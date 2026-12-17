"""Resource-bounded training and joint PD capacity planning, without simulation.

Optimality is restricted to the explicit batch menus, rectangular groups and
canonical two-region (one axis-aligned cut per wafer) fleet packing domain.
Serving rates are deterministic service-capacity proxies, not tail goodput.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
import math

from deployment_space import Hardware, Group, Scenario, route, instance_groups
from deployment_dp import layouts_for, gemm_choices
from operator_cost import translate_resource
from deployment_search import (Domain, Config, DeploymentResult, _StageSolver,
                               search_deployment)


@dataclass(frozen=True)
class Placement:
    prefill: tuple[tuple[int, Group], ...]
    decode: tuple[tuple[int, Group], ...]

    @property
    def counts(self):
        return len(self.prefill), len(self.decode)

    @property
    def signature(self):
        return tuple((phase, w, g.coords) for phase, groups in
                     (('P', self.prefill), ('D', self.decode)) for w, g in groups)


def pack_region(hw, shape, region):
    """Canonical disjoint rectangles; no area-only or folded placement."""
    r0, r1, c0, c1 = region
    rows, cols = shape
    used = set(hw.disabled_dies)
    groups = []
    for r in range(r0, r1-rows+1):
        for c in range(c0, c1-cols+1):
            coords = tuple(itertools.product(range(r,r+rows), range(c,c+cols)))
            if not used.intersection(coords):
                groups.append(Group(coords, shape))
                used.update(coords)
    return tuple(groups)


@lru_cache(maxsize=64)
def fleet_placements(hw, pshape, dshape, wafers):
    """Enumerate homogeneous phase fleets in canonical band partitions.

    Each wafer has a single P/D cut, or is entirely P/D. For the same counts,
    keep all distinct arrangements: KV routing can make them unequal.
    """
    rows, cols = hw.die_rows, hw.die_cols
    full = (0,rows,0,cols)
    patterns = [(pack_region(hw,pshape,full),()), ((),pack_region(hw,dshape,full))]
    for axis, extent in ((0,rows),(1,cols)):
        for cut in range(1,extent):
            a,b = ((0,cut,0,cols),(cut,rows,0,cols)) if axis==0 else ((0,rows,0,cut),(0,rows,cut,cols))
            for p,d in ((a,b),(b,a)):
                pg,dg = pack_region(hw,pshape,p),pack_region(hw,dshape,d)
                if pg and dg:
                    patterns.append((pg,dg))
    patterns = tuple(dict.fromkeys(patterns))
    results = {}
    for combination in itertools.combinations_with_replacement(range(len(patterns)),wafers):
        ps,ds = [],[]
        for w,index in enumerate(combination):
            pg,dg = patterns[index]
            ps.extend((w,g) for g in pg); ds.extend((w,g) for g in dg)
        if ps and ds:
            p = Placement(tuple(ps),tuple(ds))
            results[p.signature] = p
    return tuple(results.values())


def reserved_hardware(hw, fraction):
    """Static network partition: model collectives and KV never double-spend BW.

    Use the minimum directional/override bandwidth for the service profiles;
    this conservative uniform envelope supports arbitrary link overrides and
    allows translation of a profile between fleet replica origins.
    """
    minimum = min(hw.d2d_bandwidth_bytes_s_x, hw.d2d_bandwidth_bytes_s_y,
                  *(v[-1] for v in hw.link_overrides)) if hw.link_overrides else min(hw.d2d_bandwidth_bytes_s_x,hw.d2d_bandwidth_bytes_s_y)
    return replace(hw, d2d_bandwidth_bytes_s_x=minimum*(1-fraction),
                   d2d_bandwidth_bytes_s_y=minimum*(1-fraction), link_overrides=(),
                   hbm_bandwidth_bytes_s_per_stack=hw.hbm_bandwidth_bytes_s_per_stack*(1-fraction),
                   sram_rw_bandwidth_bytes_s_per_core=hw.sram_rw_bandwidth_bytes_s_per_core*(1-fraction),
                   noc_link_bandwidth_bytes_s=hw.noc_link_bandwidth_bytes_s*(1-fraction),
                   dte_bandwidth_bytes_s_per_core=hw.dte_bandwidth_bytes_s_per_core*(1-fraction),
                   inter_wafer_bandwidth_bytes_s=hw.inter_wafer_bandwidth_bytes_s*(1-fraction))


@lru_cache(maxsize=4096)
def kv_transport(hw, placement, fraction):
    """Feasible fractional uniform P-to-D transport, seconds per request byte.

    Each phase's uniform replica service emits/receives a uniform fraction of
    cache bytes at every occupied die. Route all pairs by XY/BFS. Across wafers
    use a shared bidirectional wafer-pair link and a fixed available gateway.
    This is a specified transport policy, not unconstrained max-flow capacity.
    """
    sources = [(w,c) for w,g in placement.prefill for c in g.coords]
    targets = [(w,c) for w,g in placement.decode for c in g.coords]
    loads = Counter(); max_hops = 0; remote = False
    gateway = hw.coords[0]
    share = 1/(len(sources)*len(targets))
    for (sw,s),(tw,t) in itertools.product(sources,targets):
        if sw==tw:
            paths = ((sw,_route(hw,s,t)),)
        else:
            remote = True
            paths = ((sw,_route(hw,s,gateway)),(tw,_route(hw,gateway,t)))
            loads[('wafer',sw,tw)] += share
        hops = 0
        for w,path in paths:
            hops += len(path)-1
            for a,b in zip(path,path[1:]):
                loads[('die',w,a,b)] += share
        max_hops = max(max_hops,hops)
    seconds = 0.0
    for link,load in loads.items():
        bandwidth = hw.inter_wafer_bandwidth_bytes_s if link[0]=='wafer' else hw.bandwidth((link[2],link[3]))
        seconds = max(seconds,load/(fraction*bandwidth))
    # Include source read and destination write: separate conservative KV share.
    seconds = max(seconds, 1/(fraction*hw.local_bandwidth_per_die*len(sources)),
                  1/(fraction*hw.local_bandwidth_per_die*len(targets)))
    startup = hw.collective_startup_s + max_hops*hw.hop_latency_s + (hw.inter_wafer_latency_s if remote else 0)
    return seconds, startup


@lru_cache(maxsize=8192)
def _route(hw, source, target):
    return route(source,target,hw.disabled_dies,hw.die_rows,hw.die_cols)


def cache_bytes_per_token(model):
    width = model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
    return 2*model.layers*width


def profile_memory_lower(model, scenario, group):
    # Necessary capacity bound with legal head-aligned cache partitions. It
    # ignores padding/transient bytes, so rejecting cannot discard a fit.
    lower = 2*model.parameter_count/group.size
    if scenario.phase in ('decode','prefill'):
        width = model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
        per_layer = min(math.ceil(scenario.global_batch/l.rows)*math.ceil(width/(1 if model.mla else math.gcd(l.cols,model.kv_heads)))
                        for l in layouts_for(group))
        context = scenario.context_length if scenario.phase=='decode' else scenario.sequence_length
        lower += 2*model.layers*context*per_layer
    return lower


def instance_profiles(model, hw, scenario, shape, stats, min_tp_degree=1, min_expert_tp_degree=1):
    if math.prod(shape)<min_tp_degree:
        stats['minimum_TP_rejections']+=1
        return {}
    groups = instance_groups(hw, math.prod(shape),1,shape)
    if not groups:
        return {}
    group = groups[0]
    if profile_memory_lower(model,scenario,group)>hw.usable_hbm_bytes_per_die:
        stats['capacity_lower_rejections'] += 1
        return {}
    test_m = scenario.global_batch*scenario.sequence_length
    if not gemm_choices(hw,(group,),(test_m,model.hidden,model.hidden),weight_padding=True):
        return {}
    results = {}
    for padding in (False,True):
        if padding is False and not gemm_choices(hw,(group,),(test_m,model.hidden,model.hidden)):
            continue
        for mode in ('base','W'):
            solver = _StageSolver(model,scenario,hw,groups,0,'none',mode,Domain(weight_padding=padding,min_tp_degree=min_tp_degree,
                min_expert_tp_degree=min_expert_tp_degree))
            if not solver.feasible:
                continue
            stage = solver.solve(0,model.layers,0)
            stats['solved_profiles'] += 1
            if stage is None:
                continue
            config = Config(group.size,shape,1,1,0,'none',groups,(stage,),stage.cost_s,
                            scenario.global_batch*scenario.sequence_length/stage.cost_s,mode,1,padding)
            if mode not in results or config.objective_s<results[mode].objective_s:
                results[mode] = config
    return results


def serving_score(p, d, placement, hw, prompt, output, model, ttft, tpot, reserve, headroom,
                  transport=None):
    """Joint fixed-budget service capacity; SLO applies before headroom."""
    pb,db = p[1].global_batch,d[1].global_batch
    pc,dc = p[0],d[0]
    np,nd = placement.counts
    per_byte,startup = transport or kv_transport(hw,placement,reserve)
    kv = prompt*cache_bytes_per_token(model)
    # Conservative synchronized full-prefill-batch drain, no KV/computation
    # hiding counted as WiGHT benefit; local copy/network share is reserved.
    handoff = np*pb*kv*per_byte+startup
    ttft_service = pc.objective_s+handoff
    if ttft_service>ttft or dc.objective_s>tpot:
        return None
    p_rate = np*pb/pc.objective_s
    d_rate = nd*db/((output-1)*dc.objective_s)
    kv_rate = 1/(kv*per_byte)
    capacity = min(p_rate,d_rate,kv_rate)
    return dict(capacity_requests_s=capacity,admitted_requests_s=headroom*capacity,
                prefill_capacity_requests_s=p_rate,decode_capacity_requests_s=d_rate,
                KV_capacity_requests_s=kv_rate,KV_bytes_per_request=kv,
                KV_handoff_service_s=handoff,TTFT_service_s=ttft_service,
                TPOT_worst_context_s=dc.objective_s,queue_slo_verified=False,
                prefill_replicas=np,decode_replicas=nd)


def search_pd(model, hw, settings, length, tag, progress=print):
    stats = Counter(); profiles = {'prefill':{},'decode':{}}
    reserve = settings['kv_bandwidth_fraction']
    service_hw = reserved_hardware(hw,reserve)
    for phase, batches in (('prefill',settings['prefill_batches']),('decode',settings['decode_batches'])):
        for r,c in itertools.product(range(1,hw.die_rows+1), range(1,hw.die_cols+1)):
            shape = r,c
            if r*c<settings.get('min_tp_degree',1) or not instance_groups(hw,r*c,1,shape):
                continue
            for b in batches:
                scenario = Scenario(phase,length if phase=='prefill' else 1,b,
                                    length+settings['output_tokens']-1 if phase=='decode' else 0,
                                    tag=tag)
                values = instance_profiles(model,service_hw,scenario,shape,stats,
                    settings.get('min_tp_degree',1),settings.get('min_expert_tp_degree',1))
                for mode, config in values.items():
                    limit = settings['ttft_limits_s'][tag] if phase=='prefill' else settings['tpot_limit_s']
                    if config.objective_s<=limit:
                        profiles[phase].setdefault((mode,shape),[]).append((config,scenario))
        progress(f'PROFILE {model.id} {tag} {phase}: {sum(map(len,profiles[phase].values()))} feasible',flush=True)
    winners = {}
    budget = settings['wafer_budgets'][model.id]
    for mode in ('base','W'):
        ps = {s:v for (m,s),v in profiles['prefill'].items() if m==mode}
        ds = {s:v for (m,s),v in profiles['decode'].items() if m==mode}
        best_key = None
        shape_pairs = list(itertools.product(ps,ds))
        shape_pairs.sort(key=lambda s: -min(max(v[1].global_batch/v[0].objective_s for v in ps[s[0]])/math.prod(s[0]),
                                            max(v[1].global_batch/((settings['output_tokens']-1)*v[0].objective_s) for v in ds[s[1]])/math.prod(s[1])))
        for pshape,dshape in shape_pairs:
            prate = max(v[1].global_batch/v[0].objective_s for v in ps[pshape])
            drate = max(v[1].global_batch/((settings['output_tokens']-1)*v[0].objective_s) for v in ds[dshape])
            for placement in fleet_placements(hw,pshape,dshape,budget):
                bound = settings['capacity_headroom']*min(placement.counts[0]*prate,placement.counts[1]*drate)
                if best_key is not None and bound < -best_key[0]:
                    stats['fleet_capacity_bound_pruned'] += 1
                    continue
                transport = kv_transport(hw,placement,reserve)
                for p,d in itertools.product(ps[pshape],ds[dshape]):
                    score = serving_score(p,d,placement,hw,length,settings['output_tokens'],model,
                                          settings['ttft_limits_s'][tag],settings['tpot_limit_s'],
                                          reserve,settings['capacity_headroom'],transport)
                    stats['joint_candidates'] += 1
                    if score is None:
                        continue
                    # Equal capacities favor fewer occupied dies, then fewer
                    # replicas and deterministic shape/batch/placement order.
                    occupied = placement.counts[0]*math.prod(pshape)+placement.counts[1]*math.prod(dshape)
                    key = (-score['admitted_requests_s'], occupied, sum(placement.counts),
                           pshape,dshape,p[1].global_batch,d[1].global_batch,placement.signature)
                    if best_key is None or key<best_key:
                        best_key = key
                        winners[mode] = (p,d,placement,score)
        if mode not in winners:
            raise ValueError(f'no SLO-feasible joint PD deployment: {model.id}/{tag}/{mode}')
    return winners, service_hw, dict(stats)


def training_domain(settings, model_id):
    budget=settings['wafer_budgets'][model_id]
    return Domain(pp_degrees=tuple(range(1,budget+1)),max_wafers=budget,weight_padding=True,
                  min_tp_degree=settings.get('min_tp_degree',1),
                  min_expert_tp_degree=settings.get('min_expert_tp_degree',1))


def search_training(model, hw, settings, length, tag, progress=print):
    best = {}; stats = Counter()
    budget = settings['wafer_budgets'][model.id]
    domain = training_domain(settings,model.id)
    for micro in settings['micro_batches']:
        if settings['global_batch']%micro:
            continue
        scenario = Scenario('training',length,settings['global_batch'],micro_batch=micro,tag=tag)
        try:
            result = search_deployment(model,scenario,hw,domain)
        except ValueError as error:
            if not str(error).startswith('no feasible deployment'):
                raise
            stats['infeasible_micro_batches'] += 1
            continue
        for mode,c in (('base',result.config_base),('W',result.config_W)):
            if mode not in best or (c.objective_s,math.prod(c.logical_shape),micro)<(best[mode][0].objective_s,math.prod(best[mode][0].logical_shape),best[mode][1].micro_batch):
                best[mode] = c,scenario
        stats.update({k:v for k,v in result.stats.items() if isinstance(v,(int,float))})
        progress(f'TRAIN {model.id} {tag} micro={micro}: base={result.config_base.objective_s:.6g}s W={result.config_W.objective_s:.6g}s search={result.stats["wall_time_s"]:.1f}s',flush=True)
    if len(best)!=2:
        raise ValueError(f'no training deployment: {model.id}/{tag}')
    return DeploymentResult(model,best['W'][1],hw,domain,best['base'][0],best['W'][0],
                            (best['base'][0],),(best['W'][0],),(),(),dict(stats),best['base'][1],best['W'][1])


def place_instance(config, destination):
    """Translate an origin profile to a selected fleet replica, retaining hops."""
    mapping = dict(zip(config.groups[0].coords,destination.coords))
    def group(g):
        return Group(tuple(mapping[c] for c in g.coords),g.logical_shape)
    def kernel(k):
        return replace(k,group=group(k.group),
                       base_resource=translate_resource(k.base_resource,mapping),
                       w_resource=translate_resource(k.w_resource,mapping))
    stages = []
    for stage in config.stages:
        plans = []
        for plan in stage.layers:
            nested = plan.ep_tp
            if nested:
                nested = replace(nested,tp_groups=tuple(map(group,nested.tp_groups)),
                                 ep_groups=tuple(map(group,nested.ep_groups)))
            plans.append(replace(plan,ep_tp=nested,kernels=tuple(map(kernel,plan.kernels))))
        head = replace(stage.head,kernels=tuple(map(kernel,stage.head.kernels))) if stage.head else None
        stages.append(replace(stage,layers=tuple(plans),head=head))
    return replace(config,groups=(destination,),stages=tuple(stages))
