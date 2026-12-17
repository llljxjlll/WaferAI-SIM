"""Global Sigma deployment search for a whole model/phase, without simulation.

Outer TP/DP/ZeRO/recompute/embedding choices are enumerated. A layout-aware
chain DP binds forward/backward weights. A second exact contiguous-partition
DP chooses PP cuts and degree jointly, retaining memory/time Pareto labels.
Only PP traverses wafer boundaries; DP replicas share a wafer at each stage.
Thus unrestricted degrees are finite: DP <= batch and available dies, PP <=
transformer layers. Optional domain constraints can narrow these bounds.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from .deployment_space import (Hardware,Group,Model,Scenario,NestedGroups,
                                   digest,factors,instance_groups,nested_groups,load_models,paper_scenarios)
    from .deployment_dp import (Layout,LayerPlan,Kernel,Variant,layer_plans,linear_variants,
                                gemm_choices,conversion,collective_template,non_gemm_time,weight_storage_shape,projection_output_blocks)
    from .deployment_pair_selection import select_case_pairs
except ImportError:
    from deployment_space import (Hardware,Group,Model,Scenario,NestedGroups,
                                  digest,factors,instance_groups,nested_groups,load_models,paper_scenarios)
    from deployment_dp import (Layout,LayerPlan,Kernel,Variant,layer_plans,linear_variants,
                               gemm_choices,conversion,collective_template,non_gemm_time,weight_storage_shape,projection_output_blocks)
    from deployment_pair_selection import select_case_pairs

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Domain:
    tp_sizes: tuple[int,...] | None = None
    min_tp_degree: int = 1
    min_expert_tp_degree: int = 1
    dp_degrees: tuple[int,...] | None = None
    pp_degrees: tuple[int,...] | None = None
    zero_stages: tuple[int,...] = (0,1,2,3)
    recompute_modes: tuple[str,...] = ('selective','full')
    nesting_orders: tuple[str,...] = ('compact_ep','compact_tp')
    ep_degrees: tuple[int,...] | None = None
    max_wafers: int | None = None
    top_k: int = 5
    near_optimal_fraction: float = 0.05
    weight_padding: bool = False
    physical_rectangles_only: bool = True

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        for name in ('tp_sizes','dp_degrees','pp_degrees','zero_stages','recompute_modes',
                     'nesting_orders','ep_degrees'):
            if d.get(name) is not None:
                d[name] = tuple(d[name])
        return cls(**d)

    def __post_init__(self):
        for name in ('min_tp_degree','min_expert_tp_degree'):
            if not isinstance(getattr(self,name),int) or getattr(self,name)<1:
                raise ValueError(f'{name} must be a positive integer')
        if not self.physical_rectangles_only:
            raise ValueError('deployment search requires bounded physical rectangles')
        if not self.zero_stages or any(v not in (0,1,2,3) for v in self.zero_stages):
            raise ValueError('ZeRO stages must be 0..3')
        if any(v not in ('selective','full') for v in self.recompute_modes):
            raise ValueError('unknown recompute policy')
        for name in ('tp_sizes','dp_degrees','pp_degrees','ep_degrees'):
            values = getattr(self,name)
            if values is not None and (not values or min(values)<1):
                raise ValueError(f'{name} must be nonempty positive integers')
        if self.max_wafers is not None and self.max_wafers<1:
            raise ValueError('max_wafers must be positive')


def parameter_state_bytes(training: bool, zero: int, dp: int) -> float:
    if not training:
        return 2.0
    return (16.0,4.0+12.0/dp,2.0+14.0/dp,16.0/dp)[zero]


@dataclass(frozen=True)
class StagePlan:
    start: int
    end: int
    cost_s: float
    tail_s: float
    weight_bytes_per_die: float
    saved_activation_or_kv_bytes_per_die: float
    transient_bytes_per_die: float
    hbm_peak_bytes_per_die: float
    boundary_s: float
    layers: tuple[LayerPlan,...]
    head: Variant | None = None
    layer_parameter_padding_state_bytes_per_die: float = 0.0


@dataclass(frozen=True)
class Config:
    tp_degree: int
    logical_shape: tuple[int,int]
    dp_degree: int
    pp_degree: int
    zero_stage: int
    recompute: str
    groups: tuple[Group,...]
    stages: tuple[StagePlan,...]
    objective_s: float
    throughput_per_s: float
    mode: str
    micro_batches: int
    weight_padding: bool = False

    @property
    def id(self):
        return digest((self.mode,self.tp_degree,self.logical_shape,self.dp_degree,self.pp_degree,self.weight_padding,
                       self.zero_stage,self.recompute,[(s.start,s.end,s.cost_s) for s in self.stages]))

    @property
    def wafer_count(self):
        return self.pp_degree


@dataclass
class DeploymentResult:
    model: Model
    scenario: Scenario
    hardware: Hardware
    domain: Domain
    config_base: Config
    config_W: Config
    top_base: tuple[Config,...]
    top_W: tuple[Config,...]
    resource_pareto_base: tuple[dict[str,Any],...]
    resource_pareto_W: tuple[dict[str,Any],...]
    stats: dict[str,Any]
    # Serving/training capacity objectives can choose a different batch for
    # each cost model. Keep the execution recipe attached to its own config.
    scenario_base: Scenario | None = None
    scenario_W: Scenario | None = None


@dataclass(frozen=True)
class _LayerLabel:
    time: float
    memory: float
    transient: float
    layout: Layout
    path: tuple[LayerPlan,...]


@lru_cache(maxsize=1)
def _native_frontier():
    import ctypes
    import hashlib
    binary=Path(__file__).parent.parent/'build/deployment_frontier.so'
    try:
        metadata=json.loads(binary.with_suffix('.json').read_text())
        if (metadata['source_sha256']!=hashlib.sha256(Path(__file__).with_name('deployment_frontier.cpp').read_bytes()).hexdigest()
                or metadata['library_sha256']!=hashlib.sha256(binary.read_bytes()).hexdigest()):
            return None
        function=ctypes.CDLL(str(binary)).deployment_frontier
        function.argtypes=[ctypes.c_size_t,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),
                           ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int),
                           ctypes.POINTER(ctypes.c_ulonglong)]
        function.restype=ctypes.c_longlong
        return function
    except (OSError,ValueError,KeyError):
        return None


def _prune_layer_labels(labels: Sequence[_LayerLabel], *, use_native: bool = True) -> list[_LayerLabel]:
    if use_native and len(labels)>=512 and (function:=_native_frontier()) is not None:
        import ctypes
        from array import array
        layouts={}
        ids=array('i',(layouts.setdefault(v.layout,len(layouts)) for v in labels))
        times=array('d',(v.time for v in labels));memory=array('d',(v.memory for v in labels))
        transient=array('d',(v.transient for v in labels));indices=array('Q',[0])*len(labels)
        count=function(len(labels),(ctypes.c_double*len(labels)).from_buffer(times),
                       (ctypes.c_double*len(labels)).from_buffer(memory),
                       (ctypes.c_double*len(labels)).from_buffer(transient),
                       (ctypes.c_int*len(labels)).from_buffer(ids),
                       (ctypes.c_ulonglong*len(labels)).from_buffer(indices))
        if count>=0:
            return [labels[indices[i]] for i in range(count)]
    # Sweep time; a Fenwick prefix-min index certifies dominance in memory
    # and transient footprint in O(n log n), without truncating the frontier.
    from bisect import bisect_left
    buckets={}
    for label in labels:
        buckets.setdefault(label.layout,[]).append(label)
    result=[]
    for bucket in buckets.values():
        if len({v.transient for v in bucket})==1:
            # A common residual layout often has a fixed transient footprint.
            # Its frontier is then two-dimensional: a sorted prefix minimum
            # is exactly the same dominance test without a Fenwick query.
            best_memory=math.inf
            for label in sorted(bucket,key=lambda v:(v.time,v.memory)):
                if label.memory<best_memory:
                    result.append(label)
                    best_memory=label.memory
            continue
        memories=sorted({v.memory for v in bucket})
        tree=[math.inf]*(len(memories)+1)
        for label in sorted(bucket,key=lambda v:(v.time,v.memory,v.transient)):
            index=bisect_left(memories,label.memory)+1
            cursor=index;best=math.inf
            while cursor:
                best=min(best,tree[cursor]);cursor-=cursor&-cursor
            if best<=label.transient:
                continue
            result.append(label)
            while index<len(tree):
                tree[index]=min(tree[index],label.transient);index+=index&-index
    return result


class _StageSolver:
    def __init__(self, model: Model, scenario: Scenario, hw: Hardware, groups: tuple[Group,...],
                 zero: int, recompute: str, mode: str, domain: Domain):
        self.model,self.scenario,self.hw,self.groups = model,scenario,hw,groups
        self.group,self.zero,self.recompute,self.mode,self.domain = groups[0],zero,recompute,mode,domain
        self.dp = len(groups)
        self.training = scenario.phase=='training'
        self.local_batch = scenario.micro_batch if self.training else scenario.global_batch//self.dp
        self.micro_batches = scenario.global_batch//(self.dp*scenario.micro_batch) if self.training else 1
        self.local_scenario = replace(scenario,global_batch=self.local_batch)
        self.options: dict[str,tuple[LayerPlan,...]] = {}
        self.stage_cache = {}
        self.state_cache = {}
        self.fast_state_cache = {}
        self.use_fast_paths = True
        self.use_capacity_lower_bound = True
        self.reuse_boundary_states = True
        self.head_cache = {}
        self.parameter_collective_coefficients = {}
        self.stats = Counter()
        kinds = {model.layer_kind(i) for i in range(model.layers)}
        self.layer_parameter_counts={kind:model.layer_parameters(kind) for kind in kinds}
        self.boundary_parameter_count=model.residual_parameters
        self.padded_vocab=math.ceil(model.vocab/self.group.size)*self.group.size
        self.padded_hidden=math.ceil(model.hidden/self.group.size)*self.group.size if domain.weight_padding else model.hidden
        self.state_factor=parameter_state_bytes(self.training,self.zero,self.dp)/self.group.size
        for kind in kinds:
            if self.group.size < domain.min_tp_degree:
                plans = ()
            elif kind=='dense':
                plans = layer_plans(model,self.local_scenario,hw,self.group,kind,None,recompute,mode,domain.weight_padding)
            else:
                all_plans = []
                for ep in factors(self.group.size):
                    if self.group.size//ep < domain.min_expert_tp_degree:
                        continue
                    if model.experts%ep or (domain.ep_degrees is not None and ep not in domain.ep_degrees):
                        continue
                    for order in domain.nesting_orders:
                        nested = nested_groups(self.group,model.experts,ep,order)
                        all_plans.extend(layer_plans(model,self.local_scenario,hw,self.group,kind,
                                                     nested,recompute,mode,domain.weight_padding))
                plans = tuple(all_plans)
            # EP placement changes only this layer's cost, not future tensor
            # ownership or uniform resident bytes. Keep its full cost/KV front.
            frontier = []
            width=model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
            def footprint(plan):
                return (math.ceil(self.local_batch/plan.cache_rows)*math.ceil(width/plan.cache_cols)
                        if scenario.phase!='training' else 0)
            for plan in sorted(plans,key=lambda v:(v.cost_s,-v.kv_shards)):
                if any(old.residual_layout==plan.residual_layout and old.cost_s<=plan.cost_s and
                       footprint(old)<=footprint(plan) and
                       old.parameter_padding_elements_per_die<=plan.parameter_padding_elements_per_die and
                       old.transient_bytes_per_die<=plan.transient_bytes_per_die for old in frontier):
                    continue
                frontier.append(plan)
            self.options[kind] = tuple(frontier)
        self.minimum_memory_cache={}
        self.minimum_transient={kind:min((plan.transient_bytes_per_die for plan in plans),default=math.inf)
                                for kind,plans in self.options.items()}

    @property
    def feasible(self):
        return all(self.options.values())

    def _boundary_parameters(self, first: bool, last: bool) -> int:
        model = self.model
        residual = self.boundary_parameter_count
        padding=self.padded_vocab*self.padded_hidden-model.vocab*model.hidden
        if model.tied_embeddings:
            # One copy if on the same stage, two explicit copies across PP.
            return residual+padding if first or last else 0
        return ((residual//2+(padding if self.domain.weight_padding else 0)) if first else 0)+(residual-residual//2+padding if last else 0)

    def _sync(self, parameters: int) -> float:
        if not self.training:
            return 0.0
        hw,p,dp = self.hw,self.group.size,self.dp
        phases = (('reduce_scatter','all_gather') if self.zero==0 else
                  ('reduce_scatter','all_gather','all_gather') if self.zero==1 else
                  ('reduce_scatter','all_gather') if self.zero==2 else ())
        network = sum(self._parameter_collective(parameters,op) for op in phases)
        optimizer_traffic = 30*parameters/(p*(dp if self.zero else 1))
        optimizer = optimizer_traffic/hw.local_bandwidth_per_die
        return network+optimizer

    def _parameter_collective(self, parameters: int, operation: str) -> float:
        if self.dp<=1:
            return 0.0
        hw,p = self.hw,self.group.size
        if operation not in self.parameter_collective_coefficients:
            loads,max_hops = defaultdict_float(),0
            for index in range(p):
                members = tuple(group.coords[index] for group in self.groups)
                template,hops = collective_template(hw,members,operation)
                max_hops = max(max_hops,hops)
                for link,unit in template:
                    loads[link] += 2/p*unit
            self.parameter_collective_coefficients[operation]=(
                max((amount/hw.bandwidth(link) for link,amount in loads.items()),default=0.0),
                hw.collective_startup_s+max_hops*hw.hop_latency_s)
        slope,constant=self.parameter_collective_coefficients[operation]
        return parameters*slope+constant

    def _head(self, previous: Layout) -> tuple[float,Variant | None]:
        if previous in self.head_cache:
            return self.head_cache[previous]
        scenario,model,hw,group = self.local_scenario,self.model,self.hw,self.group
        m = scenario.global_batch*scenario.sequence_length if self.training else scenario.global_batch
        candidates = linear_variants(hw,group,m,model.hidden,
                                     model.vocab if self.domain.weight_padding else self.padded_vocab,'lm_head',
                                     self.training,self.recompute,self.mode,weight_padding=self.domain.weight_padding)
        best = None
        for candidate in candidates:
            extra = conversion(hw,group,previous,candidate.input_layout,m,model.hidden)*(2 if self.training else 1)
            # Sharded vocabulary loss requires a scalar max/sum reduction,
            # not an all-gather of the full logits.
            loss = non_gemm_time(hw,m,model.vocab,group.size,3,self.training)
            value = candidate.cost_s+extra+loss
            if best is None or value < best[0]:
                kernels=[]
                for kernel in candidate.kernels:
                    valid=(m,model.hidden,model.vocab) if kernel.role=='dX' else (
                           (model.hidden,model.vocab,m) if kernel.role=='dW' else (m,model.vocab,model.hidden))
                    kernels.append(replace(kernel,shape=valid,
                        parameter_valid_shape=(model.hidden,model.vocab),
                        note='vocabulary padded for TP storage; extra logits masked; padding weights included in HBM'))
                best = value,replace(candidate,cost_s=value,conversion_s=candidate.conversion_s+extra,
                                      non_gemm_s=candidate.non_gemm_s+loss,kernels=tuple(kernels))
        self.head_cache[previous] = best if best is not None else (math.inf,None)
        return self.head_cache[previous]

    def _parameters(self, counts: tuple[int,int]) -> int:
        return (counts[0]*self.layer_parameter_counts.get('dense',0)+
                counts[1]*self.layer_parameter_counts.get('moe',0))

    def _stored_memory(self, plan: LayerPlan, inflight: int) -> float:
        padding=plan.parameter_padding_elements_per_die*parameter_state_bytes(self.training,self.zero,self.dp)
        if self.training:
            return padding+plan.activation_bytes_per_die*inflight
        if self.scenario.phase in ('decode','prefill'):
            width=self.model.kv_rank+self.model.rope_dim if self.model.mla else 2*self.model.kv_heads*self.model.head_dim
            return padding+(math.ceil(self.local_batch/plan.cache_rows)*math.ceil(width/plan.cache_cols)*
                    (self.scenario.context_length if self.scenario.phase=='decode' else self.scenario.sequence_length)*2)
        return padding

    def _fast_states(self, counts: tuple[int,int], inflight: int):
        key=counts,inflight
        if key in self.fast_state_cache:
            return self.fast_state_cache[key]
        if sum(counts)==0:
            return (_LayerLabel(0,0,0,Layout(),()),)
        kind='moe' if counts[1] else 'dense'
        prior=(counts[0],counts[1]-1) if counts[1] else (counts[0]-1,0)
        states={}
        tokens=self.local_batch*self.scenario.sequence_length
        for old in self._fast_states(prior,inflight):
            for plan in self.options[kind]:
                extra=conversion(self.hw,self.group,old.layout,plan.residual_layout,tokens,self.model.hidden)
                extra*=2 if self.training else 1
                value=_LayerLabel(old.time+extra+plan.cost_s,
                                  old.memory+self._stored_memory(plan,inflight),
                                  max(old.transient,plan.transient_bytes_per_die),
                                  plan.residual_layout,old.path+(plan,))
                previous=states.get(value.layout)
                if previous is None or (value.time,value.memory,value.transient)<(previous.time,previous.memory,previous.transient):
                    states[value.layout]=value
        result=tuple(states.values())
        self.fast_state_cache[key]=result
        return result

    def _states(self, counts: tuple[int,int], inflight: int, first: bool, last: bool):
        key = counts,inflight,first,last
        if key in self.state_cache:
            return self.state_cache[key]
        if sum(counts)==0:
            return (_LayerLabel(0,0,0,Layout(),()),)
        model,scenario,hw,p = self.model,self.local_scenario,self.hw,self.group.size
        parameters = self._parameters(counts)+self._boundary_parameters(first,last)
        weight = math.ceil(parameters*self.state_factor)
        if weight >= hw.usable_hbm_bytes_per_die:
            self.state_cache[key] = ()
            return ()
        if self.use_capacity_lower_bound:
            if inflight not in self.minimum_memory_cache:
                self.minimum_memory_cache[inflight]={kind:min((self._stored_memory(plan,inflight) for plan in plans),default=math.inf)
                                                     for kind,plans in self.options.items()}
            memory_lower=sum(count*self.minimum_memory_cache[inflight].get(kind,0)
                             for count,kind in zip(counts,('dense','moe')) if count)
            transient_lower=max((self.minimum_transient[kind]
                                 for count,kind in zip(counts,('dense','moe')) if count),default=0)
            if weight+memory_lower+transient_lower>hw.usable_hbm_bytes_per_die:
                self.state_cache[key]=()
                self.stats['stage_capacity_lower_bound_pruned']+=1
                return ()
        if self.reuse_boundary_states and (first or last):
            # Embedding/head residency only tightens the capacity budget;
            # the interior layer paths and their time/memory dominance are
            # identical. Filter the shared frontier instead of rebuilding it
            # for all four combinations of boundary flags.
            result=tuple(label for label in self._states(counts,inflight,False,False)
                         if weight+label.memory+label.transient<=hw.usable_hbm_bytes_per_die)
            self.state_cache[key]=result
            return result
        tokens = scenario.global_batch*scenario.sequence_length
        kind='moe' if counts[1] else 'dense'
        previous_counts=(counts[0],counts[1]-1) if counts[1] else (counts[0]-1,0)
        previous = self._states(previous_counts,inflight,first,last)
        choices = []
        for old in previous:
            for plan in self.options[kind]:
                extra = conversion(hw,self.group,old.layout,plan.residual_layout,tokens,model.hidden)
                extra *= 2 if self.training else 1
                stored=self._stored_memory(plan,inflight)
                memory = old.memory+stored
                transient = max(old.transient,plan.transient_bytes_per_die)
                if weight+memory+transient > hw.usable_hbm_bytes_per_die:
                    continue
                choices.append(_LayerLabel(old.time+extra+plan.cost_s,memory,transient,
                                           plan.residual_layout,old.path+(plan,)))
        result = tuple(_prune_layer_labels(choices))
        self.stats['layout_labels'] += len(result)
        self.state_cache[key] = result
        return result

    def solve(self, start: int, end: int, distance_from_end: int) -> StagePlan | None:
        model,scenario,hw,p = self.model,self.local_scenario,self.hw,self.group.size
        first,last = start==0,end==model.layers
        dense = (end-start if not model.experts else max(0,min(end,model.dense_prefix)-start))
        counts=dense,end-start-dense
        inflight = min(self.micro_batches,distance_from_end+1) if self.training else 1
        cache_key = counts,first,last,inflight
        if cache_key in self.stage_cache:
            return self.stage_cache[cache_key]
        self.stats['stage_problems'] += 1
        parameters = self._parameters(counts)+self._boundary_parameters(first,last)
        weight = math.ceil(parameters*self.state_factor)
        if weight >= hw.usable_hbm_bytes_per_die:
            self.stats['stage_hbm_rejections'] += 1
            self.stage_cache[cache_key] = None
            return None
        tokens = scenario.global_batch*scenario.sequence_length
        head_scratch=0.0
        if last and self.domain.weight_padding:
            head_m=tokens if self.training else scenario.global_batch
            mp=math.ceil(head_m/p)*p
            head_scratch=2*(mp*self.padded_hidden-head_m*model.hidden+
                            mp*self.padded_vocab-head_m*model.vocab)
        states=None
        if self.use_fast_paths:
            unconstrained=self._fast_states(counts,inflight)
            def terminal(value):
                return value.time+(self._head(value.layout)[0] if last else
                       conversion(hw,self.group,value.layout,Layout(),tokens,model.hidden)*(2 if self.training else 1))
            if unconstrained:
                fastest=min(unconstrained,key=lambda label:(terminal(label),label.memory,label.transient))
                if weight+fastest.memory+max(fastest.transient,head_scratch)<=hw.usable_hbm_bytes_per_die:
                    states=(fastest,)
                    self.stats['capacity_certified_shortest_paths']+=1
        if states is None:
            self.stats['capacity_constrained_Pareto_queries']+=1
            states = self._states(counts,inflight,first,last)
        if not states:
            self.stage_cache[cache_key] = None
            return None
        best = None
        for label in states:
            transient=max(label.transient,head_scratch)
            if weight+label.memory+transient>hw.usable_hbm_bytes_per_die:
                continue
            padding_elements=sum(plan.parameter_padding_elements_per_die for plan in label.path)
            padding_state=padding_elements*parameter_state_bytes(self.training,self.zero,self.dp)
            actual_parameters=math.ceil(parameters+padding_elements*p)
            head_cost,head = self._head(label.layout) if last else (0.0,None)
            extra = conversion(hw,self.group,label.layout,Layout(),tokens,model.hidden) if not last else 0
            extra *= 2 if self.training else 1
            embedding = non_gemm_time(hw,tokens,model.hidden,p,2,self.training) if first else 0
            boundary = 0.0
            if not first:
                boundary = (2*tokens*model.hidden/hw.inter_wafer_bandwidth_bytes_s+
                            hw.inter_wafer_latency_s)*(2 if self.training else 1)
            fsdp = 0.0
            if self.training and self.zero==3 and self.dp>1:
                # Explicit additional parameter AG (fwd+dX+recompute) and dW
                # RS. This exposed term is identical in both objective models.
                passes = 4 if self.recompute=='full' else 3
                fsdp = ((passes-1)*self._parameter_collective(actual_parameters,'all_gather')+
                        self._parameter_collective(actual_parameters,'reduce_scatter'))
                projection_count = (counts[0]*len(model.projections('dense'))+
                                    counts[1]*len(model.projections('moe'))+(1 if last else 0))
                fsdp += passes*max(0,projection_count-1)*hw.collective_startup_s
            value = label.time+head_cost+extra+embedding+boundary+fsdp
            if not math.isfinite(value):
                continue
            if best is None or value < best.cost_s:
                best = StagePlan(start,end,value,self._sync(actual_parameters),weight+padding_state,label.memory-padding_state,
                                 transient,weight+label.memory+transient,boundary,
                                 label.path,head,padding_state)
        self.stage_cache[cache_key] = best
        return best


def defaultdict_float():
    from collections import defaultdict
    return defaultdict(float)


@dataclass(frozen=True)
class _PPLabel:
    body: float
    tail: float
    stage: tuple[int,int,StagePlan] | None
    following: '_PPLabel | None' = None


def _pp_frontier(labels: Iterable[_PPLabel]) -> list[_PPLabel]:
    answer = []
    best_tail=math.inf
    for value in sorted(labels,key=lambda v:(v.body,v.tail)):
        if value.tail>=best_tail:
            continue
        answer.append(value)
        best_tail=value.tail
    return answer


def pipeline_dp(solver: _StageSolver, allowed: Sequence[int]) -> tuple[tuple[int,float,tuple[StagePlan,...]],...]:
    """Choose all PP degrees and contiguous cuts in one backward DP.

    Distance from the last stage determines 1F1B activation residency, so it
    does not depend on an unknown total PP degree. This avoids an O(L^4)
    rerun for every degree. Max stage time and exposed sync retain a Pareto
    frontier, rather than greedily balancing layer counts.
    """
    layers = solver.model.layers
    allowed = set(allowed)
    if not allowed:
        return ()
    previous = {layers:[_PPLabel(0,0,None)]}
    results = []
    for count in range(1,min(layers,max(allowed))+1):
        current = {}
        for start in range(layers-count,-1,-1):
            options = []
            for end,labels in previous.items():
                if end<=start:
                    continue
                stage = solver.solve(start,end,count-1)
                if stage is None:
                    continue
                for label in labels:
                    body = max(stage.cost_s,label.body) if solver.training else stage.cost_s+label.body
                    options.append(_PPLabel(body,max(stage.tail_s,label.tail),(start,end,stage),label))
            if options:
                current[start] = _pp_frontier(options)
        if count in allowed and 0 in current:
            label = min(current[0],key=lambda v:((solver.micro_batches+count-1)*v.body+v.tail
                                                if solver.training else v.body))
            cost = (solver.micro_batches+count-1)*label.body+label.tail if solver.training else label.body
            stages=[]
            cursor=label
            while cursor.stage is not None:
                start,end,stage=cursor.stage
                stages.append(replace(stage,start=start,end=end))
                cursor=cursor.following
            results.append((count,cost,tuple(stages)))
        previous = current
        if not previous:
            break
    return tuple(results)


def _resource_frontier(configs: Sequence[Config]) -> tuple[dict[str,Any],...]:
    answer = []
    best = math.inf
    for wafers in sorted({c.wafer_count for c in configs}):
        value = min((c for c in configs if c.wafer_count==wafers),key=lambda c:c.objective_s)
        if value.objective_s < best:
            best = value.objective_s
            answer.append({'wafers':wafers,'objective_s':value.objective_s,'config_id':value.id})
    return tuple(answer)


def search_deployment(model: Model, scenario: Scenario, hardware: Hardware,
                      domain: Domain | None = None, progress=None, *, prune_outer: bool = True) -> DeploymentResult:
    domain = domain or Domain()
    start_time = time.perf_counter()
    ranked: dict[str,list[Config]] = {'base':[],'W':[]}
    by_resource: dict[str,dict[int,Config]] = {'base':{},'W':{}}
    stats = Counter()
    ranks_domain = domain.tp_sizes or tuple(range(len(hardware.coords),0,-1))
    pp_domain = tuple(p for p in (domain.pp_degrees or range(1,model.layers+1))
                      if p<=model.layers and (domain.max_wafers is None or p<=domain.max_wafers))
    if not pp_domain:
        raise ValueError('empty PP/resource search domain')
    for ranks in ranks_domain:
        if ranks<domain.min_tp_degree or ranks>len(hardware.coords):
            continue
        for rows in factors(ranks):
            shape = rows,ranks//rows
            available=instance_groups(hardware,ranks,1,shape)
            if not available:
                stats['physical_rectangle_rejections']+=1
                continue
            group0 = available[0]
            # Preserve the exact-storage domain and optionally add a common
            # TP-aligned storage contract. No existing candidate is removed.
            test_m = scenario.micro_batch*scenario.sequence_length if scenario.phase=='training' else scenario.global_batch*scenario.sequence_length
            if not gemm_choices(hardware,(group0,),(test_m,model.hidden,model.hidden),weight_padding=domain.weight_padding):
                stats['weight_divisibility_rejections'] += 1
                continue
            exact_common=bool(gemm_choices(hardware,(group0,),(test_m,model.hidden,model.hidden)))
            padding_redundant=all(k%ranks==0 and (n//projection_output_blocks(name,model))%ranks==0
                                  for kind in {model.layer_kind(i) for i in range(model.layers)}
                                  for name,k,n,_ in model.projections(kind))
            storage_modes=(False,True) if domain.weight_padding and not padding_redundant else (False,)
            replicas = scenario.global_batch//scenario.micro_batch if scenario.phase=='training' else scenario.global_batch
            for dp in domain.dp_degrees or factors(replicas):
                if replicas%dp or ranks*dp>len(hardware.coords):
                    continue
                groups = instance_groups(hardware,ranks,dp,shape)
                if not groups:
                    continue
                zeros = domain.zero_stages if scenario.phase=='training' else (0,)
                if dp==1:
                    zeros = (min(zeros),)
                recomputes = domain.recompute_modes if scenario.phase=='training' else ('none',)
                for zero,recompute,padding in itertools.product(zeros,recomputes,storage_modes):
                    if not padding and not exact_common:
                        continue
                    for mode in ('base','W'):
                        stats['outer_families'] += 1
                        stats['padded_outer_families' if padding else 'exact_outer_families']+=1
                        solver = _StageSolver(model,scenario,hardware,groups,zero,recompute,mode,
                                              replace(domain,weight_padding=padding))
                        if not solver.feasible:
                            stats['empty_sigma_families'] += 1
                            continue
                        minimum_body=sum(min(plan.cost_s for plan in solver.options[model.layer_kind(i)])
                                         for i in range(model.layers))
                        tokens=solver.local_batch*scenario.sequence_length
                        boundary=(2*tokens*model.hidden/hardware.inter_wafer_bandwidth_bytes_s+
                                  hardware.inter_wafer_latency_s)*(2 if solver.training else 1)
                        retained=[]
                        for pp in pp_domain:
                            lower=(solver.micro_batches+pp-1)*(minimum_body+(pp-1)*boundary)/pp if solver.training else minimum_body+(pp-1)*boundary
                            incumbent=by_resource[mode].get(pp)
                            if prune_outer and incumbent is not None and lower>incumbent.objective_s+max(1e-15,incumbent.objective_s*1e-12):
                                stats['outer_PP_time_bound_pruned']+=1
                            else:
                                retained.append(pp)
                        if not retained:
                            stats['outer_families_time_pruned']+=1
                            continue
                        for pp,cost,stages in pipeline_dp(solver,retained):
                            if scenario.phase=='decode' and scenario.tpot_limit_s is not None and cost>scenario.tpot_limit_s:
                                stats['tpot_rejections'] += 1
                                continue
                            units = scenario.global_batch*scenario.sequence_length if scenario.phase!='decode' else scenario.global_batch
                            config = Config(ranks,shape,dp,pp,zero,recompute,groups,stages,
                                            cost,units/cost,mode,solver.micro_batches,padding)
                            ranked[mode].append(config)
                            ranked[mode].sort(key=lambda c:(c.objective_s,c.wafer_count,c.tp_degree,c.dp_degree,
                                                            c.logical_shape,c.zero_stage,c.recompute))
                            del ranked[mode][domain.top_k:]
                            previous = by_resource[mode].get(pp)
                            if previous is None or cost < previous.objective_s:
                                by_resource[mode][pp] = config
                            stats['feasible_configs'] += 1
                        stats.update(solver.stats)
                if progress:
                    progress({'ranks':ranks,'shape':shape,'dp':dp,'feasible':stats['feasible_configs']})
    for mode in ranked:
        ranked[mode].sort(key=lambda c:(c.objective_s,c.wafer_count,c.tp_degree,c.dp_degree,c.logical_shape,
                                        c.zero_stage,c.recompute))
    if not ranked['base'] or not ranked['W']:
        raise ValueError(f'no feasible deployment for {model.id}/{scenario.key}')
    stats['wall_time_s'] = time.perf_counter()-start_time
    stats['model_layers'] = model.layers
    stats['pp_degrees_considered'] = len(pp_domain)
    return DeploymentResult(model,scenario,hardware,domain,ranked['base'][0],ranked['W'][0],
                            tuple(ranked['base'][:domain.top_k]),tuple(ranked['W'][:domain.top_k]),
                            _resource_frontier(tuple(by_resource['base'].values())),
                            _resource_frontier(tuple(by_resource['W'].values())),dict(stats))


from operator_cost import translate_resource

def kernel_dict(kernel: Kernel) -> dict[str,Any]:
    return {'name':kernel.name,'role':kernel.role,'M':kernel.shape[0],'N':kernel.shape[1],'K':kernel.shape[2],
            'padded_M':kernel.padded_shape[0],'padded_N':kernel.padded_shape[1],'padded_K':kernel.padded_shape[2],
            'sigma':asdict(kernel.sigma) if kernel.sigma else None,
            'input_layout':asdict(kernel.input_layout),'weight_layout':asdict(kernel.weight_layout),
            'output_layout':asdict(kernel.output_layout),'topology_id':kernel.group.key,
            'multiplicity':kernel.multiplicity,'T_base_s':kernel.base_s,'T_W_s':kernel.w_s,
            'compute_s':kernel.compute_s,'local_memory_s':kernel.memory_s,
            'HBM_service_s':kernel.memory_s,'HBM_bytes_per_die_per_matrix':kernel.hbm_bytes_per_die,
            'communication_streams':kernel.communication_streams,
            'same_schedule_T_base_s':kernel.same_schedule_base_s or kernel.base_s,
            'resource_audit_per_matrix':{
                'base':kernel.base_resource.audit() if kernel.base_resource else None,
                'W':kernel.w_resource.audit() if kernel.w_resource else None},
            'communication_lower_s':kernel.communication_s,'note':kernel.note,
            'parameter_valid_shape_KN':kernel.parameter_valid_shape,
            'parameter_padded_shape_KN':kernel.parameter_padded_shape,
            'parameter_output_blocks':kernel.parameter_output_blocks,
            'parameter_alignment':kernel.parameter_alignment,
            'padding_transform_s':kernel.padding_transform_s,
            'feasible_forward_sigma_candidates':kernel.candidate_count}


def config_dict(config: Config, model: Model, scenario: Scenario, hardware: Hardware,
                 include_kernels: bool = True) -> dict[str,Any]:
    stages = []
    for stage_id,stage in enumerate(config.stages):
        layer_records = []
        for offset,plan in enumerate(stage.layers):
            record = {'layer_index':stage.start+offset,'kind':plan.kind,
                      'residual_layout':asdict(plan.residual_layout),'cost_s':plan.cost_s,
                      'conversion_s':plan.transitions_s,'non_gemm_s':plan.non_gemm_s,
                      'training_saved_activation_bytes_per_die':plan.activation_bytes_per_die,
                      'parameter_padding_elements_per_die':plan.parameter_padding_elements_per_die,
                      'padding_scratch_upper_bytes_per_die':plan.padding_scratch_upper_bytes_per_die,
                      'kv_shards':plan.kv_shards,'cache_rows':plan.cache_rows,'cache_cols':plan.cache_cols,
                      'weight_bindings':[{'linear':k.name,'topology_id':k.group.key,
                                          'stored_weight_layout':asdict(k.weight_layout),
                                          'valid_shape_KN':k.parameter_valid_shape,
                                          'padded_shape_KN':k.parameter_padded_shape,
                                          'output_blocks':k.parameter_output_blocks}
                                         for k in plan.kernels if k.role=='fwd'],
                      'EP_TP':({'EP':plan.ep_tp.ep_degree,'TP':plan.ep_tp.tp_degree,
                                'nesting':plan.ep_tp.nesting,
                                'EP_group_topology_ids':[g.key for g in plan.ep_tp.ep_groups],
                                'TP_group_topology_ids':[g.key for g in plan.ep_tp.tp_groups]}
                               if plan.ep_tp else None)}
            if include_kernels:
                record['GEMMs'] = [kernel_dict(k) for k in plan.kernels]
            layer_records.append(record)
        stages.append({'stage_id':stage_id,'wafer_id':stage_id,
                       'layer_range':[stage.start,stage.end],
                       'stage_time_s':stage.cost_s,'exposed_DP_and_optimizer_s':stage.tail_s,
                       'weight_and_training_state_bytes_per_die':stage.weight_bytes_per_die,
                       'layer_parameter_padding_state_bytes_per_die':stage.layer_parameter_padding_state_bytes_per_die,
                       'saved_activations_or_KV_bytes_per_die':stage.saved_activation_or_kv_bytes_per_die,
                       'transient_bytes_per_die':stage.transient_bytes_per_die,
                       'peak_HBM_bytes_per_die':stage.hbm_peak_bytes_per_die,
                       'usable_HBM_bytes_per_die':hardware.usable_hbm_bytes_per_die,
                       'PP_boundary_s':stage.boundary_s,'global_sigma_assignment':layer_records,
                       'lm_head':([kernel_dict(k) for k in stage.head.kernels]
                                  if stage.head and include_kernels else [])})
    tokens = scenario.global_batch*scenario.sequence_length if scenario.phase!='decode' else scenario.global_batch
    return {'schema_version':'mesh_overlap.deployment_config.v1','id':config.id,
            'model':model.id,'scenario':asdict(scenario),'mode':config.mode,
            'cost_model':('exposed initial-shard HBM + isolated compute/local transport + isolated routed collective/endpoint service'
                          if config.mode=='base' else
                          'exposed initial-shard HBM + numerical mesh schedule and joint NoC/DTE/SRAM replay; serial execution allowed'),
            'operator_model_version':'resource_replay_h1024_v1',
            'optimality_scope':'outer DP/frontier exact over enumerated boundary states and returned operator choices; shape-derived core template and aggregate replay are analytical projections',
            'HBM_policy':'initial Sigma operand shards read and output shards written once per GEMM; serialized outside on-chip overlap; no inter-GEMM weight-cache reuse assumed',
            'EP_policy':'balanced per-expert-slot dispatch/combine fused at expert fwd/dX/recompute boundaries; no separately added A2A; physical directed links and transit NoC aggregated over simultaneous EP/TP groups',
            'parallelism':{'wafer_count':config.wafer_count,'PP':config.pp_degree,'DP':config.dp_degree,
                           'dense_TP':config.tp_degree,'logical_instance_shape':config.logical_shape,
                           'ZeRO':config.zero_stage,'FSDP':config.dp_degree if config.zero_stage==3 else 1,
                           'recompute':config.recompute,'micro_batches':config.micro_batches},
            'placement':{'DP_replica_topology_ids':[g.key for g in config.groups],
                         'DP_replica_rank_coordinates':[g.coords for g in config.groups],
                         'active_dies_per_wafer':config.tp_degree*config.dp_degree,
                         'idle_die_coordinates':[c for c in hardware.coords if c not in
                                                   {c for g in config.groups for c in g.coords}],
                         'cross_wafer_parallelism':'PP only',
                         'PD_mode':'disaggregated; independent resource pool per phase'},
            'objective_time_s':config.objective_s,'tokens_per_s':tokens/config.objective_s,
            'metric':'iteration_latency' if scenario.phase=='training' else
                     'TTFT' if scenario.phase=='prefill' else 'TPOT',
            'native_context_exceeded':(scenario.context_length or scenario.sequence_length)>model.native_context
                                     if model.native_context else False,
            'weight_padding':config.weight_padding,
            'weight_padding_policy':('shared_instance_TP_aligned_KN; expert TP inherits parent alignment; fused output blocks padded separately; valid views at operator boundaries'
                                     if config.weight_padding else 'ordinary weight dimensions exact; legacy vocabulary padding'),
            'stages':stages}


def export_result(result: DeploymentResult, directory: Path) -> dict[str,Any]:
    directory.mkdir(parents=True,exist_ok=True)
    model,scenario,hw = result.model,result.scenario,result.hardware
    topologies: dict[str,dict[str,Any]] = {}
    paired: dict[str,dict[str,Any]] = {}

    def register(group: Group):
        if group.key not in topologies:
            topologies[group.key] = group.describe(hw)

    for config in (result.config_base,result.config_W):
        scenario = (result.scenario_base if config.mode=='base' else result.scenario_W) or result.scenario
        document = config_dict(config,model,scenario,hw)
        document['search_constraints']={'min_tp_degree':result.domain.min_tp_degree,
                                        'min_expert_tp_degree':result.domain.min_expert_tp_degree}
        (directory/f'config_{"base" if config.mode=="base" else "W"}_star.json').write_text(
            json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        for group in config.groups:
            register(group)
        for stage_id,stage in enumerate(config.stages):
            plans = [(stage.start+i,plan) for i,plan in enumerate(stage.layers)]
            operations = [(layer,plan,kernel) for layer,plan in plans for kernel in plan.kernels]
            if stage.head:
                operations += [(-1,None,kernel) for kernel in stage.head.kernels]
            for layer,plan,kernel in operations:
                if plan and plan.ep_tp:
                    for group in plan.ep_tp.tp_groups+plan.ep_tp.ep_groups:
                        register(group)
                # Translate all group coordinates through the actual DP
                # replica embedding; do not discard repeated physical cases.
                index = {coord:i for i,coord in enumerate(config.groups[0].coords)}
                for replica_id,replica in enumerate(config.groups):
                    translated = Group(tuple(replica.coords[index[c]] for c in kernel.group.coords),
                                       kernel.group.logical_shape)
                    register(translated)
                    mapping=dict(zip(config.groups[0].coords,replica.coords))
                    data = kernel_dict(replace(kernel,group=translated,
                        base_resource=translate_resource(kernel.base_resource,mapping),
                        w_resource=translate_resource(kernel.w_resource,mapping)))
                    ep_ids=[]
                    if plan and plan.ep_tp:
                        for group in plan.ep_tp.ep_groups:
                            ep_group=Group(tuple(replica.coords[index[c]] for c in group.coords),group.logical_shape)
                            register(ep_group)
                            ep_ids.append(ep_group.key)
                    identity = {k:data[k] for k in ('name','role','M','N','K','padded_M','padded_N','padded_K',
                                                    'sigma','input_layout','weight_layout','output_layout','topology_id')}
                    identity['EP_context']={'groups':ep_ids,'nesting':plan.ep_tp.nesting if plan and plan.ep_tp else None}
                    identity['execution_scenario']=asdict(scenario)
                    pair_id = digest(identity)
                    if pair_id not in paired:
                        paired[pair_id] = {'id':pair_id,'model':model.id,'scenario':asdict(scenario),
                                           **data,'selected_by':[],'occurrences':{},'deployments':[],
                                           'analytic_gemm_work_s':{},
                                           'EP_group_topology_ids':[],'EP_TP_nesting':None}
                    record = paired[pair_id]
                    if config.mode not in record['selected_by']:
                        record['selected_by'].append(config.mode)
                    count = kernel.multiplicity*(config.micro_batches if scenario.phase=='training' else 1)
                    record['occurrences'][config.mode] = record['occurrences'].get(config.mode,0)+count
                    work=(kernel.base_s if config.mode=='base' else kernel.w_s)*(
                          config.micro_batches if scenario.phase=='training' else 1)
                    record['analytic_gemm_work_s'][config.mode]=record['analytic_gemm_work_s'].get(config.mode,0)+work
                    record['deployments'].append({'mode':config.mode,'wafer':stage_id,'stage':stage_id,
                                                  'layer':layer,'DP_replica':replica_id,'multiplicity':count})
                    if plan and plan.ep_tp:
                        record['EP_group_topology_ids'] = ep_ids
                        record['EP_TP_nesting'] = plan.ep_tp.nesting
    scenario = result.scenario_W or result.scenario
    pair_list = sorted(paired.values(),key=lambda row:row['id'])
    totals={mode:sum(row['analytic_gemm_work_s'].get(mode,0) for row in pair_list) for mode in ('base','W')}
    for row in pair_list:
        row['normalized_gemm_work_share']={mode:value/totals[mode] for mode,value in row['analytic_gemm_work_s'].items()
                                          if totals[mode]}
    representative_pairs=select_case_pairs(pair_list,topologies,config_dict(result.config_W,model,scenario,hw,False))
    for filename,values in (('deployment_gemm_submesh_pairs',pair_list),('gemm_submesh_pairs',representative_pairs)):
        (directory/(filename+'.json')).write_text(json.dumps(
            {'schema_version':'mesh_overlap.gemm_submesh_pairs.v2','model':model.id,'scenario':asdict(scenario),
             'selection':'full base/W deployment trace' if filename.startswith('deployment_') else
                         'one config_W representative per valid M/N/K within this complete workload scenario',
             'scenario_parent_array':list(result.config_W.logical_shape),'pairs':values},
            ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (directory/'topologies.json').write_text(json.dumps(
        {'schema_version':'mesh_overlap.physical_topologies.v1','wafer_shape':[hw.die_rows,hw.die_cols],
         'topologies':topologies},ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    headers = ['id','name','role','M','N','K','padded_M','padded_N','padded_K','topology_id',
               'sigma','selected_by','occurrences','EP_TP_nesting','EP_group_topology_ids']
    for filename,values in (('deployment_gemm_submesh_pairs',pair_list),('gemm_submesh_pairs',representative_pairs)):
        columns=headers+(['array_rows','array_cols','scenario_parent_array','source_config','covered_operator_names',
                          'covered_roles','covered_W_occurrences','benchmark_work_share_W']
                         if filename=='gemm_submesh_pairs' else [])
        with (directory/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for pair in values:
                writer.writerow({key:json.dumps(pair[key],ensure_ascii=False) if isinstance(pair[key],(dict,list))
                                 else pair[key] for key in columns})
    counts = Counter()
    for mode,config in (('base',result.config_base),('W',result.config_W)):
        for stage in config.stages:
            for plan in stage.layers:
                for kernel in plan.kernels:
                    if kernel.role=='fwd' and kernel.sigma:
                        counts[mode+':'+kernel.sigma.key] += kernel.multiplicity
    summary = {'model':model.id,'scenario':asdict(scenario),'stats':result.stats,
               'config_base_star':result.config_base.id,'config_W_star':result.config_W.id,
               'base_s':result.config_base.objective_s,'W_s':result.config_W.objective_s,
               'W_lower_s':result.config_W.objective_s,
               'legacy_W_lower_s_note':'compatibility alias of W_s; resource-projected service time, not an ideal overlap lower bound',
               'independently_optimized_time_ratio':result.config_base.objective_s/result.config_W.objective_s,
               'pair_count':len(representative_pairs),'deployment_pair_count':len(pair_list),'topology_count':len(topologies),
               'scenario_parent_array':list(result.config_W.logical_shape),'single_array_per_case':True,
               'sigma_selection_distribution':dict(counts),
               'resource_pareto_base':result.resource_pareto_base,'resource_pareto_W':result.resource_pareto_W,
               'top_base':[config_dict(c,model,result.scenario_base or result.scenario,hw,False) for c in result.top_base],
               'top_W':[config_dict(c,model,scenario,hw,False) for c in result.top_W],
               'simulation_invoked':False,
               'optimality_scope':'exact outer DP over enumerated topology/degree and returned shape-derived operator candidates; numerical mesh optimum per Sigma/orientation; aggregate core/A2A replay is not a full resource DAG or simulator'}
    (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return summary


def _run_model(model: Model, scenarios: tuple[Scenario,...], hw: Hardware, domain: Domain,
                output: Path, resume: bool) -> list[str]:
    paths=[]
    for scenario in scenarios:
        directory=output/model.id/scenario.key
        if not(resume and (directory/'summary.json').exists()):
            print(f'START {model.id} {scenario.key}',flush=True)
            result=search_deployment(model,scenario,hw,domain)
            summary=export_result(result,directory)
            print(f'DONE {model.id} {scenario.key}: base={summary["base_s"]:.6g}s '
                  f'W={summary["W_lower_s"]:.6g}s pairs={summary["pair_count"]} '
                  f'search={summary["stats"]["wall_time_s"]:.2f}s',flush=True)
        paths.append(str(directory/'summary.json'))
    return paths


def _write_index(output: Path, fingerprint: str, paths: Sequence[str]):
    rows=[]
    for name in sorted(paths):
        path=Path(name)
        summary=json.loads(path.read_text())
        configs=[json.loads((path.parent/f'config_{mode}_star.json').read_text()) for mode in ('base','W')]
        rows.append({'model':summary['model'],'scenario':Scenario(**summary['scenario']).key,
                     'phase':summary['scenario']['phase'],
                     'sequence_or_context':summary['scenario']['context_length'] or summary['scenario']['sequence_length'],
                     'global_batch':summary['scenario']['global_batch'],
                     'base_s':summary['base_s'],'W_lower_s':summary['W_lower_s'],
                     'speedup_upper_bound':summary['independently_optimized_time_ratio'],
                     'base_TP':configs[0]['parallelism']['dense_TP'],'base_DP':configs[0]['parallelism']['DP'],
                     'base_PP_wafers':configs[0]['parallelism']['PP'],
                     'W_TP':configs[1]['parallelism']['dense_TP'],'W_DP':configs[1]['parallelism']['DP'],
                     'W_PP_wafers':configs[1]['parallelism']['PP'],
                     'pairs':summary['pair_count'],'search_s':summary['stats']['wall_time_s'],
                     'result_directory':str(path.parent.relative_to(output))})
    if not rows:
        return
    with (output/'index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    (output/'index.json').write_text(json.dumps({'input_digest':fingerprint,'case_count':len(rows),
        'simulation_invoked':False,'results':rows},ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',type=Path,required=True)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'exps/new_exp1/res')
    parser.add_argument('--models',nargs='*')
    parser.add_argument('--phases',nargs='*',choices=('training','prefill','decode'))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=1,help='Independent workload-case processes; no simulator')
    args = parser.parse_args()
    hardware_data = json.loads(args.hardware.read_text())
    hw = Hardware.from_dict(hardware_data)
    exp = json.loads(args.experiment.read_text())
    model_path = Path(exp.get('model_manifest_directory',ROOT/'exps/exp2/exp2_1/manifests/models'))
    if not model_path.is_absolute():
        model_path = ROOT/model_path
    models = load_models(model_path)
    scenarios = tuple(Scenario(**s) for s in exp['scenarios'])
    domain = Domain.from_dict(exp.get('domain',{}))
    args.output.mkdir(parents=True,exist_ok=True)
    engine_sources = {name:digest((Path(__file__).parent/name).read_text()) for name in
                      ('deployment_search.py','deployment_dp.py','deployment_space.py','paper_scheduler.py',
                       'deployment_frontier.cpp','deployment_pair_selection.py')}
    model_sources = {model.id:digest(json.loads(Path(model.source_manifest).read_text())) for model in models}
    fingerprint = digest({'hardware':hardware_data,'experiment':exp,'engine':engine_sources,'models':model_sources})
    inputs = {'schema_version':'mesh_overlap.deployment_run.v1','input_digest':fingerprint,
              'hardware':asdict(hw),'derived_hardware':{'peak_flops_per_die':hw.peak_flops_per_die,
                'HBM_bytes_per_die':hw.hbm_bytes_per_die,'usable_HBM_bytes_per_die':hw.usable_hbm_bytes_per_die,
                'HBM_bandwidth_per_die':hw.hbm_bandwidth_per_die,'SRAM_bytes_per_die':hw.sram_bytes_per_die},
              'experiment':exp,'domain':asdict(domain),
              'engine_source_digests':engine_sources,'model_manifest_digests':model_sources,
              'resource_domain':'DP replicas inside each stage wafer; PP=wafer count, 1..layer count unless constrained',
              'simulation_invoked':False}
    inputs_path = args.output/'resolved_inputs.json'
    if inputs_path.exists() and json.loads(inputs_path.read_text()).get('input_digest')!=fingerprint:
        raise ValueError('existing results have different code/inputs; select a new output directory')
    inputs_path.write_text(json.dumps(inputs,ensure_ascii=False,indent=2)+'\n')
    selected_models=tuple(m for m in models if not args.models or m.id in args.models)
    selected_scenarios=tuple(s for s in scenarios if not args.phases or s.phase in args.phases)
    if not selected_models or not selected_scenarios or args.workers<1:
        raise ValueError('empty model/scenario selection or invalid worker count')
    paths=[]
    if args.workers==1:
        for model in selected_models:
            paths+=_run_model(model,selected_scenarios,hw,domain,args.output,args.resume)
            _write_index(args.output,fingerprint,paths)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as pool:
            tasks=[pool.submit(_run_model,m,(scenario,),hw,domain,args.output,args.resume)
                   for m in selected_models for scenario in selected_scenarios]
            for future in as_completed(tasks):
                paths+=future.result()
                _write_index(args.output,fingerprint,paths)


if __name__=='__main__':
    main()
