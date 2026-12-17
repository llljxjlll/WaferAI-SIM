"""Shared shape-derived GEMM/collective resource projection used by deployment.

Each Sigma/orientation retains its boundary contract. Fine mesh search is
combined with the exp1 core replay. HBM initial-shard service is added by the
caller, separately from mandatory on-chip reuse/endpoint movement.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math
import paper_scheduler as paper
from intra_die_model import replay, local_dataflow_candidates, dense_shift_bytes
from physical_collectives import Traffic, combine

MODEL_VERSION='resource_replay_h1024_v1'

@dataclass(frozen=True)
class ResourceCost:
    time_s: float
    serial_s: float
    local_shape: tuple
    core_mode: str
    dataflow: str
    local_bytes: float
    endpoint_bytes: float
    shift_bytes: float
    isolated_compute_s: float
    isolated_collective_s: float
    joint_replay_s: float
    mesh_schedule_s: float
    schedule_key: str
    slices: tuple
    buffers: tuple
    buffering_bytes: float
    route_floor_s: float
    route_tail_s: float
    max_hops: int
    max_noc_link_bytes: float
    max_dte_bytes: float
    max_sram_bytes: float
    resource_floor_s: float
    attached_a2a: bool = False
    serial_fallback: bool = False
    directed_link_loads: tuple = ()
    endpoint_loads: tuple = ()
    transit_by_die: tuple = ()
    a2a_slices: int = 0
    a2a_buffering_bytes: float = 0.0

    def audit(self):
        return dict(model=MODEL_VERSION,**asdict(self))


@lru_cache(maxsize=65536)
def mesh_schedule(hw, logical_shape, shape, comp, comm, orientation, sram_reserve=0):
    # Absolute placement is handled by physical_collectives, not an ideal grid.
    bw=min(hw.d2d_bandwidth_bytes_s_x,hw.d2d_bandwidth_bytes_s_y,
           *(x[-1] for x in hw.link_overrides))
    mesh=paper.Mesh(*logical_shape,link_bw=bw,
                    peak_flops=hw.peak_flops_per_die,sram_bytes=hw.sram_bytes_per_die-sram_reserve,
                    startup_s=hw.collective_startup_s,per_hop_s=hw.hop_latency_s)
    work=paper.Workload(*shape,resident_bytes=0)
    result=paper.optimize(work,mesh,profile=paper.Profile(pe_efficiency=hw.pe_efficiency),
                         options=paper.SearchOptions(max_slices=hw.overlap_max_slices,
                                                     max_buffers=hw.overlap_max_buffers),
                         fixed_partitions=(paper.Partition(comp,comm),),fixed_orientations=(orientation,))
    # For a fixed Sigma/orientation, local shape, bytes and core replay do not
    # depend on Phi/mechanism/granularity. Thus min max(mesh(q),replay) is
    # attained by the mesh minimum; no global-Sigma shortlist is discarded.
    return result.best, paper.local_shape(work,mesh,result.best.schedule.structure)


def replay_on_hardware(hw, mode, flops, local_bytes, endpoints, shift=0., transit=()):
    return replay(mode=mode,flops_per_die=flops,local_bytes=local_bytes,
                  comm_bytes_per_die=endpoints,shift_bytes=shift,transit_flows=transit,
                  core_flops_s=hw.peak_flops_per_die*hw.pe_efficiency/hw.cores_per_die,
                  core_rows=hw.core_rows,core_cols=hw.core_cols,
                  noc_bps=hw.noc_link_bandwidth_bytes_s,dte_bps=hw.dte_bandwidth_bytes_s_per_core,
                  sram_bps=hw.sram_rw_bandwidth_bytes_s_per_core,intensity=hw.gemm_flops_per_sram_byte)


@lru_cache(maxsize=65536)
def resource_choices(hw, logical_shape, shape, comp, comm, orientation, tp, ep=Traffic(), direction='input'):
    virtual=paper.Mesh(*logical_shape)
    structure=paper.Structure(paper.Partition(comp,comm),'grid',
                              (paper.Mechanism.RHO,)*len(comp),orientation)
    local=paper.local_shape(paper.Workload(*shape),virtual,structure)
    ep_slices=0;ep_chunk=0.
    if ep.links:
        extent=local[0 if direction=='input' else 1]
        ep_slices=max(s for s in range(1,min(hw.overlap_max_slices,extent)+1) if extent%s==0)
        ep_chunk=ep.max_endpoint_bytes/ep_slices*2
    # Reserve EP buffers before fine TP search. Rejecting the fastest TP
    # schedule afterwards could miss a slower, smaller, feasible schedule.
    evaluation,local=mesh_schedule(hw,logical_shape,shape,comp,comm,orientation,math.ceil(ep_chunk))
    flops=2*math.prod(shape)/math.prod(logical_shape)
    traffic=combine((tp,ep),startups=tp.startups+ep.startups)
    endpoint=dict(traffic.endpoints);transit=dict(traffic.transit)
    dies=set(endpoint)|set(transit)
    # Traffic-free TP=1 still replays mandatory local operand reuse.
    profiles=tuple((endpoint.get(d,0.),transit.get(d,())) for d in sorted(dies)) or ((0.,()),)
    # All groups are SPMD. Include forwarding dies and the largest compute
    # demand conservatively, matching exp1's slowest-active-die envelope.
    unique_profiles=tuple(dict.fromkeys(profiles))
    route_floor=traffic.floor(hw);tail=traffic.tail(hw)
    outputs=[];count=hw.cores_per_die
    for mode in ('no_partition_placed','static_partition','phase_switch'):
        if count==1 and mode!='no_partition_placed': continue
        dedicated=max(1,count//4)
        cores=count-dedicated if mode=='static_partition' else count
        local_bytes,dataflow,_=local_dataflow_candidates(local,cores,mode=='static_partition')
        shift=dense_shift_bytes(local,count) if mode=='phase_switch' else 0.
        compute=replay_on_hardware(hw,mode,flops,local_bytes,0.,shift)
        standalone=[replay_on_hardware(hw,mode,0.,0.,e,transit=t) for e,t in unique_profiles]
        joint=[replay_on_hardware(hw,mode,flops,local_bytes,e,shift,t) for e,t in unique_profiles]
        collective=max(route_floor,*(r.time_s for r in standalone))+tail
        serial=compute.time_s+collective
        joint_time=max(r.time_s for r in joint)
        scheduled=max(evaluation.latency_s,joint_time+tail,route_floor+tail)
        slices=ep_slices;chunk=ep_chunk
        if ep.links:
            # Uniformly sliced A2A pipeline fill/drain, with buffers reserved
            # in the TP numerical search above.
            scheduled=max(scheduled,max(compute.time_s,collective)+min(compute.time_s,collective)/slices)
        max_noc=max(r.max_noc_link_bytes for r in joint)
        max_dte=max(r.max_dte_bytes for r in joint)
        max_sram=max(r.max_sram_bytes for r in joint)
        floor=max(flops/(hw.peak_flops_per_die*hw.pe_efficiency),route_floor,
                  max_noc/hw.noc_link_bandwidth_bytes_s,
                  max_dte/hw.dte_bandwidth_bytes_s_per_core,
                  max_sram/hw.sram_rw_bandwidth_bytes_s_per_core)
        scheduled=max(scheduled,floor,compute.time_s,collective)
        outputs.append(ResourceCost(scheduled,serial,local,mode,dataflow,local_bytes,
            traffic.max_endpoint_bytes,shift,compute.time_s,collective,joint_time,
            evaluation.latency_s,evaluation.schedule.key,
            tuple(g.slices for g in evaluation.schedule.granularity),
            tuple(g.buffers for g in evaluation.schedule.granularity),evaluation.buffering_bytes,
            route_floor,tail,traffic.max_hops,max_noc,max_dte,max_sram,floor,bool(ep.links),False,traffic.links,traffic.endpoints,traffic.transit,slices,chunk))
    if not outputs:
        raise ValueError('no resource-feasible core mapping')
    base=min(outputs,key=lambda q:(q.serial_s,q.core_mode))
    optimized=min(outputs,key=lambda q:(q.time_s,q.core_mode))
    # Serial is an explicit feasible execution choice, important for tiny
    # decode GEMMs whose launch/fill costs outweigh any overlap benefit.
    if base.serial_s<optimized.time_s:
        optimized=replace(base,time_s=base.serial_s,serial_fallback=True)
    return base,optimized


def translate_resource(resource, mapping):
    """Translate audit coordinates with a homogeneous fleet/DP instance."""
    if resource is None: return None
    return replace(resource,
        directed_link_loads=tuple(((mapping[a],mapping[b]),v) for (a,b),v in resource.directed_link_loads),
        endpoint_loads=tuple((mapping[d],v) for d,v in resource.endpoint_loads),
        transit_by_die=tuple((mapping[d],flows) for d,flows in resource.transit_by_die))
