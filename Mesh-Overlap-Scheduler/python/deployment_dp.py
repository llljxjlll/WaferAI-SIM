"""Physical analytical GEMM costs and layout-aware, resource-constrained DP.

GEMMs use the shared shape-derived NoC/DTE/SRAM replay and numerical mesh
schedules. Initial-shard HBM service is exposed once, separately. Tensor
layouts, weight storage and fused EP boundaries remain explicit.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Iterable, Sequence

try:
    from . import paper_scheduler as paper
    from .deployment_space import Hardware, Group, Model, Scenario, NestedGroups, Link, route, factors
except ImportError:
    import paper_scheduler as paper
    from deployment_space import Hardware, Group, Model, Scenario, NestedGroups, Link, route, factors

from operator_cost import ResourceCost, resource_choices, replay_on_hardware
from physical_collectives import Traffic, tp_traffic, a2a_traffic, unit_traffic, combine
from intra_die_model import local_dataflow_candidates


@dataclass(frozen=True, order=True)
class Layout:
    rows: int = 1
    cols: int = 1
    row_axis: str = ''
    col_axis: str = ''

    def __post_init__(self):
        if self.rows == 1:
            object.__setattr__(self,'row_axis','')
        if self.cols == 1:
            object.__setattr__(self,'col_axis','')

    @property
    def key(self) -> str:
        if self.rows*self.cols == 1:
            return 'R'
        return f'S({self.rows}@{self.row_axis},{self.cols}@{self.col_axis})'

    @property
    def shards(self) -> int:
        return self.rows*self.cols

    def transpose(self) -> 'Layout':
        return Layout(self.cols,self.rows,self.col_axis,self.row_axis)


@dataclass(frozen=True)
class Sigma:
    comp: tuple[str, ...]
    comm: tuple[str, ...] | None
    orientation: str

    @property
    def key(self) -> str:
        return '+'.join(self.comp)+'/'+('bottom' if self.comm is None else '+'.join(self.comm))+':'+self.orientation


@dataclass(frozen=True)
class GemmChoice:
    sigma: Sigma
    input_layout: Layout
    weight_layout: Layout
    output_layout: Layout
    valid_shape: tuple[int,int,int]    # M,N,K
    padded_shape: tuple[int,int,int]
    compute_s: float
    memory_s: float
    communication_base_s: float
    communication_lower_s: float
    base_s: float
    w_s: float
    communication_bytes_per_die: float
    local_bytes_per_die: float
    peak_tile_bytes_per_core: int
    padding_transform_s: float = 0.0
    base_resource: ResourceCost | None = None
    w_resource: ResourceCost | None = None
    hbm_bytes_per_die: float = 0.0
    communication_streams: tuple = ()

    def cost(self, mode: str) -> float:
        return self.base_s if mode == 'base' else self.w_s


def sigma_layouts(sigma: Sigma, group: Group) -> tuple[Layout,Layout,Layout]:
    comp, comm = sigma.comp, sigma.comm
    p = group.size
    if len(comp) == 1:
        axis = 'all'
        if comp == ('m',):
            a = Layout(p,1,axis,'')
            b = Layout(1,p,'',axis) if comm == ('n',) else Layout(p,1,axis,'')
            return a,b,Layout(p,1,axis,'')
        if comp == ('n',):
            a = Layout(p,1,axis,'') if comm == ('m',) else Layout(1,p,'',axis)
            return a,Layout(1,p,'',axis),Layout(1,p,'',axis)
        out = Layout() if comm is None else (Layout(p,1,axis,'') if comm == ('m',) else Layout(1,p,'',axis))
        return Layout(1,p,'',axis),Layout(p,1,axis,''),out
    x,y = group.logical_shape
    ax,ay = 'x','y'
    if sigma.orientation == 'yx':
        x,y,ax,ay = y,x,'y','x'
    if comp == ('m','n'):
        return Layout(x,y,ax,ay),Layout(x,y,ax,ay),Layout(x,y,ax,ay)
    if comp == ('m','k'):
        out = Layout(x,1,ax,'') if comm is None else Layout(x,y,ax,ay)
        return Layout(x,y,ax,ay),Layout(y,x,ay,ax),out
    out = Layout(1,y,'',ay) if comm is None else Layout(x,y,ax,ay)
    return Layout(y,x,ay,ax),Layout(x,y,ax,ay),out


def layouts_for(group: Group) -> tuple[Layout,...]:
    r,c = group.logical_shape
    answer = {Layout(),Layout(group.size,1,'all',''),Layout(1,group.size,'','all')}
    for a,b,aa,bb in ((r,c,'x','y'),(c,r,'y','x')):
        answer.update((Layout(a,b,aa,bb),Layout(1,a,'',aa),Layout(a,1,aa,''),
                       Layout(1,b,'',bb),Layout(b,1,bb,'')))
    return tuple(sorted(answer))


def _add_path(loads: dict[Link,float], src, dst, amount: float, hw: Hardware):
    path = route(src,dst,hw.disabled_dies,hw.die_rows,hw.die_cols)
    for edge in zip(path,path[1:]):
        loads[edge] += amount


@lru_cache(maxsize=32768)
def collective_template(hw: Hardware, members: tuple[tuple[int,int],...],
                        operation: str) -> tuple[tuple[tuple[Link,float],...],int]:
    """Unit tensor on an open participant chain, with actual physical routes.

    AG forwards each source shard once along each outward logical edge. RS
    reverses that reduction tree. A2A keeps each destination's data distinct.
    Long logical edges may traverse the same physical link multiple times.
    """
    loads: dict[Link,float] = defaultdict(float)
    q = len(members)
    max_hops = 0
    if q <= 1:
        return (),0
    if operation == 'all_to_all':
        for a in members:
            for b in members:
                if a != b:
                    _add_path(loads,a,b,1/q,hw)
                    max_hops = max(max_hops,len(route(a,b,hw.disabled_dies,hw.die_rows,hw.die_cols))-1)
    else:
        for source in range(q):
            for step in (-1,1):
                index = source
                while 0 <= index+step < q:
                    a,b = members[index],members[index+step]
                    if operation == 'reduce_scatter':
                        a,b = b,a
                    _add_path(loads,a,b,1/q,hw)
                    max_hops = max(max_hops,len(route(a,b,hw.disabled_dies,hw.die_rows,hw.die_cols))-1)
                    index += step
    return tuple(sorted(loads.items())),max_hops


def communication(hw: Hardware, groups: Sequence[Group], sigma: Sigma,
                  shape: tuple[int,int,int], return_loads: bool = False):
    """(serial-collective time, ideal overlap bandwidth bound, bytes/die).

    Paper volume/in-degree bounds are intersected with routed physical-link
    bounds. In particular a dilated EP/TP embedding never inherits the
    dilation-one bandwidth of its virtual grid.
    """
    m,n,k = shape
    r,c = groups[0].logical_shape
    virtual = paper.Mesh(r,c)
    workload = paper.Workload(m,n,k)
    structure = paper.Structure(paper.Partition(sigma.comp,sigma.comm),'grid',
                                (paper.Mechanism.RHO,)*len(sigma.comp),sigma.orientation)
    streams = paper.streams(workload,virtual,structure)
    aggregate: dict[Link,float] = defaultdict(float)
    per_stream_base, bytes_die = [],0.0
    for index, st in enumerate(streams):
        stream_loads: dict[Link,float] = defaultdict(float)
        hops = 0
        for group in groups:
            if st.axis == 'all':
                members = (group.coords,)
            else:
                axis = index if sigma.orientation == 'xy' else 1-index
                members = group.axis_groups(axis)
            for members_ in members:
                phases = ('reduce_scatter','all_gather') if st.collective == 'all_reduce' else (st.collective,)
                for operation in phases:
                    loads, distance = collective_template(hw,members_,operation)
                    hops = max(hops,distance)
                    for link, unit in loads:
                        stream_loads[link] += unit*st.tensor_bytes
        physical = max((amount/hw.bandwidth(link) for link,amount in stream_loads.items()),default=0.0)
        bw = max(hw.d2d_bandwidth_bytes_s_x,hw.d2d_bandwidth_bytes_s_y)
        serial = max(physical,st.volume/(hw.baseline_eta*bw))
        if st.ranks > 1:
            serial += hw.collective_startup_s*(2 if st.collective=='all_reduce' else 1)+hops*hw.hop_latency_s
        per_stream_base.append(serial)
        bytes_die += st.volume
        for link,amount in stream_loads.items():
            aggregate[link] += amount
    physical = max((amount/hw.bandwidth(link) for link,amount in aggregate.items()),default=0.0)
    # No more than two receiving ports for one 1D collective; a 2D line has
    # one-axis efficiency 1. Link sharing between axes is already included.
    bw = max(hw.d2d_bandwidth_bytes_s_x,hw.d2d_bandwidth_bytes_s_y)
    ideal = max((st.volume/((2 if len(streams)==1 else 1)*bw) for st in streams),default=0.0)
    result = sum(per_stream_base),max(physical,ideal),bytes_die
    return (*result,dict(aggregate)) if return_loads else result


@lru_cache(maxsize=65536)
def standalone_collective(hw: Hardware, traffic: Traffic) -> float:
    endpoints=dict(traffic.endpoints);transit=dict(traffic.transit)
    profiles=tuple(dict.fromkeys((endpoints.get(d,0.),transit.get(d,()))
                                 for d in set(endpoints)|set(transit)))
    return max(traffic.floor(hw),*(replay_on_hardware(hw,'no_partition_placed',0.,0.,e,
               transit=t).time_s for e,t in profiles),0.)+traffic.tail(hw)


@lru_cache(maxsize=262144)
def conversion(hw: Hardware, group: Group, src: Layout, dst: Layout,
               rows: int, cols: int, element_bytes: int = 2) -> float:
    if src == dst or src.shards == 1:
        return 0.0
    # Additional subdivision of an identical owner axis can be sliced locally.
    if (src.row_axis==dst.row_axis and src.col_axis==dst.col_axis and
            dst.rows%src.rows==0 and dst.cols%src.cols==0):
        return 0.0
    op = 'all_gather' if dst.shards==1 else 'all_to_all'
    traffic=unit_traffic(hw,group.coords,op).scaled(rows*cols*element_bytes)
    return standalone_collective(hw,traffic)


@lru_cache(maxsize=65536)
def conversion_many(hw: Hardware, groups: tuple[Group,...], src: Layout, dst: Layout,
                     rows: int, cols: int) -> float:
    if len(groups)==1:
        return conversion(hw,groups[0],src,dst,rows,cols)
    if src==dst or src.shards==1 or (src.row_axis==dst.row_axis and src.col_axis==dst.col_axis and
                                    dst.rows%src.rows==0 and dst.cols%src.cols==0):
        return 0.0
    operation='all_gather' if dst.shards==1 else 'all_to_all'
    traffic=combine((unit_traffic(hw,g.coords,operation).scaled(rows*cols*2) for g in groups),startups=1)
    return standalone_collective(hw,traffic)


def weight_storage_shape(k: int, n: int, ranks: int, output_blocks: int = 1) -> tuple[int,int]:
    """One shared TP-aligned parameter format for all Sigma and backward uses.

    Fused gate/up or Q/K/V blocks are padded separately and packed by rank,
    so corresponding valid columns keep their semantic identities.
    """
    if n%output_blocks:
        raise ValueError('fused projection width must divide into equal blocks')
    return (math.ceil(k/ranks)*ranks,
            output_blocks*math.ceil((n//output_blocks)/ranks)*ranks)


def projection_output_blocks(name: str, model: Model | None = None) -> int:
    if name.endswith('up_gate'):
        return 1 if model is not None and model.id=='gpt3_175b' else 2
    return 3 if name=='qkv' else 1


@lru_cache(maxsize=65536)
def gemm_choices(hw: Hardware, groups: tuple[Group,...], shape: tuple[int,int,int],
                 token_axis: int = 0, parameter_operand: bool = True,
                 weight_padding: bool = False, output_blocks: int = 1,
                 parameter_alignment: int | None = None,
                 attached_a2a: Traffic = Traffic(), a2a_direction: str = 'input') -> tuple[GemmChoice,...]:
    """All legal Sigma under exact or shared TP-aligned parameter storage.

    Ordinary learned forward matrices use fully TP-sharded resident weights,
    as required by find_opt_sigma.md. dW is allowed the whole paper Sigma
    space, but its *output* must match the forward parameter layout later.
    """
    group = groups[0]
    p = group.size
    valid_shape=shape
    if weight_padding:
        if not parameter_operand or token_axis!=0:
            raise ValueError('parameter padding is applied to the forward storage contract')
        alignment=parameter_alignment or p
        if alignment%p:
            raise ValueError('parameter alignment must be a multiple of the GEMM TP degree')
        k,n=weight_storage_shape(shape[2],shape[1],alignment,output_blocks)
        shape=(shape[0],n,k)
    candidates = []
    for part in paper.partitions(paper.Workload(*shape)):
        if parameter_operand and part.sigma_comp not in (('n',),('k',),('k','n')):
            continue
        if len(part.sigma_comp)==2 and min(group.logical_shape)==1:
            continue
        for orientation in (('xy','yx') if len(part.sigma_comp)==2 else ('xy',)):
            sigma = Sigma(part.sigma_comp,part.sigma_comm,orientation)
            a,b,out = sigma_layouts(sigma,group)
            if parameter_operand and b.shards != p:
                continue
            possible = []
            seen_shapes = set()
            for alignment in factors(p):
                padded = list(shape)
                if token_axis >= 0:
                    padded[token_axis] = math.ceil(shape[token_axis]/alignment)*alignment
                if tuple(padded) in seen_shapes:
                    continue
                seen_shapes.add(tuple(padded))
                try:
                    serial,ideal,volume = communication(hw,groups,sigma,tuple(padded))
                except ValueError:
                    continue
                possible.append((math.prod(padded),tuple(padded),serial,ideal,volume))
            if not possible:
                continue
            _,padded,serial,ideal,volume = min(possible)
            m,n,k = padded
            flops = 2*m*n*k
            compute = flops/(p*hw.peak_flops_per_die*hw.pe_efficiency)
            local_bytes = 2*(m*k/a.shards+k*n/b.shards+m*n/out.shards)
            # HBM reads/writes the initial Sigma shards once per invocation.
            # Core operand reuse and D2D endpoints are separate on-chip jobs.
            memory = local_bytes/hw.hbm_bandwidth_per_die
            extra_bytes=2*((m*k-valid_shape[0]*valid_shape[2])/a.shards+
                           (m*n-valid_shape[0]*valid_shape[1])/out.shards)
            padding_time=extra_bytes/hw.local_bandwidth_per_die if weight_padding else 0.0
            tile = min(m,32)*min(k,32)+min(k,32)*min(n,32)+min(m,32)*min(n,32)
            tile_bytes = 2*2*tile
            if tile_bytes > hw.sram_bytes_per_core:
                continue
            virtual=paper.Mesh(*group.logical_shape)
            structure=paper.Structure(part,'grid',(paper.Mechanism.RHO,)*len(part.sigma_comp),orientation)
            st=paper.streams(paper.Workload(*padded),virtual,structure)
            traffic=tp_traffic(hw,groups,st,orientation)
            try:
                base_resource,w_resource=resource_choices(hw,group.logical_shape,padded,
                    sigma.comp,sigma.comm,orientation,traffic,attached_a2a,a2a_direction)
            except ValueError:
                continue
            candidates.append(GemmChoice(sigma,a,b,out,valid_shape,padded,compute,memory,serial,ideal,
                memory+base_resource.serial_s+padding_time,memory+w_resource.time_s+padding_time,
                volume,w_resource.local_bytes,tile_bytes,padding_time,base_resource,w_resource,local_bytes,tuple(asdict(x) for x in st)))
    return tuple(candidates)


@dataclass(frozen=True)
class Kernel:
    name: str
    role: str
    shape: tuple[int,int,int]
    sigma: Sigma | None
    input_layout: Layout
    weight_layout: Layout
    output_layout: Layout
    padded_shape: tuple[int,int,int]
    group: Group
    multiplicity: int = 1
    base_s: float = 0.0
    w_s: float = 0.0
    compute_s: float = 0.0
    memory_s: float = 0.0
    communication_s: float = 0.0
    note: str = ''
    candidate_count: int = 0
    parameter_valid_shape: tuple[int,int] | None = None
    parameter_padded_shape: tuple[int,int] | None = None
    parameter_output_blocks: int = 1
    padding_transform_s: float = 0.0
    parameter_alignment: int = 1
    base_resource: ResourceCost | None = None
    w_resource: ResourceCost | None = None
    same_schedule_base_s: float = 0.0
    hbm_bytes_per_die: float = 0.0
    communication_streams: tuple = ()


@dataclass(frozen=True)
class Variant:
    input_layout: Layout
    output_layout: Layout
    cost_s: float
    kernels: tuple[Kernel,...] = ()
    conversion_s: float = 0.0
    non_gemm_s: float = 0.0
    bindings: tuple[tuple[str,str],...] = ()


def _kernel(name: str, role: str, choice: GemmChoice, group: Group, multiplicity: int = 1) -> Kernel:
    return Kernel(name,role,choice.valid_shape,choice.sigma,choice.input_layout,choice.weight_layout,
                  choice.output_layout,choice.padded_shape,group,multiplicity,choice.base_s*multiplicity,
                  choice.w_s*multiplicity,choice.compute_s*multiplicity,choice.memory_s*multiplicity,
                  choice.communication_lower_s*multiplicity,padding_transform_s=choice.padding_transform_s*multiplicity,
                  base_resource=choice.base_resource,w_resource=choice.w_resource,
                  same_schedule_base_s=(choice.memory_s+choice.w_resource.serial_s+choice.padding_transform_s)*multiplicity,
                  hbm_bytes_per_die=choice.hbm_bytes_per_die,communication_streams=choice.communication_streams)


def _weight_key(layout: Layout) -> str:
    return layout.key


@lru_cache(maxsize=32768)
def linear_variants(hw: Hardware, group: Group, m: int, k: int, n: int,
                    name: str, training: bool, recompute: str, mode: str,
                    collective_groups: tuple[Group,...] | None = None,
                    weight_padding: bool = False, output_blocks: int = 1,
                    parameter_alignment: int | None = None,
                    attached_a2a: Traffic = Traffic(), a2a_direction: str = 'input') -> tuple[Variant,...]:
    """A linear is an atomic (fwd,dX,dW) decision sharing one stored W layout.

    Backward activation conversions are explicitly priced to match the mirror
    of the forward chain. dW's output ownership equals the parameter storage.
    """
    cost_groups=collective_groups or (group,)
    alignment=parameter_alignment or group.size
    kp,np=weight_storage_shape(k,n,alignment,output_blocks) if weight_padding else (k,n)
    forwards = gemm_choices(hw,cost_groups,(m,n,k),weight_padding=weight_padding,output_blocks=output_blocks,
                            parameter_alignment=alignment,attached_a2a=attached_a2a,a2a_direction=a2a_direction)
    def backward_choices(shape,valid,axis=0,parameter=True):
        choices=gemm_choices(hw,cost_groups,shape,axis,parameter,
                             attached_a2a=attached_a2a.reversed() if parameter else Traffic(),
                             a2a_direction='output' if a2a_direction=='input' else 'input')
        answer=[]
        for choice in choices:
            pm,pn,pk=choice.padded_shape
            extra_bytes=2*((pm*pk-valid[0]*valid[2])/choice.input_layout.shards+
                           (pm*pn-valid[0]*valid[1])/choice.output_layout.shards)
            extra=extra_bytes/hw.local_bandwidth_per_die if weight_padding else 0.0
            answer.append(replace(choice,valid_shape=valid,base_s=choice.base_s+extra,
                                  w_s=choice.w_s+extra,padding_transform_s=extra))
        return tuple(answer)
    dxs = backward_choices((m,kp,np),(m,k,n)) if training else ()
    dws = backward_choices((kp,np,m),(k,n,m),2,False) if training else ()
    variants = []
    for fwd in forwards:
        kernels = [_kernel(name,'fwd',fwd,group)]
        time = fwd.cost(mode)
        convert = 0.0
        if training:
            dx_options = []
            for dx in dxs:
                if dx.weight_layout != fwd.weight_layout.transpose():
                    continue
                extra = conversion_many(hw,cost_groups,fwd.output_layout,dx.input_layout,m,n)
                extra += conversion_many(hw,cost_groups,dx.output_layout,fwd.input_layout,m,k)
                dx_options.append((dx.cost(mode)+extra,dx.sigma.key,dx,extra))
            dw_options = []
            for dw in dws:
                if dw.output_layout != fwd.weight_layout:
                    continue
                extra = conversion_many(hw,cost_groups,fwd.input_layout.transpose(),dw.input_layout,k,m)
                extra += conversion_many(hw,cost_groups,fwd.output_layout,dw.weight_layout,m,n)
                dw_options.append((dw.cost(mode)+extra,dw.sigma.key,dw,extra))
            if not dx_options or not dw_options:
                continue
            dt,_,dx,de = min(dx_options,key=lambda row:(row[0],row[1]))
            wt,_,dw,we = min(dw_options,key=lambda row:(row[0],row[1]))
            time += dt+wt
            convert += de+we
            kernels.extend((_kernel(name,'dX',dx,group),_kernel(name,'dW',dw,group)))
            if recompute == 'full':
                time += fwd.cost(mode)
                kernels.append(_kernel(name,'recompute_fwd',fwd,group))
        kernels=[replace(kernel,parameter_valid_shape=(k,n),parameter_padded_shape=(kp,np),
                         parameter_output_blocks=output_blocks,
                         parameter_alignment=alignment if weight_padding else 1,
                         note=('TP-aligned shared parameter storage; zero-filled padding; valid tensor views at operator boundaries; fused blocks packed by rank' if weight_padding else kernel.note))
                 for kernel in kernels]
        variants.append(Variant(fwd.input_layout,fwd.output_layout,time,tuple(kernels),convert,
                                bindings=((name,_weight_key(fwd.weight_layout)),)))
    # Candidates with identical boundary states and storage are interchangeable
    # to the global chain; all ownership-dependent costs are already included.
    best = {}
    for v in variants:
        key = v.input_layout,v.output_layout,v.bindings
        if key not in best or v.cost_s < best[key].cost_s:
            best[key] = v
    count = len(best)
    return tuple(replace(v,kernels=tuple(replace(k,candidate_count=count) if k.role=='fwd' else k
                                         for k in v.kernels)) for v in best.values())


@dataclass
class ChainResult:
    cost_s: float
    variants: tuple[Variant,...]
    transitions_s: float


def chain_dp(nodes: Sequence[Sequence[Variant]], layouts: Sequence[Layout],
             transition: Callable[[Layout,Layout,int],float],
             start: Layout | None = None, close: bool = True) -> ChainResult:
    """Exact Viterbi with residual closure. No per-node greedy Sigma pruning."""
    best = None
    for initial in ((start,) if start is not None else layouts):
        states: dict[Layout,tuple[float,tuple[Variant,...],float]] = {initial:(0.0,(),0.0)}
        for index,node in enumerate(nodes):
            next_states = {}
            for old,(score,path,total_transition) in states.items():
                for variant in node:
                    extra = transition(old,variant.input_layout,index)
                    value = score+extra+variant.cost_s
                    previous = next_states.get(variant.output_layout)
                    if previous is None or value < previous[0]:
                        next_states[variant.output_layout] = value,path+(variant,),total_transition+extra
            states = next_states
        for final,(score,path,total_transition) in states.items():
            extra = transition(final,initial,len(nodes)) if close else 0.0
            candidate = ChainResult(score+extra,path,total_transition+extra)
            if best is None or candidate.cost_s < best.cost_s:
                best = candidate
    if best is None:
        raise ValueError('no compatible global Sigma chain')
    return best


def chain_exhaustive(nodes: Sequence[Sequence[Variant]], layouts: Sequence[Layout],
                     transition: Callable[[Layout,Layout,int],float], close: bool = True) -> float:
    """Small independent oracle for the chain DP, not used by deployment runs."""
    answer = math.inf
    for initial in layouts:
        for path in itertools.product(*nodes):
            old,total = initial,0.0
            for index,v in enumerate(path):
                total += transition(old,v.input_layout,index)+v.cost_s
                old = v.output_layout
            answer = min(answer,total+(transition(old,initial,len(nodes)) if close else 0))
    return answer


def non_gemm_time(hw: Hardware, tokens: int, hidden: int, ranks: int,
                  factor: float = 8.0, training: bool = False) -> float:
    traffic = tokens*hidden*2*factor*(3 if training else 1)
    vector = tokens*hidden*factor*2*(3 if training else 1)
    return max(traffic/(ranks*hw.local_bandwidth_per_die),
               vector/(ranks*hw.cores_per_die*hw.vector_flops_per_core_cycle*hw.clock_hz))


def attention_kernels(model: Model, scenario: Scenario, hw: Hardware, group: Group,
                      head_parts: int, mode: str) -> tuple[float,tuple[Kernel,...],float]:
    """Head-batched attention; dimensions retain batch/head multiplicity.

    Decode uses M=1 per sequence/head. MLA decode uses the absorbed latent
    path, so resident KV is 576 elements, not expanded K/V for 128 heads.
    Attention is not credited with GEMM-collective overlap in this experiment.
    """
    batch = scenario.global_batch
    seq = scenario.sequence_length
    context = scenario.context_length or seq
    training = scenario.phase=='training'
    hd = model.q_nope_dim+model.rope_dim if model.mla else model.head_dim
    vd = model.value_dim
    specs = []
    if model.mla and scenario.phase=='decode':
        specs.extend((('mla_q_absorb',1,model.kv_rank,model.q_nope_dim),
                      ('attention_qk',1,context,model.kv_rank+model.rope_dim),
                      ('attention_pv',1,model.kv_rank,context),
                      ('mla_v_expand',1,vd,model.kv_rank)))
    else:
        specs.extend((('attention_qk',seq,context,hd),('attention_pv',seq,vd,context)))
        if training:
            specs.extend((('attention_dP',seq,context,vd),('attention_dV',context,vd,seq),
                          ('attention_dQ',seq,hd,context),('attention_dK',context,hd,seq)))
    total = 0.0
    kernels = []
    # Heads are assigned cyclically; remaining ranks share query rows. All
    # logical/physical pairings are exported, including padded query tails.
    for name,m,n,k in specs:
        count = batch*model.heads
        flops = 2*m*n*k*count
        traffic = 2*(m*k+k*n+m*n)*count
        # Streaming attention does not materialize the SxS matrix in HBM.
        if name.startswith('attention_'):
            traffic = 2*(seq*hd+context*vd)*count*(3 if training else 1)
        compute = flops/(group.size*hw.peak_flops_per_die*hw.pe_efficiency)
        memory = traffic/(group.size*hw.local_bandwidth_per_die)
        local_bytes,dataflow,_=local_dataflow_candidates((m,n,k),hw.cores_per_die,False)
        core_replay=replay_on_hardware(hw,'no_partition_placed',flops/group.size,
                                       local_bytes*count/group.size,0.)
        memory=traffic/(group.size*hw.hbm_bandwidth_per_die)
        cost = memory+core_replay.time_s
        total += cost
        layout = Layout(1,max(1,head_parts),'','head')
        kernels.append(Kernel(name,'attention_backward' if '_d' in name else 'attention_fwd',
                              (m,n,k),None,layout,layout,layout,(m,n,k),group,count,
                              cost,cost,compute,memory,0.0,
                              'head-batched GEMM; streaming HBM; shape-derived core transport; no collective overlap credit',
                              same_schedule_base_s=cost,hbm_bytes_per_die=traffic/(group.size*count)))
    softmax_elements = batch*model.heads*seq*context
    softmax = softmax_elements*5*(3 if training else 1)/(
        group.size*hw.cores_per_die*hw.vector_flops_per_core_cycle*hw.clock_hz)
    non_gemm = non_gemm_time(hw,batch*seq,model.hidden,group.size,4,training)+softmax
    return total,tuple(kernels),non_gemm


@dataclass(frozen=True)
class LayerPlan:
    kind: str
    residual_layout: Layout
    cost_s: float
    kernels: tuple[Kernel,...]
    transitions_s: float
    non_gemm_s: float
    activation_bytes_per_die: float
    transient_bytes_per_die: float
    bindings: tuple[tuple[str,str],...]
    kv_shards: int = 1
    ep_tp: NestedGroups | None = None
    cache_rows: int = 1
    cache_cols: int = 1
    parameter_padding_elements_per_die: float = 0.0
    padding_scratch_upper_bytes_per_die: float = 0.0
    weight_padding: bool = False


def layer_padding(model: Model, scenario: Scenario, group: Group, kind: str,
                  nested: NestedGroups | None) -> tuple[float,float]:
    """Resident padding for ALL experts, plus a Sigma-independent scratch bound.

    Boundary tensors retain valid shapes; padded activation views are scratch,
    not extra saved activations. MLA decode's absorbed kv_b matrices are
    per-head batched weights, not one TP-sharded kv_b linear.
    """
    padding=0;scratch=0
    tokens=scenario.global_batch*scenario.sequence_length
    for name,k,n,role in model.projections(kind):
        if model.mla and scenario.phase=='decode' and name=='kv_b':
            continue
        ranks=nested.tp_degree if role=='routed' and nested else group.size
        resident=model.experts//nested.ep_degree if role=='routed' and nested else 1
        m=max(1,math.ceil(tokens*model.top_k/model.experts)) if role=='routed' else tokens
        # A model instance shares one format across EP choices as well as
        # Sigma choices. Expert TP is a divisor of this parent TP alignment.
        kp,np=weight_storage_shape(k,n,group.size,projection_output_blocks(name,model))
        padding+=(kp*np-k*n)*(model.experts if role=='routed' else 1)
        mp=math.ceil(m/group.size)*group.size
        shapes=[((m,n,k),(mp,np,kp))]
        if scenario.phase=='training':
            shapes.extend((((m,k,n),(mp,kp,np)),((k,n,m),(kp,np,mp))))
        for valid,padded in shapes:
            # Full unsharded extra input/output storage is a safe bound for
            # every candidate layout, including replicated partial results.
            vm,vn,vk=valid;pm,pn,pk=padded
            scratch=max(scratch,2*(pm*pk-vm*vk+pm*pn-vm*vn))
    return padding/group.size,float(scratch)


def _pick_linear(variants: Sequence[Variant], hw: Hardware, group: Group,
                 source: Layout, dest: Layout, m: int, k: int, n: int,
                 training: bool) -> Variant | None:
    best = None
    multiplier = 2 if training else 1
    for v in variants:
        extra = multiplier*(conversion(hw,group,source,v.input_layout,m,k)+
                            conversion(hw,group,v.output_layout,dest,m,n))
        candidate = replace(v,input_layout=source,output_layout=dest,
                            cost_s=v.cost_s+extra,conversion_s=v.conversion_s+extra)
        if best is None or candidate.cost_s < best.cost_s:
            best = candidate
    return best


def _pick_linear_chain(nodes: Sequence[Sequence[Variant]], widths: Sequence[int],
                       hw: Hardware, group: Group, source: Layout, dest: Layout,
                       m: int, training: bool) -> Variant | None:
    """Jointly choose low-rank projections, leaving intermediate owners free.

    widths gives each projection's input width and the final output width.
    A zero-cost terminal node enforces the required attention interface.
    """
    if any(not node for node in nodes):
        return None
    multiplier=2 if training else 1
    terminal=Variant(dest,dest,0)
    result=chain_dp(tuple(nodes)+((terminal,),),(),
                    lambda a,b,index:multiplier*conversion(hw,group,a,b,m,widths[index]),
                    start=source,close=False)
    selected=result.variants[:-1]
    return Variant(source,dest,result.cost_s,
                   tuple(k for v in selected for k in v.kernels),
                   result.transitions_s+sum(v.conversion_s for v in selected),
                   sum(v.non_gemm_s for v in selected),
                   tuple(binding for v in selected for binding in v.bindings))


def _mla_qkv_variants(attention, q_options, layouts, states, hw, group, m, train):
    # q_a -> q_b and kv_a -> kv_b are separate sequential branches. Selecting
    # q_a greedily at the final attention layout can miss a better q_b pair.
    by_name={name:(k,n) for name,k,n,_ in attention}
    branches=[tuple(name for name in ('q_a','q_b') if name in by_name),
              tuple(name for name in ('kv_a','kv_b') if name in by_name)]
    variants=[]
    for source in layouts:
        for target in states:
            selected=[]
            for branch in branches:
                if not branch:
                    continue
                widths=tuple(by_name[name][0] for name in branch)+(by_name[branch[-1]][1],)
                candidate=_pick_linear_chain(tuple(q_options[name] for name in branch),
                                             widths,hw,group,source,target,m,train)
                if candidate is None:
                    break
                selected.append(candidate)
            if len(selected)!=len(branches):
                continue
            variants.append(Variant(source,target,sum(v.cost_s for v in selected),
                                    tuple(k for v in selected for k in v.kernels),
                                    sum(v.conversion_s for v in selected),
                                    sum(v.non_gemm_s for v in selected),
                                    tuple(b for v in selected for b in v.bindings)))
    return variants


def _ffn_options(model: Model, scenario: Scenario, hw: Hardware, group: Group,
                 width: int, prefix: str, recompute: str, mode: str,
                 collective_groups: tuple[Group,...] | None = None,
                 weight_padding: bool = False, parameter_alignment: int | None = None,
                 attached_a2a: Traffic = Traffic()) -> tuple[Variant,...]:
    m = scenario.global_batch*scenario.sequence_length
    train = scenario.phase=='training'
    hidden = model.hidden
    up_n = width if model.id=='gpt3_175b' else 2*width
    cost_groups=collective_groups or (group,)
    up = linear_variants(hw,group,m,hidden,up_n,prefix+'up_gate',train,recompute,mode,cost_groups,
                         weight_padding,1 if model.id=='gpt3_175b' else 2,parameter_alignment,attached_a2a,'input')
    down = linear_variants(hw,group,m,width,hidden,prefix+'down',train,recompute,mode,cost_groups,
                           weight_padding,parameter_alignment=parameter_alignment,attached_a2a=attached_a2a.reversed(),a2a_direction='output')
    answer = []
    for first in up:
        # Gate and up halves must have identical ownership before SiLU*up.
        alignment=parameter_alignment or group.size
        stored_width=math.ceil(width/alignment)*alignment if weight_padding else width
        if stored_width % first.output_layout.cols:
            continue
        for last in down:
            extra = conversion_many(hw,cost_groups,first.output_layout,last.input_layout,m,width)*(2 if train else 1)
            activation = non_gemm_time(hw,m,width,group.size,4,train)
            answer.append(Variant(first.input_layout,last.output_layout,
                                   first.cost_s+last.cost_s+extra+activation,
                                   first.kernels+last.kernels,
                                   first.conversion_s+last.conversion_s+extra,
                                   activation,first.bindings+last.bindings))
    best = {}
    for v in answer:
        key = v.input_layout,v.output_layout
        if key not in best or v.cost_s < best[key].cost_s:
            best[key] = v
    return tuple(best.values())


def a2a_time(hw: Hardware, groups: Sequence[Group], bytes_per_rank: float, return_loads: bool = False):
    loads: dict[Link,float] = defaultdict(float)
    hops = 0
    for group in groups:
        template,distance = collective_template(hw,group.coords,'all_to_all')
        hops = max(hops,distance)
        for link,unit in template:
            loads[link] += unit*bytes_per_rank
    lower = max((value/hw.bandwidth(link) for link,value in loads.items()),default=0.0)
    result = (lower+hw.collective_startup_s+hops*hw.hop_latency_s if loads else 0),lower
    return (*result,dict(loads)) if return_loads else result


@lru_cache(maxsize=8192)
def layer_plans(model: Model, scenario: Scenario, hw: Hardware, group: Group,
                kind: str, nested: NestedGroups | None, recompute: str, mode: str,
                weight_padding: bool = False) -> tuple[LayerPlan,...]:
    m = scenario.global_batch*scenario.sequence_length
    train = scenario.phase=='training'
    layouts = layouts_for(group)
    projections = model.projections(kind)
    attention = [op for op in projections if op[3]=='attention' and op[0]!='o_proj']
    # In absorbed MLA decode kv_b is split into per-head Q-absorb / V-expand
    # kernels emitted by attention_kernels, rather than expanding the cache.
    if model.mla and scenario.phase=='decode':
        attention = [op for op in attention if op[0]!='kv_b']
    o = next(op for op in projections if op[0]=='o_proj')
    q_options = {name:linear_variants(hw,group,m,k,n,name,train,recompute,mode,
                                    weight_padding=weight_padding,output_blocks=3 if name=='qkv' else 1)
                 for name,k,n,_ in attention}
    o_options = linear_variants(hw,group,m,o[1],o[2],o[0],train,recompute,mode,weight_padding=weight_padding)
    states = []
    for layout in layouts:
        if (layout.shards==group.size and layout.cols <= model.heads and
                model.heads % layout.cols == 0):
            states.append(layout)
    if not states:
        return ()
    # Q/K/V are branches sharing one input, not a fictitious sequential chain.
    qkv_variants = []
    if model.mla:
        qkv_variants = _mla_qkv_variants(attention,q_options,layouts,states,hw,group,m,train)
    else:
        for source in layouts:
            for target in states:
                selected = []
                for name,k,n,_ in attention:
                    dest = target
                    if name.startswith(('k_proj','v_proj')):
                        parts = math.gcd(target.cols,model.kv_heads)
                        dest = Layout(target.rows,parts,target.row_axis,target.col_axis)
                    # MLA low-rank projections are sequential q_a->q_b / kv_a->kv_b.
                    actual_source = source
                    if name in ('q_b','kv_b'):
                        previous_name = 'q_a' if name=='q_b' else 'kv_a'
                        previous = next((v for v in selected if v.bindings and v.bindings[0][0]==previous_name),None)
                        if previous is not None:
                            actual_source = previous.output_layout
                    candidate = _pick_linear(q_options[name],hw,group,actual_source,dest,m,k,n,train)
                    if candidate is None:
                        break
                    selected.append(candidate)
                if len(selected) != len(attention):
                    continue
                qkv_variants.append(Variant(source,target,sum(v.cost_s for v in selected),
                                            tuple(k for v in selected for k in v.kernels),
                                            sum(v.conversion_s for v in selected),
                                            bindings=tuple(b for v in selected for b in v.bindings)))
    attn_variants = []
    for layout in states:
        cost,kernels,non = attention_kernels(model,scenario,hw,group,layout.cols,mode)
        extra = 0.0
        if scenario.phase!='decode' and layout.rows>1:
            cache_width = model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
            extra = conversion(hw,group,Layout(layout.rows,1,layout.row_axis,''),Layout(),
                               scenario.global_batch*scenario.sequence_length,cache_width)
            extra *= 3 if train else 1
        kernels = tuple(replace(k,input_layout=layout,output_layout=layout) for k in kernels)
        attn_variants.append(Variant(layout,layout,cost+non+extra,kernels,conversion_s=extra,non_gemm_s=non))
    if kind=='moe':
        if nested is None:
            return ()
        # Uniform balanced routing, with explicit active/padded rows. All
        # experts' weights remain resident even when only some receive tokens.
        rows = max(1,math.ceil(m*model.top_k/model.experts))
        active = min(model.experts,m*model.top_k)
        expert_scenario = replace(scenario,global_batch=rows,sequence_length=1,
                                   context_length=scenario.context_length if scenario.phase=='decode' else 0)
        # Every EP group runs concurrently; each TP member has the same tensor
        # ownership. Costs use the slowest group; EP traffic is aggregated.
        representative=nested.tp_groups[0]
        active_counts=[len(range(e,active,nested.ep_degree)) for e in range(nested.ep_degree)]
        experts_each=max(active_counts)
        a2a_payload=2*m*model.hidden*model.top_k/group.size
        full_a2a=a2a_traffic(hw,nested.ep_groups,a2a_payload)
        per_slot_a2a=full_a2a.scaled(1/experts_each)
        expert_options=_ffn_options(model,expert_scenario,hw,representative,model.intermediate,
                                    'expert_',recompute,mode,nested.tp_groups,weight_padding,group.size,per_slot_a2a)
        if not expert_options:
            return ()
        ffn=[]
        router=linear_variants(hw,group,m,model.hidden,model.experts,'router',train,recompute,mode,
                               weight_padding=weight_padding)
        shared=_ffn_options(model,scenario,hw,group,model.intermediate*max(1,model.shared_experts),
                            'shared_',recompute,mode,weight_padding=weight_padding) if model.shared_experts else ()
        converted=[replace(v,cost_s=v.cost_s+(2 if train else 1)*conversion_many(
                   hw,nested.tp_groups,v.output_layout,Layout(),rows,model.hidden)) for v in expert_options]
        expert_variant=min(converted,key=lambda v:v.cost_s)
        # One SPMD Sigma recipe is shared by the expert TP groups. The cost
        # includes ALL simultaneous TP groups' physical traffic. Idle/tail
        # expert slots use the explicitly exported balanced padded schedule.
        expert_time=expert_variant.cost_s*experts_each
        a2a_passes=2 if not train else (6 if recompute=='full' else 4)
        # Each forward up/down and backward dX boundary carries one EP pass;
        # recompute repeats its forward passes. Per-slot traffic is multiplied
        # by the balanced expert slots exactly once. No exposed A2A is added.
        joint_expert_cost=expert_time
        best_groups=[expert_variant for _ in nested.tp_groups]
        for source in layouts:
            for dest in layouts:
                router_output = Layout(source.rows,1,source.row_axis,'')
                router_choice = _pick_linear(router,hw,group,source,router_output,m,model.hidden,model.experts,train)
                if router_choice is None:
                    continue
                chosen_shared = None
                if shared:
                    shared_with_conversions = [replace(v,cost_s=v.cost_s+
                        conversion(hw,group,source,v.input_layout,m,model.hidden)+
                        conversion(hw,group,v.output_layout,dest,m,model.hidden)) for v in shared]
                    chosen_shared = min(shared_with_conversions,key=lambda v:v.cost_s)
                # The source/destination token layouts are reconciled before
                # dispatch and after combine; payload routing is A2A, not AG.
                extra = conversion(hw,group,source,Layout(),m,model.hidden)
                cost = joint_expert_cost
                cost += router_choice.cost_s+extra+(chosen_shared.cost_s if chosen_shared else 0)
                kernels = router_choice.kernels + tuple(replace(k,multiplicity=k.multiplicity*count,
                            base_s=k.base_s*count,w_s=k.w_s*count,
                            compute_s=k.compute_s*count,memory_s=k.memory_s*count,
                            communication_s=k.communication_s*count,
                            padding_transform_s=k.padding_transform_s*count,
                            same_schedule_base_s=k.same_schedule_base_s*count,
                            note=f'balanced routing; active_experts={active}; resident_experts={model.experts}')
                            for v,count,tg in zip(best_groups,active_counts,nested.tp_groups) if count
                            for k in (replace(item,group=tg) for item in v.kernels))
                if chosen_shared:
                    kernels += chosen_shared.kernels
                bindings = router_choice.bindings+tuple(b for v in best_groups for b in v.bindings)
                if chosen_shared:
                    bindings += chosen_shared.bindings
                ffn.append(Variant(source,dest,cost,kernels,extra,bindings=bindings))
        ffn = tuple(ffn)
    else:
        width = model.dense_intermediate or model.intermediate
        ffn = _ffn_options(model,scenario,hw,group,width,'mlp_',recompute,mode,weight_padding=weight_padding)
    if not qkv_variants or not o_options or not ffn:
        return ()
    # Norm preserves ownership. Hidden-sharded norms pay a scalar reduction;
    # residual additions close BOTH attention and FFN subblocks independently.
    plans = []
    parameter_padding,padding_scratch=layer_padding(model,scenario,group,kind,nested) if weight_padding else (0.0,0.0)
    norm = non_gemm_time(hw,m,model.hidden,group.size,8,train)
    for residual in layouts:
        def transition(a,b,index):
            width = o[1] if index==2 else model.hidden
            return conversion(hw,group,a,b,m,width)*(2 if train else 1)
        ffn_plan = chain_dp((ffn,),layouts,
                            lambda a,b,index:conversion(hw,group,a,b,m,model.hidden)*(2 if train else 1),
                            residual,True)
        coeff = 2 if recompute=='full' else 34
        activation = (coeff*math.ceil(m/residual.rows)*math.ceil(model.hidden/residual.cols)*
                      (1.5 if kind=='moe' else 1))
        transient = 2*math.ceil(m/residual.rows)*math.ceil(max(model.hidden,model.intermediate)/residual.cols)
        scalar_reduce = 0.0
        if residual.cols>1:
            scalar_reduce = (m*8/max(hw.d2d_bandwidth_bytes_s_x,hw.d2d_bandwidth_bytes_s_y)+
                             hw.collective_startup_s)*2*(2 if train else 1)
        for contract in attn_variants:
            attention_plan = chain_dp((qkv_variants,(contract,),o_options),layouts,
                                      transition,residual,True)
            chosen = attention_plan.variants+ffn_plan.variants
            kv_shards = contract.input_layout.rows*(1 if model.mla else
                         math.gcd(contract.input_layout.cols,model.kv_heads))
            plans.append(LayerPlan(kind,residual,attention_plan.cost_s+ffn_plan.cost_s+norm+scalar_reduce,
                                   tuple(k for v in chosen for k in v.kernels),
                                   attention_plan.transitions_s+ffn_plan.transitions_s+
                                   sum(v.conversion_s for v in chosen),
                                   norm+scalar_reduce+sum(v.non_gemm_s for v in chosen),
                                   activation if train else 0,transient+padding_scratch,
                                   tuple(b for v in chosen for b in v.bindings),kv_shards,nested,
                                   contract.input_layout.rows,
                                   1 if model.mla else math.gcd(contract.input_layout.cols,model.kv_heads),
                                   parameter_padding,padding_scratch,weight_padding))
    # Retain the exact cost/KV-memory frontier for each residual layout.
    frontier = []
    cache_width=model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
    def cache_footprint(plan):
        return math.ceil(scenario.global_batch/plan.cache_rows)*math.ceil(cache_width/plan.cache_cols)
    for plan in sorted(plans,key=lambda v:(v.cost_s,-v.kv_shards)):
        if any(old.residual_layout==plan.residual_layout and old.cost_s<=plan.cost_s and
               (scenario.phase=='training' or cache_footprint(old)<=cache_footprint(plan)) for old in frontier):
            continue
        frontier.append(plan)
    return tuple(frontier)
