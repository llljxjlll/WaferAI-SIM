"""Workload deployment inputs and physical EP/TP embeddings (no simulator).

Units are bytes, seconds, Hz and FLOP/s. The hardware schema describes a
homogeneous rectangular wafer, with optional disabled dies/link overrides.
Logical collective groups may be nonrectangular or have dilation > 1.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

Coord = tuple[int, int]
Link = tuple[Coord, Coord]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:20]


@dataclass(frozen=True)
class Hardware:
    die_rows: int = 6
    die_cols: int = 6
    core_rows: int = 4
    core_cols: int = 4
    controllers_per_core: int = 1
    noc_router_primitive: str = 'Base'
    noc_link_bandwidth_bytes_s: float = 256e9
    dte_channels: int = 2
    dte_bandwidth_bytes_s_per_core: float = 256e9
    gemm_flops_per_sram_byte: float = 72.0
    intra_die_barrier_s: float = 150e-9
    overlap_max_slices: int = 256
    overlap_max_buffers: int = 2
    matrix_engine_pes_per_core: int = 4096
    clock_hz: float = 1e9
    flops_per_pe_cycle: float = 2.0
    pe_efficiency: float = 1.0
    sram_bytes_per_core: int = 3 * 1024**2
    sram_rw_bandwidth_bytes_s_per_core: float = 256e9
    hbm_equipped_edges: int = 2
    hbm_stacks_per_edge: int = 2
    hbm_bytes_per_stack: int = 16_000_000_000
    hbm_bandwidth_bytes_s_per_stack: float = 819.2e9
    hbm_usable_fraction: float = 0.9
    d2d_bandwidth_bytes_s_x: float = 1e12
    d2d_bandwidth_bytes_s_y: float = 1e12
    collective_startup_s: float = 80e-9
    hop_latency_s: float = 2e-9
    inter_wafer_bandwidth_bytes_s: float = 100e9
    inter_wafer_latency_s: float = 1e-6
    baseline_eta: float = 1.0
    vector_flops_per_core_cycle: int = 256
    disabled_dies: tuple[Coord, ...] = ()
    link_overrides: tuple[tuple[int, int, int, int, float], ...] = ()
    provenance: str = 'paper Table 5; clock, launch and inter-wafer values are explicit assumptions'

    def __post_init__(self):
        for name in ('die_rows', 'die_cols', 'core_rows', 'core_cols', 'controllers_per_core',
                     'overlap_max_slices', 'overlap_max_buffers', 'dte_channels', 'matrix_engine_pes_per_core', 'sram_bytes_per_core',
                     'hbm_equipped_edges', 'hbm_stacks_per_edge', 'hbm_bytes_per_stack'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('dte_bandwidth_bytes_s_per_core', 'gemm_flops_per_sram_byte', 'clock_hz', 'flops_per_pe_cycle', 'pe_efficiency',
                     'hbm_bandwidth_bytes_s_per_stack', 'noc_link_bandwidth_bytes_s',
                     'sram_rw_bandwidth_bytes_s_per_core', 'd2d_bandwidth_bytes_s_x',
                     'd2d_bandwidth_bytes_s_y', 'inter_wafer_bandwidth_bytes_s', 'baseline_eta'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < self.hbm_usable_fraction <= 1 or not 0 < self.pe_efficiency <= 1:
            raise ValueError('capacity/utilization fractions must be in (0,1]')
        if self.overlap_max_buffers < 2:
            raise ValueError('overlap_max_buffers must be at least two')
        if min(self.intra_die_barrier_s, self.collective_startup_s, self.hop_latency_s, self.inter_wafer_latency_s) < 0:
            raise ValueError('latencies cannot be negative')
        if len(self.coords) == 0:
            raise ValueError('wafer has no available dies')

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> 'Hardware':
        data = dict(value)
        data.pop('schema_version', None)
        data.pop('notes', None)
        for name in ('disabled_dies', 'link_overrides'):
            if name in data:
                data[name] = tuple(tuple(row) for row in data[name])
        return cls(**data)

    @property
    def coords(self) -> tuple[Coord, ...]:
        return tuple(c for c in itertools.product(range(self.die_rows), range(self.die_cols))
                     if c not in self.disabled_dies)

    @property
    def cores_per_die(self) -> int:
        return self.core_rows * self.core_cols

    @property
    def peak_flops_per_die(self) -> float:
        return self.cores_per_die * self.matrix_engine_pes_per_core * self.clock_hz * self.flops_per_pe_cycle

    @property
    def hbm_bytes_per_die(self) -> int:
        return self.hbm_equipped_edges * self.hbm_stacks_per_edge * self.hbm_bytes_per_stack

    @property
    def usable_hbm_bytes_per_die(self) -> float:
        return self.hbm_bytes_per_die * self.hbm_usable_fraction

    @property
    def hbm_bandwidth_per_die(self) -> float:
        return self.hbm_equipped_edges * self.hbm_stacks_per_edge * self.hbm_bandwidth_bytes_s_per_stack

    @property
    def sram_bytes_per_die(self) -> int:
        return self.cores_per_die * self.sram_bytes_per_core

    @property
    def local_bandwidth_per_die(self) -> float:
        return min(self.hbm_bandwidth_per_die,
                   self.cores_per_die * self.sram_rw_bandwidth_bytes_s_per_core,
                   self.cores_per_die * self.noc_link_bandwidth_bytes_s)

    def bandwidth(self, link: Link) -> float:
        a, b = link
        for ar, ac, br, bc, bw in self.link_overrides:
            if a == (ar, ac) and b == (br, bc):
                return bw
        return self.d2d_bandwidth_bytes_s_y if a[0] == b[0] else self.d2d_bandwidth_bytes_s_x


@lru_cache(maxsize=131072)
def route(src: Coord, dst: Coord, disabled: tuple[Coord, ...] = (),
          rows: int = 0, cols: int = 0) -> tuple[Coord, ...]:
    """Deterministic XY routing, or shortest BFS route around disabled dies."""
    r, c = src
    path = [(r, c)]
    while c != dst[1]:
        c += 1 if dst[1] > c else -1
        path.append((r, c))
    while r != dst[0]:
        r += 1 if dst[0] > r else -1
        path.append((r, c))
    if not any(c in disabled for c in path):
        return tuple(path)
    queue = [src]
    previous = {src: None}
    for point in queue:
        if point == dst:
            answer = []
            while point is not None:
                answer.append(point)
                point = previous[point]
            return tuple(reversed(answer))
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            other = point[0] + dr, point[1] + dc
            if (0 <= other[0] < rows and 0 <= other[1] < cols and
                    other not in disabled and other not in previous):
                previous[other] = point
                queue.append(other)
    raise ValueError(f'no physical route from {src} to {dst}')


@dataclass(frozen=True)
class Group:
    coords: tuple[Coord, ...]
    logical_shape: tuple[int, int]

    def __post_init__(self):
        if (math.prod(self.logical_shape) != len(self.coords) or not self.coords or
                len(set(self.coords)) != len(self.coords)):
            raise ValueError('group requires unique coordinates matching its logical shape')

    @property
    def size(self) -> int:
        return len(self.coords)

    @property
    def key(self) -> str:
        return digest(asdict(self))

    def axis_groups(self, axis: int) -> tuple[tuple[Coord, ...], ...]:
        r, c = self.logical_shape
        if axis == 0:
            return tuple(tuple(self.coords[i*c+j] for i in range(r)) for j in range(c))
        return tuple(tuple(self.coords[i*c+j] for j in range(c)) for i in range(r))

    def describe(self, hw: Hardware) -> dict[str, Any]:
        if (self.logical_shape[0]>hw.die_rows or self.logical_shape[1]>hw.die_cols or
                any(not(0<=r<hw.die_rows and 0<=c<hw.die_cols) or (r,c) in hw.disabled_dies
                    for r,c in self.coords)):
            raise ValueError('submesh dimensions and coordinates must fit the physical die mesh')
        paths, hops = [], []
        for src in self.coords:
            row, distances = [], []
            for dst in self.coords:
                path = route(src, dst, hw.disabled_dies, hw.die_rows, hw.die_cols)
                row.append([list(c) for c in path])
                distances.append(len(path)-1)
            paths.append(row)
            hops.append(distances)
        edges = []
        for axis in (0, 1):
            for members in self.axis_groups(axis):
                for src, dst in zip(members, members[1:]):
                    path = route(src, dst, hw.disabled_dies, hw.die_rows, hw.die_cols)
                    edges.append({'axis': axis, 'src': src, 'dst': dst,
                                  'hops': len(path)-1, 'physical_path': path,
                                  'bottleneck_bandwidth_bytes_s':min(hw.bandwidth(link) for link in zip(path,path[1:]))})
        nonzero = [n for row in hops for n in row if n]
        return {'id': self.key, 'logical_shape': self.logical_shape, 'rank_coordinates': self.coords,
                'die_ids': [r*hw.die_cols+c for r, c in self.coords],
                'all_pairs_hops': hops, 'all_pairs_paths': paths, 'logical_edges': edges,
                'max_pair_hops': max(nonzero, default=0),
                'mean_pair_hops': sum(nonzero)/len(nonzero) if nonzero else 0,
                'max_logical_edge_hops': max((e['hops'] for e in edges), default=0),
                'transit_dies':sorted({tuple(c) for row in paths for path in row for c in path}-set(self.coords)),
                'dilation_one': all(e['hops'] == 1 for e in edges)}


def factors(n: int) -> tuple[int, ...]:
    return tuple(i for i in range(1, n+1) if n % i == 0)


def instance_groups(hw: Hardware, ranks: int, replicas: int,
                    shape: tuple[int, int]) -> tuple[Group, ...]:
    """Canonical disjoint physical rectangles; never fold a virtual grid."""
    r, c = shape
    if (min(r,c,ranks,replicas)<1 or r*c!=ranks or
            r>hw.die_rows or c>hw.die_cols or ranks*replicas>len(hw.coords)):
        return ()
    groups=[];used=set(hw.disabled_dies)
    for br in range(hw.die_rows-r+1):
        for bc in range(hw.die_cols-c+1):
            coords=tuple((br+i,bc+j) for i in range(r) for j in range(c))
            if used.isdisjoint(coords):
                groups.append(Group(coords,shape));used.update(coords)
                if len(groups)==replicas:
                    return tuple(groups)
    return ()


@dataclass(frozen=True)
class NestedGroups:
    ep_degree: int
    tp_degree: int
    nesting: str
    tp_groups: tuple[Group, ...]
    ep_groups: tuple[Group, ...]


def nested_groups(instance: Group, experts: int, ep: int, nesting: str) -> NestedGroups:
    if experts % ep or instance.size % ep or nesting not in ('compact_ep', 'compact_tp'):
        raise ValueError('invalid EP/TP nesting')
    tp = instance.size // ep
    rows, cols = instance.logical_shape
    embeddings = []
    for er in factors(ep):
        ec = ep // er
        if rows % er == 0 and cols % ec == 0:
            tr, tc = rows//er, cols//ec
            embeddings.append((abs(tr-tc), er, ec, tr, tc))
    if embeddings:
        _, er, ec, tr, tc = min(embeddings)
        def coordinate(e, t):
            ei, ej, ti, tj = e//ec, e%ec, t//tc, t%tc
            i, j = ((ti*er+ei, tj*ec+ej) if nesting == 'compact_ep'
                    else (ei*tr+ti, ej*tc+tj))
            return instance.coords[i*cols+j]
        t_shape, e_shape = (tr, tc), (er, ec)
    else:
        raise ValueError('EP/TP must factor into the bounded parent rectangle')
    return NestedGroups(ep, tp, nesting,
                        tuple(Group(tuple(coordinate(e,t) for t in range(tp)), t_shape) for e in range(ep)),
                        tuple(Group(tuple(coordinate(e,t) for e in range(ep)), e_shape) for t in range(tp)))


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    parameter_count: int
    attention_type: str = 'MHA'
    experts: int = 0
    top_k: int = 0
    shared_experts: int = 0
    dense_prefix: int = 0
    dense_intermediate: int = 0
    q_rank: int = 0
    kv_rank: int = 0
    rope_dim: int = 0
    q_nope_dim: int = 0
    value_dim: int = 128
    native_context: int = 0
    tied_embeddings: bool = False
    source_manifest: str = ''

    @property
    def mla(self):
        return self.attention_type == 'MLA'

    def layer_kind(self, layer: int) -> str:
        return 'moe' if self.experts and layer >= self.dense_prefix else 'dense'

    def projections(self, kind: str) -> tuple[tuple[str, int, int, str], ...]:
        h = self.hidden
        if self.mla:
            attention = (('q_a', h, self.q_rank, 'attention'),
                         ('q_b', self.q_rank, self.heads*(self.q_nope_dim+self.rope_dim), 'attention'),
                         ('kv_a', h, self.kv_rank+self.rope_dim, 'attention'),
                         ('kv_b', self.kv_rank, self.heads*(self.q_nope_dim+self.value_dim), 'attention'),
                         ('o_proj', self.heads*self.value_dim, h, 'attention'))
        elif self.id == 'gpt3_175b':
            attention = (('qkv', h, 3*h, 'attention'), ('o_proj', h, h, 'attention'))
        else:
            attention = (('q_proj', h, self.heads*self.head_dim, 'attention'),
                         ('k_proj', h, self.kv_heads*self.head_dim, 'attention'),
                         ('v_proj', h, self.kv_heads*self.value_dim, 'attention'),
                         ('o_proj', self.heads*self.value_dim, h, 'attention'))
        if kind == 'moe':
            tail = (('router', h, self.experts, 'router'),
                    ('expert_up_gate', h, 2*self.intermediate, 'routed'),
                    ('expert_down', self.intermediate, h, 'routed'))
            if self.shared_experts:
                tail += (('shared_up_gate', h, 2*self.intermediate*self.shared_experts, 'shared'),
                         ('shared_down', self.intermediate*self.shared_experts, h, 'shared'))
        else:
            width = self.dense_intermediate or self.intermediate
            up_width = width if self.id == 'gpt3_175b' else 2*width
            tail = (('up_gate', h, up_width, 'dense'), ('down', width, h, 'dense'))
        return attention + tail

    def layer_parameters(self, kind: str) -> int:
        total = 0
        for _, k, n, role in self.projections(kind):
            total += k*n*(self.experts if role == 'routed' else 1)
        return total + 2*self.hidden

    @property
    def residual_parameters(self) -> int:
        return max(0, self.parameter_count - sum(self.layer_parameters(self.layer_kind(i))
                                                 for i in range(self.layers)))


def load_models(directory: Path) -> tuple[Model, ...]:
    contexts = {'llama2_7b':4096,'llama3_8b':8192,'gpt3_175b':2048,
                'llama3_1_405b':131072,'mixtral_8x7b':32768,'deepseek_v3':163840}
    answer = []
    for key in ('llama2_7b','llama3_8b','gpt3_175b','llama3_1_405b','mixtral_8x7b','deepseek_v3'):
        path = directory / f'{key}.json'
        d = json.loads(path.read_text())
        mla = d.get('mla_dimensions', {})
        answer.append(Model(key, d['display_name'], d['num_layers'],d['hidden_size'],
                            d.get('moe_intermediate_size',d['intermediate_size']),
                            d['num_attention_heads'],d['num_kv_heads'],d['head_dim'] or 192,
                            d['vocab_size'],d['parameter_count'],
                            'MLA' if d['attention_type']=='MLA' else 'GQA' if d['num_kv_heads']<d['num_attention_heads'] else 'MHA',
                            d['routed_expert_count'],d['top_k'],d['shared_expert_count'],
                            d.get('dense_layer_prefix',0),d.get('dense_intermediate_size',0),
                            mla.get('q_lora_rank',0),mla.get('kv_lora_rank',0),
                            mla.get('qk_rope_head_dim',0),mla.get('qk_nope_head_dim',0),
                            mla.get('v_head_dim',d['head_dim'] or 128),contexts[key],
                            key=='gpt3_175b',str(path)))
    return tuple(answer)


@dataclass(frozen=True)
class Scenario:
    phase: str
    sequence_length: int
    global_batch: int
    context_length: int = 0
    micro_batch: int = 1
    tpot_limit_s: float | None = None
    tag: str = ''

    def __post_init__(self):
        if self.phase not in ('training','prefill','decode') or min(
                self.sequence_length,self.global_batch,self.micro_batch) < 1:
            raise ValueError('invalid scenario')
        if self.phase == 'decode' and (self.sequence_length != 1 or self.context_length < 1):
            raise ValueError('decode uses one new token and a positive KV context')
        if self.phase=='training' and self.global_batch%self.micro_batch:
            raise ValueError('global training batch must be divisible by micro-batch')

    @property
    def key(self) -> str:
        return f'{self.phase}_{self.tag}_s{self.context_length or self.sequence_length}_b{self.global_batch}'


def paper_scenarios() -> tuple[Scenario, ...]:
    result = []
    for s, tag in ((2048,'SS'),(32768,'LS')):
        result.append(Scenario('training',s,4,micro_batch=1,tag=tag))
        result.append(Scenario('prefill',s,1,tag=tag))
        for b in (64,512):
            result.append(Scenario('decode',1,b,s,tag=tag))
    return tuple(result)
