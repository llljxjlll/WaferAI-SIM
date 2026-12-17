"""WiGHT §4: Sigma/Phi/M, two pruning levels, and numerical refinement.

All times are seconds; all bandwidths are bytes/second. This is an executable
analytical model, with explicit coefficient/profile inputs, not a hardware
simulator. In the absence of offline measurements the default PE efficiency
is the optimistic value 1.0. No historical V3 timings are used for calibration.

Bounds are certified against this model. Calibrated margins only *widen* a
certified incumbent threshold: an unverified calibration never discards a
potential optimum. Parameter branch-and-bound certifies the discrete answer
after seeding with the paper's continuous S_bal/S_star solutions.
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class Mechanism(str, Enum):
    RHO = "rho"
    PI = "pi"
    EPSILON = "epsilon"


class Objective(str, Enum):
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    MEMORY = "memory"
    PARETO = "pareto"


@dataclass(frozen=True)
class Mesh:
    rows: int
    cols: int
    link_bw: float = 1e12
    peak_flops: float = 131.072e12
    sram_bytes: int = 256 * 1024 * 1024
    startup_s: float = 80e-9
    per_hop_s: float = 2e-9
    descriptor_s: float = 0.0
    min_tile: tuple[int, int, int] = (1, 1, 1)
    pe_tile: tuple[int, int, int] = (32, 32, 32)
    link_bw_x: float | None = None
    link_bw_y: float | None = None

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.sram_bytes) < 1:
            raise ValueError("positive mesh dimensions and SRAM capacity required")
        if min(self.link_bw, self.peak_flops, self.bw_x, self.bw_y) <= 0:
            raise ValueError("positive bandwidth and peak compute required")
        if min(self.startup_s, self.per_hop_s, self.descriptor_s) < 0:
            raise ValueError("latencies cannot be negative")
        if len(self.min_tile) != 3 or len(self.pe_tile) != 3:
            raise ValueError("PE tile shapes have three dimensions")
        if min(*self.min_tile, *self.pe_tile) < 1:
            raise ValueError("PE tile dimensions must be positive")

    @property
    def size(self) -> int:
        return self.rows * self.cols

    @property
    def bw_x(self) -> float:
        return self.link_bw if self.link_bw_x is None else self.link_bw_x

    @property
    def bw_y(self) -> float:
        return self.link_bw if self.link_bw_y is None else self.link_bw_y


@dataclass(frozen=True)
class Workload:
    m: int
    n: int
    k: int
    element_bytes: int = 2
    name: str = "gemm"
    experts: int = 0
    ep_role: str = "dispatch"
    payload_bytes: float | None = None
    # Optional externally supplied resident footprint per die. Default derives
    # the actual initial tensor shards, including replicated AR output.
    resident_bytes: int | None = None

    def __post_init__(self) -> None:
        if min(self.m, self.n, self.k, self.element_bytes) < 1:
            raise ValueError("positive integer matrix dimensions required")
        if self.experts < 0 or self.ep_role not in ("dispatch", "combine"):
            raise ValueError("invalid expert workload")
        if self.experts and self.m % self.experts:
            raise ValueError("M is total routed rows and must divide evenly by experts")
        if self.payload_bytes is not None and self.payload_bytes < 0:
            raise ValueError("payload_bytes cannot be negative")
        if self.resident_bytes is not None and self.resident_bytes < 0:
            raise ValueError("resident_bytes cannot be negative")

    @property
    def flops(self) -> int:
        return 2 * self.m * self.n * self.k


@dataclass(frozen=True)
class Partition:
    """Figure 5: explicit compute axes and extra tensor-sharding dimensions.

    None is bottom (replicated reduction output / AR). Tuple entries in
    sigma_comm name tensor dimensions, not physical axes. For 2D AR the
    input all-gather is the standard 2D operand distribution in Figure 5.
    """

    sigma_comp: tuple[str, ...]
    sigma_comm: tuple[str, ...] | None

    @property
    def dimensionality(self) -> int:
        return len(self.sigma_comp)

    @property
    def key(self) -> str:
        return "+".join(self.sigma_comp) + "/" + (
            "bottom" if self.sigma_comm is None else "+".join(self.sigma_comm))


@dataclass(frozen=True)
class Structure:
    partition: Partition
    phi: str                     # ring or grid
    mechanisms: tuple[Mechanism, ...]
    orientation: str = "xy"      # first compute axis -> X or Y

    @property
    def key(self) -> str:
        return ":".join((self.partition.key, self.phi, self.orientation,
                         "/".join(m.value for m in self.mechanisms)))


@dataclass(frozen=True)
class Granularity:
    d: str
    slices: int
    block_bytes: float
    buffers: int = 2


@dataclass(frozen=True)
class Schedule:
    structure: Structure
    granularity: tuple[Granularity, ...]

    @property
    def key(self) -> str:
        return self.structure.key + ":" + "/".join(
            f"{g.d},{g.slices},{g.buffers}" for g in self.granularity)


@dataclass(frozen=True)
class Profile:
    """Offline coefficient interface. Unspecified values are explicit ideals.

    tile_efficiency keys are 'M,N,K' for actual numerical compute tiles.
    Mechanism overrides can be 'rho', 'grid:rho', or 'grid:rho:1d'.
    eta_scale is <=1 and multiplies topology-derived physical efficiency.
    omega_s overrides *all* fixed overhead per slice; omega_occ_s is the
    resource-occupying subset. beta is forwarding PE overhead / GEMM time.
    """

    pe_efficiency: float = 1.0
    tile_efficiency: Mapping[str, float] = field(default_factory=dict)
    mechanisms: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    partition_margin: float = 0.0
    overlap_margins: Mapping[str, float] = field(default_factory=dict)
    personalized_route_floor_s: float = 0.0
    personalized_max_hops: int = 0
    provenance: str = "ideal analytical coefficients; no measurement calibration"

    def __post_init__(self) -> None:
        if any(not 0 < x <= 1 for x in
               (self.pe_efficiency, *self.tile_efficiency.values())):
            raise ValueError("PE efficiency must be in (0,1]")
        if self.partition_margin < 0 or any(x < 0 for x in self.overlap_margins.values()):
            raise ValueError("calibration margins must be nonnegative")
        if self.personalized_route_floor_s < 0 or self.personalized_max_hops < 0:
            raise ValueError("physical A2A route coefficients must be nonnegative")
        for values in self.mechanisms.values():
            for name, value in values.items():
                if name not in ("eta_scale", "omega_s", "omega_occ_s", "beta", "jitter_s"):
                    raise ValueError(f"unknown mechanism coefficient {name}")
                if value < 0 or (name == "eta_scale" and not 0 < value <= 1):
                    raise ValueError("invalid mechanism coefficient")

    @property
    def efficiency_upper(self) -> float:
        return max((self.pe_efficiency, *self.tile_efficiency.values()))

    def efficiency(self, shape: tuple[int, int, int]) -> float:
        return self.tile_efficiency.get(",".join(map(str, shape)), self.pe_efficiency)

    def coefficients(self, s: Structure, mechanism: Mechanism) -> dict[str, float]:
        result: dict[str, float] = {}
        for key in (mechanism.value, f"{s.phi}:{mechanism.value}",
                    f"{s.phi}:{mechanism.value}:{s.partition.dimensionality}d"):
            result.update(self.mechanisms.get(key, {}))
        return result


@dataclass(frozen=True)
class SearchOptions:
    objective: Objective = Objective.LATENCY
    # A finite, explicit numerical domain. None permits every aligned slice
    # count allowed by the minimum PE tile; never silently capped at 16.
    max_slices: int | None = 256
    max_buffers: int = 4
    slice_counts: tuple[int, ...] | None = None
    time_budget_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "objective", Objective(self.objective))
        if self.max_slices is not None and self.max_slices < 1:
            raise ValueError("max_slices must be positive or None")
        if self.max_buffers < 2:
            raise ValueError("overlap requires b >= 2")
        if self.slice_counts is not None and (
                not self.slice_counts or min(self.slice_counts) < 1):
            raise ValueError("slice_counts must contain positive integers")
        if self.objective == Objective.MEMORY and (
                self.time_budget_s is None or self.time_budget_s <= 0):
            raise ValueError("memory optimization requires a positive time budget")


@dataclass(frozen=True)
class Stream:
    axis: str
    ranks: int
    tensor: str
    collective: str
    direction: str              # input or output
    tensor_bytes: float        # tensor extent within its collective group
    volume: float              # effective received bytes per participating die
    slice_dims: tuple[str, ...]
    extents: tuple[int, ...]
    personalized: bool = False


@dataclass(frozen=True)
class StreamCost:
    stream: Stream
    mechanism: Mechanism
    lam: float
    eta: float
    tau: float
    omega: float
    omega_occ: float
    beta: float
    jitter: float
    physical_link_floor_s: float


@dataclass
class Evaluation:
    schedule: Schedule
    objective: float
    latency_s: float
    throughput_s: float
    buffering_bytes: float
    resident_bytes: int
    pe_scratch_bytes: int
    compute_busy_s: float
    link_busy_s: tuple[float, ...]
    first_unit_s: float
    head_tail_s: float
    order_delay_s: float
    lower_latency_s: float
    upper_latency_s: float
    communication_bytes_per_die: float
    physical_link_floor_s: float
    feasible: bool
    reason: str = ""


@dataclass
class SearchStats:
    partitions_total: int = 0
    partitions_infeasible: int = 0
    partitions_pruned: int = 0
    structures_total: int = 0
    structures_infeasible: int = 0
    structures_pruned: int = 0
    interval_evaluations: int = 0
    seed_evaluations: int = 0
    refined_structures: int = 0
    parameter_evaluations: int = 0
    parameter_boxes: int = 0
    parameter_boxes_pruned: int = 0
    wall_time_s: float = 0.0


@dataclass
class SearchResult:
    best: Evaluation
    pareto: list[Evaluation]
    stats: SearchStats
    trace: list[dict[str, Any]]
    model: str = "WiGHT §4 analytical model; optimum certified in configured domain"
    candidates: list[Evaluation] = field(default_factory=list)


def _strictly_worse(bound: float, incumbent: float) -> bool:
    # Keep equal-cost optima and deterministic tie-breaking.
    return bound > incumbent + max(1e-18, abs(incumbent) * 1e-12)


def hamiltonian_ring(rows: int, cols: int) -> tuple[tuple[int, int], ...] | None:
    """§4.1 comb construction; every edge including wraparound is one hop."""
    if min(rows, cols) < 2 or rows * cols % 2:
        return None
    if rows % 2:
        cycle = hamiltonian_ring(cols, rows)
        assert cycle is not None
        return tuple((c, r) for r, c in cycle)
    cycle = [(r, c) for r in range(rows)
             for c in (range(1, cols) if r % 2 == 0 else range(cols - 1, 0, -1))]
    cycle.extend((r, 0) for r in range(rows - 1, -1, -1))
    return tuple(cycle)


def partitions(workload: Workload) -> tuple[Partition, ...]:
    if workload.experts:
        # 2D expert replication confines A2A to one physical expert axis.
        return (Partition(("e",), ("t",)),
                Partition(("e", "n"), ("t", "k")),
                Partition(("e", "k"), ("t", "n")))
    return tuple(Partition((d,), (c,)) for d, cs in
                 (("m", ("k", "n")), ("n", ("m", "k")), ("k", ("m", "n")))
                 for c in cs) + (
        Partition(("k",), None), Partition(("m", "n"), ("k",)),
        Partition(("m", "k"), ("n",)), Partition(("m", "k"), None),
        Partition(("k", "n"), ("m",)), Partition(("k", "n"), None))


def structures(mesh: Mesh, partition: Partition) -> tuple[Structure, ...]:
    if partition.dimensionality == 1:
        phis = ("ring", "grid") if hamiltonian_ring(mesh.rows, mesh.cols) else ("grid",)
        # One collective -> one mechanism even when the inner algorithm has
        # multiple physical stages. No TP1D mixed-axis mechanisms.
        return tuple(Structure(partition, phi, (mu,)) for phi in phis for mu in Mechanism)
    if min(mesh.rows, mesh.cols) < 2:
        return ()
    # Keep both orientations even on square meshes: unequal X/Y bandwidths
    # or position-dependent profiles can make them observably different.
    return tuple(Structure(partition, "grid", mus, order)
                 for order in ("xy", "yx")
                 for mus in itertools.product(Mechanism, repeat=2))


def _axes(mesh: Mesh, s: Structure) -> tuple[int, int]:
    return (mesh.rows, mesh.cols) if s.orientation == "xy" else (mesh.cols, mesh.rows)


def _axis_bw(mesh: Mesh, s: Structure, axis: int) -> float:
    physical = axis if s.orientation == "xy" else 1 - axis
    return (mesh.bw_x, mesh.bw_y)[physical]


def local_shape(w: Workload, mesh: Mesh, s: Structure) -> tuple[int, int, int]:
    sizes = {"m": w.m, "n": w.n, "k": w.k, "e": w.experts}
    factors = (mesh.size,) if s.partition.dimensionality == 1 else _axes(mesh, s)
    for d, q in zip(s.partition.sigma_comp, factors):
        if sizes[d] % q:
            raise ValueError(f"{d}={sizes[d]} is not divisible by rank count {q}")
        sizes[d] //= q
    if w.experts:
        sizes["m"] = w.m // factors[0]
    return sizes["m"], sizes["n"], sizes["k"]


def streams(w: Workload, mesh: Mesh, s: Structure) -> tuple[Stream, ...]:
    """Derive Figure 5 communications from actual I/W/O tensor shapes."""
    comp, comm = s.partition.sigma_comp, s.partition.sigma_comm
    if s.partition not in partitions(w):
        raise ValueError("partition is not in Figure 5's workload domain")
    lm, ln, lk = local_shape(w, mesh, s)
    e = w.element_bytes
    p = mesh.size

    def make(axis: str, q: int, tensor: str, op: str, direction: str,
             tensor_elements: float, dims: tuple[str, ...], extents: tuple[int, ...],
             personal: bool = False) -> Stream:
        tensor_bytes = tensor_elements * e
        volume = tensor_bytes * (q - 1) / q
        if op == "all_reduce":
            volume *= 2
        return Stream(axis, q, tensor, op, direction, tensor_bytes,
                      volume, dims, extents, personal)

    if comp == ("e",):
        payload = (w.payload_bytes if w.payload_bytes is not None else
                   w.m * (w.k if w.ep_role == "dispatch" else w.n) * e / p)
        return (make("all", p, "I" if w.ep_role == "dispatch" else "O", "all_to_all",
                     "input" if w.ep_role == "dispatch" else "output", payload / e,
                     ("m",) if w.ep_role == "dispatch" else ("n",),
                     (lm,) if w.ep_role == "dispatch" else (ln,), True),)
    if len(comp) == 1:
        d = comp[0]
        # Sigma_comm further shards the otherwise replicated tensor.
        if comm is not None and {"m": w.m, "n": w.n, "k": w.k}[comm[0]] % p:
            raise ValueError("Sigma_comm dimension is not divisible by P")
        if d == "m":
            return (make("all", p, "W", "all_gather", "input", w.k * w.n,
                         ("k", "n"), (lk // p if comm == ("k",) else lk,
                                       ln // p if comm == ("n",) else ln)),)
        if d == "n":
            return (make("all", p, "I", "all_gather", "input", w.m * w.k,
                         ("m", "k"), (lm // p if comm == ("m",) else lm,
                                       lk // p if comm == ("k",) else lk)),)
        return (make("all", p, "O", "all_reduce" if comm is None else "reduce_scatter",
                     "output", w.m * w.n, ("m", "n"),
                     (lm // p if comm == ("m",) else lm,
                      ln // p if comm == ("n",) else ln)),)

    x, y = _axes(mesh, s)
    if comp[0] == "e":
        if w.experts % x:
            raise ValueError("expert count is not divisible by expert-axis ranks")
        payload = (w.payload_bytes if w.payload_bytes is not None else
                   w.m * (w.k if w.ep_role == "dispatch" else w.n)
                   * e / mesh.size)
        expert = make("a", x, "I" if w.ep_role == "dispatch" else "O", "all_to_all",
                      "input" if w.ep_role == "dispatch" else "output", payload / e,
                      ("m",) if w.ep_role == "dispatch" else ("n",),
                      (lm,) if w.ep_role == "dispatch" else (ln,), True)
        if comp[1] == "n":
            tensor = make("b", y, "I", "all_gather", "input", w.m * w.k / x,
                          ("m", "k"), (lm, lk))
        else:
            tensor = make("b", y, "O", "reduce_scatter", "output", w.m * w.n / x,
                          ("m", "n"), (lm, ln))
        return expert, tensor
    if comp == ("m", "n"):
        if w.k % math.lcm(x, y):
            raise ValueError("K must align to both input-sharding axes")
        return (make("a", x, "W", "all_gather", "input", w.k * w.n / y,
                     ("k", "n"), (w.k // x, ln)),
                make("b", y, "I", "all_gather", "input", w.m * w.k / x,
                     ("m", "k"), (lm, w.k // y)))
    if comp == ("m", "k"):
        if w.n % x or (comm is not None and w.n % y):
            raise ValueError("N must align to input/output sharding axes")
        return (make("a", x, "W", "all_gather", "input", w.k * w.n / y,
                     ("k", "n"), (lk, ln // x)),
                make("b", y, "O", "all_reduce" if comm is None else "reduce_scatter",
                     "output", w.m * w.n / x, ("m", "n"),
                     (lm, ln // y if comm is not None else ln)))
    if w.m % y or (comm is not None and w.m % x):
        raise ValueError("M must align to input/output sharding axes")
    return (make("a", x, "O", "all_reduce" if comm is None else "reduce_scatter",
                 "output", w.m * w.n / y, ("m", "n"),
                 (lm // x if comm is not None else lm, ln)),
            make("b", y, "I", "all_gather", "input", w.m * w.k / x,
                 ("m", "k"), (lm // y, lk)))


def resident_memory(w: Workload, mesh: Mesh, s: Structure) -> int:
    if w.resident_bytes is not None:
        return w.resident_bytes
    comp = s.partition.sigma_comp
    p, e = mesh.size, w.element_bytes
    if w.experts:
        qe = p if len(comp) == 1 else _axes(mesh, s)[0]
        qt = p // qe
        # Each expert has its own KxN matrix; expert replication is explicit.
        return math.ceil(e * (w.m * w.k / qe + w.experts * w.k * w.n / (qe * qt)
                              + w.m * w.n / (qe * qt)))
    if len(comp) == 1:
        if comp == ("k",) and s.partition.sigma_comm is None:
            return math.ceil(e * ((w.m * w.k + w.k * w.n) / p + w.m * w.n))
        return math.ceil(e * (w.m * w.k + w.k * w.n + w.m * w.n) / p)
    # AG operands start sharded on both axes; AR output remains replicated
    # along its reduction axis, whereas RS output is sharded on both.
    output_divisor = p
    if s.partition.sigma_comm is None:
        x, y = _axes(mesh, s)
        output_divisor = x if comp == ("m", "k") else y
    return math.ceil(e * ((w.m * w.k + w.k * w.n) / p
                          + w.m * w.n / output_divisor))


def _xy(src: tuple[int, int], dst: tuple[int, int], y_first: bool = True
        ) -> tuple[tuple[int, int], ...]:
    r, c = src
    result = [(r, c)]
    for axis in ((1, 0) if y_first else (0, 1)):
        target = dst[axis]
        while (c if axis == 1 else r) != target:
            if axis == 1:
                c += 1 if target > c else -1
            else:
                r += 1 if target > r else -1
            result.append((r, c))
    return tuple(result)


def endpoint_order(mesh: Mesh, structure: Structure, coord: tuple[int, int],
                   direction: str, axis: int | None = None) -> tuple[tuple[int, int], ...]:
    """§4.1 pi: local/nearest first for consumers, farthest first for producers.

    1D ring uses ring distance; 1D grid uses Manhattan distance. For 2D the
    endpoints are restricted to the selected physical row/column.
    """
    if direction not in ("input", "output"):
        raise ValueError("direction must be input or output")
    coords = tuple(itertools.product(range(mesh.rows), range(mesh.cols)))
    if coord not in coords:
        raise ValueError("endpoint is outside the mesh")
    if structure.partition.dimensionality == 2:
        if axis not in (0, 1):
            raise ValueError("a physical collective axis is required for 2D pi")
        physical_axis = axis if structure.orientation == "xy" else 1 - axis
        coords = tuple(other for other in coords if other[1 - physical_axis] == coord[1 - physical_axis])
    cycle = hamiltonian_ring(mesh.rows, mesh.cols) if structure.phi == "ring" else None
    if structure.phi == "ring" and cycle is None:
        raise ValueError("ring pi requires a Hamiltonian cycle")
    index = {c: i for i, c in enumerate(cycle or ())}
    def distance(other: tuple[int, int]) -> int:
        if cycle:
            hops = abs(index[other] - index[coord])
            return min(hops, mesh.size - hops)
        return abs(other[0] - coord[0]) + abs(other[1] - coord[1])
    return tuple(sorted(coords, key=lambda c: ((1 if direction == "input" else -1) * distance(c), c)))


@lru_cache(maxsize=256)
def _all_rank_load(rows: int, cols: int, phi: str, mu: Mechanism,
                   personal: bool) -> tuple[float, float]:
    """Unit-tensor directional-link load and maximum endpoint distance.

    Grid rho splits each shard equally between XY and YX broadcast trees.
    Epsilon uses a hierarchical XY tree; pi specifies only endpoints, with
    router XY paths. Non-personalized RS reverses the AG trees and reduces
    along them; AR has twice their traffic. Personalized relays cannot reduce
    or merge destination-specific payloads, so use routed all-pairs traffic.
    """
    coords = tuple(itertools.product(range(rows), range(cols)))
    p = len(coords)
    loads: dict[tuple[Any, Any], float] = defaultdict(float)
    cycle = hamiltonian_ring(rows, cols) if phi == "ring" else None
    if phi == "ring" and cycle is None:
        raise ValueError("ring requires a physical Hamiltonian cycle")
    index = {coord: i for i, coord in enumerate(cycle or ())}
    hops = 0
    for src in coords:
        if phi == "ring" and mu != Mechanism.PI and not personal:
            directions = (-1, 1) if mu == Mechanism.RHO else (1,)
            for direction in directions:
                for step in range(p - 1):
                    a = cycle[(index[src] + direction * step) % p]
                    b = cycle[(index[src] + direction * (step + 1)) % p]
                    loads[a, b] += 1 / (p * len(directions))
            hops = max(hops, p - 1)
            continue
        if phi == "grid" and mu != Mechanism.PI and not personal:
            orders = (True, False) if mu == Mechanism.RHO else (True,)
            for order in orders:
                tree = set()
                for dst in coords:
                    path = _xy(src, dst, order)
                    tree.update(zip(path, path[1:]))
                    hops = max(hops, len(path) - 1)
                for edge in tree:
                    loads[edge] += 1 / (p * len(orders))
            continue
        for dst in coords:
            if src == dst:
                continue
            if cycle:
                a, b = index[src], index[dst]
                forward = (b - a) % p
                direction = 1 if forward <= p - forward else -1
                distance = min(forward, p - forward)
                path = tuple(cycle[(a + direction * i) % p] for i in range(distance + 1))
            else:
                path = _xy(src, dst)
            hops = max(hops, len(path) - 1)
            for edge in zip(path, path[1:]):
                # personal tensor_bytes is a per-rank payload, unlike AG's
                # group-wide tensor_bytes; each destination owns 1/P of it.
                loads[edge] += 1 / p
    horizontal = max((v for (a, b), v in loads.items() if a[0] == b[0]), default=0.0)
    vertical = max((v for (a, b), v in loads.items() if a[1] == b[1]), default=0.0)
    # Return both physical-axis coefficients; distance is separately known.
    return vertical, horizontal


def stream_costs(w: Workload, mesh: Mesh, s: Structure,
                 profile: Profile) -> tuple[StreamCost, ...]:
    result = []
    for i, st in enumerate(streams(w, mesh, s)):
        mu = s.mechanisms[i]
        override = profile.coefficients(s, mu)
        q = st.ranks
        lam = 1.0 if mu == Mechanism.EPSILON else 1.0 / q
        if st.axis == "all":
            vx, vy = _all_rank_load(mesh.rows, mesh.cols, s.phi, mu, st.personalized)
            multiplier = 2 if st.collective == "all_reduce" else 1
            physical = st.tensor_bytes * multiplier * max(vx / mesh.bw_x, vy / mesh.bw_y)
            # Table 3: effective receive bandwidth, not aggregate injection.
            eta_max = 4 / max(mesh.rows, mesh.cols) if st.personalized else 2.0
            bw = max(mesh.bw_x, mesh.bw_y)
            floor = max(physical, st.volume / (eta_max * bw))
            distance = q - 1 if s.phi == "ring" else mesh.rows + mesh.cols - 2
            rounds = q - 1 if s.phi == "ring" else distance
        else:
            bw = _axis_bw(mesh, s, i)
            eta_max = 4 / q if st.personalized else 1.0
            # Direct endpoints may contend on an interior link. Relaying AG
            # broadcasts and RS reductions avoid repeated bytes on that link.
            factor = 1.0
            if mu == Mechanism.PI or st.personalized:
                factor = max(1.0, (q // 2) * (q - q // 2) / max(1, q - 1))
            floor = st.volume * max(factor, 1 / eta_max) / bw
            distance = rounds = q - 1
        if st.personalized:
            floor = max(floor, profile.personalized_route_floor_s)
            distance = max(distance, profile.personalized_max_hops)
            rounds = max(rounds, distance)
        scale = override.get("eta_scale", 1.0)
        tau = floor / scale
        eta = st.volume / (tau * bw) if tau else eta_max
        phases = 2 if st.collective == "all_reduce" else 1
        if mu == Mechanism.EPSILON:
            omega = phases * (mesh.startup_s + rounds * (mesh.per_hop_s + mesh.descriptor_s))
        elif mu == Mechanism.PI:
            omega = phases * ((q - 1) * (mesh.startup_s + mesh.descriptor_s)
                              + distance * mesh.per_hop_s)
        else:
            omega = phases * rounds * (mesh.startup_s + mesh.per_hop_s + mesh.descriptor_s)
        omega = override.get("omega_s", omega) if q > 1 else 0.0
        occ = override.get("omega_occ_s", phases * max(0, q - 1) * mesh.descriptor_s)
        if occ > omega + 1e-30:
            raise ValueError("omega_occ_s must not exceed omega_s")
        result.append(StreamCost(st, mu, lam, eta, tau, omega, occ,
                                 override.get("beta", 0.0),
                                 override.get("jitter_s", mesh.per_hop_s * distance
                                              if mu == Mechanism.PI else 0.0), floor))
    return tuple(result)


def legal_slices(extent: int, minimum: int, options: SearchOptions) -> tuple[int, ...]:
    limit = extent // minimum
    if options.max_slices is not None:
        limit = min(limit, options.max_slices)
    if options.slice_counts is not None:
        return tuple(sorted({s for s in options.slice_counts if s <= limit and extent % s == 0}))
    # Enumerate divisors in O(sqrt(extent)), not every integer up to extent.
    values = set()
    for d in range(1, math.isqrt(extent) + 1):
        if extent % d == 0:
            if d <= limit:
                values.add(d)
            if extent // d <= limit:
                values.add(extent // d)
    return tuple(sorted(values))


class _Context:
    def __init__(self, w: Workload, mesh: Mesh, structure: Structure,
                 profile: Profile, options: SearchOptions):
        self.w, self.mesh, self.s, self.profile, self.options = w, mesh, structure, profile, options
        if structure not in structures(mesh, structure.partition):
            raise ValueError("illegal Phi/mechanism/orientation combination")
        self.shape = local_shape(w, mesh, structure)
        if any(d < minimum for d, minimum in zip(self.shape, mesh.min_tile)):
            raise ValueError("partition produces a sub-GEMM smaller than minimum PE tile")
        self.costs = stream_costs(w, mesh, structure, profile)
        self.resident = resident_memory(w, mesh, structure)
        self.scratch = 2 * w.element_bytes * sum(
            a * b for a, b in itertools.combinations(
                tuple(min(a, b) for a, b in zip(self.shape, mesh.pe_tile)), 2))
        self.budget = mesh.sram_bytes - self.resident - self.scratch
        if self.budget <= 0:
            raise ValueError("resident tensor shards and PE scratch exhaust SRAM")
        self.compute_floor = w.flops / (mesh.size * mesh.peak_flops * profile.efficiency_upper)
        self.beta = 1 + sum(c.beta for c in self.costs)
        # Feasibility with b=2 and the smallest possible blocks is optimistic.
        self.domains = []
        for c in self.costs:
            dims = []
            for d, extent in zip(c.stream.slice_dims, c.stream.extents):
                minimum = mesh.min_tile[("m", "n", "k").index(d)]
                shape_extent = self.shape[("m", "n", "k").index(d)]
                values = tuple(n for n in legal_slices(extent, 1, options)
                               if shape_extent // n >= minimum)
                if values:
                    dims.append((d, values))
            if not dims:
                raise ValueError("no aligned slicing dimension")
            self.domains.append(tuple(dims))
        min_buffer = sum(2 * c.lam * c.stream.volume /
                         max(values[-1] for _, values in domain)
                         for c, domain in zip(self.costs, self.domains))
        if min_buffer > self.budget:
            raise ValueError("minimum streaming buffers exceed SRAM")

    def buffer_bytes(self, counts: Sequence[int], buffers: Sequence[int]) -> float:
        return sum(b * c.lam * c.stream.volume / n
                   for c, n, b in zip(self.costs, counts, buffers))

    def compute_time(self, ds: Sequence[str], counts: Sequence[int]) -> float:
        shape = list(self.shape)
        for d in set(ds):
            # Axes slicing the same dimension share a common block lattice;
            # it must divide the local extent (checked by evaluate).
            n = math.lcm(*(s for name, s in zip(ds, counts) if name == d))
            axis = ("m", "n", "k").index(d)
            shape[axis] //= n
        return self.w.flops * self.beta / (
            self.mesh.size * self.mesh.peak_flops * self.profile.efficiency(tuple(shape)))

    def evaluate(self, ds: Sequence[str], counts: Sequence[int], buffers: Sequence[int]
                 ) -> Evaluation:
        for d in set(ds):
            n = math.lcm(*(s for name, s in zip(ds, counts) if name == d))
            axis = ("m", "n", "k").index(d)
            if self.shape[axis] % n or self.shape[axis] // n < self.mesh.min_tile[axis]:
                raise ValueError("two axes do not share an aligned compute-block lattice")
        memory = self.buffer_bytes(counts, buffers)
        compute = self.compute_time(ds, counts)
        busy = tuple(c.tau + n * c.omega for c, n in zip(self.costs, counts))
        occ = tuple(c.tau + n * c.omega_occ for c, n in zip(self.costs, counts))
        ell = tuple(c.lam * b / n for c, b, n in zip(self.costs, busy, counts))
        tc = compute / max(n / c.lam for c, n in zip(self.costs, counts))
        chain = len(self.costs) == 2 and len({c.stream.direction for c in self.costs}) == 2
        first = (sum(ell) if chain else max(ell)) + tc
        # Table 4 / §4.2: remove only the first unit's contribution on the
        # bottleneck resource. Never subtract hidden communication busy time.
        resources = (compute, *busy)
        bottleneck = max(range(len(resources)), key=resources.__getitem__)
        if bottleneck == 0:
            part = tc
        elif chain or len(self.costs) == 1:
            part = ell[bottleneck - 1]
        else:
            part = ell[bottleneck - 1]
        head = max(0.0, first - part)
        lower = max(resources) + head
        if len(self.costs) == 1:
            # The exact 1D reduction stated in §4.2 (also handles lambda=1).
            lower = max(resources) + self.costs[0].lam * min(resources) / counts[0]
            head = lower - max(resources)
        # Explicit ordering model: unmatched rank arrivals at a corner wait
        # ceil((Q-1)/2) steps. Extra buffers absorb one such step each. A
        # separate jitter term accounts for nonuniform endpoint transfers.
        # This is an analytical coefficient model, not simulated arrivals.
        step_waits = []
        if len(self.costs) == 2:
            unequal = (self.s.mechanisms[0] != self.s.mechanisms[1] or
                       ds[0] != ds[1] or counts[0] != counts[1] or
                       not math.isclose(ell[0], ell[1], rel_tol=1e-12))
            for c in self.costs:
                step_waits.append(math.ceil((c.stream.ranks - 1) / 2) if unequal else 0)
        else:
            step_waits = [0]
        order_upper = max((steps * unit for steps, unit in zip(step_waits, ell)), default=0.0)
        order = max((max(0, steps - (b - 2)) * unit
                     for steps, unit, b in zip(step_waits, ell, buffers)), default=0.0)
        jitter_upper = sum(c.jitter for c in self.costs)
        jitter = sum(c.jitter / (b - 1) for c, b in zip(self.costs, buffers))
        latency = lower + order + jitter
        throughput = max(compute, *occ)
        feasible = memory <= self.budget + 1e-9
        reason = "" if feasible else "streaming buffers exceed SRAM"
        if self.options.objective == Objective.MEMORY and latency > self.options.time_budget_s:
            feasible, reason = False, "latency exceeds memory objective time budget"
        objective = (throughput if self.options.objective == Objective.THROUGHPUT else
                     memory if self.options.objective == Objective.MEMORY else latency)
        gs = tuple(Granularity(d, n, c.stream.volume / n, b)
                   for d, n, c, b in zip(ds, counts, self.costs, buffers))
        return Evaluation(Schedule(self.s, gs), objective, latency, throughput,
                          memory, self.resident, self.scratch, compute, busy, first,
                          head, order + jitter, lower, lower + order_upper + jitter_upper,
                          sum(c.stream.volume for c in self.costs),
                          max(c.physical_link_floor_s for c in self.costs), feasible, reason)

    def box_bound(self, ds: Sequence[str], lows: Sequence[int], highs: Sequence[int],
                  buffers: Sequence[int], target: str = "objective") -> float:
        # Resource lower bounds use smallest S; head/tail lower bounds use
        # largest S. Combining these independent optimistic values is safe.
        memory = self.buffer_bytes(highs, buffers)
        if memory > self.budget + 1e-9:
            return math.inf
        compute = self.compute_floor * self.beta
        omega = ("omega_occ" if self.options.objective == Objective.THROUGHPUT
                 and target == "objective" else "omega")
        busy = [c.tau + n * getattr(c, omega) for c, n in zip(self.costs, lows)]
        resource = max(compute, *busy)
        ell_lo = [c.lam * (c.tau / n + c.omega) for c, n in zip(self.costs, highs)]
        tc_lo = compute / max(n / c.lam for c, n in zip(self.costs, highs))
        if len(self.costs) == 1:
            head = self.costs[0].lam * min(compute, busy[0]) / highs[0]
        elif len({c.stream.direction for c in self.costs}) == 1:
            head = min(max(ell_lo), tc_lo)
        else:
            head = min(sum(ell_lo), tc_lo + min(ell_lo))
        latency_lb = resource + head
        if self.options.objective == Objective.MEMORY and target == "objective":
            return math.inf if latency_lb > self.options.time_budget_s else memory
        if target == "latency":
            return latency_lb
        return resource if self.options.objective == Objective.THROUGHPUT else latency_lb


def evaluate(w: Workload, mesh: Mesh, schedule: Schedule, profile: Profile | None = None,
             options: SearchOptions | None = None) -> Evaluation:
    context = _Context(w, mesh, schedule.structure, profile or Profile(), options or SearchOptions())
    gs = schedule.granularity
    if len(gs) != len(context.costs):
        raise ValueError("one (d,S,B,b) is required per collective")
    for g, domain, cost in zip(gs, context.domains, context.costs):
        if (g.d, g.slices) not in {(d, n) for d, ns in domain for n in ns}:
            raise ValueError("unaligned or out-of-domain slicing parameter")
        if not 2 <= g.buffers <= context.options.max_buffers:
            raise ValueError("buffer count is outside the configured overlap domain")
        if not math.isclose(g.block_bytes, cost.stream.volume / g.slices, rel_tol=1e-12):
            raise ValueError("B must follow from V/S, rather than an independent knob")
    return context.evaluate(tuple(g.d for g in gs), tuple(g.slices for g in gs),
                            tuple(g.buffers for g in gs))


def partition_bound(w: Workload, mesh: Mesh, partition: Partition,
                    profile: Profile | None = None) -> float:
    """Table 3 LB, minimizing over feasible physical axis orientations."""
    profile = profile or Profile()
    estimates = []
    for s in structures(mesh, partition):
        # Mu does not enter LB; one representative per orientation is enough.
        if any(mu != Mechanism.RHO for mu in s.mechanisms):
            continue
        try:
            local_shape(w, mesh, s)
            sts = streams(w, mesh, s)
        except ValueError:
            continue
        compute = w.flops / (mesh.size * mesh.peak_flops * profile.efficiency_upper)
        if len(sts) == 1:
            eta = 4 / max(mesh.rows, mesh.cols) if sts[0].personalized else 2.0
            comm = sts[0].volume / (eta * max(mesh.bw_x, mesh.bw_y))
        else:
            comm = max(st.volume / ((4 / st.ranks if st.personalized else 1.0)
                                    * _axis_bw(mesh, s, i))
                       for i, st in enumerate(sts))
        estimates.append(max(compute, comm))
    return min(estimates, default=math.inf)


def _continuous_seeds(context: _Context, values: Sequence[tuple[int, ...]],
                      buffers: Sequence[int]) -> Iterable[tuple[int, ...]]:
    """§4.2 closed-form Slo/Sbal/Sstar, plus the adjacent legal integers.

    In 2D also seed the three bottleneck regimes. Branch bounds below certify
    discrete alignment and shared-SRAM coupling; no convexity of arbitrary
    externally supplied tile-efficiency tables is assumed.
    """
    compute = context.compute_floor * context.beta
    seeds: list[set[int]] = []
    continuous = []
    for c, ns, b in zip(context.costs, values, buffers):
        lo = max(ns[0], b * c.lam * c.stream.volume / context.budget)
        bal = (compute - c.tau) / c.omega if c.omega else ns[-1]
        star = math.sqrt(c.lam * compute / c.omega) if c.omega else ns[-1]
        continuous.append(min(ns[-1], max(lo, bal, star)))
    for axis, (c, ns, b) in enumerate(zip(context.costs, values, buffers)):
        slo = max(1.0, b * c.lam * c.stream.volume / context.budget)
        bal = (compute - c.tau) / c.omega if c.omega else ns[-1]
        star = math.sqrt(c.lam * compute / c.omega) if c.omega else ns[-1]
        targets = [slo, max(slo, bal, star), ns[0], ns[-1]]
        # Compute, link A, and link B bottleneck regimes. Balance against the
        # other link at its continuous optimum as well as against B_PE.
        if len(context.costs) == 2 and c.omega:
            other = context.costs[1 - axis]
            other_busy = other.tau + continuous[1 - axis] * other.omega
            targets.append(max(slo, (other_busy - c.tau) / c.omega))
        if context.options.objective == Objective.THROUGHPUT:
            targets = [slo, ns[0], ns[-1]]
        elif context.options.objective == Objective.MEMORY:
            # Largest S allowed by the time budget, before head/tail correction.
            budget = context.options.time_budget_s
            targets += [(budget - c.tau) / c.omega if c.omega else ns[-1]]
        picks = set()
        for target in targets:
            pos = bisect.bisect_left(ns, target)
            for j in (pos - 1, pos):
                if 0 <= j < len(ns):
                    picks.add(j)
        seeds.append(picks)
    return itertools.product(*seeds)


def _structure_lower(context: _Context) -> float:
    """Closed-form optimistic interval endpoint; no fine-grid enumeration.

    1D uses Sopt=max(Slo,Sbal,Sstar), clipped to the legal extent. For 2D,
    resource/head-tail relaxations are evaluated for every legal d pair.
    The relaxation deliberately drops shared-buffer and arrival-order waits;
    the three bottleneck regimes are explored by numerical refinement.
    """
    result = math.inf
    for dims in itertools.product(*context.domains):
        ds = tuple(d for d, _ in dims)
        ns = tuple(values for _, values in dims)
        lows, highs = tuple(v[0] for v in ns), tuple(v[-1] for v in ns)
        bound = context.box_bound(ds, lows, highs, (2,) * len(ns))
        if len(ns) == 1 and context.options.objective in (Objective.LATENCY, Objective.PARETO):
            c = context.costs[0]
            compute = context.compute_floor * context.beta
            lo = max(lows[0], 2 * c.lam * c.stream.volume / context.budget)
            hi = highs[0]
            if lo > hi:
                continue
            if c.omega:
                optimum = max(lo, (compute - c.tau) / c.omega,
                              math.sqrt(c.lam * compute / c.omega))
            else:
                optimum = hi
            optimum = min(hi, optimum)
            busy = c.tau + optimum * c.omega
            bound = max(compute, busy) + c.lam * min(compute, busy) / optimum
        result = min(result, bound)
    return result


def _pareto_insert(front: list[Evaluation], value: Evaluation,
                   throughput: bool = False) -> None:
    def xy(v: Evaluation) -> tuple[float, float]:
        return (v.throughput_s if throughput else v.latency_s, v.buffering_bytes)
    x, y = xy(value)
    if any(a <= x and b <= y for a, b in map(xy, front)):
        return
    front[:] = [v for v in front if not (x <= xy(v)[0] and y <= xy(v)[1])]
    front.append(value)


def _refine(context: _Context, stats: SearchStats, *,
            exhaustive: bool = False) -> tuple[Evaluation | None, float, list[Evaluation]]:
    """Discrete certification, with independently varying per-axis d/S/b.

    Feasible evaluations supply UBs; no LB is misrepresented as an incumbent.
    """
    best: Evaluation | None = None
    best_value = math.inf
    front: list[Evaluation] = []
    buffer_values = ((2,) if context.options.objective == Objective.MEMORY
                     else range(2, context.options.max_buffers + 1))
    for dim_values in itertools.product(*context.domains):
        ds = tuple(d for d, _ in dim_values)
        values = tuple(ns for _, ns in dim_values)
        for buffers in itertools.product(buffer_values, repeat=len(values)):
            seen: set[tuple[int, ...]] = set()

            def run(indices: tuple[int, ...]) -> None:
                nonlocal best, best_value
                if indices in seen:
                    return
                seen.add(indices)
                counts = tuple(ns[i] for ns, i in zip(values, indices))
                try:
                    ev = context.evaluate(ds, counts, buffers)
                except ValueError:
                    return
                stats.parameter_evaluations += 1
                if not ev.feasible:
                    return
                score = ev.objective
                if context.options.objective == Objective.PARETO:
                    _pareto_insert(front, ev)
                if score < best_value or (score == best_value and best is not None
                                          and ev.schedule.key < best.schedule.key):
                    best, best_value = ev, score

            if exhaustive or context.options.objective == Objective.PARETO:
                for indices in itertools.product(*(range(len(ns)) for ns in values)):
                    run(indices)
                continue
            for indices in _continuous_seeds(context, values, buffers):
                run(indices)
            initial = tuple((0, len(ns) - 1) for ns in values)
            queue: list[tuple[float, tuple[tuple[int, int], ...]]] = []

            def enqueue(box: tuple[tuple[int, int], ...]) -> None:
                lows = tuple(ns[lo] for ns, (lo, _) in zip(values, box))
                highs = tuple(ns[hi] for ns, (_, hi) in zip(values, box))
                bound = context.box_bound(ds, lows, highs, buffers)
                stats.parameter_boxes += 1
                if not math.isfinite(bound) or _strictly_worse(bound, best_value):
                    stats.parameter_boxes_pruned += 1
                else:
                    heapq.heappush(queue, (bound, box))
            enqueue(initial)
            while queue:
                bound, box = heapq.heappop(queue)
                if _strictly_worse(bound, best_value):
                    stats.parameter_boxes_pruned += 1
                    continue
                if all(lo == hi for lo, hi in box):
                    run(tuple(lo for lo, _ in box))
                    continue
                axis = max(range(len(box)), key=lambda j: box[j][1] - box[j][0])
                lo, hi = box[axis]
                mid = (lo + hi) // 2
                for interval in ((lo, mid), (mid + 1, hi)):
                    child = list(box)
                    child[axis] = interval
                    enqueue(tuple(child))
    return best, best_value, front


def optimize(w: Workload, mesh: Mesh, *, profile: Profile | None = None,
             options: SearchOptions | None = None,
             fixed_partitions: Sequence[Partition] | None = None,
             fixed_orientations: Sequence[str] | None = None,
             prune: bool = True, exhaustive_parameters: bool = False) -> SearchResult:
    """Two-level certified pruning; the same model also has a full-search oracle.

    Level 1 uses each concrete Sigma's physical LB and a feasible witness for
    Sigma_A. In the absence of certified offline delta its observed feasible
    gap supplies an attainability margin, with no speculative elimination.
    Level 2 minimizes optimistic timing and uses the best *feasible* schedule
    as the interval UB. Calibrated delta_phi widens that threshold by regime.
    Pareto search uses dominance in (time,memory), never scalar pruning.
    """
    started = time.perf_counter()
    profile, options = profile or Profile(), options or SearchOptions()
    stats, trace = SearchStats(), []
    ps = tuple(dict.fromkeys(fixed_partitions if fixed_partitions is not None else partitions(w)))
    stats.partitions_total = len(ps)
    contexts: dict[Partition, list[_Context]] = {}
    for p in ps:
        contexts[p] = []
        for s in structures(mesh, p):
            if fixed_orientations is not None and s.orientation not in fixed_orientations:
                continue
            stats.structures_total += 1
            try:
                contexts[p].append(_Context(w, mesh, s, profile, options))
            except ValueError as error:
                stats.structures_infeasible += 1
                trace.append({"level": "feasibility", "structure": s.key, "reason": str(error)})
        if not contexts[p]:
            stats.partitions_infeasible += 1
    bounds = {p: partition_bound(w, mesh, p, profile) for p in ps if contexts[p]}
    if not bounds:
        raise ValueError("no feasible partitions: divisibility, PE tile or SRAM constraints")
    order = sorted(bounds, key=lambda p: (bounds[p], p.key))
    best: Evaluation | None = None
    frontier: list[Evaluation] = []
    candidate_map: dict[str, Evaluation] = {}
    partition_inc = math.inf

    def accept(value: Evaluation | None, front: Sequence[Evaluation] = ()) -> None:
        nonlocal best
        if value is not None and value.feasible:
            candidate_map[value.schedule.key] = value
        if value is not None and (best is None or value.objective < best.objective or
                                 (value.objective == best.objective and
                                  value.schedule.key < best.schedule.key)):
            best = value
        for v in front:
            _pareto_insert(frontier, v)
        if options.objective == Objective.PARETO and value is not None:
            _pareto_insert(frontier, value)

    # A feasible seed under the minimum-LB Sigma turns the attainability
    # margin into a certificate for this query. No complete fine search is
    # performed before either pruning level.
    first = order[0]
    for context in contexts[first]:
        for dims in itertools.product(*context.domains):
            ds = tuple(d for d, _ in dims)
            values = tuple(ns for _, ns in dims)
            for indices in _continuous_seeds(context, values, (2,) * len(values)):
                try:
                    ev = context.evaluate(ds, tuple(ns[i] for ns, i in zip(values, indices)),
                                          (2,) * len(values))
                except ValueError:
                    continue
                stats.seed_evaluations += 1
                if ev.feasible:
                    accept(ev)
    if best is not None:
        partition_inc = best.objective
    time_objective = options.objective in (Objective.LATENCY, Objective.THROUGHPUT)
    base_lb = bounds[first]
    for p in order:
        threshold = max(partition_inc, (1 + profile.partition_margin) * base_lb)
        eliminate = prune and time_objective and _strictly_worse(bounds[p], threshold)
        trace.append({"level": "partition", "partition": p.key, "lb": bounds[p],
                      "incumbent": partition_inc, "threshold": threshold, "pruned": eliminate,
                      "certified_delta": max(0.0, partition_inc / base_lb - 1)
                      if math.isfinite(partition_inc) else None})
        if eliminate:
            stats.partitions_pruned += 1
            continue
        intervals = []
        for context in contexts[p]:
            if not prune or options.objective == Objective.PARETO:
                lb = 0.0
            else:
                # Min over numerical parameters with optimistic b=2 memory
                # and Delta_order=0. This is not a full simulation evaluation.
                lb = _structure_lower(context)
                stats.interval_evaluations += 1
            intervals.append((lb, context.s.key, context))
        # Establish feasible interval UBs using closed-form seed candidates;
        # a cheap feasible UB can prune a structure before exact refinement.
        witnesses: dict[Structure, Evaluation] = {}
        for _, _, context in intervals:
            for dims in itertools.product(*context.domains):
                ds = tuple(d for d, _ in dims)
                values = tuple(ns for _, ns in dims)
                for indices in _continuous_seeds(context, values, (2,) * len(values)):
                    try:
                        ev = context.evaluate(ds, tuple(ns[j] for ns, j in zip(values, indices)),
                                              (2,) * len(values))
                    except ValueError:
                        continue
                    stats.seed_evaluations += 1
                    if ev.feasible and (context.s not in witnesses or
                                        ev.objective < witnesses[context.s].objective):
                        witnesses[context.s] = ev
        inc = min((v.objective for v in witnesses.values()), default=math.inf)
        for witness in witnesses.values():
            candidate_map[witness.schedule.key] = witness
        for lb, _, context in sorted(intervals, key=lambda item: (item[0], item[1])):
            regime = "compute" if context.compute_floor >= max(c.tau for c in context.costs) else "communication"
            margin = profile.overlap_margins.get(
                f"{p.dimensionality}d:{regime}", 0.0)
            threshold = (1 + margin) * inc
            eliminate = prune and options.objective != Objective.PARETO and _strictly_worse(lb, threshold)
            trace.append({"level": "overlap", "structure": context.s.key, "j_lb": lb,
                          "j_ub": witnesses[context.s].objective if context.s in witnesses else None,
                          "j_inc": inc, "threshold": threshold, "regime": regime, "pruned": eliminate})
            if eliminate:
                stats.structures_pruned += 1
                continue
            stats.refined_structures += 1
            value = _refine(context, stats, exhaustive=exhaustive_parameters)
            accept(value[0], value[2])
            if value[0] is not None:
                inc = min(inc, value[0].objective)
        if best is not None:
            partition_inc = min(partition_inc, best.objective)
    if best is None:
        raise ValueError("no numerical schedule satisfies SRAM, alignment and objective budget")
    stats.wall_time_s = time.perf_counter() - started
    return SearchResult(
        best, sorted(frontier, key=lambda ev: (ev.latency_s, ev.buffering_bytes)),
        stats, trace,
        candidates=sorted(candidate_map.values(), key=lambda ev: (ev.latency_s, ev.schedule.key)),
    )


def exhaustive_search(w: Workload, mesh: Mesh, **kwargs: Any) -> SearchResult:
    """Independent enumeration mode: disables BOTH pruning levels and boxes."""
    return optimize(w, mesh, prune=False, exhaustive_parameters=True, **kwargs)


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): to_dict(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_dict(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _bridge() -> None:
    """Structured stdin -> scalar key/value stdout for the C/MLIR adapter."""
    request = json.load(sys.stdin)
    mesh = Mesh(**request["mesh"])
    w = Workload(**request["workload"])
    ps = None
    if request.get("partitions") is not None:
        ps = tuple(Partition(tuple(p["sigma_comp"]),
                             None if p["sigma_comm"] is None else tuple(p["sigma_comm"]))
                   for p in request["partitions"])
    result = optimize(w, mesh, fixed_partitions=ps,
                      options=SearchOptions(**request.get("options", {})))
    ev, st = result.best, result.best.schedule.structure
    fields = {"protocol": 1, "time_s": ev.latency_s, "objective": ev.objective,
              "compute_s": ev.compute_busy_s, "comm_s": max(ev.link_busy_s),
              "buffering_bytes": ev.buffering_bytes, "resident_bytes": ev.resident_bytes,
              "scratch_bytes": ev.pe_scratch_bytes, "phi": 1 if st.phi == "ring" else 2,
              "orientation": st.orientation, "sigma_comp": "+".join(st.partition.sigma_comp),
              "sigma_comm": "bottom" if st.partition.sigma_comm is None else "+".join(st.partition.sigma_comm),
              "comm_bytes": ev.communication_bytes_per_die, "head_tail_s": ev.head_tail_s,
              "order_delay_s": ev.order_delay_s,
              "partitions_pruned": result.stats.partitions_pruned,
              "structures_pruned": result.stats.structures_pruned}
    for i, (g, mu) in enumerate(zip(ev.schedule.granularity, st.mechanisms)):
        fields.update({f"mu_{i}": mu.value, f"d_{i}": g.d, f"s_{i}": g.slices,
                       f"b_{i}": g.buffers, f"block_{i}": g.block_bytes})
    for key, value in fields.items():
        print(key, value)


def main() -> None:
    if "--bridge" in sys.argv:
        try:
            _bridge()
        except (ValueError, TypeError, KeyError) as error:
            print(f"paper_scheduler bridge: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--bandwidth", type=float, default=1e12)
    parser.add_argument("--sram-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--max-slices", type=int, default=256)
    parser.add_argument("--max-buffers", type=int, default=4)
    parser.add_argument("--objective", choices=[o.value for o in Objective], default="latency")
    parser.add_argument("--time-budget", type=float)
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--ep-role", choices=("dispatch", "combine"), default="dispatch")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-exhaustive", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    w = Workload(args.m, args.n, args.k, experts=args.experts, ep_role=args.ep_role)
    mesh = Mesh(args.rows, args.cols, link_bw=args.bandwidth, sram_bytes=args.sram_bytes)
    options = SearchOptions(Objective(args.objective), args.max_slices, args.max_buffers,
                            time_budget_s=args.time_budget)
    profile = Profile(**json.loads(args.profile.read_text())) if args.profile else Profile()
    result = optimize(w, mesh, profile=profile, options=options)
    output = {"workload": to_dict(w), "mesh": to_dict(mesh), "options": to_dict(options),
              "profile": to_dict(profile), "result": to_dict(result)}
    if args.verify_exhaustive:
        reference = exhaustive_search(w, mesh, profile=profile, options=options)
        agreement = math.isclose(result.best.objective, reference.best.objective, rel_tol=1e-10,
                                 abs_tol=1e-18)
        output["verification"] = {"agrees_with_exhaustive": agreement,
                                  "reference_objective": reference.best.objective,
                                  "reference_stats": to_dict(reference.stats)}
        if not agreement:
            raise AssertionError("pruned search differs from exhaustive optimum")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        best = result.best
        print("WiGHT §4: 分区剪枝 → 重叠方式区间剪枝 → 参数细化")
        print("模型：解析代价；保证针对配置的离散搜索域")
        print("最优结构：", best.schedule.structure.key)
        print("参数：", ", ".join(f"d={g.d} S={g.slices} B={g.block_bytes:g} b={g.buffers}"
                                 for g in best.schedule.granularity))
        print(f"latency={best.latency_s * 1e6:.6f} us throughput={best.throughput_s * 1e6:.6f} us")
        print("搜索计数：", json.dumps(to_dict(result.stats), ensure_ascii=False))
        if args.verify_exhaustive:
            print("穷举对照：", output["verification"]["agrees_with_exhaustive"])


if __name__ == "__main__":
    main()
