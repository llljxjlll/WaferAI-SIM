"""MeshSlice chapter 4 prototype, version 3.

V3 expands the search space and adds dependency-aware open-chain shifting:

* TP1D includes Phi=1, mu=pi endpoint reordering.
* TP2D searches all nine (mu_x, mu_y) pairs from {rho, pi, epsilon}^2.
* rho always moves a subweight across an open sequence of neighbor links. It
  never sends data from the last participant back to the first.
* TP2D compute events are released per die when that die's local input
  dependencies are ready. A full-mesh barrier is not required by the model.

Run this version directly; the network model is fixed to the v2 latency model:
    python .\\python\\mesh_overlap_v3.py --demo
    python .\\python\\mesh_overlap_v3.py --sweep
    python .\\python\\mesh_overlap_v3.py --json

This standalone file bundles its own common data structures, route estimator,
and Chinese report formatter below; V3 candidate search and scheduling are local.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from itertools import product
from typing import Any, Optional, Sequence

# Bundled common engine snapshot: this V3 file has no project-module dependency.
import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional, Sequence

Coord = tuple[int, int]
DirectedLink = tuple[Coord, Coord]


def ceil_div(a: int, b: int) -> int:
    """Integer ceiling division, used for tail tiles and uneven shard shapes."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    return (a + b - 1) // b


class Sigma(str, Enum):
    """The source of communication semantics in the logical workload."""

    TP1D = "tp1d"
    TP2D = "tp2d"
    EP = "ep"


class Mu(str, Enum):
    """The three scheduling mechanisms from the updated design note."""

    RHO = "rho"       # rotate data through a ring / bidirectional brigade
    PI = "pi"          # reorder endpoint tasks; needs a route-aware plan on Mesh
    EPSILON = "epsilon"  # split a collective into partial collectives


class Dataflow(str, Enum):
    OS = "os"  # output stationary
    IS = "is"  # input / left stationary
    WS = "ws"  # weight / right stationary


class CollectiveKind(str, Enum):
    """Communication semantics attached to a workload boundary."""

    AUTO = "auto"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_REDUCE = "all_reduce"
    ALL_TO_ALL = "all_to_all"


@dataclass(frozen=True)
class Mesh:
    """Rectangular 2D die mesh and the hardware values used by the estimator.

    ``link_bw_x`` and ``link_bw_y`` are the bandwidths of the two physical
    directions. ``link_bw`` remains a convenient common default.  The model
    treats each directed link independently (full duplex) and uses deterministic
    XY routes, making contention calculations reproducible.
    """

    rows: int
    cols: int
    link_bw: float = 1.0e12
    link_bw_x: Optional[float] = None
    link_bw_y: Optional[float] = None
    startup_s: float = 80e-9
    peak_flops: float = 131.072e12
    sram_bytes: int = 2 * 1024 * 1024
    inflight_limit: int = 8
    # The default keeps existing callers on the original bandwidth-only model.
    # ``mesh_overlap_v2.py`` selects v2 and these configurable latency terms.
    network_model: str = "v2"
    # Experiment baseline: 2 ns per short-reach D2D hop. The generated YAML
    # distinguishes these assumptions from measured hardware characteristics.
    per_hop_latency_s: float = 2e-9
    arbitration_latency_s: float = 1e-9
    link_buffer_bytes: int = 64 * 1024
    backpressure_latency_s: float = 4e-9
    # Optional local-memory roofline. None preserves the original V3 model.
    memory_bw_bytes_per_s_per_die: Optional[float] = None

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("mesh rows and cols must be positive")
        if self.link_bw <= 0 or self.startup_s < 0 or self.peak_flops <= 0:
            raise ValueError("bandwidth/compute must be positive and startup nonnegative")
        if self.sram_bytes <= 0 or self.inflight_limit <= 0:
            raise ValueError("SRAM and inflight limit must be positive")
        if self.network_model not in ("v1", "v2"):
            raise ValueError("network_model must be v1 or v2")
        if min(self.per_hop_latency_s, self.arbitration_latency_s,
               self.backpressure_latency_s) < 0:
            raise ValueError("network latency parameters cannot be negative")
        if self.link_buffer_bytes <= 0:
            raise ValueError("link_buffer_bytes must be positive")
        if (self.memory_bw_bytes_per_s_per_die is not None
                and self.memory_bw_bytes_per_s_per_die <= 0):
            raise ValueError("local memory bandwidth must be positive when enabled")

    @property
    def size(self) -> int:
        return self.rows * self.cols

    @property
    def bw_x(self) -> float:
        return self.link_bw_x or self.link_bw

    @property
    def bw_y(self) -> float:
        return self.link_bw_y or self.link_bw

    def coords(self) -> list[Coord]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def route(self, src: Coord, dst: Coord) -> list[Coord]:
        """Return a deterministic XY path, including both endpoints."""
        if src == dst:
            return [src]
        r, c = src
        dr, dc = dst
        path = [(r, c)]
        step_c = 1 if dc >= c else -1
        while c != dc:
            c += step_c
            path.append((r, c))
        step_r = 1 if dr >= r else -1
        while r != dr:
            r += step_r
            path.append((r, c))
        return path


@dataclass(frozen=True)
class Workload:
    """A single GEMM plus its distributed communication context.

    For TP1D, ``split_dim`` may be m, n, or k. For TP2D, ``dataflow`` selects
    OS/IS/WS. For EP, ``ep_role`` selects the dispatch or combine boundary and
    ``payload_bytes`` is the mean per-rank dynamic traffic estimate.
    """

    name: str
    sigma: Sigma
    m: int
    n: int
    k: int
    element_bytes: int = 2
    split_dim: Optional[str] = None
    dataflow: Optional[Dataflow] = None
    ep_role: str = "dispatch"
    payload_bytes: float = 0.0
    payload_p95_bytes: float = 0.0
    # ``auto`` infers AG/RS from the TP split; set ALL_TO_ALL for personalized
    # traffic that is not represented by the EP workload family.
    collective_kind: CollectiveKind = CollectiveKind.AUTO
    # Total bytes moved between local memory and the GEMM engine. When absent,
    # the roofline experiment estimates A-read + B-read + C-write traffic.
    memory_bytes: Optional[float] = None

    def __post_init__(self) -> None:
        if min(self.m, self.n, self.k, self.element_bytes) <= 0:
            raise ValueError("GEMM dimensions and element size must be positive")
        if self.split_dim not in (None, "m", "n", "k"):
            raise ValueError("split_dim must be m, n, or k")
        if self.ep_role not in ("dispatch", "combine"):
            raise ValueError("ep_role must be dispatch or combine")
        if self.payload_bytes < 0 or self.payload_p95_bytes < 0:
            raise ValueError("MoE payload sizes cannot be negative")
        if self.memory_bytes is not None and self.memory_bytes <= 0:
            raise ValueError("memory_bytes must be positive when specified")
        try:
            object.__setattr__(self, "collective_kind", CollectiveKind(self.collective_kind))
        except ValueError as exc:
            raise ValueError("collective_kind must be auto/all_gather/reduce_scatter/all_reduce/all_to_all") from exc
        if self.sigma == Sigma.TP2D and self.dataflow is None:
            raise ValueError("2D TP requires OS, IS, or WS dataflow")

    @property
    def flops(self) -> float:
        return 2.0 * self.m * self.n * self.k

    def dim_size(self, dim: str) -> int:
        return {"m": self.m, "n": self.n, "k": self.k}[dim]


@dataclass(frozen=True)
class Candidate:
    """A concrete point in the sigma/Phi/mu/granularity search space."""

    phi: int
    mu_x: Mu
    mu_y: Optional[Mu]
    split_dim: str
    tile: int
    slices: int
    axis_order: str = "xy"
    route_safe: bool = True

    @property
    def mechanisms(self) -> tuple[str, ...]:
        return (self.mu_x.value,) if self.mu_y is None else (
            self.mu_x.value,
            self.mu_y.value,
        )


@dataclass
class PlanEvaluation:
    """A schedule candidate plus inspectable cost and topology metrics."""

    sigma: str
    dataflow: Optional[str]
    phi: int
    mechanisms: tuple[str, ...]
    collective_algorithm: str
    split_dim: str
    tile: int
    slices: int
    axis_order: str
    route_policy: str
    total_time_s: float
    prologue_s: float
    steady_s: float
    epilogue_s: float
    compute_time_s: float
    communication_time_s: float
    startup_time_s: float
    network_bandwidth_time_s: float
    per_hop_latency_time_s: float
    arbitration_time_s: float
    backpressure_time_s: float
    compute_flops_per_die: float
    communication_bytes_per_die: float
    initial_memory_bytes_per_die: int
    working_set_bytes_per_die: int
    average_hops: float
    max_path_hops: int
    critical_hop_count: int
    contended_link_count: int
    backpressured_link_count: int
    sync_count: int
    canonical_eq_bandwidth: float
    phase_eq_bandwidth: float
    objective_s: float
    feasible: bool
    # Roofline diagnostics. The first value is the peak-compute-only lower
    # bound; memory time and arithmetic intensity are zero when unmodeled.
    compute_only_time_s: float = 0.0
    memory_time_s: float = 0.0
    arithmetic_intensity_flops_per_byte: float = 0.0
    bound_type: str = "unmodeled"
    notes: list[str] = field(default_factory=list)
    schedule: list[dict[str, Any]] = field(default_factory=list)

    def short(self) -> dict[str, Any]:
        """Compact, JSON-friendly row for CLI output."""
        return {
            "sigma": self.sigma,
            "dataflow": self.dataflow,
            "Phi": self.phi,
            "mu": "/".join(self.mechanisms),
            "collective_algorithm": self.collective_algorithm,
            "split": self.split_dim,
            "tile": self.tile,
            "S": self.slices,
            "axis": self.axis_order,
            "time_us": round(self.total_time_s * 1e6, 4),
            "bound_type": self.bound_type,
            "compute_only_us": round(self.compute_only_time_s * 1e6, 4),
            "memory_us": round(self.memory_time_s * 1e6, 4),
            "arithmetic_intensity": round(self.arithmetic_intensity_flops_per_byte, 3),
            "comm_us": round(self.communication_time_s * 1e6, 4),
            "startup_us": round(self.startup_time_s * 1e6, 4),
            "bandwidth_us": round(self.network_bandwidth_time_s * 1e6, 4),
            "per_hop_us": round(self.per_hop_latency_time_s * 1e6, 4),
            "arbitration_us": round(self.arbitration_time_s * 1e6, 4),
            "backpressure_us": round(self.backpressure_time_s * 1e6, 4),
            "avg_hops": round(self.average_hops, 3),
            "max_path_hops": self.max_path_hops,
            "critical_hop_count": self.critical_hop_count,
            "contended_links": self.contended_link_count,
            "backpressured_links": self.backpressured_link_count,
            "syncs": self.sync_count,
            "Beq_GB_s": round(self.phase_eq_bandwidth / 1e9, 3),
            "feasible": self.feasible,
        }


@dataclass(frozen=True)
class Message:
    src: Coord
    dst: Coord
    nbytes: float
    # Messages sharing a round execute concurrently. Different round IDs are
    # serialized protocol steps (e.g. sparse TidalMesh or two-stage A2A).
    protocol_round: Optional[int] = None
    phase: Optional[str] = None
    # Optional teaching label (e.g. W0 subweight or C2 output shard). It does
    # not affect routing or cost; V3 uses it to make relay waves readable.
    payload_id: Optional[str] = None


@dataclass(frozen=True)
class NetworkTiming:
    """One communication phase split into explainable delay components."""

    total_s: float
    bandwidth_s: float
    per_hop_s: float
    arbitration_s: float
    backpressure_s: float
    total_bytes: float
    average_hops: float
    max_path_hops: int
    critical_hops: int
    active_links: int
    contended_links: int
    backpressured_links: int

    def scaled(self, factor: int) -> "NetworkTiming":
        """Scale repeated communication rounds while retaining topology counts."""
        return NetworkTiming(
            total_s=self.total_s * factor,
            bandwidth_s=self.bandwidth_s * factor,
            per_hop_s=self.per_hop_s * factor,
            arbitration_s=self.arbitration_s * factor,
            backpressure_s=self.backpressure_s * factor,
            total_bytes=self.total_bytes * factor,
            average_hops=self.average_hops,
            max_path_hops=self.max_path_hops,
            critical_hops=self.critical_hops * factor,
            active_links=self.active_links,
            contended_links=self.contended_links,
            backpressured_links=self.backpressured_links,
        )


def hamiltonian_ring(rows: int, cols: int) -> Optional[list[Coord]]:
    """Construct the chapter's serpentine Hamiltonian cycle when one exists.

    A rectangular grid has a cycle if both dimensions are at least two and its
    area is even. The formula walks across every row except column zero, then
    closes the remaining column. If rows are odd and cols even, transpose the
    construction so the even dimension is used for the serpentine direction.
    """
    if rows < 2 or cols < 2 or (rows * cols) % 2:
        return None
    transpose = rows % 2 == 1
    x, y = (cols, rows) if transpose else (rows, cols)
    cycle: list[Coord] = []
    for t in range(x * (y - 1)):
        q, s = divmod(t, y - 1)
        yy = 1 + s if q % 2 == 0 else y - 1 - s
        cycle.append((q, yy))
    for t in range(x * (y - 1), x * y):
        cycle.append((x - 1 - (t - x * (y - 1)), 0))
    if transpose:
        cycle = [(c, r) for r, c in cycle]
    if len(set(cycle)) != rows * cols:
        raise AssertionError("Hamiltonian construction did not visit each die once")
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            raise AssertionError("Hamiltonian cycle contains a non-neighbor hop")
    return cycle


def hamiltonian_path(rows: int, cols: int) -> list[Coord]:
    """Return a serpentine open path that visits every die exactly once."""
    if rows < 1 or cols < 1:
        return []
    return [
        (row, col)
        for row in range(rows)
        for col in (range(cols) if row % 2 == 0 else range(cols - 1, -1, -1))
    ]


def _physical_shape(mesh: Mesh, axis_order: str) -> tuple[int, int, float, float]:
    """Return logical x/y sizes and their physical directional bandwidths."""
    if axis_order == "xy":
        return mesh.rows, mesh.cols, mesh.bw_x, mesh.bw_y
    if axis_order == "yx":
        return mesh.cols, mesh.rows, mesh.bw_y, mesh.bw_x
    raise ValueError("axis_order must be xy or yx")


def _logical_to_physical(mesh: Mesh, x: int, y: int, order: str) -> Coord:
    return (x, y) if order == "xy" else (y, x)


def _link_bw(mesh: Mesh, a: Coord, b: Coord) -> float:
    return mesh.bw_y if a[0] == b[0] else mesh.bw_x


def _axis_groups(mesh: Mesh, axis: str, order: str) -> list[list[Coord]]:
    """Return the independent physical lines that form one mesh axis."""
    x_size = mesh.rows if order == "xy" else mesh.cols
    y_size = mesh.cols if order == "xy" else mesh.rows
    if axis == "x":
        return [[_logical_to_physical(mesh, x, y, order) for x in range(x_size)]
                for y in range(y_size)]
    if axis == "y":
        return [[_logical_to_physical(mesh, x, y, order) for y in range(y_size)]
                for x in range(x_size)]
    raise ValueError("axis must be x or y")


def _flows_for_axis(
    mesh: Mesh,
    axis: str,
    order: str,
    local_shard_bytes: float,
    slices: int,
    *,
    protocol_round: Optional[int] = None,
    phase: Optional[str] = None,
) -> list[Message]:
    """Expand an axis all-gather/reduce-scatter into directed endpoint flows.

    This is a byte-accurate all-pairs template, not a packet simulator. In
    reduce-scatter each directed pair carries the corresponding partial result
    shard; the combine arithmetic itself is accounted as collective overhead.
    """
    messages: list[Message] = []
    groups = _axis_groups(mesh, axis, order)
    for members in groups:
        for src in members:
            for dst in members:
                if src != dst:
                    messages.append(Message(src, dst, local_shard_bytes / slices,
                                            protocol_round, phase))
    return messages


def _bidirectional_axis_collective(
    mesh: Mesh,
    axis: str,
    order: str,
    local_bytes: float,
    operation: CollectiveKind,
    first_protocol_round: int,
) -> tuple[list[Message], int]:
    """Expand a 1D bidirectional collective into hop-by-hop line traffic.

    AllGather broadcasts each rank's local shard outward in both directions.
    ReduceScatter sends each source's partial output shards toward their owner;
    the two sides of a line therefore converge on owners in both directions.
    Every message traverses one physical link and receives a round number based
    on its hop from the source. This is a readable topology-level approximation
    of the diagram, not a packet-accurate implementation of a vendor library.
    """
    groups = _axis_groups(mesh, axis, order)
    axis_size = len(groups[0]) if groups else 1
    if axis_size <= 1:
        return [], 0
    if operation not in (CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER):
        raise ValueError("1D Bidirectional phase must be AllGather or ReduceScatter")

    messages: list[Message] = []
    for group in groups:
        if operation == CollectiveKind.ALL_GATHER:
            # A rank's shard fans out toward both endpoints. Each forwarded
            # hop is a separate timed exchange round; no direct long-distance
            # message is allowed to skip the intervening mesh links.
            for source_index in range(axis_size):
                for direction in (-1, 1):
                    current_index = source_index
                    distance = 0
                    while 0 <= current_index + direction < axis_size:
                        next_index = current_index + direction
                        messages.append(Message(
                            group[current_index], group[next_index], local_bytes,
                            first_protocol_round + distance,
                            f"bidirectional_{axis}_all_gather",
                        ))
                        current_index = next_index
                        distance += 1
        else:
            # ReduceScatter's output is divided among line owners. Each
            # source contributes one equal shard to every other owner; partial
            # values travel along adjacent links toward that owner.
            bytes_per_owner = local_bytes / axis_size
            for source_index in range(axis_size):
                for owner_index in range(axis_size):
                    if source_index == owner_index:
                        continue
                    direction = 1 if owner_index > source_index else -1
                    distance = abs(owner_index - source_index)
                    for hop in range(distance):
                        current_index = source_index + direction * hop
                        next_index = current_index + direction
                        messages.append(Message(
                            group[current_index], group[next_index], bytes_per_owner,
                            first_protocol_round + hop,
                            f"bidirectional_{axis}_reduce_scatter",
                        ))
    return messages, axis_size - 1


def _tidalmesh_sparse_phase(
    mesh: Mesh,
    axis: str,
    order: str,
    phase_tensor_bytes: float,
    operation: CollectiveKind,
    first_protocol_round: int,
) -> tuple[list[Message], int]:
    """Generate one sparse TidalMesh RS or reverse-order AG over 1D lines.

    This follows the paper's sparse schedule: edge nodes communicate first,
    then the active region expands one node per timestep. Each transfer carries
    one of N equal slices. AllGather reverses both the timestep order and each
    edge direction of the ReduceScatter schedule.
    """
    groups = _axis_groups(mesh, axis, order)
    axis_size = len(groups[0]) if groups else 1
    if axis_size <= 1:
        return [], 0
    if operation not in (CollectiveKind.ALL_GATHER, CollectiveKind.REDUCE_SCATTER):
        raise ValueError("TidalMesh phase must be all_gather or reduce_scatter")

    # First construct Algorithm 2's sparse ReduceScatter waves for each line.
    reduce_scatter_steps: list[list[tuple[Coord, Coord]]] = [
        [] for _ in range(axis_size - 1)
    ]
    for step in range(axis_size - 1):
        for group in groups:
            for rank in range(axis_size):
                # Send toward the lower-index end, as in the paper's "down" arm.
                if rank <= step and rank < axis_size - 1:
                    reduce_scatter_steps[step].append((group[rank], group[rank + 1]))
                # Send toward the higher-index end, as in the paper's "up" arm.
                if rank >= axis_size - 1 - step and rank > 0:
                    reduce_scatter_steps[step].append((group[rank], group[rank - 1]))

    if operation == CollectiveKind.ALL_GATHER:
        step_edges = [
            [(dst, src) for src, dst in edges]
            for edges in reversed(reduce_scatter_steps)
        ]
        phase_name = "tidalmesh_all_gather"
    else:
        step_edges = reduce_scatter_steps
        phase_name = "tidalmesh_reduce_scatter"

    bytes_per_transfer = phase_tensor_bytes / axis_size
    messages = [
        Message(src, dst, bytes_per_transfer,
                first_protocol_round + step, phase_name)
        for step, edges in enumerate(step_edges)
        for src, dst in edges
    ]
    return messages, axis_size - 1


def _two_stage_a2a_messages(
    mesh: Mesh,
    payload_per_rank: float,
    slices: int,
) -> tuple[list[Message], int]:
    """Model personalized traffic as row A2A followed by column A2A."""
    messages: list[Message] = []
    per_peer = payload_per_rank / max(1, mesh.rows + mesh.cols - 2) / slices
    syncs = 0

    # These are physical rows first (D0<->D1 and D2<->D3 in the 2x2 figure).
    row_groups = [[(row, col) for col in range(mesh.cols)]
                  for row in range(mesh.rows)]
    if mesh.cols > 1:
        for group in row_groups:
            for src in group:
                for dst in group:
                    if src != dst:
                        messages.append(Message(src, dst, per_peer, 0, "row_a2a"))
        syncs += 1

    # Then physical columns (D0<->D2 and D1<->D3 in the 2x2 figure).
    col_groups = [[(row, col) for row in range(mesh.rows)]
                  for col in range(mesh.cols)]
    if mesh.rows > 1:
        for group in col_groups:
            for src in group:
                for dst in group:
                    if src != dst:
                        messages.append(Message(src, dst, per_peer, 1, "column_a2a"))
        syncs += 1
    return messages, syncs


def _ring_messages(mesh: Mesh, nbytes_per_die: float, slices: int) -> list[Message]:
    """One ring-exchange round template for all-gather/reduce-scatter."""
    cycle = hamiltonian_ring(mesh.rows, mesh.cols)
    if cycle is None:
        return []
    messages: list[Message] = []
    # A bidirectional ring uses both directions. Each message carries a shard;
    # P-1 such rounds circulate all shards to all participants.
    for src, dst in zip(cycle, cycle[1:] + cycle[:1]):
        # Split the shard over the two directions; this models a bidirectional
        # rotate without counting the same payload twice.
        half = nbytes_per_die / (2 * slices)
        messages.append(Message(src, dst, half))
        messages.append(Message(dst, src, half))
    return messages


def _ring_collective_messages(mesh: Mesh, nbytes_per_rank: float) -> list[Message]:
    """One round of the conventional one-direction Ring AllGather/ReduceScatter.

    Every rank sends its current shard to the next rank in the Hamiltonian
    cycle. The caller accounts for the complete P-1 rounds and the matching
    synchronization startup cost. This is intentionally separate from
    ``_ring_messages``, which models the bidirectional rotate used by rho.
    """
    cycle = hamiltonian_ring(mesh.rows, mesh.cols)
    if cycle is None:
        return []
    return [
        Message(src, dst, nbytes_per_rank)
        for src, dst in zip(cycle, cycle[1:] + cycle[:1])
    ]


def _ring_route(cycle: Sequence[Coord], src: Coord, dst: Coord) -> list[Coord]:
    """Shortest path along the chosen Hamiltonian ring for endpoint traffic."""
    index = {coord: i for i, coord in enumerate(cycle)}
    a, b = index[src], index[dst]
    forward = (b - a) % len(cycle)
    if forward <= len(cycle) - forward:
        return [cycle[(a + i) % len(cycle)] for i in range(forward + 1)]
    backward = len(cycle) - forward
    return [cycle[(a - i) % len(cycle)] for i in range(backward + 1)]


def _network_time(
    mesh: Mesh, messages: Sequence[Message], ring_order: Optional[Sequence[Coord]] = None
) -> tuple[float, float, float, int]:
    """Return (network seconds, total bytes, weighted hops, active links).

    Concurrent flows share a directed link. Within each protocol round, the
    largest accumulated link load divided by link bandwidth sets the duration;
    serialized rounds are added. This exposes routing hot spots without
    pretending to model router arbitration.
    """
    # Each protocol round is serialized; messages within one round share links
    # concurrently. Untagged legacy messages all belong to round zero.
    link_load_by_round: dict[int, dict[DirectedLink, float]] = {}
    link_load: dict[DirectedLink, float] = {}
    total_bytes = 0.0
    total_hops = 0.0
    for msg in messages:
        if msg.nbytes <= 0 or msg.src == msg.dst:
            continue
        path = (_ring_route(ring_order, msg.src, msg.dst)
                if ring_order is not None else mesh.route(msg.src, msg.dst))
        total_bytes += msg.nbytes
        hops = len(path) - 1
        total_hops += msg.nbytes * hops
        round_id = msg.protocol_round if msg.protocol_round is not None else 0
        for a, b in zip(path, path[1:]):
            link = (a, b)
            link_load[link] = link_load.get(link, 0.0) + msg.nbytes
            loads = link_load_by_round.setdefault(round_id, {})
            loads[link] = loads.get(link, 0.0) + msg.nbytes
    seconds = sum(
        max((load / _link_bw(mesh, *link) for link, load in loads.items()), default=0.0)
        for loads in link_load_by_round.values()
    )
    avg_hops = total_hops / total_bytes if total_bytes else 0.0
    return seconds, total_bytes, avg_hops, len(link_load)


def _network_time_v2(
    mesh: Mesh, messages: Sequence[Message], ring_order: Optional[Sequence[Coord]] = None
) -> NetworkTiming:
    """Estimate a communication phase with bandwidth and router latency terms.

    The estimate is deliberately transparent rather than cycle accurate:
    * the largest directed-link byte load determines the bandwidth bottleneck;
    * every hop adds a fixed router traversal latency;
    * a link with multiple flows adds arbitration latency for each extra flow;
    * traffic beyond the configured output-buffer capacity adds one credit-return
      latency per additional buffer-sized window along the critical route.

    Latency terms are added to the phase bandwidth time as a conservative
    critical-path estimate. The model uses deterministic XY routes (or the
    supplied Hamiltonian ring) and does not simulate individual packets.
    """
    link_load: dict[DirectedLink, float] = {}
    round_load: dict[int, dict[DirectedLink, float]] = {}
    round_flows: dict[int, dict[DirectedLink, int]] = {}
    routed_by_round: dict[int, list[tuple[Message, list[Coord]]]] = {}
    total_bytes = 0.0
    weighted_hops = 0.0
    max_hops = 0

    for message in messages:
        if message.nbytes <= 0 or message.src == message.dst:
            continue
        path = (_ring_route(ring_order, message.src, message.dst)
                if ring_order is not None else mesh.route(message.src, message.dst))
        hops = len(path) - 1
        round_id = message.protocol_round if message.protocol_round is not None else 0
        routed_by_round.setdefault(round_id, []).append((message, path))
        total_bytes += message.nbytes
        weighted_hops += message.nbytes * hops
        max_hops = max(max_hops, hops)
        for link in zip(path, path[1:]):
            link_load[link] = link_load.get(link, 0.0) + message.nbytes
            round_load.setdefault(round_id, {})[link] = (
                round_load.setdefault(round_id, {}).get(link, 0.0) + message.nbytes
            )
            round_flows.setdefault(round_id, {})[link] = (
                round_flows.setdefault(round_id, {}).get(link, 0) + 1
            )

    # Distinct protocol rounds serialize; messages within one round overlap.
    # This is important for sparse TidalMesh, whose traffic is neighbor-to-
    # neighbor over many steps and must not be treated as one giant burst.
    bandwidth_s = 0.0
    arbitration_s = 0.0
    backpressure_s = 0.0
    critical_hops = 0
    contended_links: set[DirectedLink] = set()
    backpressured_links: set[DirectedLink] = set()
    for round_id, messages_in_round in routed_by_round.items():
        loads = round_load[round_id]
        flows = round_flows[round_id]
        bandwidth_s += max(
            (load / _link_bw(mesh, *link) for link, load in loads.items()),
            default=0.0,
        )
        critical_hops += max(
            (len(path) - 1 for _message, path in messages_in_round),
            default=0,
        )
        arbitration_by_link = {
            link: max(0, flow_count - 1) * mesh.arbitration_latency_s
            for link, flow_count in flows.items()
        }
        backpressure_by_link: dict[DirectedLink, float] = {}
        for link, load in loads.items():
            overflow = max(0.0, load - mesh.link_buffer_bytes)
            blocked_windows = math.ceil(overflow / mesh.link_buffer_bytes)
            backpressure_by_link[link] = blocked_windows * mesh.backpressure_latency_s
        arbitration_s += max(
            (sum(arbitration_by_link[link] for link in zip(path, path[1:]))
             for _message, path in messages_in_round),
            default=0.0,
        )
        backpressure_s += max(
            (sum(backpressure_by_link[link] for link in zip(path, path[1:]))
             for _message, path in messages_in_round),
            default=0.0,
        )
        contended_links.update(link for link, count in flows.items() if count > 1)
        backpressured_links.update(link for link, delay in backpressure_by_link.items()
                                   if delay > 0)

    per_hop_s = critical_hops * mesh.per_hop_latency_s
    total_s = bandwidth_s + per_hop_s + arbitration_s + backpressure_s
    return NetworkTiming(
        total_s=total_s,
        bandwidth_s=bandwidth_s,
        per_hop_s=per_hop_s,
        arbitration_s=arbitration_s,
        backpressure_s=backpressure_s,
        total_bytes=total_bytes,
        average_hops=weighted_hops / total_bytes if total_bytes else 0.0,
        max_path_hops=max_hops,
        critical_hops=critical_hops,
        active_links=len(link_load),
        contended_links=len(contended_links),
        backpressured_links=len(backpressured_links),
    )


def _network_metrics(
    mesh: Mesh, messages: Sequence[Message], ring_order: Optional[Sequence[Coord]] = None
) -> NetworkTiming:
    """Dispatch to the selected network model while preserving the v1 baseline."""
    if mesh.network_model == "v2":
        return _network_time_v2(mesh, messages, ring_order)

    seconds, total_bytes, average_hops, active_links = _network_time(
        mesh, messages, ring_order
    )
    route_lengths = [
        len((_ring_route(ring_order, msg.src, msg.dst)
             if ring_order is not None else mesh.route(msg.src, msg.dst))) - 1
        for msg in messages if msg.nbytes > 0 and msg.src != msg.dst
    ]
    return NetworkTiming(
        total_s=seconds,
        bandwidth_s=seconds,
        per_hop_s=0.0,
        arbitration_s=0.0,
        backpressure_s=0.0,
        total_bytes=total_bytes,
        average_hops=average_hops,
        max_path_hops=max(route_lengths, default=0),
        critical_hops=max(route_lengths, default=0),
        active_links=active_links,
        contended_links=0,
        backpressured_links=0,
    )


def _eta(tile: int, k: int) -> float:
    """Small transparent stand-in for a measured GEMM efficiency table."""
    tile_term = min(1.0, tile / 128.0)
    k_term = min(1.0, k / 256.0)
    return min(0.92, 0.35 + 0.42 * tile_term + 0.15 * k_term)


def _tile_options(workload: Workload, dim: Optional[str] = None) -> list[int]:
    limit = workload.dim_size(dim or workload.split_dim or "m")
    return sorted({min(limit, t) for t in (32, 64, 128, 256, 512) if limit > 0})


def _slice_options(mesh: Mesh, workload: Workload) -> list[int]:
    # Keep the search small for teaching. In production, constrain S by aligned
    # memory blocks, divisibility, and collective implementation requirements.
    largest_axis = max(mesh.rows, mesh.cols)
    limit = max(1, min(16, max(workload.k, workload.m, workload.n) // 32))
    return sorted({s for s in (1, 2, 4, 8, 16) if s <= limit and s <= 4 * largest_axis}) or [1]


def generate_candidates(mesh: Mesh, workload: Workload) -> list[Candidate]:
    """Generate legal candidates while honoring sigma -> Phi -> mu dependence."""
    axes = ("xy", "yx") if mesh.rows != mesh.cols else ("xy",)
    tiles = _tile_options(workload)
    slices = _slice_options(mesh, workload)
    candidates: list[Candidate] = []

    if workload.sigma == Sigma.TP1D:
        if workload.collective_kind == CollectiveKind.ALL_TO_ALL:
            # Personalized traffic cannot be represented by ring/TidalMesh
            # reductions. Restrict this workload to the requested row/column
            # two-stage A2A on Phi=2 with epsilon slicing.
            split_dim = workload.split_dim or "m"
            for order in axes:
                for slices in _slice_options(mesh, workload):
                    for tile in _tile_options(workload):
                        candidates.append(Candidate(
                            2, Mu.EPSILON, Mu.EPSILON, split_dim, tile, slices,
                            order, True,
                        ))
            return list(dict.fromkeys(candidates))

        dims = (workload.split_dim,) if workload.split_dim else ("m", "n", "k")
        for dim in dims:
            assert dim is not None
            for tile in sorted({min(workload.dim_size(dim), t) for t in (32, 64, 128, 256, 512)}):
                # rho is an open Hamiltonian neighbor path and exists on
                # odd-area meshes too. Phi=1 epsilon requires a closed ring.
                candidates.append(Candidate(1, Mu.RHO, None, dim, tile, 1))
                if hamiltonian_ring(mesh.rows, mesh.cols):
                    for s in slices:
                        candidates.append(Candidate(1, Mu.EPSILON, None, dim, tile, s))
                # Phi=2 binds logical traffic to physical axes. Collective
                # slicing is legal; endpoint reordering is only admitted with
                # explicit XY path constraints (condition B in the design note).
                for order in axes:
                    # On an open rectangle, rho becomes two-axis brigade
                    # diffusion. Its waves move along physical neighbors.
                    candidates.append(Candidate(2, Mu.RHO, Mu.RHO,
                                               dim, tile, 1, order, True))
                    for s in slices:
                        candidates.append(Candidate(2, Mu.EPSILON, Mu.EPSILON,
                                                   dim, tile, s, order, True))
                    candidates.append(Candidate(2, Mu.PI, Mu.PI,
                                               dim, tile, 1, order, True))

    elif workload.sigma == Sigma.TP2D:
        # 2D TP fixes Phi=2. The three dataflows have different collective
        # pairs, while MeshSlice's S is searched independently of tile size.
        for dataflow in (workload.dataflow,):
            assert dataflow is not None
            split_dims = {
                Dataflow.OS: "m+n",
                Dataflow.IS: "k+n",
                Dataflow.WS: "m+k",
            }
            for order in axes:
                for s in slices:
                    for tile in tiles:
                        candidates.append(Candidate(2, Mu.EPSILON, Mu.EPSILON,
                                                   split_dims[dataflow], tile, s, order, True))
                # π is only meaningful when the route is exposed to the plan;
                # the route-safe endpoint scheduler is an explicit alternative.
                for tile in tiles:
                    candidates.append(Candidate(2, Mu.PI, Mu.PI,
                                               split_dims[dataflow], tile, 1, order, True))

    else:  # expert parallelism: personalized traffic uses the A2A-specific model.
        dim = "m" if workload.ep_role == "dispatch" else "n"
        tiles = _tile_options(Workload(
            workload.name, Sigma.TP1D, workload.m, workload.n, workload.k,
            workload.element_bytes, split_dim=dim,
        ))
        slices = _slice_options(mesh, workload)
        has_ring = hamiltonian_ring(mesh.rows, mesh.cols) is not None
        for mechanism in (Mu.RHO, Mu.PI, Mu.EPSILON):
            if mechanism == Mu.PI and not has_ring:
                continue
            if mechanism == Mu.EPSILON and not has_ring:
                continue
            s_values = slices if mechanism == Mu.EPSILON else (1,)
            for tile in tiles:
                for slice_count in s_values:
                    candidates.append(Candidate(
                        1, mechanism, None, dim, tile, slice_count, "xy", True,
                    ))
        for order in axes:
            for mu_x in (Mu.RHO, Mu.PI, Mu.EPSILON):
                for mu_y in (Mu.RHO, Mu.PI, Mu.EPSILON):
                    s_values = (slices if Mu.EPSILON in (mu_x, mu_y) else (1,))
                    for tile in tiles:
                        for slice_count in s_values:
                            candidates.append(Candidate(
                                2, mu_x, mu_y, dim, tile, slice_count, order, True,
                            ))

    # Deduplicate if small dimensions collapse multiple requested tile sizes.
    return list(dict.fromkeys(candidates))


def _collective_algorithm(workload: Workload, candidate: Candidate) -> str:
    """Select the collective algorithm from sigma/Phi/mu and personalization."""
    if workload.sigma == Sigma.EP:
        if candidate.phi == 1:
            return {
                Mu.RHO: "open_chain_a2a",
                Mu.PI: "ring_route_aware_a2a",
                Mu.EPSILON: "ring_sliced_a2a",
            }[candidate.mu_x]
        if Mu.EPSILON in (candidate.mu_x, candidate.mu_y):
            return "two_stage_row_column_a2a"
        if Mu.RHO in (candidate.mu_x, candidate.mu_y):
            return "neighbor_relay_mesh_a2a"
        return "route_aware_mesh_a2a"
    if workload.sigma == Sigma.TP1D:
        if candidate.phi == 1 and candidate.mu_x == Mu.EPSILON:
            return "ring_collective"
        if candidate.phi == 2 and candidate.mu_x == Mu.EPSILON:
            if workload.collective_kind == CollectiveKind.ALL_TO_ALL:
                return "two_stage_row_column_a2a"
            return "sparse_tidalmesh"
    if workload.sigma == Sigma.TP2D and candidate.phi == 2 \
            and candidate.mu_x == Mu.EPSILON:
        return "bidirectional_1d"
    if workload.sigma == Sigma.EP and candidate.phi == 2:
        return "route_aware_collective"
    return "route_aware_collective"


def _ep_personalized_messages(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    payload_scale: float,
    use_p95: bool,
) -> tuple[list[Message], int, float]:
    """Build personalized EP traffic for each legal topology/mechanism plan.

    rho forwards shards over open neighbor paths, pi schedules route-aware
    endpoint messages, and epsilon models one S-sliced A2A unit. Phi=2 routes
    each destination through the row/column intersection, with an independent
    mechanism on each mesh axis.
    """
    p = mesh.size
    base_payload = (
        workload.payload_p95_bytes
        if use_p95 and workload.payload_p95_bytes
        else workload.payload_bytes
    )
    total_per_rank = base_payload * payload_scale
    has_epsilon = Mu.EPSILON in (candidate.mu_x, candidate.mu_y)
    slices = max(1, candidate.slices if has_epsilon else 1)
    bytes_per_peer = total_per_rank / max(1, p - 1) / slices
    messages: list[Message] = []

    if candidate.phi == 1:
        coords = mesh.coords()
        if candidate.mu_x == Mu.RHO:
            path = hamiltonian_path(mesh.rows, mesh.cols)
            position = {coord: index for index, coord in enumerate(path)}
            for src in coords:
                for dst in coords:
                    if src == dst:
                        continue
                    src_index, dst_index = position[src], position[dst]
                    direction = 1 if dst_index > src_index else -1
                    for hop in range(abs(dst_index - src_index)):
                        edge_index = src_index + direction * hop
                        messages.append(Message(
                            path[edge_index], path[edge_index + direction],
                            bytes_per_peer, hop, "phi1_open_chain_a2a",
                        ))
            return messages, max(1, p - 1), sum(m.nbytes for m in messages) / p

        # Phi=1 pi/epsilon candidates are admitted only when the Hamiltonian
        # cycle exists. The network estimator uses that cycle as their route.
        for src in coords:
            for dst in coords:
                if src != dst:
                    messages.append(Message(
                        src, dst, bytes_per_peer, 0,
                        "phi1_ring_a2a" if candidate.mu_x == Mu.EPSILON
                        else "phi1_endpoint_a2a",
                    ))
        return messages, max(1, p - 1), sum(m.nbytes for m in messages) / p

    # Phi=2: route through the logical X/Y intersection, then apply the
    # selected mechanism independently on each open mesh axis.
    if candidate.axis_order == "xy":
        x_size, y_size = mesh.rows, mesh.cols

        def to_logical(coord: Coord) -> Coord:
            return coord

        def to_physical(coord: Coord) -> Coord:
            return coord
    else:
        x_size, y_size = mesh.cols, mesh.rows

        def to_logical(coord: Coord) -> Coord:
            return coord[1], coord[0]

        def to_physical(coord: Coord) -> Coord:
            return coord[1], coord[0]

    x_mu = candidate.mu_x
    y_mu = candidate.mu_y or candidate.mu_x
    x_rounds = max(1, x_size - 1) if x_mu == Mu.RHO else 1
    syncs = x_rounds if x_size > 1 else 0
    if y_size > 1:
        syncs += max(1, y_size - 1) if y_mu == Mu.RHO else 1

    for src in mesh.coords():
        sx, sy = to_logical(src)
        for dst in mesh.coords():
            if src == dst:
                continue
            dx, dy = to_logical(dst)
            intermediate = to_physical((sx, dy))
            stages = (
                (src, intermediate, x_mu, 0, "x"),
                (intermediate, dst, y_mu, x_rounds, "y"),
            )
            for start, end, mechanism, round_offset, axis in stages:
                if start == end:
                    continue
                if mechanism == Mu.RHO:
                    route = mesh.route(start, end)
                    for hop, (hop_src, hop_dst) in enumerate(zip(route, route[1:])):
                        messages.append(Message(
                            hop_src, hop_dst, bytes_per_peer,
                            round_offset + hop, f"phi2_{axis}_rho_a2a",
                        ))
                else:
                    messages.append(Message(
                        start, end, bytes_per_peer, round_offset,
                        f"phi2_{axis}_{mechanism.value}_a2a",
                    ))

    return messages, syncs, sum(m.nbytes for m in messages) / p


def _axis_display_name(axis: str, order: str) -> str:
    """Translate a logical TP axis into its physical row or column."""
    x_is_row = order == "xy"
    is_row = x_is_row if axis == "x" else not x_is_row
    return "物理行" if is_row else "物理列"


def _collective_templates(
    mesh: Mesh, workload: Workload, candidate: Candidate, payload_scale: float,
    use_p95: bool = False,
) -> tuple[list[Message], int, float]:
    """Build one S-slice's routed message template and its sync-round count."""
    x, y, _bwx, _bwy = _physical_shape(mesh, candidate.axis_order)
    p = mesh.size
    d = workload.element_bytes
    messages: list[Message] = []
    syncs = 0

    if workload.sigma == Sigma.EP:
        return _ep_personalized_messages(
            mesh, workload, candidate, payload_scale, use_p95
        )

    if workload.sigma == Sigma.TP2D:
        # Each dimension runs its own 1D bidirectional collective. OS runs
        # both AllGathers together; IS/WS run the input AllGather before GEMM
        # and the output ReduceScatter after GEMM.
        flow_specs: list[tuple[str, float, CollectiveKind, int]]
        if workload.dataflow == Dataflow.OS:
            flow_specs = [
                ("x", (workload.m / x) * (workload.k / (y * candidate.slices)) * d,
                 CollectiveKind.ALL_GATHER, 0),
                ("y", (workload.k / (x * candidate.slices)) * (workload.n / y) * d,
                 CollectiveKind.ALL_GATHER, 0),
            ]
        elif workload.dataflow == Dataflow.IS:
            flow_specs = [
                ("x", (workload.k / (x * candidate.slices)) * (workload.n / y) * d,
                 CollectiveKind.REDUCE_SCATTER, y - 1),
                ("y", (workload.m / x) * (workload.n / (y * candidate.slices)) * d,
                 CollectiveKind.ALL_GATHER, 0),
            ]
        else:  # WS / right stationary
            flow_specs = [
                ("y", (workload.m / x) * (workload.k / (y * candidate.slices)) * d,
                 CollectiveKind.REDUCE_SCATTER, x - 1),
                ("x", (workload.m / (x * candidate.slices)) * (workload.n / y) * d,
                 CollectiveKind.ALL_GATHER, 0),
            ]
        axis_sync_counts: list[int] = []
        for axis, shard_bytes, operation, protocol_round in flow_specs:
            axis_size = x if axis == "x" else y
            if axis_size > 1:
                axis_messages, _axis_syncs = _bidirectional_axis_collective(
                    mesh, axis, candidate.axis_order, shard_bytes,
                    operation, protocol_round,
                )
                messages.extend(axis_messages)
                axis_sync_counts.append(_axis_syncs)
        # OS launches both AllGathers together; IS/WS serialize their input
        # AllGather and output ReduceScatter phases.
        syncs = (max(axis_sync_counts, default=0)
                 if workload.dataflow == Dataflow.OS
                 else sum(axis_sync_counts))
        return messages, syncs, sum(m.nbytes for m in messages) / p

    # Derive the logical collective size for a 1D TP projection.
    if candidate.split_dim == "m":
        tensor_bytes = workload.m * workload.k * d
    elif candidate.split_dim == "n":
        tensor_bytes = workload.k * workload.n * d
    else:
        tensor_bytes = workload.m * workload.n * d
    shard_bytes = tensor_bytes / p / candidate.slices

    # A personalized workload is a two-stage row/column All-to-All. Its
    # payload comes from the explicit dynamic estimate or a shape-based fallback.
    if workload.collective_kind == CollectiveKind.ALL_TO_ALL:
        base_payload = (workload.payload_p95_bytes if use_p95 and workload.payload_p95_bytes
                        else workload.payload_bytes)
        payload = base_payload * payload_scale
        if payload <= 0:
            payload = workload.m * workload.k * d / p
        messages, syncs = _two_stage_a2a_messages(
            mesh, payload, candidate.slices
        )
        return messages, syncs, sum(m.nbytes for m in messages) / p

    if candidate.phi == 1 and candidate.mu_x == Mu.RHO:
        messages.extend(_ring_messages(mesh, shard_bytes, 1))
        syncs += max(1, p - 1)
    elif candidate.phi == 1 and candidate.mu_x == Mu.EPSILON:
        # Slicing changes the payload, not the algorithm: every partial
        # AllGather/ReduceScatter still uses a complete Ring collective.
        messages.extend(_ring_collective_messages(mesh, shard_bytes))
        syncs += max(1, p - 1)
    elif candidate.phi == 2 and candidate.mu_x == Mu.EPSILON:
        # Non-personalized Phi=2 collectives use Sparse TidalMesh on open
        # physical lines. A 2D mesh is handled hierarchically by dimension.
        operation = workload.collective_kind
        if operation == CollectiveKind.AUTO:
            operation = (CollectiveKind.ALL_REDUCE if candidate.split_dim == "k"
                         else CollectiveKind.ALL_GATHER)
        if operation == CollectiveKind.ALL_GATHER:
            current_bytes = shard_bytes
            phases = [("y", CollectiveKind.ALL_GATHER),
                      ("x", CollectiveKind.ALL_GATHER)]
        elif operation == CollectiveKind.REDUCE_SCATTER:
            current_bytes = tensor_bytes / candidate.slices
            phases = [("x", CollectiveKind.REDUCE_SCATTER),
                      ("y", CollectiveKind.REDUCE_SCATTER)]
        elif operation == CollectiveKind.ALL_REDUCE:
            current_bytes = tensor_bytes / candidate.slices
            phases = [
                ("x", CollectiveKind.REDUCE_SCATTER),
                ("y", CollectiveKind.REDUCE_SCATTER),
                ("y", CollectiveKind.ALL_GATHER),
                ("x", CollectiveKind.ALL_GATHER),
            ]
        else:
            raise ValueError("Sparse TidalMesh requires a non-personalized AG/RS/AllReduce")

        first_round = 0
        for axis, phase_operation in phases:
            axis_size = x if axis == "x" else y
            if axis_size <= 1:
                continue
            if phase_operation == CollectiveKind.REDUCE_SCATTER:
                phase_bytes = current_bytes
                current_bytes /= axis_size
            else:
                current_bytes *= axis_size
                phase_bytes = current_bytes
            phase_messages, phase_syncs = _tidalmesh_sparse_phase(
                mesh, axis, candidate.axis_order, phase_bytes,
                phase_operation, first_round,
            )
            messages.extend(phase_messages)
            syncs += phase_syncs
            first_round += phase_syncs
    elif candidate.mu_x == Mu.PI:
        # Endpoint collective: send each local shard directly to all peers.
        coords = mesh.coords()
        for src in coords:
            for dst in coords:
                if src != dst:
                    messages.append(Message(src, dst, tensor_bytes / p))
        syncs += max(1, p - 1)
    elif candidate.mu_x == Mu.RHO:
        # Bidirectional brigade: one neighbor-hop wave per logical mesh axis.
        # Each local shard advances along the axis; later rounds are included
        # by the estimator's route-round multiplier below.
        for axis, axis_size in (("x", x), ("y", y)):
            if axis_size <= 1:
                continue
            for coord in mesh.coords():
                a = coord[0] if candidate.axis_order == "xy" else coord[1]
                b = coord[1] if candidate.axis_order == "xy" else coord[0]
                for direction in (-1, 1):
                    na, nb = (a + direction, b) if axis == "x" else (a, b + direction)
                    if 0 <= na < x and 0 <= nb < y:
                        dst = _logical_to_physical(mesh, na, nb, candidate.axis_order)
                        messages.append(Message(coord, dst, shard_bytes / 2))
            syncs += axis_size - 1
    return messages, syncs, sum(m.nbytes for m in messages) / p


def _schedule(
    mesh: Mesh, workload: Workload, candidate: Candidate, max_events: int = 24
) -> list[dict[str, Any]]:
    """Create a small, readable scoreboard schedule for the selected plan."""
    result: list[dict[str, Any]] = []
    cycle = hamiltonian_ring(mesh.rows, mesh.cols) if candidate.phi == 1 else None
    algorithm = _collective_algorithm(workload, candidate)

    if algorithm == "two_stage_row_column_a2a":
        if mesh.cols > 1:
            result.append({
                "seq": 0, "stage": "row_a2a", "action": "row_all_to_all",
                "algorithm": "Two-stage A2A", "groups": mesh.rows,
                "flows": mesh.rows * mesh.cols * (mesh.cols - 1),
                "slice_count": candidate.slices,
            })
        if mesh.rows > 1:
            result.append({
                "seq": 1, "stage": "column_a2a", "action": "column_all_to_all",
                "algorithm": "Two-stage A2A", "groups": mesh.cols,
                "flows": mesh.cols * mesh.rows * (mesh.rows - 1),
                "slice_count": candidate.slices,
            })
        return result

    if algorithm == "sparse_tidalmesh":
        operation = workload.collective_kind
        if operation == CollectiveKind.AUTO:
            operation = (CollectiveKind.ALL_REDUCE if candidate.split_dim == "k"
                         else CollectiveKind.ALL_GATHER)
        if operation == CollectiveKind.ALL_GATHER:
            phases = [("y", CollectiveKind.ALL_GATHER),
                      ("x", CollectiveKind.ALL_GATHER)]
        elif operation == CollectiveKind.REDUCE_SCATTER:
            phases = [("x", CollectiveKind.REDUCE_SCATTER),
                      ("y", CollectiveKind.REDUCE_SCATTER)]
        else:
            phases = [
                ("x", CollectiveKind.REDUCE_SCATTER),
                ("y", CollectiveKind.REDUCE_SCATTER),
                ("y", CollectiveKind.ALL_GATHER),
                ("x", CollectiveKind.ALL_GATHER),
            ]
        for index, (axis, phase_operation) in enumerate(phases):
            axis_size = ((mesh.rows if candidate.axis_order == "xy" else mesh.cols)
                         if axis == "x" else
                         (mesh.cols if candidate.axis_order == "xy" else mesh.rows))
            if axis_size <= 1:
                continue
            action = ("tidalmesh_reduce_scatter" if phase_operation == CollectiveKind.REDUCE_SCATTER
                      else "tidalmesh_all_gather")
            result.append({
                "seq": index, "stage": "tidalmesh_phase", "axis_name": _axis_display_name(axis, candidate.axis_order),
                "action": action, "algorithm": "Sparse TidalMesh",
                "rounds": axis_size - 1,
                "slice_count": candidate.slices,
            })
        return result

    if algorithm == "bidirectional_1d":
        if workload.dataflow == Dataflow.OS:
            phases = [("x", CollectiveKind.ALL_GATHER, 0),
                      ("y", CollectiveKind.ALL_GATHER, 0)]
        elif workload.dataflow == Dataflow.IS:
            phases = [("y", CollectiveKind.ALL_GATHER, 0),
                      ("x", CollectiveKind.REDUCE_SCATTER, 1)]
        else:
            phases = [("x", CollectiveKind.ALL_GATHER, 0),
                      ("y", CollectiveKind.REDUCE_SCATTER, 1)]
        for axis, operation, seq in phases:
            axis_size = ((mesh.rows if candidate.axis_order == "xy" else mesh.cols)
                         if axis == "x" else
                         (mesh.cols if candidate.axis_order == "xy" else mesh.rows))
            if axis_size <= 1:
                continue
            action = ("axis_all_gather" if operation == CollectiveKind.ALL_GATHER
                      else "axis_reduce_scatter")
            result.append({
                "seq": seq, "stage": "bidirectional_1d_phase",
                "axis_name": _axis_display_name(axis, candidate.axis_order),
                "action": action, "algorithm": "1D Bidirectional",
                "rounds": axis_size - 1,
                "slice_count": candidate.slices,
            })
        return result

    if workload.sigma == Sigma.EP:
        messages, _syncs, _bytes = _collective_templates(mesh, workload, candidate, 1.0)
        # For a compute producer (combine), start long paths early; for a
        # communication producer (dispatch), consume local/nearby tokens first.
        far_first = workload.ep_role == "combine"
        ring = hamiltonian_ring(mesh.rows, mesh.cols) if candidate.phi == 1 else None
        route_for = (lambda msg: _ring_route(ring, msg.src, msg.dst)) if ring else (
            lambda msg: mesh.route(msg.src, msg.dst)
        )
        messages.sort(key=lambda msg: len(route_for(msg)) - 1, reverse=far_first)
        for i, msg in enumerate(messages[:max_events]):
            if ring:
                stage = "ring_endpoint_a2a"
            elif msg.src[0] == msg.dst[0]:
                stage = "mesh_y_axis_a2a"
            else:
                stage = "mesh_x_axis_a2a"
            result.append({"seq": i, "stage": stage, "src": msg.src, "dst": msg.dst,
                           "bytes": msg.nbytes, "hops": len(route_for(msg)) - 1,
                           "route": route_for(msg),
                           "action": "combine_far_tile_first" if far_first
                                     else "dispatch_local_or_near_first"})
        return result

    if candidate.mu_x == Mu.RHO:
        output_reduce = workload.sigma == Sigma.TP1D and candidate.split_dim == "k"
        if cycle:
            for step in range(min(mesh.size - 1, 4)):
                for rank, coord in enumerate(cycle[: max(1, max_events // 4)]):
                    dst = cycle[(rank + 1) % mesh.size]
                    result.append({"seq": step, "rank": rank, "src": coord, "dst": dst,
                                   "action": ("compute_then_rotate_partial_result" if output_reduce
                                              else "rotate_operand_then_compute"),
                                   "wait_for": "previous_chunk"})
        else:
            # Open Mesh: show one-hop brigade transfers along the physical axes.
            for coord in mesh.coords():
                r, c = coord
                for dst in ((r + 1, c), (r, c + 1)):
                    if dst in mesh.coords():
                        result.append({"seq": 0, "src": coord, "dst": dst,
                                       "action": ("brigade_partial_result" if output_reduce
                                                  else "brigade_operand"),
                                       "wait_for": "neighbor_ready"})
        return result[:max_events]

    if candidate.mu_x == Mu.PI:
        messages, _syncs, _bytes = _collective_templates(mesh, workload, candidate, 1.0)
        ring = hamiltonian_ring(mesh.rows, mesh.cols) if candidate.phi == 1 else None
        route = (lambda msg: _ring_route(ring, msg.src, msg.dst)) if ring else (
            lambda msg: mesh.route(msg.src, msg.dst)
        )
        # A communication producer feeding GEMM prioritizes data that is
        # already local or near. GEMM producing a collective prioritizes long
        # destinations so their transfer begins while nearby tiles compute.
        far_first = (
            workload.sigma == Sigma.TP1D and candidate.split_dim == "k"
        ) or (
            workload.sigma == Sigma.TP2D and workload.dataflow in {Dataflow.IS, Dataflow.WS}
        )
        messages.sort(key=lambda msg: len(route(msg)) - 1, reverse=far_first)
        for i, msg in enumerate(messages[:max_events]):
            result.append({"seq": i, "stage": "endpoint_reorder", "src": msg.src,
                           "dst": msg.dst, "hops": len(route(msg)) - 1,
                           "action": "far_first" if far_first else "near_first",
                           "route": route(msg)})
        return result

    ring_sliced_collective = (
        workload.sigma == Sigma.TP1D
        and candidate.phi == 1
        and candidate.mu_x == Mu.EPSILON
    )
    for s in range(min(candidate.slices, 4)):
        if workload.sigma == Sigma.TP2D:
            phase_names = {
                Dataflow.OS: ("AG_X(A)+AG_Y(B)", "GEMM_accumulate"),
                Dataflow.IS: ("AG_Y(B)", "GEMM_then_RS_X(C)"),
                Dataflow.WS: ("AG_X(A)", "GEMM_then_RS_Y(C)"),
            }[workload.dataflow]
            collective_action, compute_action = phase_names
        else:
            if workload.sigma == Sigma.TP1D and candidate.split_dim == "k":
                collective_action = ("Ring_ReduceScatter_partial" if ring_sliced_collective
                                     else "ReduceScatter_partial_result")
                compute_action = "GEMM_partial_sum"
            else:
                collective_action = ("Ring_AllGather_partial" if ring_sliced_collective
                                     else "AllGather_operand")
                compute_action = "GEMM_accumulate"
        if workload.sigma == Sigma.TP1D and candidate.split_dim == "k":
            result.append({"seq": s, "stage": "compute", "slice": s,
                           "action": compute_action, "wait_for": "local_operand_ready"})
            result.append({"seq": s, "stage": "partial_collective", "slice": s,
                           "action": collective_action, "wait_for": "partial_result_ready"})
        else:
            result.append({"seq": s, "stage": "partial_collective", "slice": s,
                           "action": collective_action, "wait_for": "slice_ready"})
            result.append({"seq": s, "stage": "compute", "slice": s,
                           "action": compute_action, "wait_for": "collective_complete"})
    if ring_sliced_collective:
        # Tell the human-readable printer that every S slice runs a complete
        # ring collective, with P-1 neighbor-exchange rounds per slice.
        for event in result:
            if event.get("stage") == "partial_collective":
                event["algorithm"] = "Ring"
                event["rounds"] = max(1, mesh.size - 1)
    return result[:max_events]


def evaluate_candidate(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    *,
    payload_scale: float = 1.0,
    use_p95: bool = False,
    lambda_complexity: float = 0.12,
    lambda_idle: float = 0.08,
) -> PlanEvaluation:
    """Estimate one schedule using a prologue/steady-state/epilogue pipeline."""
    p = mesh.size
    tile = candidate.tile
    slices = candidate.slices
    eta = _eta(tile, workload.k)
    local_flops = workload.flops / p
    compute_only_s = local_flops / (mesh.peak_flops * eta)
    # The roofline is optional so existing V1/V2/V3 experiments retain their
    # previous estimates. For the sensitivity experiment, count one read of A,
    # one read of B, and one write of C unless the caller supplies aggregate
    # traffic for independent heads/experts explicitly.
    total_memory_bytes = workload.memory_bytes
    if total_memory_bytes is None:
        total_memory_bytes = (
            workload.m * workload.k
            + workload.k * workload.n
            + workload.m * workload.n
        ) * workload.element_bytes
    local_memory_bytes = total_memory_bytes / p
    memory_only_s = (
        local_memory_bytes / mesh.memory_bw_bytes_per_s_per_die
        if mesh.memory_bw_bytes_per_s_per_die is not None else 0.0
    )
    total_compute_s = max(compute_only_s, memory_only_s)
    arithmetic_intensity = workload.flops / total_memory_bytes
    bound_type = (
        "unmodeled" if mesh.memory_bw_bytes_per_s_per_die is None else
        "memory-bound" if memory_only_s > compute_only_s else "compute-bound"
    )

    # Build a single partial-collective unit, then account for pipelined slices.
    messages, syncs_per_unit, bytes_per_unit = _collective_templates(
        mesh, workload, candidate, payload_scale, use_p95
    )
    ring_order = (
        hamiltonian_ring(mesh.rows, mesh.cols)
        if candidate.phi == 1 and candidate.mu_x != Mu.RHO else None
    )
    network = _network_metrics(mesh, messages, ring_order)
    net_s = network.total_s
    avg_hops = network.average_hops
    # `_network_time` sums all directed flows in the group. Public metrics are
    # per die, matching compute_flops_per_die and the user-facing cost table.
    comm_bytes = network.total_bytes / p
    # Each ring all-gather/reduce-scatter consists of P-1 nearest-neighbor
    # rounds. Epsilon repeats that complete ring independently for each slice.
    if (candidate.phi == 1 and candidate.mu_x in (Mu.RHO, Mu.EPSILON)
            and workload.sigma != Sigma.EP):
        network = network.scaled(max(1, p - 1))
        net_s = network.total_s
        comm_bytes *= max(1, p - 1)
        avg_hops = 1.0
    elif (candidate.phi == 2 and candidate.mu_x == Mu.RHO
          and workload.sigma != Sigma.EP):
        x, y, _bwx, _bwy = _physical_shape(mesh, candidate.axis_order)
        route_rounds = max(1, x - 1, y - 1)
        network = network.scaled(route_rounds)
        net_s = network.total_s
        comm_bytes *= route_rounds
        avg_hops = 1.0
    # For epsilon, the message template describes one partial collective. For
    # rho/pi, `tile` determines the number of scoreboard units.
    epsilon_pipeline = (candidate.mu_x == Mu.EPSILON or
                        (workload.sigma == Sigma.EP
                         and candidate.mu_y == Mu.EPSILON))
    if epsilon_pipeline:
        pipeline_units = slices
        per_unit_compute = total_compute_s / slices
        per_unit_comm = net_s + syncs_per_unit * mesh.startup_s
        comm_total = per_unit_comm * slices
        sync_count = syncs_per_unit * slices
        network_repeat = slices
        startup_time = syncs_per_unit * mesh.startup_s * slices
    else:
        dim = workload.dim_size(candidate.split_dim) if candidate.split_dim in {"m", "n", "k"} else workload.m
        pipeline_units = max(1, ceil_div(dim, tile))
        per_unit_compute = total_compute_s / pipeline_units
        # Every chunk incurs a fixed launch/synchronization cost. Network bytes
        # are spread across chunks; the ring has P-1 data-shift rounds per chunk.
        startup_rounds = (syncs_per_unit if mesh.network_model == "v2"
                          else max(1, syncs_per_unit))
        startup_per_unit = startup_rounds * mesh.startup_s
        per_unit_comm = net_s / pipeline_units + startup_per_unit
        comm_total = per_unit_comm * pipeline_units
        sync_count = syncs_per_unit * pipeline_units
        network_repeat = 1
        startup_time = startup_per_unit * pipeline_units

    # Report communication time by cause. In v1 only the bandwidth term is
    # populated; v2 adds router, arbitration, and finite-buffer delays.
    bandwidth_time = network.bandwidth_s * network_repeat
    hop_latency_time = network.per_hop_s * network_repeat
    arbitration_time = network.arbitration_s * network_repeat
    backpressure_time = network.backpressure_s * network_repeat
    comm_total = (startup_time + bandwidth_time + hop_latency_time
                  + arbitration_time + backpressure_time)

    # Standard three-stage software pipeline: first communication, steady
    # overlap, and the final computation drain. This makes both the exposed
    # startup and steady-state bottleneck visible in the output.
    if workload.sigma == Sigma.EP:
        # Dispatch makes token shards available to GroupGEMM; combine consumes
        # GEMM outputs, so its ordering and pipeline drain are reversed.
        comm_produces_compute = workload.ep_role == "dispatch"
    else:
        comm_produces_compute = not (
            workload.sigma == Sigma.TP1D and candidate.split_dim == "k"
        )
    prologue = per_unit_comm if comm_produces_compute else per_unit_compute
    steady = max(per_unit_comm, per_unit_compute)
    epilogue = per_unit_compute if comm_produces_compute else per_unit_comm
    total = prologue + max(0, pipeline_units - 1) * steady + epilogue

    # 2D formulas use exact logical flops, while eta captures tile utilization.
    # The comm time is the routed phase time; canonical bandwidth is the
    # mapping-only baseline and phase bandwidth includes this candidate's paths.
    phase_eq_bw = comm_bytes / max(1e-30, net_s) if comm_bytes else mesh.link_bw
    # Canonical bandwidth is mapping + a standard unsliced communication
    # template. Phase bandwidth below includes this candidate's chosen overlap
    # mechanism, slice count, and concurrent route set.
    canonical_candidate = Candidate(
        candidate.phi, Mu.EPSILON,
        Mu.EPSILON if candidate.phi == 2 else None,
        candidate.split_dim, candidate.tile, 1, candidate.axis_order, True,
    )
    canonical_messages, _canonical_syncs, _canonical_bytes = _collective_templates(
        mesh, workload, canonical_candidate, payload_scale, use_p95
    )
    canonical_ring = hamiltonian_ring(mesh.rows, mesh.cols) if candidate.phi == 1 else None
    canonical_network = _network_metrics(mesh, canonical_messages, canonical_ring)
    canonical_net_s = canonical_network.total_s
    canonical_bytes = canonical_network.total_bytes
    if candidate.phi == 1 and workload.sigma != Sigma.EP:
        canonical_network = canonical_network.scaled(max(1, p - 1))
        canonical_net_s = canonical_network.total_s
        canonical_bytes *= max(1, p - 1)
    canonical_bytes /= p
    canonical_bw = canonical_bytes / max(1e-30, canonical_net_s) if canonical_bytes else mesh.link_bw

    if workload.sigma == Sigma.TP2D:
        x, y, _bwx, _bwy = _physical_shape(mesh, candidate.axis_order)
        local_a = ceil_div(workload.m, x) * ceil_div(workload.k, y) * workload.element_bytes
        local_b = ceil_div(workload.k, x) * ceil_div(workload.n, y) * workload.element_bytes
        local_c = ceil_div(workload.m, x) * ceil_div(workload.n, y) * workload.element_bytes
    else:
        local_a = ceil_div(workload.m * workload.k, p) * workload.element_bytes
        local_b = ceil_div(workload.k * workload.n, p) * workload.element_bytes
        local_c = ceil_div(workload.m * workload.n, p) * workload.element_bytes
    # The full local shards normally live in HBM; only a compute tile and its
    # double-buffered communication tile must fit in SRAM. Report both numbers
    # so this teaching assumption is visible rather than hidden in pruning.
    initial_memory = int(local_a + local_b + local_c)
    tm = min(workload.m, max(16, tile))
    tn = min(workload.n, max(16, tile))
    tk = min(workload.k, 128)
    tile_bytes = (tm * tk + tk * tn + tm * tn) * workload.element_bytes
    working_set = int(2 * tile_bytes)
    # ``pipeline_units`` is total work, not simultaneous queue occupancy. The
    # units are streamed in waves, so only the per-tile SRAM footprint is a hard
    # feasibility limit; ``inflight_limit`` affects the overlap penalty above.
    feasible = working_set <= mesh.sram_bytes
    if candidate.mu_x == Mu.PI and not candidate.route_safe:
        feasible = False

    # A simple deployment penalty for control fan-out and underused axes.
    active_directions = 2 if candidate.phi == 1 else (4 if mesh.rows > 1 and mesh.cols > 1 else 2)
    port_util = active_directions / 4.0
    complexity = sync_count / max(1, mesh.inflight_limit)
    objective = total * (1.0 + lambda_complexity * complexity / (1.0 + complexity)
                         + lambda_idle * (1.0 - port_util))
    notes = [f"GEMM efficiency eta={eta:.3f} (replace with measured calibration)"]
    if (workload.sigma == Sigma.TP1D and candidate.phi == 1
            and candidate.mu_x == Mu.EPSILON):
        notes.append("TP1D Phi=1 epsilon: every partial collective uses Ring with P-1 neighbor rounds")
    if candidate.mu_x == Mu.PI:
        notes.append("endpoint tasks are sorted using deterministic XY route lengths")
    if workload.sigma == Sigma.TP2D:
        notes.append(f"MeshSlice {workload.dataflow.value.upper()} dataflow; partial collective count S={slices}")
    if (workload.payload_p95_bytes > 0
            and (workload.sigma == Sigma.EP
                 or workload.collective_kind == CollectiveKind.ALL_TO_ALL)):
        notes.append("Dynamic traffic is robustly selected using mean and p95 payload")
    if working_set > mesh.sram_bytes:
        notes.append("pruned: double-buffered GEMM/communication tile exceeds SRAM")
    schedule = _schedule(mesh, workload, candidate)
    return PlanEvaluation(
        sigma=workload.sigma.value,
        dataflow=workload.dataflow.value if workload.dataflow else None,
        phi=candidate.phi,
        mechanisms=candidate.mechanisms,
        collective_algorithm=_collective_algorithm(workload, candidate),
        split_dim=candidate.split_dim,
        tile=tile,
        slices=slices,
        axis_order=candidate.axis_order,
        route_policy=("hamiltonian-shortest-path" if candidate.phi == 1 and workload.sigma == Sigma.EP
                      else "hamiltonian-neighbor" if candidate.phi == 1
                      else "xy-path-aware"),
        total_time_s=total,
        prologue_s=prologue,
        steady_s=steady,
        epilogue_s=epilogue,
        compute_time_s=total_compute_s,
        communication_time_s=comm_total,
        startup_time_s=startup_time,
        network_bandwidth_time_s=bandwidth_time,
        per_hop_latency_time_s=hop_latency_time,
        arbitration_time_s=arbitration_time,
        backpressure_time_s=backpressure_time,
        compute_flops_per_die=local_flops,
        communication_bytes_per_die=comm_bytes,
        initial_memory_bytes_per_die=initial_memory,
        working_set_bytes_per_die=working_set,
        average_hops=avg_hops,
        max_path_hops=network.max_path_hops,
        critical_hop_count=network.critical_hops,
        contended_link_count=network.contended_links,
        backpressured_link_count=network.backpressured_links,
        sync_count=sync_count,
        canonical_eq_bandwidth=canonical_bw,
        phase_eq_bandwidth=phase_eq_bw,
        objective_s=objective,
        feasible=feasible,
        compute_only_time_s=compute_only_s,
        memory_time_s=memory_only_s,
        arithmetic_intensity_flops_per_byte=arithmetic_intensity,
        bound_type=bound_type,
        notes=notes,
        schedule=schedule,
    )


def optimize(mesh: Mesh, workload: Workload) -> tuple[PlanEvaluation, list[PlanEvaluation]]:
    """Search the legal candidate set and robustly recheck dynamic EP traffic."""
    candidates = [
        evaluate_candidate(mesh, workload, c)
        for c in generate_candidates(mesh, workload)
    ]
    feasible = [p for p in candidates if p.feasible]
    if not feasible:
        raise RuntimeError("no schedule fits the estimated SRAM/queue constraints")
    if (workload.payload_p95_bytes > 0
            and (workload.sigma == Sigma.EP
                 or workload.collective_kind == CollectiveKind.ALL_TO_ALL)):
        # Retain candidates near the mean optimum, then pick the one whose
        # expected or p95 objective is lower. The p95 rerun changes traffic only.
        threshold = min(p.objective_s for p in feasible) * 1.25
        shortlist = [p for p in feasible if p.objective_s <= threshold]
        robust_scores: list[tuple[float, PlanEvaluation]] = []
        for plan in shortlist:
            c = Candidate(plan.phi, Mu(plan.mechanisms[0]),
                          Mu(plan.mechanisms[1]) if len(plan.mechanisms) > 1 else None,
                          plan.split_dim, plan.tile, plan.slices, plan.axis_order, True)
            p95 = evaluate_candidate(mesh, workload, c, use_p95=True)
            robust_scores.append((max(plan.objective_s, p95.objective_s), plan))
        selected = min(robust_scores, key=lambda item: item[0])[1]
        selected.notes.append("selected after mean/p95 traffic robustness check")
        return selected, candidates
    return min(feasible, key=lambda p: p.objective_s), candidates


def demo_workloads() -> list[Workload]:
    """Representative examples chosen to exercise each sigma family."""
    return [
        Workload("decoder_projection_1d", Sigma.TP1D, 1024, 2048, 4096),
        Workload("decoder_projection_os", Sigma.TP2D, 4096, 4096, 4096,
                 dataflow=Dataflow.OS),
        Workload("decoder_projection_is", Sigma.TP2D, 4096, 4096, 4096,
                 dataflow=Dataflow.IS),
        Workload("decoder_projection_ws", Sigma.TP2D, 4096, 4096, 4096,
                 dataflow=Dataflow.WS),
        Workload("tp1d_personalized_a2a", Sigma.TP1D, 1024, 2048, 4096,
                 split_dim="m", payload_bytes=8e6, payload_p95_bytes=1.2e7,
                 collective_kind=CollectiveKind.ALL_TO_ALL),
        Workload("moe_dispatch", Sigma.EP, 2048, 4096, 1024,
                 ep_role="dispatch", payload_bytes=8e6, payload_p95_bytes=1.2e7),
    ]


_WORKLOAD_LABELS = {
    "decoder_projection_1d": "解码器投影：一维张量并行",
    "decoder_projection_os": "解码器投影：二维张量并行，输出驻留（OS）",
    "decoder_projection_is": "解码器投影：二维张量并行，输入驻留（IS）",
    "decoder_projection_ws": "解码器投影：二维张量并行，权重驻留（WS）",
    "tp1d_personalized_a2a": "个性化通信：一维张量并行 A2A",
    "moe_dispatch": "MoE 专家并行：Token 派发",
}

_COLLECTIVE_ALGORITHM_LABELS = {
    "ring_collective": "标准单向 Ring",
    "sparse_tidalmesh": "Sparse TidalMesh（稀疏潮汐）",
    "two_stage_row_column_a2a": "两阶段行列 A2A",
    "bidirectional_1d": "1D Bidirectional（单维双向通信）",
    "route_aware_collective": "路由感知集合通信",
}

_SIGMA_LABELS = {
    "tp1d": "一维张量并行（TP1D）",
    "tp2d": "二维张量并行（TP2D）",
    "ep": "专家并行（EP）",
}

_DATAFLOW_LABELS = {
    "os": "输出驻留（OS）",
    "is": "输入驻留（IS）",
    "ws": "权重驻留（WS）",
}

_SPLIT_LABELS = {
    "m": "M 维（输出行维）",
    "n": "N 维（输出列维）",
    "k": "K 维（规约维）",
    "m+n": "M、N 两个输出维度",
    "k+n": "K 规约维与 N 输出维度",
    "m+k": "M 输出维度与 K 规约维",
}

_MU_LABELS = {
    "rho": "ρ：邻接旋转/接力传递",
    "pi": "π：按路由距离重排通信端点",
    "epsilon": "ε：把集合通信切成多个部分集合通信",
}

_STAGE_LABELS = {
    "ring_endpoint_a2a": "环形拓扑上的端点全对全通信",
    "mesh_y_axis_a2a": "网格纵向全对全通信阶段",
    "mesh_x_axis_a2a": "网格横向全对全通信阶段",
    "row_a2a": "第一阶段：物理行内 A2A",
    "column_a2a": "第二阶段：物理列内 A2A",
    "tidalmesh_phase": "Sparse TidalMesh 单维阶段",
    "bidirectional_1d_phase": "1D Bidirectional 单维阶段",
    "endpoint_reorder": "按端点距离重排通信",
    "compute": "计算阶段",
    "partial_collective": "部分集合通信阶段",
}

_ACTION_LABELS = {
    "row_all_to_all": "同一物理行内完成个性化全对全交换",
    "column_all_to_all": "同一物理列内完成个性化全对全交换",
    "tidalmesh_reduce_scatter": "Sparse TidalMesh 稀疏规约分片（Reduce-Scatter）",
    "tidalmesh_all_gather": "Sparse TidalMesh 反向稀疏传播（All-Gather）",
    "axis_all_gather": "沿该物理轴执行双向邻接 All-Gather",
    "axis_reduce_scatter": "沿该物理轴执行双向邻接 Reduce-Scatter",
    "compute_then_rotate_partial_result": "先计算，再沿环旋转部分结果",
    "rotate_operand_then_compute": "先沿环旋转输入，再执行计算",
    "brigade_partial_result": "沿网格邻接链路转发部分结果",
    "brigade_operand": "沿网格邻接链路转发输入数据",
    "far_first": "远端通信优先启动",
    "near_first": "本地/近端通信优先启动",
    "combine_far_tile_first": "合并阶段优先启动远端 Token 块",
    "dispatch_local_or_near_first": "派发阶段优先处理本地/近端 Token",
    "AG_X(A)+AG_Y(B)": "横向聚合输入矩阵 A + 纵向聚合权重矩阵 B",
    "AG_Y(B)": "纵向聚合权重矩阵 B",
    "AG_X(A)": "横向聚合输入矩阵 A",
    "GEMM_accumulate": "执行矩阵乘并累加输出",
    "GEMM_then_RS_X(C)": "执行矩阵乘，再沿横向对输出 C 做 Reduce-Scatter",
    "GEMM_then_RS_Y(C)": "执行矩阵乘，再沿纵向对输出 C 做 Reduce-Scatter",
    "ReduceScatter_partial_result": "对部分结果执行 Reduce-Scatter（规约分片）",
    "Ring_ReduceScatter_partial": "用单向 Ring 算法对部分结果执行 Reduce-Scatter",
    "GEMM_partial_sum": "计算本地矩阵乘部分和",
    "AllGather_operand": "对输入操作数执行 All-Gather（全收集）",
    "Ring_AllGather_partial": "用单向 Ring 算法对当前输入切片执行 All-Gather",
}

_WAIT_LABELS = {
    "previous_chunk": "上一块数据完成",
    "neighbor_ready": "相邻芯片已就绪",
    "partial_result_ready": "本地部分结果已就绪",
    "slice_ready": "当前切片数据已就绪",
    "collective_complete": "集合通信已完成",
    "local_operand_ready": "本地操作数已就绪",
    "previous_neighbor_transfer": "上一轮相邻芯片转发已完成",
    "local_input_dependencies_ready": "本芯片所需输入已全部到达",
    "local_partial_result_ready": "本芯片部分结果已就绪",
}


def _format_bytes(nbytes: float) -> str:
    """把字节数转成适合终端阅读的二进制单位。"""
    value = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TiB"


def _format_coord(coord: Sequence[int]) -> str:
    """用芯片坐标表示网格中的一个 die。"""
    return f"芯片({coord[0]}, {coord[1]})"


def _format_schedule_event(event: dict[str, Any]) -> str:
    """把内部调度字典转换成面向读者的中文句子。"""
    parts: list[str] = []
    if "seq" in event:
        parts.append(f"步骤 {int(event['seq']) + 1}")
    if "rank" in event:
        parts.append(f"参与者编号 {event['rank']}")
    if "slice" in event:
        parts.append(f"第 {int(event['slice']) + 1} 个切片")
    if "stage" in event:
        parts.append(_STAGE_LABELS.get(str(event["stage"]), str(event["stage"])))
    if "src" in event and "dst" in event:
        parts.append(f"{_format_coord(event['src'])} -> {_format_coord(event['dst'])}")
    if "coord" in event:
        parts.append(_format_coord(event["coord"]))
    if "action" in event:
        parts.append(_ACTION_LABELS.get(str(event["action"]), str(event["action"])))
    if "axis_name" in event:
        parts.append(f"通信维度：{event['axis_name']}")
    if "groups" in event:
        parts.append(f"并行通信组 {event['groups']} 组")
    if "flows" in event:
        parts.append(f"组内定向数据流 {event['flows']} 条")
    if "payloads" in event:
        parts.append("涉及数据块：" + "、".join(str(item) for item in event["payloads"]))
    if "slice_count" in event:
        parts.append(f"对 {event['slice_count']} 个通信切片分别执行")
    if "bytes" in event:
        parts.append(f"数据量 {_format_bytes(float(event['bytes']))}")
    if "hops" in event:
        parts.append(f"经过 {event['hops']} 跳")
    if "wait_for" in event:
        wait_label = _WAIT_LABELS.get(str(event["wait_for"]), str(event["wait_for"]))
        parts.append(f"等待条件：{wait_label}")
    if "route" in event:
        route = " -> ".join(_format_coord(coord) for coord in event["route"])
        parts.append(f"路由：{route}")
    if "algorithm" in event:
        raw_algorithm = str(event["algorithm"])
        algorithm = {"rho": "ρ 开链邻移", "pi": "π 端点重排",
                     "epsilon": "ε 双向集合通信",
                     "π ring endpoint A2A": "Hamiltonian 路径上的 A2A 端点重排"}.get(
                         raw_algorithm, raw_algorithm
                     )
        if raw_algorithm.startswith("rho_"):
            operation = raw_algorithm.removeprefix("rho_").replace("_", " ")
            algorithm = f"ρ 开链邻移（{operation}）"
        parts.append(f"算法：{algorithm}")
    if "round_index" in event:
        parts.append(f"第 {event['round_index']} 轮")
    if "ready_after_round" in event:
        parts.append(f"数据依赖在第 {event['ready_after_round']} 轮后满足")
    if "dependency_scope" in event:
        parts.append(f"依赖范围：{event['dependency_scope']}")
    if "overlap" in event:
        parts.append(str(event["overlap"]))
    if "rounds" in event:
        algorithm = event.get("algorithm")
        if algorithm == "Ring":
            parts.append(f"每个切片执行 {event['rounds']} 轮环邻接交换")
        elif algorithm == "Sparse TidalMesh":
            parts.append(f"该维度分 {event['rounds']} 个稀疏邻接步骤")
        elif algorithm == "1D Bidirectional":
            parts.append(f"该维度执行 {event['rounds']} 轮双向邻接传播")
    return "；".join(parts)


def _translate_note(note: str) -> str:
    """翻译模型生成的说明文本；未知说明保留原文以免丢失信息。"""
    eta_prefix = "GEMM efficiency eta="
    if note.startswith(eta_prefix):
        eta_value = note[len(eta_prefix):].split(" ", 1)[0]
        return f"矩阵乘效率系数 η={eta_value}；当前使用启发式估算，后续可用实测数据校准。"
    exact = {
        "TP1D Phi=1 epsilon: every partial collective uses Ring with P-1 neighbor rounds":
            "一维张量并行且 Φ=1、μ=ε 时，每个切片都使用标准单向 Ring 集合通信；每轮发给环上的下一个芯片，共执行 P−1 轮。",
        "endpoint tasks are sorted using deterministic XY route lengths":
            "端点任务按确定性的 XY 路由长度排序。",
        "selected after mean/p95 traffic robustness check":
            "方案经过平均流量与 p95 高分位流量的稳健性复核。",
        "Dynamic traffic is robustly selected using mean and p95 payload":
            "动态通信负载已同时按平均值和 p95 高分位值复核候选方案。",
        "pruned: double-buffered GEMM/communication tile exceeds SRAM":
            "已排除：双缓冲的矩阵乘/通信分块超出 SRAM 容量。",
    }
    if note in exact:
        return exact[note]
    prefix = "MeshSlice "
    suffix = " dataflow; partial collective count S="
    if note.startswith(prefix) and suffix in note:
        flow, count = note[len(prefix):].split(suffix, 1)
        flow_label = _DATAFLOW_LABELS.get(flow.lower(), flow.upper())
        return f"采用 MeshSlice {flow_label} 数据流；部分集合通信数量 S={count}。"
    return note


def _print_plan(mesh: Mesh, workload: Workload, plan: PlanEvaluation) -> None:
    """以中文分组输出选中的方案、估算指标和少量调度步骤。"""
    workload_label = _WORKLOAD_LABELS.get(workload.name, workload.name)
    sigma_label = _SIGMA_LABELS.get(plan.sigma, plan.sigma)
    phi_label = "单哈密顿环嵌入" if plan.phi == 1 else "二维网格双轴嵌入"
    v3_plan = plan.collective_algorithm.startswith("v3_")
    mu_descriptions = [
        ("ρ：开链邻移（不回绕）" if mechanism == "rho" and v3_plan else
         "ρ：环形旋转" if mechanism == "rho" and plan.phi == 1 else
         "ρ：网格邻接接力" if mechanism == "rho" else
         _MU_LABELS.get(mechanism, mechanism))
        for mechanism in plan.mechanisms
    ]
    if len(mu_descriptions) == 2:
        mu_labels = f"横向机制：{mu_descriptions[0]}；纵向机制：{mu_descriptions[1]}"
    elif mu_descriptions:
        mu_labels = mu_descriptions[0]
    else:
        mu_labels = "无"
    dataflow_label = _DATAFLOW_LABELS.get(plan.dataflow or "", "不适用")
    split_label = _SPLIT_LABELS.get(plan.split_dim, plan.split_dim)
    axis_label = (
        "逻辑 X 映射到物理横向，逻辑 Y 映射到物理纵向"
        if plan.axis_order == "xy" else
        "逻辑 X 映射到物理纵向，逻辑 Y 映射到物理横向"
    )
    route_labels = {
        "hamiltonian-shortest-path": "沿哈密顿环选择较短路径",
        "hamiltonian-open-path": "沿 Hamiltonian 排序开链邻移，不连接首尾",
        "hamiltonian-neighbor": "按哈密顿环邻接关系传递",
        "xy-path-aware": "使用路由感知的 XY 网格路径",
    }

    print(f"\n{'=' * 72}")
    print(f"案例：{workload_label}")
    print("— 选中的映射与调度方案 —")
    print(f"  并行策略 σ：{sigma_label}")
    print(f"  数据流：{dataflow_label}")
    print(f"  物理嵌入 Φ={plan.phi}：{phi_label}")
    print(f"  通信机制 μ：{mu_labels}")
    print(f"  集合通信算法：{_COLLECTIVE_ALGORITHM_LABELS.get(plan.collective_algorithm, plan.collective_algorithm)}")
    print(f"  切分维度：{split_label}")
    print(f"  分块粒度 g：{plan.tile} 个元素；部分集合通信数量 S：{plan.slices}")
    print(f"  轴映射顺序：{axis_label}（{plan.axis_order}）")
    print(f"  路由策略：{route_labels.get(plan.route_policy, plan.route_policy)}")

    print("— 性能与资源估算（解析模型，不是实机测量）—")
    print(f"  预计总耗时：{plan.total_time_s * 1e6:.3f} 微秒")
    print("  流水线分解（稳态值是每个中间分块的耗时；阶段间存在重叠）:")
    print(f"    前导阶段：{plan.prologue_s * 1e6:.3f} 微秒")
    print(f"    单个稳态分块：{plan.steady_s * 1e6:.3f} 微秒")
    print(f"    收尾阶段：{plan.epilogue_s * 1e6:.3f} 微秒")
    print(f"  其中计算：{plan.compute_time_s * 1e6:.3f} 微秒；通信：{plan.communication_time_s * 1e6:.3f} 微秒")
    print("  通信延迟分解：")
    print(f"    集合通信启动/同步：{plan.startup_time_s * 1e6:.3f} 微秒")
    print(f"    链路带宽传输：{plan.network_bandwidth_time_s * 1e6:.3f} 微秒")
    print(f"    每跳路由器延迟：{plan.per_hop_latency_time_s * 1e6:.3f} 微秒")
    print(f"    仲裁等待：{plan.arbitration_time_s * 1e6:.3f} 微秒 "
          f"（争用链路 {plan.contended_link_count} 条）")
    print(f"    反压等待：{plan.backpressure_time_s * 1e6:.3f} 微秒 "
          f"（缓冲溢出链路 {plan.backpressured_link_count} 条）")
    print(f"  等效带宽：整体口径 {plan.canonical_eq_bandwidth / 1e9:.2f} GB/s；阶段口径 {plan.phase_eq_bandwidth / 1e9:.2f} GB/s")
    print(f"  每颗芯片的计算量：{plan.compute_flops_per_die:.3e} FLOP")
    print(f"  每颗芯片的通信量：{_format_bytes(plan.communication_bytes_per_die)}")
    print(f"  每颗芯片的初始分片：{_format_bytes(plan.initial_memory_bytes_per_die)}")
    print(f"  每颗芯片的 SRAM 工作集：{_format_bytes(plan.working_set_bytes_per_die)}")
    print(f"  通信加权平均跳数：{plan.average_hops:.2f}；单条路径最大跳数：{plan.max_path_hops}；"
          f"串行关键步骤累计跳数：{plan.critical_hop_count}；"
          f"同步次数估算：{plan.sync_count}")
    print(f"  约束检查：{'通过' if plan.feasible else '未通过'}")

    if plan.schedule:
        print("— 调度过程示例（仅展示前 6 项）—")
        for event in plan.schedule[:6]:
            print(f"  - {_format_schedule_event(event)}")
    if plan.notes:
        print("— 补充说明 —")
        for note in plan.notes:
            print(f"  - {_translate_note(note)}")


def _print_sweep(workload: Workload, candidates: list[PlanEvaluation]) -> None:
    """用中文列出代价最低的候选方案，避免把 JSON 当作报告阅读。"""
    workload_label = _WORKLOAD_LABELS.get(workload.name, workload.name)
    print(f"\n案例：{workload_label}；共搜索 {len(candidates)} 个候选方案；按综合目标值排序")
    print("候选 | 物理映射 | 通信机制 | 集合通信算法 | 切分维度 | g | S | 总耗时 | 通信 | 启动 | 带宽 | 每跳 | 仲裁 | 反压 | 平均跳数 | 可行 (耗时单位：微秒)")
    print("-" * 220)
    for rank, plan in enumerate(sorted(candidates, key=lambda p: p.objective_s)[:10], 1):
        phi_text = "哈密顿环" if plan.phi == 1 else "网格双轴"
        mu_text = "/".join(
            "ρ旋转" if mechanism == "rho" else
            "π端点重排" if mechanism == "pi" else
            "ε通信切片"
            for mechanism in plan.mechanisms
        )
        split_text = _SPLIT_LABELS.get(plan.split_dim, plan.split_dim)
        algorithm_text = _COLLECTIVE_ALGORITHM_LABELS.get(
            plan.collective_algorithm, plan.collective_algorithm
        )
        print(
            f"{rank:>2} | Φ={plan.phi}（{phi_text}） | {mu_text} | {algorithm_text} | {split_text} | "
            f"{plan.tile} | {plan.slices} | {plan.total_time_s * 1e6:.3f} | "
            f"{plan.communication_time_s * 1e6:.3f} | "
            f"{plan.startup_time_s * 1e6:.3f} | "
            f"{plan.network_bandwidth_time_s * 1e6:.3f} | "
            f"{plan.per_hop_latency_time_s * 1e6:.3f} | "
            f"{plan.arbitration_time_s * 1e6:.3f} | "
            f"{plan.backpressure_time_s * 1e6:.3f} | {plan.average_hops:.2f} | "
            f"{'是' if plan.feasible else '否'}"
        )


def main(
    default_network_model: str = "v1",
    default_rows: int = 2,
    default_cols: int = 2,
) -> None:
    # Windows 在把输出重定向到文件或 Codex 日志时，可能默认使用 GBK。
    # 非交互输出统一使用 UTF-8，避免中文乱码；交互式终端沿用其自身编码。
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="运行内置示例（默认就是示例模式）")
    parser.add_argument("--sweep", action="store_true", help="以中文表格比较每个案例的候选方案")
    parser.add_argument("--json", action="store_true", help="输出供程序读取的 JSON（字段名保持英文）")
    parser.add_argument("--rows", type=int, default=default_rows, help="网格行数")
    parser.add_argument("--cols", type=int, default=default_cols, help="网格列数")
    args = parser.parse_args()
    mesh = Mesh(args.rows, args.cols, link_bw=1.0e12, startup_s=80e-9,
                peak_flops=131.072e12, sram_bytes=2 * 1024 * 1024, inflight_limit=8,
                network_model=default_network_model, per_hop_latency_s=2e-9,
                arbitration_latency_s=1e-9, link_buffer_bytes=64 * 1024,
                backpressure_latency_s=4e-9)
    if not args.json:
        print("MeshSlice 第四章原型：通信与计算重叠调度")
        print(f"网络估算模型：{mesh.network_model}")
        print(f"硬件网格：{mesh.rows} 行 × {mesh.cols} 列，共 {mesh.size} 颗芯片")
        print(f"链路带宽：横向 {mesh.bw_x / 1e9:.1f} GB/s，纵向 {mesh.bw_y / 1e9:.1f} GB/s；"
              f"单芯片峰值算力 {mesh.peak_flops / 1e12:.2f} TFLOP/s")
        if mesh.network_model == "v2":
            print(f"v2 假设：每跳 {mesh.per_hop_latency_s * 1e9:.1f} ns；"
                  f"每个额外争用流 {mesh.arbitration_latency_s * 1e9:.1f} ns；"
                  f"每链路缓冲 {mesh.link_buffer_bytes / 1024:.0f} KiB；"
                  f"每个缓冲窗口反压 {mesh.backpressure_latency_s * 1e9:.1f} ns")
    workloads = demo_workloads()
    results: list[dict[str, Any]] = []
    for workload in workloads:
        best, all_candidates = optimize(mesh, workload)
        if args.json:
            results.append({
                "workload": asdict(workload),
                "selected": asdict(best),
                "candidate_count": len(all_candidates),
                "candidate_summary": [p.short() for p in sorted(
                    all_candidates, key=lambda p: p.objective_s
                )[:8]],
            })
        elif args.sweep:
            _print_sweep(workload, all_candidates)
        else:
            _print_plan(mesh, workload, best)
    if args.json:
        print(json.dumps({"mesh": asdict(mesh), "results": results},
                         ensure_ascii=False, indent=2, default=str))

core = sys.modules[__name__]

Sigma = core.Sigma
Mu = core.Mu
Dataflow = core.Dataflow
CollectiveKind = core.CollectiveKind
Mesh = core.Mesh
Workload = core.Workload
Candidate = core.Candidate
Message = core.Message
PlanEvaluation = core.PlanEvaluation
NetworkTiming = core.NetworkTiming

_MECHANISMS = (Mu.RHO, Mu.PI, Mu.EPSILON)

# Extend the shared Chinese formatter with V3-specific plan and timeline words.
core._COLLECTIVE_ALGORITHM_LABELS.update({
    "v3_open_chain_neighbor_shift": "V3 开链邻移（按依赖与 GEMM 重叠）",
    "v3_ring_endpoint_reorder": "Hamiltonian 路径端点重排（π）",
    "v3_standard_ring": "标准单向 Ring（ε）",
    "v3_sparse_tidalmesh": "Sparse TidalMesh（稀疏潮汐）",
    "v3_two_stage_a2a": "两阶段行列 A2A",
    "v3_route_aware_collective": "路由感知端点通信",
    "v3_tp2d_axis_specific": "TP2D 逐轴集合通信与局部依赖重叠",
})
core._STAGE_LABELS.update({
    "v3_input_relay": "输入开链邻移",
    "v3_compute_ready": "本地依赖满足后的计算",
    "v3_output_relay": "输出部分和邻移",
})
core._ACTION_LABELS.update({
    "v3_rho_shift": "ρ：向相邻芯片转发子权重（开链，不回绕）",
    "v3_bidirectional": "ε：在当前一维开链上执行双向集合通信",
    "v3_endpoint_reorder": "π：按端点路由距离安排通信任务",
    "v3_compute_on_ready": "本芯片所需输入到齐后立即启动 GEMM",
    "v3_reduce_on_arrival": "本地部分结果就绪后开始规约分发",
})


def _axis_size(mesh: Mesh, axis: str, order: str) -> int:
    """Return the number of dies on one logical axis."""
    x, y, _bwx, _bwy = core._physical_shape(mesh, order)
    return x if axis == "x" else y


def _axis_label(axis: str, order: str) -> str:
    return core._axis_display_name(axis, order)


def generate_candidates_v3(mesh: Mesh, workload: Workload) -> list[Candidate]:
    """Generate V3 legal plans, including the full 2D mechanism cross product."""
    if workload.sigma == Sigma.TP1D:
        # Keep the V1/V2 search points, then add the documented Phi=1, pi row.
        # For personalized traffic this adds a ring-routed endpoint option next
        # to the existing Phi=2 row-column A2A candidate family.
        candidates = core.generate_candidates(mesh, workload)
        if core.hamiltonian_ring(mesh.rows, mesh.cols):
            dims = (workload.split_dim,) if workload.split_dim else ("m", "n", "k")
            for dim in dims:
                assert dim is not None
                for tile in core._tile_options(workload, dim):
                    candidates.append(Candidate(1, Mu.PI, None, dim, tile, 1, "xy", True))
        # TP1D with Phi=2 still has two independently selectable mesh-axis
        # mechanisms. The shared legacy generator only emitted diagonal pairs
        # (rho/rho, pi/pi, epsilon/epsilon), so add the six mixed pairs here.
        # Personalized A2A has its own two-stage traffic model and remains in
        # that dedicated candidate family.
        if workload.collective_kind != CollectiveKind.ALL_TO_ALL:
            axes = ("xy", "yx") if mesh.rows != mesh.cols else ("xy",)
            dims = (workload.split_dim,) if workload.split_dim else ("m", "n", "k")
            slices = core._slice_options(mesh, workload)
            for dim in dims:
                assert dim is not None
                for order in axes:
                    for mu_x, mu_y in product(_MECHANISMS, repeat=2):
                        if mu_x == mu_y:
                            continue  # The diagonal is already in the core set.
                        s_values = slices if Mu.EPSILON in (mu_x, mu_y) else [1]
                        for slice_count, tile in product(
                            s_values, core._tile_options(workload, dim)
                        ):
                            candidates.append(Candidate(
                                2, mu_x, mu_y, dim, tile, slice_count,
                                order, True,
                            ))
        return list(dict.fromkeys(candidates))

    if workload.sigma == Sigma.TP2D:
        assert workload.dataflow is not None
        # MeshSlice fixes Phi=2. Each axis gets its own independent mechanism;
        # an epsilon mechanism enables the S-slice search for that plan.
        split_dim = {
            Dataflow.OS: "m+n",
            Dataflow.IS: "k+n",
            Dataflow.WS: "m+k",
        }[workload.dataflow]
        orders = ("xy", "yx") if mesh.rows != mesh.cols else ("xy",)
        # TP2D GEMMs schedule tiles across all three matrix dimensions. Derive
        # tile candidates from the largest dimension, not the default M split
        # dimension: decode commonly has M=1 while N/K are several thousand,
        # and limiting the search to tiny tiles would miss efficient schedules.
        largest_gemm_dim = max(workload.m, workload.n, workload.k)
        tiles = sorted({
            min(largest_gemm_dim, tile)
            for tile in (32, 64, 128, 256, 512)
        })
        candidates: list[Candidate] = []
        for order, (mu_x, mu_y) in product(orders, product(_MECHANISMS, repeat=2)):
            slices = (core._slice_options(mesh, workload)
                      if Mu.EPSILON in (mu_x, mu_y) else [1])
            for slice_count, tile in product(slices, tiles):
                candidates.append(Candidate(
                    2, mu_x, mu_y, split_dim, tile, slice_count, order, True,
                ))
        return list(dict.fromkeys(candidates))

    # EP routing semantics are unchanged in V3.
    return core.generate_candidates(mesh, workload)


def _axis_phase_specs(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Describe the input and output collective performed on each TP2D axis."""
    x, y, _bwx, _bwy = core._physical_shape(mesh, candidate.axis_order)
    d = workload.element_bytes
    slices = candidate.slices

    if workload.dataflow == Dataflow.OS:
        # Output-stationary: both inputs are gathered on independent axes and
        # can progress concurrently before their GEMM tiles become runnable.
        input_specs = [
            {"axis": "x", "operation": CollectiveKind.ALL_GATHER,
             "bytes": (workload.m / x) * (workload.k / (y * slices)) * d},
            {"axis": "y", "operation": CollectiveKind.ALL_GATHER,
             "bytes": (workload.k / (x * slices)) * (workload.n / y) * d},
        ]
        return input_specs, []

    if workload.dataflow == Dataflow.IS:
        # Input-stationary: gather weights along Y, then scatter output partials
        # along X after each local GEMM dependency has completed.
        return ([{"axis": "y", "operation": CollectiveKind.ALL_GATHER,
                  "bytes": (workload.m / x) * (workload.n / (y * slices)) * d}],
                [{"axis": "x", "operation": CollectiveKind.REDUCE_SCATTER,
                  "bytes": (workload.k / (x * slices)) * (workload.n / y) * d}])

    # Weight-stationary: gather activations along X; scatter output partials Y.
    return ([{"axis": "x", "operation": CollectiveKind.ALL_GATHER,
              "bytes": (workload.m / (x * slices)) * (workload.n / y) * d}],
            [{"axis": "y", "operation": CollectiveKind.REDUCE_SCATTER,
              "bytes": (workload.m / x) * (workload.k / (y * slices)) * d}])


def _axis_round_count(mu: Mu, axis_size: int) -> int:
    """Count serialized steps: pi is endpoint work; rho/epsilon use line waves."""
    if axis_size <= 1:
        return 0
    return 1 if mu == Mu.PI else axis_size - 1


def _rho_axis_messages(
    mesh: Mesh,
    axis: str,
    order: str,
    local_bytes: float,
    operation: Any,
    first_round: int,
    phase_name: str,
) -> list[Message]:
    """Make explicit W_i/C_i neighbor relays on every open physical line."""
    messages: list[Message] = []
    groups = core._axis_groups(mesh, axis, order)
    axis_size = len(groups[0]) if groups else 1
    for group in groups:
        if operation == CollectiveKind.ALL_GATHER:
            # W_i starts at rank i and walks one edge per round in both legal
            # directions. The line ends are never connected to each other.
            for source_index in range(axis_size):
                for direction in (-1, 1):
                    current = source_index
                    distance = 0
                    while 0 <= current + direction < axis_size:
                        next_index = current + direction
                        messages.append(Message(
                            group[current], group[next_index], local_bytes,
                            first_round + distance, phase_name,
                            payload_id=f"W{source_index}",
                        ))
                        current = next_index
                        distance += 1
        else:
            # C_j denotes the partial output shard owned by rank j. Each
            # source's contribution follows adjacent links toward that owner.
            bytes_per_owner = local_bytes / axis_size
            for source_index in range(axis_size):
                for owner_index in range(axis_size):
                    if source_index == owner_index:
                        continue
                    direction = 1 if owner_index > source_index else -1
                    distance = abs(owner_index - source_index)
                    for hop in range(distance):
                        current = source_index + direction * hop
                        messages.append(Message(
                            group[current], group[current + direction], bytes_per_owner,
                            first_round + hop, phase_name,
                            payload_id=f"C{owner_index}",
                        ))
    return messages


def _axis_messages(
    mesh: Mesh,
    candidate: Candidate,
    spec: dict[str, Any],
    phase_name: str,
    first_round: int,
) -> tuple[list[Message], int]:
    """Build this axis's flows according to rho, pi, or epsilon semantics."""
    axis = str(spec["axis"])
    operation = spec["operation"]
    mu = candidate.mu_x if axis == "x" else candidate.mu_y
    assert mu is not None
    groups = core._axis_groups(mesh, axis, candidate.axis_order)
    axis_size = len(groups[0]) if groups else 1
    if axis_size <= 1:
        return [], 0

    if mu == Mu.PI:
        # π exposes endpoint tasks. Each pair uses the deterministic XY route;
        # ReduceScatter carries only the destination-owned output fragment.
        per_destination = float(spec["bytes"])
        if operation == CollectiveKind.REDUCE_SCATTER:
            per_destination /= axis_size
        messages = [
            Message(src, dst, per_destination, first_round,
                    f"pi_{phase_name}_{axis}")
            for group in groups for src in group for dst in group if src != dst
        ]
        return messages, 1

    if mu == Mu.RHO:
        # rho gets explicit subweight IDs so its dependency-driven relay is
        # visible as W0/W1/... in the printed timeline.
        return (_rho_axis_messages(
            mesh, axis, candidate.axis_order, float(spec["bytes"]), operation,
            first_round, f"rho_shift_{phase_name}_{axis}",
        ), axis_size - 1)

    flows, sync_count = core._bidirectional_axis_collective(
        mesh, axis, candidate.axis_order, float(spec["bytes"]), operation,
        first_round,
    )
    return ([replace(message, phase=f"epsilon_bidirectional_{phase_name}_{axis}")
             for message in flows], sync_count)


def _tp1d_phi2_phase_specs(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Expand one-dimensional TP into ordered, independently mapped mesh axes.

    For M/N sharding, the input shard is gathered first along Y and then X.
    For K sharding, partial output is reduce-scattered along X then Y and
    gathered back in reverse order. The protocol on each axis is selected by
    that axis's own mu value, so mixed pairs have distinct modeled costs.
    """
    if candidate.split_dim == "m":
        tensor_bytes = workload.m * workload.k * workload.element_bytes
    elif candidate.split_dim == "n":
        tensor_bytes = workload.k * workload.n * workload.element_bytes
    else:
        tensor_bytes = workload.m * workload.n * workload.element_bytes

    operation = workload.collective_kind
    if operation == CollectiveKind.AUTO:
        operation = (CollectiveKind.ALL_REDUCE if candidate.split_dim == "k"
                     else CollectiveKind.ALL_GATHER)
    if operation == CollectiveKind.ALL_TO_ALL:
        raise ValueError("TP1D Phi=2 A2A uses its dedicated personalized evaluator")

    slices = candidate.slices if Mu.EPSILON in (candidate.mu_x, candidate.mu_y) else 1
    per_slice_tensor = tensor_bytes / max(1, slices)
    input_specs: list[dict[str, Any]] = []
    output_specs: list[dict[str, Any]] = []
    input_rounds = 0
    output_rounds = 0

    def append_phase(
        specs: list[dict[str, Any]], axis: str, phase: str,
        phase_operation: CollectiveKind, payload_bytes: float,
        round_base: int,
    ) -> int:
        mu = candidate.mu_x if axis == "x" else candidate.mu_y
        assert mu is not None
        round_count = _axis_round_count(mu, _axis_size(mesh, axis, candidate.axis_order))
        specs.append({
            "axis": axis, "phase": phase, "operation": phase_operation,
            "bytes": payload_bytes, "mu": mu,
            "round_base": round_base, "round_count": round_count,
        })
        return round_count

    if operation == CollectiveKind.ALL_GATHER:
        # The first axis carries the original local shard. The second carries
        # the shard already assembled across the first axis.
        current_bytes = per_slice_tensor / mesh.size
        for axis in ("y", "x"):
            phase_rounds = append_phase(
                input_specs, axis, "input", CollectiveKind.ALL_GATHER,
                current_bytes, input_rounds,
            )
            input_rounds += phase_rounds
            current_bytes *= _axis_size(mesh, axis, candidate.axis_order)
    elif operation == CollectiveKind.REDUCE_SCATTER:
        current_bytes = per_slice_tensor
        for axis in ("x", "y"):
            phase_rounds = append_phase(
                output_specs, axis, "output", CollectiveKind.REDUCE_SCATTER,
                current_bytes, output_rounds,
            )
            output_rounds += phase_rounds
            current_bytes /= max(1, _axis_size(mesh, axis, candidate.axis_order))
    elif operation == CollectiveKind.ALL_REDUCE:
        # Hierarchical AllReduce = X/Y ReduceScatter followed by Y/X AllGather.
        current_bytes = per_slice_tensor
        for axis in ("x", "y"):
            phase_rounds = append_phase(
                output_specs, axis, "output", CollectiveKind.REDUCE_SCATTER,
                current_bytes, output_rounds,
            )
            output_rounds += phase_rounds
            current_bytes /= max(1, _axis_size(mesh, axis, candidate.axis_order))
        for axis in ("y", "x"):
            phase_rounds = append_phase(
                output_specs, axis, "output", CollectiveKind.ALL_GATHER,
                current_bytes, output_rounds,
            )
            output_rounds += phase_rounds
            current_bytes *= _axis_size(mesh, axis, candidate.axis_order)
    else:
        raise ValueError(f"Unsupported TP1D collective: {operation}")

    return input_specs, output_specs, input_rounds, output_rounds


def _tp1d_phi2_schedule(
    mesh: Mesh,
    candidate: Candidate,
    input_specs: list[dict[str, Any]],
    output_specs: list[dict[str, Any]],
    input_messages: list[Message],
    output_messages: list[Message],
) -> list[dict[str, Any]]:
    """Expose per-axis communication rounds and local compute dependencies."""
    timeline: list[tuple[int, int, dict[str, Any]]] = []
    for spec in input_specs:
        axis = str(spec["axis"])
        mu = spec["mu"]
        for round_index in range(int(spec["round_count"])):
            protocol_round = int(spec["round_base"]) + round_index
            flow_count = sum(
                message.protocol_round == protocol_round
                and message.phase is not None
                and message.phase.endswith(f"input_{axis}")
                for message in input_messages
            )
            timeline.append((protocol_round + 1, 0, {
                "stage": "v3_input_relay", "axis_name": _axis_label(axis, candidate.axis_order),
                "action": "v3_rho_shift" if mu == Mu.RHO else
                          "v3_endpoint_reorder" if mu == Mu.PI else "v3_bidirectional",
                "algorithm": mu.value, "round_index": round_index + 1,
                "ready_after_round": protocol_round + 1,
                "flows": flow_count, "wait_for": "previous_axis_or_neighbor_round",
                "dependency_scope": "该轴上的参与芯片",
                "overlap": "已满足本地输入依赖的 GEMM 可并行启动",
            }))

    for coord in mesh.coords():
        ready_round = 0
        for spec in input_specs:
            index, axis_size = _rank_axis_index(
                mesh, str(spec["axis"]), candidate.axis_order, coord
            )
            local_distance = (1 if spec["mu"] == Mu.PI else
                              max(index, axis_size - 1 - index))
            ready_round = max(
                ready_round, int(spec["round_base"]) + local_distance
            )
        timeline.append((ready_round, 1, {
            "stage": "v3_compute_ready", "coord": coord,
            "action": "v3_compute_on_ready", "ready_after_round": ready_round,
            "wait_for": "local_input_dependencies_ready" if input_specs
                        else "local_operand_ready",
            "dependency_scope": "this die only",
            "overlap": "其他芯片可继续进行后续轴通信",
        }))

    for spec in output_specs:
        axis = str(spec["axis"])
        mu = spec["mu"]
        for round_index in range(int(spec["round_count"])):
            protocol_round = int(spec["round_base"]) + round_index
            flow_count = sum(
                message.protocol_round == protocol_round
                and message.phase is not None
                and message.phase.endswith(f"output_{axis}")
                for message in output_messages
            )
            timeline.append((protocol_round + 1, 2, {
                "stage": "v3_output_relay", "axis_name": _axis_label(axis, candidate.axis_order),
                "action": "v3_reduce_on_arrival" if mu == Mu.RHO else
                          "v3_endpoint_reorder" if mu == Mu.PI else "v3_bidirectional",
                "algorithm": mu.value, "round_index": round_index + 1,
                "ready_after_round": protocol_round + 1,
                "flows": flow_count, "wait_for": "local_partial_result_ready",
                "dependency_scope": "each die independently",
                "overlap": "集合通信可与其他分块的 GEMM 重叠",
            }))

    timeline.sort(key=lambda item: (item[0], item[1]))
    schedule = []
    for _slot, _priority, event in timeline[:64]:
        event["seq"] = len(schedule)
        schedule.append(event)
    return schedule


def _evaluate_tp1d_phi2_v3(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> PlanEvaluation:
    """Evaluate TP1D Phi=2 using an independently modeled protocol per axis."""
    base_plan = core.evaluate_candidate(mesh, workload, candidate)
    input_specs, output_specs, input_syncs, output_syncs = (
        _tp1d_phi2_phase_specs(mesh, workload, candidate)
    )
    input_messages: list[Message] = []
    output_messages: list[Message] = []
    for spec in input_specs:
        flows, _ = _axis_messages(
            mesh, candidate, spec, "input", int(spec["round_base"])
        )
        input_messages.extend(flows)
    for spec in output_specs:
        flows, _ = _axis_messages(
            mesh, candidate, spec, "output", int(spec["round_base"])
        )
        output_messages.extend(flows)

    input_net = core._network_metrics(mesh, input_messages)
    output_net = core._network_metrics(mesh, output_messages)
    all_net = core._network_metrics(mesh, input_messages + output_messages)
    has_epsilon = Mu.EPSILON in (candidate.mu_x, candidate.mu_y)
    tiles = max(1, core.ceil_div(
        max(workload.m, workload.n, workload.k), candidate.tile
    ))
    units = max(candidate.slices if has_epsilon else 1, tiles)
    repeat = candidate.slices if has_epsilon else 1
    communication_instances = candidate.slices if has_epsilon else units
    input_rho_depth = max(
        (int(spec["round_base"]) + int(spec["round_count"])
         for spec in input_specs if spec["mu"] == Mu.RHO), default=0,
    )
    output_rho_depth = max(
        (int(spec["round_count"]) for spec in output_specs
         if spec["mu"] == Mu.RHO), default=0,
    )
    schedule = _tp1d_phi2_schedule(
        mesh, candidate, input_specs, output_specs,
        input_messages, output_messages,
    )
    return _pipeline_plan(
        mesh, workload, candidate, base_plan, input_net, output_net, all_net,
        input_syncs, output_syncs, units, repeat, communication_instances,
        input_rho_depth, output_rho_depth, schedule,
        "v3_tp1d_phi2_axis_specific", "axis-wise-open-line",
        [f"TP1D Φ=2 V3：X 轴 μ={candidate.mu_x.value}，Y 轴 μ={candidate.mu_y.value}",
         "TP1D Φ=2 V3：M/N 的 AllGather 按 Y→X 分阶段；K 的 AllReduce 按 X/Y ReduceScatter、Y/X AllGather"],
    )


def _build_tp2d_flows(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> tuple[list[Message], list[Message], list[dict[str, Any]],
           list[dict[str, Any]], int, int]:
    """Create one slice's input/output flows and their protocol dependencies."""
    input_specs, output_specs = _axis_phase_specs(mesh, workload, candidate)
    input_messages: list[Message] = []
    output_messages: list[Message] = []
    first_round = 0

    # OS axes are concurrent. IS/WS have one input axis, followed by one output
    # axis; the ReduceScatter round IDs start only after the input wave finishes.
    for spec in input_specs:
        axis = str(spec["axis"])
        mu = candidate.mu_x if axis == "x" else candidate.mu_y
        assert mu is not None
        spec["mu"] = mu
        spec["phase"] = "input"
        spec["round_base"] = 0
        spec["round_count"] = _axis_round_count(mu, _axis_size(mesh, axis, candidate.axis_order))
        flows, _syncs = _axis_messages(mesh, candidate, spec, "input", 0)
        input_messages.extend(flows)

    if workload.dataflow == Dataflow.OS:
        input_syncs = max((int(spec["round_count"]) for spec in input_specs), default=0)
    else:
        input_syncs = sum(int(spec["round_count"]) for spec in input_specs)
    first_round = input_syncs

    for spec in output_specs:
        axis = str(spec["axis"])
        mu = candidate.mu_x if axis == "x" else candidate.mu_y
        assert mu is not None
        spec["mu"] = mu
        spec["phase"] = "output"
        spec["round_base"] = first_round
        spec["round_count"] = _axis_round_count(mu, _axis_size(mesh, axis, candidate.axis_order))
        flows, _syncs = _axis_messages(mesh, candidate, spec, "output", first_round)
        output_messages.extend(flows)
        first_round += int(spec["round_count"])

    output_syncs = sum(int(spec["round_count"]) for spec in output_specs)
    return (input_messages, output_messages, input_specs, output_specs,
            input_syncs, output_syncs)


def _rank_axis_index(
    mesh: Mesh, axis: str, order: str, coord: tuple[int, int]
) -> tuple[int, int]:
    """Return this die's position and the line length for one axis."""
    for group in core._axis_groups(mesh, axis, order):
        if coord in group:
            return group.index(coord), len(group)
    raise AssertionError("mesh coordinate was not present in its axis groups")


def _local_gather_ready_round(
    mesh: Mesh, spec: dict[str, Any], order: str, coord: tuple[int, int]
) -> int:
    """Approximate when this die has received all shards required by its GEMM."""
    index, line_size = _rank_axis_index(mesh, str(spec["axis"]), order, coord)
    # In an open line, the farthest shard is at one of the two endpoints.
    # Interior dies can therefore compute before an endpoint has finished.
    return max(index, line_size - 1 - index)


def _tp2d_schedule(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    input_specs: list[dict[str, Any]],
    output_specs: list[dict[str, Any]],
    input_messages: list[Message],
    output_messages: list[Message],
    max_events: int = 64,
) -> list[dict[str, Any]]:
    """Build a dependency scoreboard; compute release is per die, not global."""
    schedule: list[dict[str, Any]] = []
    input_rounds = max((int(spec["round_count"]) for spec in input_specs), default=0)

    for slice_index in range(min(candidate.slices, 4)):
        timeline: list[tuple[int, int, dict[str, Any]]] = []

        # One event summarizes the links used in a given axis/round. Protocol
        # rounds sharing the same index are concurrent and receive the same
        # timeline slot even when they belong to separate physical axes.
        for spec in input_specs:
            axis = str(spec["axis"])
            mu = spec["mu"]
            phase_prefix = "rho_shift" if mu == Mu.RHO else (
                "pi_input" if mu == Mu.PI else "epsilon_bidirectional_input"
            )
            for round_index in range(int(spec["round_count"])):
                protocol_round = int(spec["round_base"]) + round_index
                round_flows = [
                    message for message in input_messages
                    if message.protocol_round == protocol_round
                    and message.phase is not None
                    and message.phase.endswith(f"input_{axis}")
                ]
                flow_count = len(round_flows)
                payloads = sorted({message.payload_id for message in round_flows
                                   if message.payload_id is not None})
                action = ("v3_rho_shift" if mu == Mu.RHO else
                          "v3_endpoint_reorder" if mu == Mu.PI else
                          "v3_bidirectional")
                event = {
                    "stage": "v3_input_relay", "slice": slice_index,
                    "axis_name": _axis_label(axis, candidate.axis_order),
                    "action": action, "algorithm": mu.value,
                    "round_index": round_index + 1,
                    "ready_after_round": round_index + 1,
                    "flows": flow_count,
                    "payloads": payloads,
                    "wait_for": "local_operand_ready" if round_index == 0
                                else "previous_neighbor_transfer",
                    "dependency_scope": "neighbor link",
                    "overlap": "本轮转发可与已就绪芯片的 GEMM 重叠",
                }
                timeline.append((round_index + 1, 0, event))

        # Release each die's GEMM as soon as all of its own input-axis shards
        # arrive. No event waits for the slowest unrelated die in the mesh.
        for coord in mesh.coords():
            ready_round = max(
                (_local_gather_ready_round(mesh, spec, candidate.axis_order, coord)
                 for spec in input_specs), default=0,
            )
            event = {
                "stage": "v3_compute_ready", "slice": slice_index,
                "coord": coord, "action": "v3_compute_on_ready",
                "ready_after_round": ready_round,
                "wait_for": "local_input_dependencies_ready",
                "dependency_scope": "this die only",
                "overlap": "可与其他芯片的后续邻移并行",
            }
            timeline.append((ready_round, 1, event))

        # Output reductions are launched when each chip's partial output exists.
        # Their event dependencies are local; the model does not add a global
        # post-GEMM barrier before the first output link can become active.
        for spec in output_specs:
            axis = str(spec["axis"])
            mu = spec["mu"]
            phase_base = int(spec["round_base"])
            action = ("v3_rho_shift" if mu == Mu.RHO else
                      "v3_endpoint_reorder" if mu == Mu.PI else
                      "v3_bidirectional")
            for round_index in range(int(spec["round_count"])):
                protocol_round = phase_base + round_index
                round_flows = [
                    message for message in output_messages
                    if message.protocol_round == protocol_round
                    and message.phase is not None
                    and message.phase.endswith(f"output_{axis}")
                ]
                flow_count = len(round_flows)
                payloads = sorted({message.payload_id for message in round_flows
                                   if message.payload_id is not None})
                event = {
                    "stage": "v3_output_relay", "slice": slice_index,
                    "axis_name": _axis_label(axis, candidate.axis_order),
                    "action": "v3_reduce_on_arrival" if mu == Mu.RHO else action,
                    "algorithm": mu.value,
                    "round_index": round_index + 1,
                    "ready_after_round": input_rounds + round_index + 1,
                    "flows": flow_count,
                    "payloads": payloads,
                    "wait_for": "local_partial_result_ready",
                    "dependency_scope": "each die independently",
                    "overlap": "本地规约转发可与其他切片的 GEMM 重叠",
                }
                timeline.append((input_rounds + round_index + 1, 2, event))

        timeline.sort(key=lambda item: (item[0], item[1]))
        for _slot, _priority, event in timeline:
            event["seq"] = len(schedule)
            schedule.append(event)
            if len(schedule) >= max_events:
                return schedule
    return schedule


def _open_line_collective(
    line: Sequence[tuple[int, int]],
    local_bytes: float,
    operation: Any,
    first_round: int,
    phase: str,
) -> list[Message]:
    """Propagate AG shards or RS partials on a linearized Hamiltonian path.

    The path visits every die using physical neighbor links, but deliberately
    omits the final-to-first edge. This keeps V3 rho semantics open-chain even
    when Phi=1 supplies a Hamiltonian ordering for assigning participants.
    """
    line_size = len(line)
    if line_size <= 1:
        return []
    messages: list[Message] = []
    if operation == CollectiveKind.ALL_GATHER:
        for source_index in range(line_size):
            for direction in (-1, 1):
                current = source_index
                distance = 0
                while 0 <= current + direction < line_size:
                    next_index = current + direction
                    messages.append(Message(
                        line[current], line[next_index], local_bytes,
                        first_round + distance, phase,
                        payload_id=f"W{source_index}",
                    ))
                    current = next_index
                    distance += 1
    else:  # ReduceScatter: source partials travel to each output owner.
        bytes_per_owner = local_bytes / line_size
        for source_index in range(line_size):
            for owner_index in range(line_size):
                if source_index == owner_index:
                    continue
                direction = 1 if owner_index > source_index else -1
                distance = abs(owner_index - source_index)
                for hop in range(distance):
                    current = source_index + direction * hop
                    messages.append(Message(
                        line[current], line[current + direction], bytes_per_owner,
                        first_round + hop, phase,
                        payload_id=f"C{owner_index}",
                    ))
    return messages


def _tp1d_phi1_rho_flows(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> tuple[list[Message], list[Message], int, int, list[dict[str, Any]]]:
    """Build TP1D/Phi=1 rho traffic on an open Hamiltonian neighbor path."""
    line = core.hamiltonian_path(mesh.rows, mesh.cols)
    p = mesh.size
    d = workload.element_bytes
    if candidate.split_dim == "m":
        tensor_bytes = workload.m * workload.k * d
    elif candidate.split_dim == "n":
        tensor_bytes = workload.k * workload.n * d
    else:
        tensor_bytes = workload.m * workload.n * d

    operation = workload.collective_kind
    if operation == CollectiveKind.AUTO:
        operation = (CollectiveKind.ALL_REDUCE if candidate.split_dim == "k"
                     else CollectiveKind.ALL_GATHER)
    stages: list[tuple[Any, str]]
    if operation == CollectiveKind.ALL_REDUCE:
        stages = [(CollectiveKind.REDUCE_SCATTER, "output"),
                  (CollectiveKind.ALL_GATHER, "output")]
    else:
        stage = "output" if candidate.split_dim == "k" else "input"
        stages = [(operation, stage)]

    input_messages: list[Message] = []
    output_messages: list[Message] = []
    specs: list[dict[str, Any]] = []
    syncs_in = 0
    syncs_out = 0
    round_base = 0
    for stage_index, (stage_op, stage) in enumerate(stages):
        if stage_op == CollectiveKind.ALL_GATHER:
            bytes_per_rank = tensor_bytes / p
        else:
            bytes_per_rank = tensor_bytes
        phase_name = f"rho_{stage}_{stage_index}"
        flows = _open_line_collective(
            line, bytes_per_rank, stage_op, round_base, phase_name
        )
        if stage == "input":
            input_messages.extend(flows)
            syncs_in += max(0, p - 1)
        else:
            output_messages.extend(flows)
            syncs_out += max(0, p - 1)
        specs.append({"operation": stage_op, "phase": stage,
                      "phase_name": phase_name, "round_base": round_base,
                      "round_count": max(0, p - 1)})
        round_base += max(0, p - 1)
    return input_messages, output_messages, syncs_in, syncs_out, specs


def _open_line_rho_schedule(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    input_specs: list[dict[str, Any]],
    output_specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Make TP1D/Phi=1 rho's no-wrap shift and compute dependencies visible."""
    line = core.hamiltonian_path(mesh.rows, mesh.cols)
    schedule: list[dict[str, Any]] = []
    input_rounds = max((int(spec["round_count"]) for spec in input_specs), default=0)
    for round_index in range(input_rounds):
        schedule.append({
            "seq": len(schedule), "stage": "v3_input_relay",
            "axis_name": "Hamiltonian 开链",
            "action": "v3_rho_shift", "algorithm": "rho",
            "round_index": round_index + 1,
            "ready_after_round": round_index + 1,
            "wait_for": "previous_neighbor_transfer" if round_index else "local_operand_ready",
            "dependency_scope": "neighbor link",
            "overlap": "本轮邻移可与已就绪参与者的 GEMM 重叠",
        })
    for coord in line:
        index = line.index(coord)
        ready = max(index, len(line) - 1 - index) if input_specs else 0
        schedule.append({
            "seq": len(schedule), "stage": "v3_compute_ready", "coord": coord,
            "action": "v3_compute_on_ready", "ready_after_round": ready,
            "wait_for": "local_input_dependencies_ready" if input_specs
                        else "local_operand_ready",
            "dependency_scope": "this die only",
            "overlap": "可与开链上的后续子权重邻移并行",
        })
    for spec in output_specs:
        for round_index in range(int(spec["round_count"])):
            action = ("v3_reduce_on_arrival"
                      if spec["operation"] == CollectiveKind.REDUCE_SCATTER
                      else "v3_rho_shift")
            schedule.append({
                "seq": len(schedule), "stage": "v3_output_relay",
                "axis_name": "Hamiltonian 开链",
                "action": action,
                "algorithm": f"rho_{spec['operation'].value}",
                "round_index": round_index + 1,
                "ready_after_round": int(spec["round_base"]) + round_index + 1,
                "wait_for": "local_partial_result_ready",
                "dependency_scope": "each die independently",
                "overlap": "可与后续 GEMM 分块重叠",
            })
    return schedule


def _pipeline_plan(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    base_plan: PlanEvaluation,
    input_net: NetworkTiming,
    output_net: NetworkTiming,
    all_net: NetworkTiming,
    input_syncs_per_unit: int,
    output_syncs_per_unit: int,
    pipeline_units: int,
    network_repeat: int,
    communication_instances: int,
    input_rho_depth: int,
    output_rho_depth: int,
    schedule: list[dict[str, Any]],
    algorithm: str,
    route_policy: str,
    extra_notes: Optional[list[str]] = None,
) -> PlanEvaluation:
    """Combine dependency-ready input, GEMM, and output stages into a pipeline."""
    p = mesh.size
    units = max(1, pipeline_units)
    compute_unit = base_plan.compute_time_s / units
    # Epsilon templates describe one slice, while rho/pi templates describe
    # the complete tensor. Spread the communication instances over the larger
    # of the S slices and g-sized GEMM chunks so local GEMM can start early.
    repeat = max(1, network_repeat)
    comm_instances = max(1, communication_instances)
    input_network_unit = input_net.total_s * repeat / units
    output_network_unit = output_net.total_s * repeat / units
    input_startup_unit = input_syncs_per_unit * comm_instances * mesh.startup_s / units
    output_startup_unit = output_syncs_per_unit * comm_instances * mesh.startup_s / units
    input_comm_unit = input_network_unit + input_startup_unit
    output_comm_unit = output_network_unit + output_startup_unit

    # rho can run useful GEMM work as soon as local input dependencies arrive.
    # Approximate the hidden portion as one compute chunk per interior relay
    # step, capped by the actual communication stage duration.
    input_hidden = min(input_comm_unit,
                       max(0, input_rho_depth - 1) * compute_unit)
    output_hidden = min(output_comm_unit,
                        max(0, output_rho_depth - 1) * compute_unit)
    visible_input = input_comm_unit - input_hidden
    visible_output = output_comm_unit - output_hidden

    prologue = visible_input
    steady = max(visible_input, compute_unit, visible_output)
    # The final slice still has to finish its GEMM and any output collective.
    epilogue = compute_unit + visible_output
    total = prologue + max(0, units - 1) * steady + epilogue

    startup_time = ((input_syncs_per_unit + output_syncs_per_unit)
                    * mesh.startup_s * comm_instances)
    communication_time = ((input_net.total_s + output_net.total_s) * repeat
                           + startup_time)
    bandwidth_time = (input_net.bandwidth_s + output_net.bandwidth_s) * repeat
    hop_time = (input_net.per_hop_s + output_net.per_hop_s) * repeat
    arbitration_time = (input_net.arbitration_s + output_net.arbitration_s) * repeat
    backpressure_time = (input_net.backpressure_s + output_net.backpressure_s) * repeat
    comm_bytes = (input_net.total_bytes + output_net.total_bytes) * repeat / p
    avg_hops = (
        (input_net.average_hops * input_net.total_bytes
         + output_net.average_hops * output_net.total_bytes)
        / max(1e-30, input_net.total_bytes + output_net.total_bytes)
    )
    phase_eq_bw = comm_bytes / max(1e-30, (input_net.total_s + output_net.total_s) * repeat)

    sync_count = (input_syncs_per_unit + output_syncs_per_unit) * comm_instances
    complexity = sync_count / max(1, mesh.inflight_limit)
    active_directions = 4 if mesh.rows > 1 and mesh.cols > 1 else 2
    port_util = active_directions / 4.0
    objective = total * (1.0 + 0.12 * complexity / (1.0 + complexity)
                         + 0.08 * (1.0 - port_util))
    # Long GEMMs can have more tile waves than the on-chip queue depth. They
    # remain schedulable; only the live tile working set must fit in SRAM.
    feasible = base_plan.working_set_bytes_per_die <= mesh.sram_bytes

    notes = list(base_plan.notes)
    notes.append("V3：rho 只沿开链相邻链路邻移，不存在末端回绕")
    notes.append("V3：每颗芯片在本地输入依赖满足后即可启动 GEMM，不等待全网屏障")
    if input_rho_depth or output_rho_depth:
        notes.append("V3：ρ 邻移轮次与 GEMM 分块按依赖关系估算重叠")
    if extra_notes:
        notes.extend(extra_notes)

    return replace(
        base_plan,
        collective_algorithm=algorithm,
        route_policy=route_policy,
        total_time_s=total,
        prologue_s=prologue,
        steady_s=steady,
        epilogue_s=epilogue,
        communication_time_s=communication_time,
        startup_time_s=startup_time,
        network_bandwidth_time_s=bandwidth_time,
        per_hop_latency_time_s=hop_time,
        arbitration_time_s=arbitration_time,
        backpressure_time_s=backpressure_time,
        communication_bytes_per_die=comm_bytes,
        average_hops=avg_hops,
        max_path_hops=all_net.max_path_hops,
        critical_hop_count=(input_net.critical_hops + output_net.critical_hops) * repeat,
        contended_link_count=all_net.contended_links,
        backpressured_link_count=all_net.backpressured_links,
        sync_count=sync_count,
        phase_eq_bandwidth=phase_eq_bw,
        objective_s=objective,
        feasible=feasible,
        notes=notes,
        schedule=schedule,
    )


def _evaluate_tp2d_v3(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> PlanEvaluation:
    """Evaluate a TP2D plan with axis-local protocols and local readiness."""
    base_plan = core.evaluate_candidate(mesh, workload, candidate)
    input_messages, output_messages, input_specs, output_specs, input_syncs, output_syncs = (
        _build_tp2d_flows(mesh, workload, candidate)
    )
    input_net = core._network_metrics(mesh, input_messages)
    output_net = core._network_metrics(mesh, output_messages)
    all_messages = input_messages + output_messages
    all_net = core._network_metrics(mesh, all_messages)

    has_epsilon = Mu.EPSILON in (candidate.mu_x, candidate.mu_y)
    gemm_tiles = max(1, core.ceil_div(
        max(workload.m, workload.n, workload.k), candidate.tile
    ))
    units = max(candidate.slices if has_epsilon else 1, gemm_tiles)
    repeat = candidate.slices if has_epsilon else 1
    communication_instances = candidate.slices if has_epsilon else units
    input_rho_depth = max(
        (int(spec["round_count"]) for spec in input_specs if spec["mu"] == Mu.RHO),
        default=0,
    )
    output_rho_depth = max(
        (int(spec["round_count"]) for spec in output_specs if spec["mu"] == Mu.RHO),
        default=0,
    )
    schedule = _tp2d_schedule(
        mesh, workload, candidate, input_specs, output_specs,
        input_messages, output_messages,
    )
    return _pipeline_plan(
        mesh, workload, candidate, base_plan, input_net, output_net, all_net,
        input_syncs, output_syncs, units, repeat, communication_instances,
        input_rho_depth, output_rho_depth, schedule,
        "v3_tp2d_axis_specific", "axis-wise-open-line",
        [f"TP2D V3：X 轴 μ={candidate.mu_x.value}，Y 轴 μ={candidate.mu_y.value}",
         "TP2D V3：OS 两轴 AllGather 并行；IS/WS 先输入 AllGather，再输出 ReduceScatter"],
    )


def _evaluate_tp1d_phi1_rho_v3(
    mesh: Mesh, workload: Workload, candidate: Candidate
) -> PlanEvaluation:
    """Use an open Hamiltonian path for Phi=1 rho instead of closing the loop."""
    base_plan = core.evaluate_candidate(mesh, workload, candidate)
    input_messages, output_messages, syncs_in, syncs_out, specs = _tp1d_phi1_rho_flows(
        mesh, workload, candidate
    )
    input_net = core._network_metrics(mesh, input_messages)
    output_net = core._network_metrics(mesh, output_messages)
    all_net = core._network_metrics(mesh, input_messages + output_messages)
    dim = workload.dim_size(candidate.split_dim)
    units = max(1, core.ceil_div(dim, candidate.tile))
    schedule = _open_line_rho_schedule(
        mesh, workload, candidate,
        [spec for spec in specs if spec["phase"] == "input"],
        [spec for spec in specs if spec["phase"] == "output"],
    )
    return _pipeline_plan(
        mesh, workload, candidate, base_plan, input_net, output_net, all_net,
        syncs_in, syncs_out, units, 1, units,
        max((int(s["round_count"]) for s in specs
             if s["phase"] == "input"), default=0),
        max((int(s["round_count"]) for s in specs
             if s["phase"] == "output"), default=0),
        schedule, "v3_open_chain_neighbor_shift", "hamiltonian-open-path",
    )


def _evaluate_tp1d_phi1_pi_a2a_v3(
    mesh: Mesh, workload: Workload, candidate: Candidate, use_p95: bool
) -> PlanEvaluation:
    """Evaluate personalized TP1D A2A with pi endpoints routed on the ring."""
    cycle = core.hamiltonian_ring(mesh.rows, mesh.cols)
    if cycle is None:
        raise ValueError("Phi=1 pi requires a valid Hamiltonian ring mapping")
    base_plan = core.evaluate_candidate(mesh, workload, candidate, use_p95=use_p95)
    payload = (workload.payload_p95_bytes if use_p95 and workload.payload_p95_bytes
               else workload.payload_bytes)
    if payload <= 0:
        payload = workload.m * workload.k * workload.element_bytes / mesh.size
    bytes_per_peer = payload / max(1, mesh.size - 1)
    messages = [
        Message(src, dst, bytes_per_peer, 0, "phi1_pi_personalized_a2a")
        for src in mesh.coords() for dst in mesh.coords() if src != dst
    ]
    all_net = core._network_metrics(mesh, messages, cycle)
    zero_net = replace(
        all_net, total_s=0.0, bandwidth_s=0.0, per_hop_s=0.0,
        arbitration_s=0.0, backpressure_s=0.0, total_bytes=0.0,
        average_hops=0.0, max_path_hops=0, critical_hops=0,
        active_links=0, contended_links=0, backpressured_links=0,
    )
    pipeline_units = max(1, core.ceil_div(
        workload.dim_size(candidate.split_dim), candidate.tile
    ))
    syncs = max(1, mesh.size - 1)
    is_output = candidate.split_dim == "k"
    schedule: list[dict[str, Any]] = []
    ordered = sorted(
        messages,
        key=lambda message: len(core._ring_route(cycle, message.src, message.dst)) - 1,
        reverse=is_output,
    )
    for sequence, message in enumerate(ordered[:64]):
        route = core._ring_route(cycle, message.src, message.dst)
        schedule.append({
            "seq": sequence, "stage": "endpoint_reorder",
            "src": message.src, "dst": message.dst,
            "bytes": message.nbytes, "hops": len(route) - 1,
            "route": route, "action": "far_first" if is_output else "near_first",
            "algorithm": "π ring endpoint A2A",
        })
    return _pipeline_plan(
        mesh, workload, candidate, base_plan,
        zero_net if is_output else all_net,
        all_net if is_output else zero_net,
        all_net, 0 if is_output else syncs, syncs if is_output else 0,
        pipeline_units, 1, pipeline_units, 0, 0, schedule,
        "v3_ring_endpoint_reorder", "hamiltonian-shortest-path",
        ["V3：个性化 A2A 使用 Φ=1 的环路径端点重排 π"],
    )


def _v3_algorithm(workload: Workload, candidate: Candidate) -> str:
    """Give every V3 candidate an explicit, reportable collective name."""
    if workload.sigma == Sigma.TP2D:
        return "v3_tp2d_axis_specific"
    if workload.sigma == Sigma.TP1D and candidate.phi == 2:
        return "v3_tp1d_phi2_axis_specific"
    if workload.sigma == Sigma.EP:
        if candidate.phi == 1:
            return {
                Mu.RHO: "v3_ep_open_chain_a2a",
                Mu.PI: "v3_ep_ring_endpoint_a2a",
                Mu.EPSILON: "v3_ep_sliced_ring_a2a",
            }[candidate.mu_x]
        if Mu.EPSILON in (candidate.mu_x, candidate.mu_y):
            return "v3_ep_two_stage_a2a"
        if Mu.RHO in (candidate.mu_x, candidate.mu_y):
            return "v3_ep_neighbor_relay_a2a"
        return "v3_ep_route_aware_a2a"
    if workload.sigma == Sigma.TP1D:
        if candidate.mu_x == Mu.RHO:
            return "v3_open_chain_neighbor_shift"
        if candidate.phi == 1 and candidate.mu_x == Mu.PI:
            return "v3_ring_endpoint_reorder"
        if candidate.phi == 1 and candidate.mu_x == Mu.EPSILON:
            return "v3_standard_ring"
        if candidate.phi == 2 and candidate.mu_x == Mu.EPSILON:
            if workload.collective_kind == CollectiveKind.ALL_TO_ALL:
                return "v3_two_stage_a2a"
            return "v3_sparse_tidalmesh"
        if candidate.mu_x == Mu.PI:
            return "v3_endpoint_reorder"
    return "v3_route_aware_collective"


def evaluate_candidate_v3(
    mesh: Mesh,
    workload: Workload,
    candidate: Candidate,
    *,
    use_p95: bool = False,
) -> PlanEvaluation:
    """Evaluate a V3 candidate, specializing TP2D and open-chain rho plans."""
    if workload.sigma == Sigma.TP2D:
        return _evaluate_tp2d_v3(mesh, workload, candidate)
    if (workload.sigma == Sigma.TP1D and candidate.phi == 2
            and workload.collective_kind != CollectiveKind.ALL_TO_ALL):
        return _evaluate_tp1d_phi2_v3(mesh, workload, candidate)
    if (workload.sigma == Sigma.TP1D and candidate.phi == 1
            and candidate.mu_x == Mu.RHO):
        return _evaluate_tp1d_phi1_rho_v3(mesh, workload, candidate)
    if (workload.sigma == Sigma.TP1D and candidate.phi == 1
            and candidate.mu_x == Mu.PI
            and workload.collective_kind == CollectiveKind.ALL_TO_ALL):
        return _evaluate_tp1d_phi1_pi_a2a_v3(mesh, workload, candidate, use_p95)

    plan = core.evaluate_candidate(mesh, workload, candidate, use_p95=use_p95)
    algorithm = _v3_algorithm(workload, candidate)
    route_policy = plan.route_policy
    if candidate.phi == 1 and candidate.mu_x == Mu.PI:
        route_policy = "hamiltonian-shortest-path"
    notes = list(plan.notes)
    if workload.sigma == Sigma.TP1D and candidate.phi == 2 and candidate.mu_x == Mu.RHO:
        notes.append("V3：ρ 是二维 Mesh 开链上的邻接数据移位，不是环形 AllReduce")
    if workload.sigma == Sigma.TP1D and candidate.phi == 1 and candidate.mu_x == Mu.PI:
        notes.append("V3：Φ=1 的 π 将远端通信端点沿 Hamiltonian 路径排序")
    return replace(plan, collective_algorithm=algorithm,
                   route_policy=route_policy, notes=notes)


def optimize_v3(
    mesh: Mesh, workload: Workload
) -> tuple[PlanEvaluation, list[PlanEvaluation]]:
    """Search V3 candidates and retain the mean/p95 check for dynamic traffic."""
    candidates = [evaluate_candidate_v3(mesh, workload, candidate)
                  for candidate in generate_candidates_v3(mesh, workload)]
    feasible = [plan for plan in candidates if plan.feasible]
    if not feasible:
        raise RuntimeError("V3 没有满足本地 SRAM 工作集约束的候选方案")

    has_p95 = workload.payload_p95_bytes > 0 and (
        workload.sigma == Sigma.EP
        or workload.collective_kind == CollectiveKind.ALL_TO_ALL
    )
    if not has_p95:
        return min(feasible, key=lambda plan: plan.objective_s), candidates

    threshold = min(plan.objective_s for plan in feasible) * 1.25
    shortlist = [plan for plan in feasible if plan.objective_s <= threshold]
    robust_scores: list[tuple[float, PlanEvaluation]] = []
    for plan in shortlist:
        candidate = Candidate(
            plan.phi, Mu(plan.mechanisms[0]),
            Mu(plan.mechanisms[1]) if len(plan.mechanisms) > 1 else None,
            plan.split_dim, plan.tile, plan.slices, plan.axis_order, True,
        )
        p95_plan = evaluate_candidate_v3(mesh, workload, candidate, use_p95=True)
        robust_scores.append((max(plan.objective_s, p95_plan.objective_s), plan))
    selected = min(robust_scores, key=lambda pair: pair[0])[1]
    selected.notes.append("V3 方案经过平均流量与 p95 高分位流量复核")
    return selected, candidates


def _v3_demo_workloads() -> list[Workload]:
    """Use the shared six workload examples, which include personalized A2A."""
    return core.demo_workloads()


def main() -> None:
    """Run V3; this script fixes the latency model and has no version switch."""
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="运行六个中文示例")
    parser.add_argument("--sweep", action="store_true", help="显示候选方案排名")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--rows", type=int, default=4, help="网格行数")
    parser.add_argument("--cols", type=int, default=4, help="网格列数")
    args = parser.parse_args()

    mesh = Mesh(args.rows, args.cols, link_bw=1.0e12, startup_s=80e-9,
                peak_flops=131.072e12, sram_bytes=2 * 1024 * 1024,
                inflight_limit=8, network_model="v2", per_hop_latency_s=2e-9,
                arbitration_latency_s=1e-9, link_buffer_bytes=64 * 1024,
                backpressure_latency_s=4e-9)
    workloads = _v3_demo_workloads()
    if not args.json:
        print("MeshSlice 第四章原型 V3：逐维机制搜索与开链邻移重叠")
        print(f"硬件网格：{mesh.rows} 行 × {mesh.cols} 列，共 {mesh.size} 颗芯片")
        print("V3 规则：ρ=开链邻移；TP2D 搜索 ρ/π/ε 的九种 X/Y 组合；"
              "每颗芯片在本地依赖满足后即可开始计算。")
        print("网络估算：V3 带宽、每跳、仲裁与反压；数值是解析假设。")

    results: list[dict[str, Any]] = []
    for workload in workloads:
        best, candidates = optimize_v3(mesh, workload)
        if args.json:
            results.append({
                "workload": asdict(workload),
                "selected": asdict(best),
                "candidate_count": len(candidates),
                "candidate_summary": [plan.short() for plan in sorted(
                    candidates, key=lambda plan: plan.objective_s
                )[:12]],
            })
        elif args.sweep:
            core._print_sweep(workload, candidates)
        else:
            core._print_plan(mesh, workload, best)

    if args.json:
        print(json.dumps({"version": "v3", "mesh": asdict(mesh), "results": results},
                         ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
