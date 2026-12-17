"""Fluid replay of competing core, SRAM, DTE, and 4x4 NoC work.

This is a topology/resource estimate, not a cycle-accurate implementation of
Section 5 of WiGHT.  Each active transfer gets a max-min fair rate on its
directed XY route.  Compute jobs consume PE and SRAM service concurrently.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from native_fluid import run as native_run

NOC_BPS = 256e9
DTE_BPS = 256e9
SRAM_BPS_PER_CORE = 1e12
FLOPS_PER_SRAM_BYTE = 72.0  # 128x512x256 BF16 tile, including output traffic
INTRA_DIE_BARRIER_S = 150e-9  # assumed 16-core sync, separate from inter-die startup


@dataclass(frozen=True)
class Replay:
    mode: str
    time_s: float
    max_noc_link_bytes: float
    max_dte_bytes: float
    max_sram_bytes: float
    flow_count: int


def _xy(a: int, b: int, cols: int = 4) -> tuple[str, ...]:
    x, y = a % cols, a // cols
    bx, by = b % cols, b // cols
    path = []
    while x != bx:
        nx = x + (1 if bx > x else -1)
        path.append(f"noc:{y * cols + x}>{y * cols + nx}")
        x = nx
    while y != by:
        ny = y + (1 if by > y else -1)
        path.append(f"noc:{y * cols + x}>{ny * cols + x}")
        y = ny
    return tuple(path)


def _transfer(flows: list[tuple[float, tuple[str, ...]]], amount: float,
              source: int, target: int, cols: int = 4) -> None:
    if amount <= 0:
        return
    resources = set(_xy(source, target, cols))
    resources.update((f"dte:{source}", f"dte:{target}",
                      f"sram:{source}", f"sram:{target}"))
    flows.append((amount, tuple(sorted(resources))))


TRANSIT_PORT_CORES = {
    "W": (0, 4, 8, 12), "E": (3, 7, 11, 15),
    "N": (0, 1, 2, 3), "S": (12, 13, 14, 15),
}


def _transit(flows: list[tuple[float, tuple[str, ...]]],
             amount: float, ingress: str, egress: str, rows: int = 4, cols: int = 4) -> None:
    """Forward D2D traffic through four NoC lanes, without endpoint DMA."""
    if amount <= 0:
        return
    ports = {"W": tuple(r*cols for r in range(rows)),
             "E": tuple(r*cols+cols-1 for r in range(rows)),
             "N": tuple(range(cols)), "S": tuple((rows-1)*cols+c for c in range(cols))}
    if ingress not in ports or egress not in ports:
        raise ValueError("invalid wafer transit port")
    for lane, (source, target) in enumerate(zip(
            ports[ingress], ports[egress])):
        resources = set(_xy(source, target, cols))
        resources.update((f"noc:port:{ingress}:{lane}:in",
                          f"noc:port:{egress}:{lane}:out"))
        flows.append((amount / min(len(ports[ingress]), len(ports[egress])), tuple(sorted(resources))))


def _fair_rates(active: list[int], flows: list[tuple[float, tuple[str, ...]]],
                capacity: dict[str, float]) -> dict[int, float]:
    """Progressive filling with frozen flows on each saturated resource."""
    residual = capacity.copy()
    unfrozen = set(active)
    rates = {i: 0.0 for i in active}
    while unfrozen:
        incidence = {key: [i for i in unfrozen if key in flows[i][1]]
                     for key in residual}
        steps = [(residual[key] / len(indices), key)
                 for key, indices in incidence.items() if indices]
        if not steps:
            raise AssertionError("flow without a resource")
        step = max(0.0, min(value for value, _ in steps))
        for i in unfrozen:
            rates[i] += step
        for key, indices in incidence.items():
            residual[key] = max(0.0, residual[key] - step * len(indices))
        saturated = {key for value, key in steps
                     if value <= step + max(1e-9, step * 1e-10)}
        frozen = {i for i in unfrozen if any(key in flows[i][1] for key in saturated)}
        if not frozen:
            raise AssertionError("water filling made no progress")
        unfrozen.difference_update(frozen)
    return rates


def _run(flows: list[tuple[float, tuple[str, ...]]], core_flops_s: float,
         noc_bps: float, dte_bps: float, sram_bps: float, intensity: float) -> Replay:
    capacity = {}
    loads = {}
    for amount, resources in flows:
        for key in resources:
            loads[key] = loads.get(key, 0.0) + amount
            if key.startswith("noc:") or key.startswith("dte:"):
                capacity[key] = noc_bps if key.startswith("noc:") else dte_bps
            elif key.startswith("sram:"):
                capacity[key] = sram_bps
            else:
                capacity[key] = core_flops_s / intensity
    remaining = [amount for amount, _ in flows]
    accelerated = native_run(flows, capacity)
    elapsed = 0.0 if accelerated is None else accelerated
    while accelerated is None:
        active = [i for i, value in enumerate(remaining) if value > 1e-7]
        if not active:
            break
        rates = _fair_rates(active, flows, capacity)
        step = min(remaining[i] / rates[i] for i in active if rates[i] > 0)
        elapsed += step
        for i in active:
            remaining[i] = max(0.0, remaining[i] - step * rates[i])
    def maximum(prefix: str) -> float:
        return max((value for key, value in loads.items() if key.startswith(prefix)), default=0.0)
    return Replay("", elapsed, maximum("noc:"), maximum("dte:"),
                  maximum("sram:"), len(flows))


@lru_cache(maxsize=65536)
def replay(*, mode: str, flops_per_die: float, local_bytes: float,
           comm_bytes_per_die: float, shift_bytes: float = 0.0,
           core_flops_s: float = 64e12,
           transit_flows: tuple[tuple[str, str, float], ...] = (),
           core_rows: int = 4, core_cols: int = 4,
           noc_bps: float = NOC_BPS, dte_bps: float = DTE_BPS,
           sram_bps: float = SRAM_BPS_PER_CORE,
           intensity: float = FLOPS_PER_SRAM_BYTE) -> Replay:
    """Replay §5.1's no partition, 12+4 static, or two-phase alternatives.

    The baseline uses a row-major core ring.  Static partition sends local
    traffic between the 12 outer cores and four central communication cores.
    Phase switching uses a physically adjacent snake ring and pays an
    explicit redistribution after communication.  D2D bytes use four edge
    attachments; each receive and send accounts for half the traffic.
    """
    count = core_rows * core_cols
    if min(core_rows, core_cols, core_flops_s, noc_bps, dte_bps, sram_bps, intensity) <= 0:
        raise ValueError("positive core dimensions and resource rates required")
    if (core_rows, core_cols) == (4, 4):
        center = (5, 6, 9, 10)
    else:
        center = tuple(range(max(1, count // 4))) if count > 1 else ()
    outer = tuple(i for i in range(count) if i not in center)
    snake = tuple(r*core_cols+c for r in range(core_rows)
                  for c in (range(core_cols) if r % 2 == 0 else range(core_cols-1,-1,-1)))
    edges = tuple(dict.fromkeys((0,core_cols-1,(core_rows-1)*core_cols,count-1)))
    if mode in ("static_partition", "phase_switch") and not center:
        raise ValueError("dedicated mapping needs at least two cores")
    if mode in ("no_partition", "no_partition_placed"):
        cores = tuple(range(count))
    elif mode == "static_partition":
        cores = outer
    elif mode == "phase_switch":
        cores = outer
    else:
        raise ValueError(mode)
    flows: list[tuple[float, tuple[str, ...]]] = []
    for core in cores:
        early_flops = flops_per_die * (0.75 if mode == "phase_switch" else 1.0)
        amount = early_flops / len(cores) / intensity
        flows.append((amount, (f"pe:{core}", f"sram:{core}")))
    if mode in ("no_partition", "no_partition_placed"):
        order = tuple(range(count)) if mode == "no_partition" else snake
        for i, core in enumerate(order):
            _transfer(flows, local_bytes / count, core, order[(i + 1) % count], core_cols)
        endpoints = tuple(range(count))
    elif mode == "static_partition":
        for i, core in enumerate(outer):
            _transfer(flows, local_bytes / len(outer), core, center[i % len(center)], core_cols)
        endpoints = center
    else:
        for i, core in enumerate(snake):
            _transfer(flows, local_bytes / count, core, snake[(i + 1) % count], core_cols)
        endpoints = edges
    for i, core in enumerate(endpoints):
        edge = edges[i % len(edges)]
        # Half inbound, half outbound on separate directed routes.
        _transfer(flows, comm_bytes_per_die / (2 * len(endpoints)), edge, core, core_cols)
        _transfer(flows, comm_bytes_per_die / (2 * len(endpoints)), core, edge, core_cols)
    for ingress, egress, amount in transit_flows:
        _transit(flows, amount, ingress, egress, core_rows, core_cols)
    result = _run(flows, core_flops_s, noc_bps, dte_bps, sram_bps, intensity)
    if mode == "phase_switch":
        shift_flows: list[tuple[float, tuple[str, ...]]] = []
        for i, core in enumerate(outer):
            _transfer(shift_flows, shift_bytes / len(outer), center[i % len(center)], core, core_cols)
        shift = _run(shift_flows, core_flops_s, noc_bps, dte_bps, sram_bps, intensity)
        final_compute_s = 0.25 * flops_per_die / (count * core_flops_s)
        return Replay(mode, result.time_s + shift.time_s + final_compute_s,
                      max(result.max_noc_link_bytes, shift.max_noc_link_bytes),
                      max(result.max_dte_bytes, shift.max_dte_bytes),
                      max(result.max_sram_bytes, shift.max_sram_bytes),
                      result.flow_count + shift.flow_count)
    return Replay(mode, result.time_s, result.max_noc_link_bytes,
                  result.max_dte_bytes, result.max_sram_bytes, result.flow_count)


def local_dataflow_candidates(shape: tuple[int, int, int], cores: int,
                              output_to_comm_group: bool
                              ) -> tuple[float, str, float]:
    """§5.2 m/n core layouts with resident operand reuse across GEMM tiles.

    A pm-by-pn dataflow broadcasts each A element to pn-1 other columns and
    each B element to pm-1 other rows. Only the current local shape is used.
    A separate communication CG receives one output shard from each compute
    tile; its aggregate movement is one output tensor per die.
    """
    m, n, k = shape
    a_bytes = 2 * m * k
    b_bytes = 2 * k * n
    candidates = []
    for pm in range(1, cores + 1):
        if cores % pm:
            continue
        pn = cores // pm
        bytes_moved = a_bytes * (pn - 1) + b_bytes * (pm - 1)
        if output_to_comm_group:
            bytes_moved += 2 * m * n
        candidates.append((bytes_moved, f"mn_{pm}x{pn}"))
    best_bytes, best_name = min(candidates)
    return best_bytes, best_name, best_bytes


def dense_shift_bytes(shape: tuple[int, int, int], cores: int = 16) -> float:
    """Redistribute one double-buffered tile live set per core on phase switch."""
    m, n, k = (min(extent, tile) for extent, tile in zip(shape, (128, 512, 256)))
    return cores * (4 * (m * k + k * n) + 8 * m * n + 512 * 1024)


