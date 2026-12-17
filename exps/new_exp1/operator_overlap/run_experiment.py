#!/usr/bin/env python3
"""Operator-only exp1 with mesh search and analytical 16-core resource replay.

The scheduler chooses Sigma/Phi/mechanisms/granularity with three-stage
pruning. Both references use the selected Sigma. HBM service is excluded from
the comparisons; its audit and the MoE D2D physical-route floor are retained.
The intra-die fluid replay is explicit but not a cycle-accurate DMA simulator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Mesh-Overlap-Scheduler" / "python"))
sys.path.insert(0, str(ROOT / "exps" / "exp1" / "exp1_2"))
sys.path.insert(0, str(ROOT / "exps" / "exp1" / "exp1_1"))

from paper_scheduler import (  # noqa: E402
    Mechanism, Mesh, Profile, SearchOptions, Workload,
    _Context, local_shape, optimize, resident_memory, streams, structures,
)
from run_experiment import iter_cases  # type: ignore  # noqa: E402
from intra_die import (  # noqa: E402
    Replay, replay, NOC_BPS, DTE_BPS, SRAM_BPS_PER_CORE, FLOPS_PER_SRAM_BYTE,
    INTRA_DIE_BARRIER_S,
)
from intra_die_model import local_dataflow_candidates, dense_shift_bytes
from physical_model import (  # noqa: E402
    build_remote_moe_flows, die_id_to_coordinate, placement_groups,
    x_first_directed_edges,
)

GIB = 1024 ** 3
HBM_STACKS = 4
HBM_STACK_BYTES = 16 * GIB
HBM_BPS_PER_STACK = 256e9
D2D_BPS = 1e12
CORE_SRAM_BYTES = 3 * 1024 ** 2
CORES_PER_DIE = 16
DIE_FLOPS = 1024e12
FIXED_EPSILON_SLICES = 128
MAX_SRAM_BYTES_PER_DIE = CORES_PER_DIE * CORE_SRAM_BYTES


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    operator: str
    model: str
    mesh_name: str
    rows: int
    cols: int
    placement: str
    seq_len: int
    profile: str
    die_flops: float
    logical_flops: int
    m: int
    n: int
    k: int
    experts: int = 0
    ep_role: str = "dispatch"
    hbm_floor_s: float = 0.0
    physical_route_floor_s: float = 0.0
    physical_max_hops: int = 0
    physical_max_link_bytes: float = 0.0
    physical_max_outbound_bytes: float = 0.0
    physical_max_inbound_bytes: float = 0.0
    physical_total_byte_hops: float = 0.0
    physical_critical_link: str = ""
    physical_directed_link_loads: str = ""
    physical_group_count: int = 0
    physical_transit_by_die: tuple[tuple[tuple[str, str, float], ...], ...] = ()
    physical_max_transit_bytes: float = 0.0
    physical_total_transit_bytes: float = 0.0
    hbm_capacity_feasible: bool = True
    baseline_local_bytes_per_die: float = 0.0
    optimized_local_bytes_per_die: float = 0.0
    phase_shift_bytes_per_die: float = 0.0
    layer: str = ""
    gemm_position: str = ""
    logical_shape: tuple[int, int, int] | None = None

    @property
    def dies(self) -> int:
        return self.rows * self.cols


def dense_cases() -> list[Case]:
    """Import only workload sizes; legacy operator names do not constrain Sigma.

    Preserve the existing attention/MLP shape table (including its attention
    second-GEMM QKV-width convention). Neither the old TP-padded shapes nor
    the old AG/RS trace traffic enters this experiment.
    """
    result = []
    for source in iter_cases():
        logical_shape = source.logical_mnk
        alignment = math.lcm(FIXED_EPSILON_SLICES, source.mesh.dies)
        m, n, k = (align_up(value, alignment) for value in logical_shape)
        position = "first" if source.operator == "AG_GEMM" else "second"
        operator = f"GEMM_{position.upper()}"
        result.append(Case(
            case_id=source.case_id.replace(source.operator.lower(), operator.lower()),
            family="exp1_1", operator=operator, layer=source.layer,
            gemm_position=position, logical_shape=logical_shape,
            model=source.model.name, mesh_name=source.mesh.name,
            rows=source.mesh.rows, cols=source.mesh.columns,
            placement="contiguous_mesh", seq_len=source.seq_len,
            profile="H1024", die_flops=DIE_FLOPS,
            logical_flops=2 * math.prod(logical_shape), m=m, n=n, k=k,
        ))
    return result


def moe_cases() -> list[Case]:
    result = []
    for profile in ("h128",):
        path = ROOT / "exps" / "exp1" / "exp1_2" / "results" / profile / "architecture" / "results.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                experts = int(row["expert_count"])
                per_expert_m = json.loads(row["per_expert_runtime_M"])
                # The balanced exp1 main path is equal across experts.  Keep
                # the maximum padded expert height if a future case is skewed.
                m = experts * max(int(value) for value in per_expert_m)
                hidden = int(row["runtime_K"]) if row["operator"] == "DISPATCH_GEMM" else int(row["runtime_N"])
                intermediate = int(row["runtime_N"]) if row["operator"] == "DISPATCH_GEMM" else int(row["runtime_K"])
                if row["operator"] == "DISPATCH_GEMM":
                    n, k, ep_role = 2 * intermediate, hidden, "dispatch"
                else:
                    n, k, ep_role = hidden, intermediate, "combine"
                # Replay all nine concurrently active EP groups on the 6x6
                # wafer. A logical 2x2 mesh does not encode their physical
                # spacing or the links shared by different groups.
                groups = placement_groups(row["placement"], "loaded_groups")
                flows = build_remote_moe_flows(
                    groups, json.loads(row["assignment_matrix"]),
                    json.loads(row["expert_home_rank"]), hidden,
                )
                link_loads: dict[str, float] = {}
                outbound: dict[int, float] = {}
                inbound: dict[int, float] = {}
                transit: dict[int, dict[tuple[str, str], float]] = {}
                max_hops = 0
                total_byte_hops = 0.0
                for flow in flows:
                    src, dst = (flow.source_die, flow.destination_die)
                    if ep_role == "combine":
                        src, dst = dst, src
                    route = x_first_directed_edges(src, dst)
                    amount = float(flow.total_bytes)
                    outbound[src] = outbound.get(src, 0.0) + amount
                    inbound[dst] = inbound.get(dst, 0.0) + amount
                    max_hops = max(max_hops, len(route))
                    total_byte_hops += amount * len(route)
                    for edge in route:
                        link_loads[edge.edge_id] = link_loads.get(edge.edge_id, 0.0) + amount
                    for before, after in zip(route, route[1:]):
                        middle = before.destination_die
                        assert middle == after.source_die
                        center = die_id_to_coordinate(middle)
                        prev = die_id_to_coordinate(before.source_die)
                        following = die_id_to_coordinate(after.destination_die)
                        def side(other: Any) -> str:
                            return ("W" if other.x < center.x else
                                    "E" if other.x > center.x else
                                    "N" if other.y < center.y else "S")
                        pair = (side(prev), side(following))
                        loads = transit.setdefault(middle, {})
                        loads[pair] = loads.get(pair, 0.0) + amount
                critical_link = max(link_loads, key=link_loads.get)
                max_link_bytes = link_loads[critical_link]
                max_outbound = max(outbound.values())
                max_inbound = max(inbound.values())
                route_floor_s = max(max_link_bytes, max_outbound, max_inbound) / D2D_BPS
                transit_by_die = tuple(
                    tuple((ingress, egress, value)
                          for (ingress, egress), value in sorted(transit.get(die, {}).items()))
                    for die in range(36)
                )
                transit_totals = [sum(value for _, _, value in profile)
                                  for profile in transit_by_die]
                result.append(Case(
                    case_id="h1024__" + row["case_id"], family="exp1_2", operator=row["operator"],
                    model=row["model"], mesh_name="2x2", rows=2, cols=2,
                    placement=row["placement"], seq_len=int(row["seq_len"]),
                    profile="H1024", die_flops=DIE_FLOPS,
                    logical_flops=int(row["logical_flops"]), m=m, n=n, k=k,
                    experts=experts, ep_role=ep_role,
                    hbm_floor_s=float(row["hbm_max_stack_service_cycles"]) / 1e9,
                    physical_route_floor_s=route_floor_s,
                    physical_max_hops=max_hops,
                    physical_max_link_bytes=max_link_bytes,
                    physical_max_outbound_bytes=max_outbound,
                    physical_max_inbound_bytes=max_inbound,
                    physical_total_byte_hops=total_byte_hops,
                    physical_critical_link=critical_link,
                    physical_directed_link_loads=json.dumps(
                        dict(sorted(link_loads.items())), separators=(",", ":")
                    ),
                    physical_group_count=len(groups),
                    physical_transit_by_die=transit_by_die,
                    physical_max_transit_bytes=max(transit_totals),
                    physical_total_transit_bytes=sum(transit_totals),
                    hbm_capacity_feasible=row["hbm_capacity_feasible"] == "True",
                    baseline_local_bytes_per_die=float(row["baseline_local_transport_bytes"]),
                    optimized_local_bytes_per_die=float(row["local_transport_bytes"]),
                    phase_shift_bytes_per_die=16 * float(row["tile_live_bytes"]),
                ))
    return result


def fixed_grid_epsilon(work: Workload, mesh: Mesh, sigma: Any,
                       profile: Profile, options: SearchOptions,
                       fixed_slices: int) -> Any:
    """Canonical XY grid/epsilon, two buffers, and one fixed global S.

    A slice dimension is chosen by the first legal m/n/k combination.  This
    is a feasibility rule, not a latency search over numerical parameters.
    """
    for structure in structures(mesh, sigma):
        if structure.phi != "grid" or structure.orientation != "xy" or any(
            mechanism != Mechanism.EPSILON for mechanism in structure.mechanisms
        ):
            continue
        try:
            context = _Context(work, mesh, structure, profile, options)
        except ValueError:
            continue
        dimensions = [
            tuple(d for d, values in domain if fixed_slices in values)
            for domain in context.domains
        ]
        if any(not options for options in dimensions):
            continue
        for ds in itertools.product(*dimensions):
            try:
                value = context.evaluate(
                    ds, (fixed_slices,) * len(ds), (2,) * len(ds)
                )
            except ValueError:
                continue
            if value.feasible:
                return value
    raise ValueError(f"chosen Sigma has no feasible grid+epsilon S={fixed_slices} schedule")


def communication_audit(work: Workload, mesh: Mesh, evaluation: Any) -> dict[str, Any]:
    """Export exactly the streams used by the scheduler's chosen structure."""
    derived = streams(work, mesh, evaluation.schedule.structure)
    volume = sum(stream.volume for stream in derived)
    if not math.isclose(volume, evaluation.communication_bytes_per_die,
                        rel_tol=1e-12, abs_tol=1e-9):
        raise AssertionError("reported communication differs from scheduler streams")
    return {
        "collectives": "+".join(stream.collective for stream in derived),
        "communication_bytes_per_die": volume,
        "communication_streams": json.dumps([asdict(stream) for stream in derived],
                                             separators=(",", ":")),
    }


def mesh_shortlist(search: Any, top_k: int = 8) -> list[Any]:
    """Feasible mesh-search witnesses, diverse in Sigma and overlap family.

    This re-ranks candidates produced during the original three-level search;
    its mesh pruning bounds do not certify an optimum of the new joint cost.
    """
    ordered = search.candidates
    per_partition: dict[str, Any] = {}
    per_style: dict[tuple[Any, ...], Any] = {}
    for candidate in ordered:
        structure = candidate.schedule.structure
        per_partition.setdefault(structure.partition.key, candidate)
        style = (structure.phi, tuple(x.value for x in structure.mechanisms),
                 structure.partition.dimensionality)
        per_style.setdefault(style, candidate)
    unique = {item.schedule.key: item for item in
              [search.best, *ordered[:top_k], *per_partition.values(), *per_style.values()]}
    return sorted(unique.values(), key=lambda item: (item.latency_s, item.schedule.key))


def replay_case(case: Case, *, mode: str, flops_per_die: float,
                local_bytes: float, comm_bytes_per_die: float,
                shift_bytes: float, core_flops_s: float,
                include_transit: bool = True) -> Replay:
    """The slowest of 36 active dies, including physical D2D transit traffic."""
    profiles = (case.physical_transit_by_die if include_transit and
                case.physical_transit_by_die else ((),))
    estimates = [replay(
        mode=mode, flops_per_die=flops_per_die, local_bytes=local_bytes,
        comm_bytes_per_die=comm_bytes_per_die, shift_bytes=shift_bytes,
        core_flops_s=core_flops_s, transit_flows=profile,
    ) for profile in profiles]
    return Replay(
        mode, max(item.time_s for item in estimates),
        max(item.max_noc_link_bytes for item in estimates),
        max(item.max_dte_bytes for item in estimates),
        max(item.max_sram_bytes for item in estimates),
        max(item.flow_count for item in estimates),
    )


def run_case(case: Case, max_slices: int, max_buffers: int,
             profile: Profile, fixed_slices: int) -> dict[str, Any]:
    work = Workload(case.m, case.n, case.k, experts=case.experts,
                    ep_role=case.ep_role, resident_bytes=0)
    mesh = Mesh(case.rows, case.cols, peak_flops=case.die_flops,
                sram_bytes=MAX_SRAM_BYTES_PER_DIE, link_bw=D2D_BPS,
                pe_tile=(32, 32, 32))
    options = SearchOptions(max_slices=max_slices, max_buffers=max_buffers)
    fixed_options = SearchOptions(max_slices=fixed_slices, max_buffers=2,
                                  slice_counts=(fixed_slices,))
    route_profile = (Profile(
        pe_efficiency=profile.pe_efficiency,
        tile_efficiency=profile.tile_efficiency,
        mechanisms=profile.mechanisms,
        partition_margin=profile.partition_margin,
        overlap_margins=profile.overlap_margins,
        personalized_route_floor_s=case.physical_route_floor_s,
        personalized_max_hops=case.physical_max_hops,
        provenance=profile.provenance + ";explicit_loaded_6x6_a2a_routes",
    ) if case.family == "exp1_2" else profile)
    optimum = optimize(work, mesh, profile=route_profile, options=options)
    core_flops_s = case.die_flops / CORES_PER_DIE
    physical_hop_latency_s = (case.physical_max_hops * mesh.per_hop_s
                              if case.family == "exp1_2" else 0.0)
    replay_cache: dict[tuple[Any, ...], Replay] = {}
    def estimate_replay(mode: str, flops_per_die: float, local_bytes: float,
                        comm_bytes_per_die: float, shift_bytes: float = 0.0,
                        include_transit: bool = True) -> Replay:
        key = (mode, flops_per_die, local_bytes, comm_bytes_per_die,
               shift_bytes, include_transit)
        if key not in replay_cache:
            replay_cache[key] = replay_case(
                case, mode=mode, flops_per_die=flops_per_die,
                local_bytes=local_bytes, comm_bytes_per_die=comm_bytes_per_die,
                shift_bytes=shift_bytes, core_flops_s=core_flops_s,
                include_transit=include_transit,
            )
        return replay_cache[key]
    scored = []
    shortlist = mesh_shortlist(optimum)
    for candidate in shortlist:
        shape = local_shape(work, mesh, candidate.schedule.structure)
        for mode, cores, separate_comm in (
            ("no_partition_placed", 16, False),
            ("static_partition", 12, True),
            ("phase_switch", 16, False),
        ):
            # Same shape-derived §5.2 template as the fixed grid+epsilon
            # reference, for dense and MoE alike.
            local_bytes, dataflow, template_bytes = local_dataflow_candidates(
                shape, cores, separate_comm,
            )
            shift_bytes = (dense_shift_bytes(shape) if case.family == "exp1_1"
                           else case.phase_shift_bytes_per_die)
            estimate = estimate_replay(
                mode, work.flops / case.dies, local_bytes,
                candidate.communication_bytes_per_die,
                shift_bytes,
            )
            score = max(candidate.latency_s,
                        estimate.time_s + physical_hop_latency_s,
                        case.physical_route_floor_s + physical_hop_latency_s)
            scored.append((score, candidate.latency_s, candidate.schedule.key,
                           mode, candidate, estimate, local_bytes, dataflow,
                           template_bytes, shift_bytes))
    scored.sort(key=lambda item: item[:4])
    mesh_only_joint_s = min(
        entry[0] for entry in scored
        if entry[4].schedule.key == optimum.best.schedule.key)
    for item in scored:
        candidate = item[4]
        try:
            fixed = fixed_grid_epsilon(
                work, mesh, candidate.schedule.structure.partition,
                route_profile, fixed_options, fixed_slices,
            )
        except ValueError:
            continue
        break
    else:
        raise ValueError("no joint candidate has a feasible fixed grid+epsilon reference")
    (optimized_s, _, _, _, best, chosen_replay, chosen_local_bytes,
     chosen_dataflow, chosen_template_bytes, chosen_shift_bytes) = item

    chosen_shape = local_shape(work, mesh, best.schedule.structure)
    fixed_shape = local_shape(work, mesh, fixed.schedule.structure)
    if case.family == "exp1_1":
        fixed_local_bytes, fixed_dataflow, _ = local_dataflow_candidates(
            fixed_shape, CORES_PER_DIE, False)
        # Audit initial tensor shards under the selected partition, including
        # replicated outputs for AR. HBM service remains excluded from timing.
        initial_bytes = resident_memory(Workload(case.m, case.n, case.k),
                                        mesh, best.schedule.structure) * case.dies
        hbm_floor_s = initial_bytes / (HBM_STACKS * HBM_BPS_PER_STACK)
        hbm_capacity_feasible = initial_bytes <= HBM_STACKS * HBM_STACK_BYTES
    else:
        # Same local-dataflow search as exp1_1 so the grid+epsilon reference
        # differs from the optimized schedule only in Sigma/schedule structure.
        fixed_local_bytes, fixed_dataflow, _ = local_dataflow_candidates(
            fixed_shape, CORES_PER_DIE, False)
        hbm_floor_s = case.hbm_floor_s
        hbm_capacity_feasible = case.hbm_capacity_feasible
    selected_communication = communication_audit(work, mesh, best)
    fixed_communication = communication_audit(work, mesh, fixed)

    # HBM service is excluded from every compared time. The fair serial
    # reference uses the *same* Sigma and core mapping, but executes local
    # GEMM work and the D2D collective in two isolated phases.
    pure_compute_s = case.logical_flops / (case.dies * case.die_flops)
    runtime_compute_s = work.flops / (case.dies * case.die_flops)
    c = runtime_compute_s
    m = max(best.physical_link_floor_s, case.physical_route_floor_s)
    ideal_no_overlap_s = c + m + physical_hop_latency_s
    isolated_compute = estimate_replay(
        chosen_replay.mode, work.flops / case.dies, chosen_local_bytes, 0,
        chosen_shift_bytes, include_transit=False,
    )
    isolated_collective = estimate_replay(
        chosen_replay.mode, 0, 0, best.communication_bytes_per_die,
    )
    isolated_collective_s = max(isolated_collective.time_s, m) + physical_hop_latency_s
    no_overlap_s = isolated_compute.time_s + isolated_collective_s
    ideal_overlap_bottleneck_s = max(isolated_compute.time_s, isolated_collective_s)
    fixed_replay = estimate_replay(
        "no_partition", work.flops / case.dies,
        fixed_local_bytes,
        fixed.communication_bytes_per_die,
    )
    epsilon_s = max(fixed.latency_s,
                    fixed_replay.time_s + physical_hop_latency_s,
                    case.physical_route_floor_s + physical_hop_latency_s)
    epsilon_s += fixed_slices * INTRA_DIE_BARRIER_S
    if optimized_s + 1e-12 < max(c, m):
        raise AssertionError(f"{case.case_id}: optimized estimate violates resource lower bound")
    if no_overlap_s / optimized_s > 2 + 1e-9:
        raise AssertionError(f"{case.case_id}: no-overlap speedup exceeds two")
    if ideal_overlap_bottleneck_s > optimized_s + 1e-12:
        raise AssertionError(f"{case.case_id}: ideal overlap bottleneck exceeds optimized time")
    resource_floors = {
        "padded_compute": c,
        "D2D_link": m,
        "NoC_link": chosen_replay.max_noc_link_bytes / NOC_BPS,
        "DTE_endpoint": chosen_replay.max_dte_bytes / DTE_BPS,
        "SRAM_port": chosen_replay.max_sram_bytes / SRAM_BPS_PER_CORE,
    }
    resource_bottleneck = max(resource_floors, key=resource_floors.get)
    resource_floor_s = resource_floors[resource_bottleneck]
    if resource_floor_s > optimized_s + 1e-12:
        raise AssertionError(f"{case.case_id}: replay violates on-chip resource floor")
    return {
        "case_id": case.case_id, "family": case.family, "operator": case.operator,
        "model": case.model, "mesh": case.mesh_name, "placement": case.placement,
        "seq_len": case.seq_len, "profile": case.profile,
        "M": case.m, "N": case.n, "K": case.k, "experts": case.experts,
        "logical_flops": case.logical_flops, "runtime_flops": work.flops,
        "runtime_flops_over_logical_flops": work.flops / case.logical_flops,
        "layer": case.layer, "gemm_position": case.gemm_position,
        "logical_shape": json.dumps(case.logical_shape),
        "optimized_local_shape": json.dumps(chosen_shape),
        "grid_epsilon_local_shape": json.dumps(fixed_shape),
        **{f"optimized_{key}": value for key, value in selected_communication.items()},
        **{f"grid_epsilon_{key}": value for key, value in fixed_communication.items()},
        "communication_derivation": "selected_sigma_and_tensor_shapes",
        "submesh_dies": case.dies, "die_theoretical_flops_s": case.die_flops,
        "pure_compute_s": pure_compute_s, "runtime_compute_s": runtime_compute_s,
        "hbm_floor_s_audit_only": hbm_floor_s,
        "physical_route_floor_s": case.physical_route_floor_s,
        "physical_hop_latency_s": physical_hop_latency_s,
        "physical_max_hops": case.physical_max_hops,
        "physical_max_link_bytes": case.physical_max_link_bytes,
        "physical_max_outbound_bytes": case.physical_max_outbound_bytes,
        "physical_max_inbound_bytes": case.physical_max_inbound_bytes,
        "physical_total_byte_hops": case.physical_total_byte_hops,
        "physical_critical_link": case.physical_critical_link,
        "physical_directed_link_loads": case.physical_directed_link_loads,
        "physical_group_count": case.physical_group_count,
        "physical_max_transit_bytes": case.physical_max_transit_bytes,
        "physical_total_transit_bytes": case.physical_total_transit_bytes,
        "physical_transit_by_die": json.dumps(
            {str(die): profile for die, profile in
             enumerate(case.physical_transit_by_die) if profile},
            separators=(",", ":"),
        ),
        "ideal_collective_s": m,
        "ideal_no_overlap_s": ideal_no_overlap_s,
        "no_overlap_isolated_compute_s": isolated_compute.time_s,
        "no_overlap_isolated_collective_s": isolated_collective_s,
        "ideal_overlap_bottleneck_s": ideal_overlap_bottleneck_s,
        "no_overlap_core_group_mode": chosen_replay.mode,
        "no_overlap_local_dataflow": chosen_dataflow,
        "no_overlap_s": no_overlap_s,
        "grid_epsilon_s": epsilon_s, "optimized_s": optimized_s,
        "ideal_no_overlap_tflops": case.logical_flops / ideal_no_overlap_s / 1e12,
        "ideal_overlap_upper_tflops": case.logical_flops / ideal_overlap_bottleneck_s / 1e12,
        "no_overlap_tflops": case.logical_flops / no_overlap_s / 1e12,
        "grid_epsilon_tflops": case.logical_flops / epsilon_s / 1e12,
        "optimized_tflops": case.logical_flops / optimized_s / 1e12,
        "speedup_vs_no_overlap": no_overlap_s / optimized_s,
        "speedup_vs_ideal_no_overlap": ideal_no_overlap_s / optimized_s,
        "speedup_vs_grid_epsilon": epsilon_s / optimized_s,
        "compute_fraction": pure_compute_s / optimized_s,
        "ideal_overlap_attainment": ideal_overlap_bottleneck_s / optimized_s,
        "padding_efficiency": pure_compute_s / runtime_compute_s,
        "padded_compute_fraction": runtime_compute_s / optimized_s,
        "resource_floor_s": resource_floor_s,
        "resource_bottleneck": resource_bottleneck,
        "resource_floor_fraction": resource_floor_s / optimized_s,
        "pure_compute_fraction_resource_ceiling": pure_compute_s / resource_floor_s,
        "overlap_speedup_upper_bound": no_overlap_s / ideal_overlap_bottleneck_s,
        "overlap_speedup_attainment": ideal_overlap_bottleneck_s / optimized_s,
        "resource_speedup_upper_bound": no_overlap_s / resource_floor_s,
        "sigma_comp": "+".join(best.schedule.structure.partition.sigma_comp),
        "sigma_comm": ("bottom" if best.schedule.structure.partition.sigma_comm is None
                       else "+".join(best.schedule.structure.partition.sigma_comm)),
        "optimized_phi": best.schedule.structure.phi,
        "optimized_mechanisms": "+".join(item.value for item in best.schedule.structure.mechanisms),
        "optimized_schedule": best.schedule.key,
        "grid_epsilon_schedule": fixed.schedule.key,
        "grid_epsilon_fixed_slices": fixed_slices,
        "grid_epsilon_core_group_mode": fixed_replay.mode,
        "optimized_core_group_mode": chosen_replay.mode,
        "grid_epsilon_intra_die_replay_s": fixed_replay.time_s,
        "grid_epsilon_intra_die_barrier_s": fixed_slices * INTRA_DIE_BARRIER_S,
        "optimized_intra_die_replay_s": chosen_replay.time_s,
        "grid_epsilon_local_bytes_per_die": fixed_local_bytes,
        "grid_epsilon_local_dataflow": fixed_dataflow,
        "optimized_local_bytes_per_die": chosen_local_bytes,
        "optimized_local_template_bytes_per_die": chosen_template_bytes,
        "optimized_local_dataflow": chosen_dataflow,
        "optimized_phase_shift_bytes_per_die": chosen_shift_bytes,
        "grid_epsilon_max_noc_link_bytes": fixed_replay.max_noc_link_bytes,
        "optimized_max_noc_link_bytes": chosen_replay.max_noc_link_bytes,
        "grid_epsilon_max_dte_bytes": fixed_replay.max_dte_bytes,
        "optimized_max_dte_bytes": chosen_replay.max_dte_bytes,
        "grid_epsilon_max_sram_bytes": fixed_replay.max_sram_bytes,
        "optimized_max_sram_bytes": chosen_replay.max_sram_bytes,
        "scheduler_optimized_s": best.latency_s,
        "scheduler_mesh_only_best_s": optimum.best.latency_s,
        "scheduler_mesh_only_best_schedule": optimum.best.schedule.key,
        "mesh_only_schedule_joint_s": mesh_only_joint_s,
        "joint_rerank_gain": mesh_only_joint_s / optimized_s,
        "joint_shortlist_size": len(shortlist),
        "joint_candidates_evaluated": len(scored),
        "joint_selection_changed": best.schedule.key != optimum.best.schedule.key,
        "scheduler_grid_epsilon_s": fixed.latency_s,
        "scheduler_physical_link_floor_s": best.physical_link_floor_s,
        "scheduler_compute_busy_s": best.compute_busy_s,
        "scheduler_partitions_total": optimum.stats.partitions_total,
        "scheduler_partitions_pruned": optimum.stats.partitions_pruned,
        "scheduler_structures_pruned": optimum.stats.structures_pruned,
        "scheduler_parameter_boxes_pruned": optimum.stats.parameter_boxes_pruned,
        "hbm_capacity_feasible": hbm_capacity_feasible,
        "source": "mesh_three_stage_search_with_resource_aware_shortlist_rerank",
        "memory_mode": "hbm_service_excluded",
        "intra_die_multistream_contention_simulated": True,
        "moe_transit_status": (
            "four_lane_noc_router_forwarding_no_endpoint_dte_or_sram"
            if case.family == "exp1_2" else "not_applicable"
        ),
        "grid_epsilon_status": "analytical_resource_replay_with_shared_noc_dte_sram",
        "scheduler_profile_provenance": route_profile.provenance,
        "limitations": (
            "target_profile_uncalibrated;hbm_service_excluded;"
            "intra_die_fluid_replay_not_cycle_accurate"
            + (";loaded_6x6_a2a_link_replay" if case.family == "exp1_2" else "")
        ),
    }


def write_results(records: list[dict[str, Any]], output: Path, max_slices: int,
                  max_buffers: int, failures: list[dict[str, str]],
                  profile: Profile, profile_digest: str | None,
                  fixed_slices: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if records:
        with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    document = {
        "schema_version": "new_exp1.operator_overlap.v8",
        "scheduler_sha256": hashlib.sha256(
            (ROOT / "Mesh-Overlap-Scheduler" / "python" / "paper_scheduler.py").read_bytes()
        ).hexdigest(),
        "intra_die_model_sha256": hashlib.sha256(
            (Path(__file__).parent / "intra_die.py").read_bytes()
        ).hexdigest(),
        "search_options": {"max_slices": max_slices, "max_buffers": max_buffers,
                           "grid_epsilon_fixed_slices": fixed_slices,
                           "objective": "resource_aware_shortlist_rerank",
                           "mesh_search_objective": "latency",
                           "shortlist": "top8_mesh_plus_best_per_partition_and_overlap_family",
                           "partitions": "all paper_scheduler partitions"},
        "dense_workload_semantics": "first_second_gemm_shapes_only",
        "dense_communication": "derived_from_searched_partition",
        "dense_local_transport": "current_local_shape_mn_core_templates",
        "profile_provenance": profile.provenance,
        "profile_sha256": profile_digest,
        "intra_die_model": {"cores": 16, "core_mesh": "4x4", "noc_link_Bps": NOC_BPS,
                            "dte_Bps_per_core": DTE_BPS,
                            "sram_Bps_per_core": SRAM_BPS_PER_CORE,
                            "flops_per_sram_byte": FLOPS_PER_SRAM_BYTE,
                            "intra_die_barrier_s_per_epsilon_slice": INTRA_DIE_BARRIER_S,
                            "fairness": "per-flow progressive filling on directed XY routes"},
        "results": records, "failures": failures,
    }
    (output / "results.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "case_count": len(records), "failure_count": len(failures),
        "family_counts": dict(Counter(row["family"] for row in records)),
        "optimized_mechanisms": dict(Counter(row["optimized_mechanisms"] for row in records)),
        "optimized_phi": dict(Counter(row["optimized_phi"] for row in records)),
        "dense_collectives_by_gemm_position": {
            position: dict(Counter(row["optimized_collectives"] for row in records
                                   if row["family"] == "exp1_1"
                                   and row["gemm_position"] == position))
            for position in ("first", "second")
        },
        "no_overlap_speedup_range": [
            min(row["speedup_vs_no_overlap"] for row in records),
            max(row["speedup_vs_no_overlap"] for row in records),
        ] if records else [],
        "grid_epsilon_speedup_range": [
            min(row["speedup_vs_grid_epsilon"] for row in records),
            max(row["speedup_vs_grid_epsilon"] for row in records),
        ] if records else [],
        "family_speedup_summary": {
            family: {
                "cases": len(group),
                "median_vs_no_overlap": statistics.median(
                    row["speedup_vs_no_overlap"] for row in group),
                "median_vs_grid_epsilon": statistics.median(
                    row["speedup_vs_grid_epsilon"] for row in group),
                "optimized_faster_than_no_overlap": sum(
                    row["speedup_vs_no_overlap"] > 1 + 1e-9 for row in group),
                "serial_and_optimized_equal_within_tolerance": sum(
                    abs(row["speedup_vs_no_overlap"] - 1) <= 1e-9 for row in group),
                "median_joint_rerank_gain": statistics.median(
                    row["joint_rerank_gain"] for row in group),
                "median_pure_compute_fraction": statistics.median(
                    row["compute_fraction"] for row in group),
                "median_ideal_overlap_attainment": statistics.median(
                    row["ideal_overlap_attainment"] for row in group),
                "median_resource_floor_fraction": statistics.median(
                    row["resource_floor_fraction"] for row in group),
                "median_overlap_speedup_upper_bound": statistics.median(
                    row["overlap_speedup_upper_bound"] for row in group),
                "resource_bottlenecks": dict(Counter(
                    row["resource_bottleneck"] for row in group)),
            }
            for family in sorted({row["family"] for row in records})
            for group in [[row for row in records if row["family"] == family]]
        },
        "memory_mode": "hbm_service_excluded_from_all_compared_times",
        "intra_die_multistream_contention_simulated": True,
        "optimized_core_group_modes": dict(Counter(row["optimized_core_group_mode"] for row in records)),
        "joint_selection_changed_count": sum(row["joint_selection_changed"] for row in records),
        "no_overlap_reference": "same_sigma_and_core_mapping_isolated_compute_then_collective",
        "ideal_no_overlap_reference": "theoretical_compute_plus_ideal_physical_collective",
        "limitations": [
            "analytical scheduler coefficients are not target calibrated",
            "HBM service time is excluded; capacity is audited separately",
            "4x4 NoC/SRAM/DTE contention uses an uncalibrated fluid replay, not a cycle simulator",
            "joint rerank uses mesh-search witnesses; pruning does not certify a joint-resource optimum",
            "MoE physical D2D routes replay nine simultaneous EP groups on the 6x6 wafer",
            "MoE transit dies use four NoC router lanes without endpoint DTE or SRAM staging; packet-level backpressure is not simulated",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--max-slices", type=int, default=256)
    parser.add_argument("--max-buffers", type=int, default=2)
    parser.add_argument("--fixed-epsilon-slices", type=int, default=FIXED_EPSILON_SLICES)
    parser.add_argument("--profile-json", type=Path,
                        help="offline paper_scheduler Profile coefficients, including measured contention")
    parser.add_argument("--limit", type=int, default=0,
                        help="first N cases for a quick smoke run; 0 means all")
    parser.add_argument("--family", choices=("all", "exp1_1", "exp1_2"),
                        default="all", help="run one experiment family independently")
    parser.add_argument("--noc-gbps", type=float, default=None,
                        help="override the per-link 4x4 NoC bandwidth in GB/s (default: intra_die.NOC_BPS)")
    args = parser.parse_args()
    if args.noc_gbps is not None:
        global NOC_BPS
        import intra_die
        NOC_BPS = intra_die.NOC_BPS = args.noc_gbps * 1e9
    if args.profile_json:
        profile_bytes = args.profile_json.read_bytes()
        profile = Profile(**json.loads(profile_bytes))
        profile_digest = hashlib.sha256(profile_bytes).hexdigest()
    else:
        profile = Profile(provenance="exp1 target arithmetic; uncalibrated ideal on-chip coefficients")
        profile_digest = None
    cases = ((dense_cases() if args.family in ("all", "exp1_1") else [])
             + (moe_cases() if args.family in ("all", "exp1_2") else []))
    if args.limit:
        cases = cases[:args.limit]
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, case in enumerate(cases, 1):
        try:
            records.append(run_case(
                case, args.max_slices, args.max_buffers, profile,
                args.fixed_epsilon_slices,
            ))
        except (ValueError, AssertionError) as error:
            failures.append({"case_id": case.case_id, "error": str(error)})
        if index % 25 == 0 or index == len(cases):
            print(f"searched {index}/{len(cases)}; completed={len(records)} failures={len(failures)}", flush=True)
    write_results(records, args.output, args.max_slices, args.max_buffers,
                  failures, profile, profile_digest, args.fixed_epsilon_slices)
    print(f"wrote {args.output / 'results.csv'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
