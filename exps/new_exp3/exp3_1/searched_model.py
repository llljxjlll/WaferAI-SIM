"""Exp1 wafer evaluation and measured-kernel-constrained inter-die search."""
from dataclasses import asdict, replace
import json
import math

from shared import exp1
from paper_scheduler import (
    Mesh, Partition, Profile, SearchOptions, Workload, local_shape, optimize,
    stream_costs,
)


def profile():
    return Profile(provenance="exp1 target arithmetic; uncalibrated ideal on-chip coefficients")


def balanced_routes(case):
    """Uniform source/destination rank traffic, explicitly routed in this mesh.

    This is a balanced fractional reference when E does not divide D. It does
    not certify integer expert ownership or token assignment.
    """
    payload = case.S * case.topk / case.D * case.hidden_size * 2
    amount = payload / case.D
    links, outgoing, incoming = {}, {}, {}
    transit = [{} for _ in range(case.D)]
    max_hops = 0
    for src in range(case.D):
        for dst in range(case.D):
            if src == dst:
                continue
            if case.stage == "down":
                start, end = dst, src
            else:
                start, end = src, dst
            y, x = divmod(start, case.Py)
            ty, tx = divmod(end, case.Py)
            path = [start]
            while x != tx:
                x += 1 if x < tx else -1
                path.append(y * case.Py + x)
            while y != ty:
                y += 1 if y < ty else -1
                path.append(y * case.Py + x)
            outgoing[start] = outgoing.get(start, 0) + amount
            incoming[end] = incoming.get(end, 0) + amount
            max_hops = max(max_hops, len(path) - 1)
            for a, b in zip(path, path[1:]):
                key = f"{a}->{b}"
                links[key] = links.get(key, 0) + amount
            for prev, mid, following in zip(path, path[1:], path[2:]):
                def side(other):
                    oy, ox = divmod(other, case.Py)
                    my, mx = divmod(mid, case.Py)
                    return "W" if ox < mx else "E" if ox > mx else "N" if oy < my else "S"
                pair = side(prev), side(following)
                transit[mid][pair] = transit[mid].get(pair, 0) + amount
    critical = max(links, key=links.get)
    return dict(
        physical_route_floor_s=max(max(links.values()), max(outgoing.values()),
                                   max(incoming.values())) / exp1.D2D_BPS,
        physical_max_hops=max_hops,
        physical_max_link_bytes=max(links.values()),
        physical_max_outbound_bytes=max(outgoing.values()),
        physical_max_inbound_bytes=max(incoming.values()),
        physical_total_byte_hops=sum(links.values()),
        physical_critical_link=critical,
        physical_directed_link_loads=json.dumps(links, sort_keys=True),
        physical_group_count=1,
        physical_transit_by_die=tuple(tuple((a, b, v) for (a, b), v in sorted(t.items()))
                                     for t in transit),
        physical_max_transit_bytes=max(sum(t.values()) for t in transit),
        physical_total_transit_bytes=sum(sum(t.values()) for t in transit),
    )


def wafer_case(case):
    common = dict(case_id=case.case_id, model=case.model,
                  mesh_name=f"{case.Px}x{case.Py}", rows=case.Px, cols=case.Py,
                  placement="contiguous_mesh", seq_len=case.S, profile="H1024",
                  die_flops=exp1.DIE_FLOPS)
    if case.operator_family == "gemm_rs":
        # Exp1 aligns the original logical workload uniformly, before search.
        alignment = math.lcm(exp1.FIXED_EPSILON_SLICES, case.D)
        m, n, k = (exp1.align_up(v, alignment) for v in case.logical_shape)
        return exp1.Case(**common, family="exp1_1", operator="GEMM_SECOND",
                         layer="attention" if case.stage == "o_proj" else "mlp",
                         gemm_position="second", logical_shape=case.logical_shape,
                         logical_flops=case.valid_flops, m=m, n=n, k=k)
    # Same fused gate/up arithmetic as Exp1; GPU retains TWO measured kernels.
    m = case.S * case.topk
    n = case.coarse_key[1] * case.gemm_execution_count
    k = case.coarse_key[2]
    return exp1.Case(**common, family="exp1_2",
                     operator="DISPATCH_GEMM" if case.stage == "up_gate" else "GEMM_COMBINE",
                     logical_shape=(m, n, k), logical_flops=2*m*n*k,
                     m=m, n=n, k=k, experts=case.D,
                     ep_role="dispatch" if case.stage == "up_gate" else "combine",
                     phase_shift_bytes_per_die=exp1.dense_shift_bytes((m//case.D, n, k)),
                     **balanced_routes(case))


def route_profile(wcase):
    return replace(profile(), personalized_route_floor_s=wcase.physical_route_floor_s,
                   personalized_max_hops=wcase.physical_max_hops)


def metadata(work, mesh, best):
    return dict(
        algorithm=best.schedule.key,
        sigma_comp=list(best.schedule.structure.partition.sigma_comp),
        sigma_comm=best.schedule.structure.partition.sigma_comm,
        local_shape=list(local_shape(work, mesh, best.schedule.structure)),
        phi=best.schedule.structure.phi,
        mechanisms=[m.value for m in best.schedule.structure.mechanisms],
        granularity=[asdict(g) for g in best.schedule.granularity],
        **exp1.communication_audit(work, mesh, best),
    )


def inter_only(wcase, native, max_slices, max_buffers):
    """Fixed canonical 4x4 dataflow; search only inter-die scheduling.

    Both sides retain Sigma, NoC placement, local work and collective streams.
    The isolated phases use the very same replay as the concurrent run.
    """
    work = Workload(wcase.m, wcase.n, wcase.k, experts=wcase.experts,
                    ep_role=wcase.ep_role, resident_bytes=0)
    shape = json.loads(native["optimized_local_shape"])
    m, n, k = shape
    local_bytes = 6 * (m*k + k*n)  # Pm=Pn=4, bf16
    def replay(flops, comm, transit=True):
        return exp1.replay_case(wcase, mode="no_partition", flops_per_die=flops,
                                local_bytes=local_bytes if flops else 0,
                                comm_bytes_per_die=comm, shift_bytes=0,
                                core_flops_s=wcase.die_flops/16,
                                include_transit=transit)
    compute = replay(work.flops/wcase.dies, 0, False).time_s
    partition = Partition(tuple(native["sigma_comp"].split("+")),
                          None if native["sigma_comm"] == "bottom"
                          else tuple(native["sigma_comm"].split("+")))
    mesh = Mesh(wcase.rows, wcase.cols, link_bw=exp1.D2D_BPS,
                peak_flops=work.flops/(wcase.dies*compute),
                sram_bytes=exp1.MAX_SRAM_BYTES_PER_DIE)
    search = optimize(work, mesh, profile=route_profile(wcase),
                      options=SearchOptions(max_slices=max_slices, max_buffers=max_buffers),
                      fixed_partitions=(partition,),
                      fixed_orientations=(native["optimized_schedule"].split(":")[2],))
    best = search.best
    comm = max(replay(0, best.communication_bytes_per_die).time_s,
               best.physical_link_floor_s, wcase.physical_route_floor_s)
    hop = wcase.physical_max_hops * mesh.per_hop_s
    on = max(best.latency_s, replay(work.flops/wcase.dies,
                                   best.communication_bytes_per_die).time_s) + hop
    return dict(compute_s=compute, communication_s=comm+hop,
                off_s=compute+comm+hop, on_s=on,
                local_bytes_per_die=local_bytes, intra_schedule="canonical_mn_4x4",
                evidence="searched_inter_with_fixed_16core_resource_replay",
                **metadata(work, mesh, best))


def gpu_candidates(case, lut, max_slices, max_buffers):
    """Search collectives using exactly the existing measured kernel shapes.

    Numerical slices are analytical overlap units, not new measured kernels.
    No measurement is interpolated to support an unmeasured Sigma.
    """
    if case.operator_family == "gemm_rs":
        work = Workload(*case.runtime_shape, resident_bytes=0)
        kernels = (
            ("1d_ring_c_eq_d", case.ring_key, case.D,
             (Partition(("k",), ("m",)), Partition(("k",), ("n",)), Partition(("k",), None))),
            ("2d_row_column", case.rc_key, 1,
             (Partition(("k", "n"), ("m",)), Partition(("k", "n"), None))),
        )
        p = profile()
    else:
        # D balanced rank buckets permit fractional expert ownership; actual E
        # is kept in the LUT execution count and in the ownership audit.
        work = Workload(case.S*case.topk, case.coarse_key[1], case.coarse_key[2],
                        experts=case.D,
                        ep_role="dispatch" if case.stage == "up_gate" else "combine",
                        resident_bytes=0)
        kernels = (
            ("balanced_source_expert_chunk", case.chunk_key,
             case.gemm_execution_count*case.experts, (Partition(("e",), ("t",)),)),
        )
        routes = balanced_routes(case)
        p = replace(profile(), personalized_route_floor_s=routes["physical_route_floor_s"],
                    personalized_max_hops=routes["physical_max_hops"])
    results = []
    for kernel, key, count, partitions in kernels:
        compute = lut.lookup(key)*count*1e-9
        # This effective rate reproduces the measured aggregate local time.
        mesh = Mesh(case.Px, case.Py, link_bw=exp1.D2D_BPS,
                    peak_flops=work.flops/(case.D*compute),
                    sram_bytes=exp1.MAX_SRAM_BYTES_PER_DIE)
        search = optimize(work, mesh, profile=p,
                          options=SearchOptions(max_slices=max_slices, max_buffers=max_buffers),
                          fixed_partitions=partitions, fixed_orientations=("xy",))
        best = search.best
        # Standalone streams execute as serial phases, paying one startup each.
        costs = stream_costs(work, mesh, best.schedule.structure, p)
        comm = sum(c.tau+c.omega for c in costs)
        if not math.isclose(best.compute_busy_s, compute, rel_tol=1e-12):
            raise AssertionError("GPU search must preserve measured compute duration")
        results.append(dict(
            kernel=kernel, lookup_key=list(key), lookup_latency_ns=lut.lookup(key),
            execution_count=count, compute_s=compute, communication_s=comm,
            off_s=compute+comm, on_s=best.latency_s,
            search_stats={k:v for k,v in asdict(search.stats).items() if k != "wall_time_s"},
            evidence=lut.evidence, **metadata(work, mesh, best),
        ))
    return min(results, key=lambda x:(x["on_s"], x["algorithm"], x["kernel"])), results
