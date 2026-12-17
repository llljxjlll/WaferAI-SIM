"""Run V4 theory-first pruning and compare it with the previous V3 results.

Usage from the workspace root::

    python .\python\generate_v4_v1.py

The main output is ``outputs/v4_v1/v4-v1.csv``.  The companion summary CSV
contains Top-1/5/10 hit rates.  The reference strategy is the strategy family
selected in the existing V3 analytical-model CSV; it is not hardware ground
truth.  EP/A2A rows are preserved in the detail output, but excluded from hit
rates because the attached coarse AG/RS/AR equations do not model personalized
all-to-all traffic.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
    import generate_v3_bound_sweep as bound
    import mesh_overlap_v3 as v3
    import mesh_overlap_v4 as theory
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import generate_v3_bound_sweep as bound
    from python import mesh_overlap_v3 as v3
    from python import mesh_overlap_v4 as theory


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "v4_v1"
REFERENCE_CSV = ROOT / "outputs" / "v3_bound_v1" / "model_matrix_v3_bound_results_v1.csv"
ELEMENT_BYTES = base.ELEMENT_BYTES
PEAK_FLOPS_PER_DIE = base.PEAK_FLOPS_PER_DIE
D2D_BW = base.LINK_BW_PER_DIRECTION
KEEP_WITHIN = 1.20

DETAIL_HEADERS = [
    "序号", "测试ID", "参数情景", "实际瓶颈", "模型", "模型ID", "工作负载",
    "矩阵算子", "M", "N", "K", "网格", "芯片数", "本地内存带宽_GBps每芯片",
    "公式范围", "P1", "P2", "P×", "消息延迟阈值_KB", "阈值建议σ",
    "1D理论下界_ns", "2D理论下界_ns", "全局理论最优下界_ns",
    "高粒度保留σ", "细粒度保留切分或数据流", "全候选点数", "剪枝后候选点数",
    "理论候选剪枝率_百分比", "基准正确策略族", "理论排名", "理论Top1策略",
    "理论Top1时间_ns", "命中Top1", "命中Top5", "命中Top10", "Top10理论策略_JSON",
    "命中率口径",
]

SUMMARY_HEADERS = [
    "统计范围", "参数情景", "网格", "基准策略σ", "有效样本数", "被剪枝样本数",
    "Top1命中数", "Top1命中率_百分比", "Top5命中数", "Top5命中率_百分比",
    "Top10命中数", "Top10命中率_百分比", "候选平均剪枝率_百分比",
]


def _effective_shape(case: dict[str, Any]) -> tuple[int, int, int]:
    """Match the V3 experiment's folding of independent GEMMs into M."""
    matrix = case["matrix"]
    separate_gemms = max(1, int(matrix["batch_gemms"]))
    routed_experts = (max(1, int(matrix["expert_instances_per_layer"]))
                      if matrix.get("route_kind") == "routed" else 1)
    return (int(matrix["M"]) * separate_gemms * routed_experts,
            int(matrix["N"]), int(matrix["K"]))


def _profile_memory_bytes(case: dict[str, Any]) -> float:
    return bound._matrix_memory_bytes(case)


def _test_id(case: dict[str, Any], regime_id: str, rows: int, cols: int) -> str:
    return f"{case['test_case_id']}.{regime_id}.{rows}x{cols}"


def _read_reference(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 V3 对照 CSV：{path}。请先运行 python/generate_v3_bound_sweep.py。"
        )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["测试ID"]: row for row in rows}


def _build_workload(
    case: dict[str, Any], *, sigma: str, split_dim: str | None,
    dataflow: str | None, memory_bytes: float, payload_bytes: float,
) -> v3.Workload:
    m, n, k = _effective_shape(case)
    common = {"element_bytes": ELEMENT_BYTES, "memory_bytes": memory_bytes}
    if sigma == "tp1d":
        return v3.Workload(
            f"v4_tp1d_{split_dim}_{m}_{n}_{k}", v3.Sigma.TP1D, m, n, k,
            split_dim=split_dim, collective_kind=v3.CollectiveKind.AUTO,
            **common,
        )
    if sigma == "tp2d":
        assert dataflow is not None
        return v3.Workload(
            f"v4_tp2d_{dataflow}_{m}_{n}_{k}", v3.Sigma.TP2D, m, n, k,
            dataflow=getattr(v3.Dataflow, dataflow.upper()),
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
            **common,
        )
    return v3.Workload(
        f"v4_ep_{m}_{n}_{k}", v3.Sigma.EP, m, n, k,
        ep_role="dispatch", payload_bytes=payload_bytes,
        element_bytes=ELEMENT_BYTES,
    )


def _coarse(
    case: dict[str, Any], rows: int, cols: int, regime: dict[str, Any],
) -> tuple[theory.CoarseTheory, dict[str, float], dict[str, float]]:
    m, n, k = _effective_shape(case)
    mesh = base._make_mesh(rows, cols)
    mesh = replace(mesh,
                   memory_bw_bytes_per_s_per_die=regime["memory_bw_bytes_per_s_per_die"])
    # V* uses alpha0=startup and o0=per-hop + router arbitration + credit return.
    fixed_round = (mesh.per_hop_latency_s + mesh.arbitration_latency_s
                   + mesh.backpressure_latency_s)
    result = theory.compute_coarse_theory(
        m=m, n=n, k=k, mesh_size=mesh.size,
        peak_flops_per_die=mesh.peak_flops,
        d2d_bandwidth_bytes_per_s=D2D_BW,
        element_bytes=ELEMENT_BYTES,
        startup_s=mesh.startup_s,
        fixed_round_overhead_s=fixed_round,
        memory_bytes_total=_profile_memory_bytes(case),
        local_memory_bandwidth_per_die=mesh.memory_bw_bytes_per_s_per_die,
        keep_within=KEEP_WITHIN,
    )
    return result, dict(result.one_d_scores_s), dict(result.two_d_scores_s)


def _all_candidates(
    case: dict[str, Any], rows: int, cols: int, regime: dict[str, Any],
) -> dict[str, list[tuple[v3.Workload, v3.Candidate]]]:
    """Generate every legal V3 point once, so pruning counts are exact."""
    m, n, k = _effective_shape(case)
    memory_bytes = _profile_memory_bytes(case)
    mesh = replace(base._make_mesh(rows, cols),
                   memory_bw_bytes_per_s_per_die=regime["memory_bw_bytes_per_s_per_die"])
    by_family: dict[str, list[tuple[v3.Workload, v3.Candidate]]] = defaultdict(list)
    for split_dim in theory.DIMENSIONS:
        workload = _build_workload(
            case, sigma="tp1d", split_dim=split_dim, dataflow=None,
            memory_bytes=memory_bytes, payload_bytes=0.0,
        )
        for candidate in v3.generate_candidates_v3(mesh, workload):
            by_family[f"tp1d:{split_dim}"].append((workload, candidate))
    for dataflow in theory.TP2D_CUTS:
        workload = _build_workload(
            case, sigma="tp2d", split_dim=None, dataflow=dataflow,
            memory_bytes=memory_bytes, payload_bytes=0.0,
        )
        for candidate in v3.generate_candidates_v3(mesh, workload):
            by_family[f"tp2d:{dataflow}"].append((workload, candidate))
    return by_family


def _score_families(
    all_candidates: dict[str, list[tuple[v3.Workload, v3.Candidate]]],
    keep_1d: tuple[str, ...], keep_2d: tuple[str, ...],
    mesh: v3.Mesh,
) -> tuple[list[dict[str, Any]], int, int]:
    """Apply coarse pruning, then evaluate only retained tile/slice candidates.

    V3's evaluator implements the fine-granularity topology and latency model.
    TP1D's M/N tensor payload is then corrected to the updated document's
    mapping before applying its max-plus flow-shop equation.  TP2D already uses
    the updated OS/IS/WS axis mapping, so its full V3 timeline is retained.
    """
    all_points = sum(len(points) for points in all_candidates.values())
    retained_points = 0
    best_by_family: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    keep_keys = ({f"tp1d:{dim}" for dim in keep_1d}
                 | {f"tp2d:{flow}" for flow in keep_2d})
    for family, points in all_candidates.items():
        if family not in keep_keys:
            continue
        retained_points += len(points)
        for workload, candidate in points:
            plan = v3.evaluate_candidate_v3(mesh, workload, candidate)
            if not plan.feasible:
                continue
            key = theory.family_key(plan)
            fine_time_s = plan.total_time_s
            if workload.sigma == v3.Sigma.TP1D:
                # The V3 topological model supplies route distance, per-hop,
                # arbitration, backpressure, and startup estimates.  Correct
                # its byte-proportional service term for the updated TP1D
                # tensor mapping, then apply the document's max-plus pipeline:
                # max(C,M) + min(C/U,M/U).
                volume_ratio = theory.tp1d_updated_to_legacy_volume_ratio(
                    workload.m, workload.n, workload.k, candidate.split_dim,
                )
                corrected_network_s = (
                    plan.network_bandwidth_time_s * volume_ratio
                    + plan.per_hop_latency_time_s
                    + plan.arbitration_time_s
                    + plan.backpressure_time_s
                )
                corrected_communication_s = corrected_network_s + plan.startup_time_s
                if candidate.mu_x == v3.Mu.EPSILON:
                    units = max(1, candidate.slices)
                else:
                    split_length = workload.dim_size(candidate.split_dim)
                    units = max(1, math.ceil(split_length / candidate.tile))
                compute_s = plan.compute_time_s
                fine_time_s = (
                    max(compute_s, corrected_communication_s)
                    + min(compute_s / units, corrected_communication_s / units)
                )
                # Preserve the explicit V3 complexity/idle correction while
                # replacing only the fine-grained max-plus elapsed time.
                v3_penalty = (plan.objective_s / plan.total_time_s
                              if plan.total_time_s > 0 else 1.0)
                score = fine_time_s * v3_penalty
            else:
                score = plan.objective_s
            previous = best_by_family.get(key)
            if previous is None or score < previous["score_s"]:
                best_by_family[key] = {
                    "key": key,
                    "score_s": score,
                    "time_s": fine_time_s,
                    "phi": plan.phi,
                    "mu_x": plan.mechanisms[0],
                    "mu_y": plan.mechanisms[1] if len(plan.mechanisms) > 1 else "",
                    "tile": plan.tile,
                    "slices": plan.slices,
                    "axis_order": plan.axis_order,
                    "algorithm": plan.collective_algorithm,
                }
    ranked = sorted(best_by_family.values(), key=lambda item: item["score_s"])
    return ranked, all_points, retained_points


def _target_key(row: dict[str, str]) -> tuple[str, str, int, str, str]:
    return theory.family_key_from_row(row)


def _top_plan_json(ranked: list[dict[str, Any]], limit: int = 10) -> str:
    output = []
    for rank, item in enumerate(ranked[:limit], 1):
        output.append({
            "排名": rank,
            "策略族": theory.family_label(item["key"]),
            "细粒度估算_ns": round(item["score_s"] * 1e9, 3),
            "流水端到端_ns": round(item["time_s"] * 1e9, 3),
            "tile": item["tile"], "S": item["slices"],
            "轴顺序": item["axis_order"], "通信算法": item["algorithm"],
        })
    return json.dumps(output, ensure_ascii=False, separators=(",", ":"))


def _detail_row(
    index: int, case: dict[str, Any], old: dict[str, str], rows: int, cols: int,
    regime: dict[str, Any], coarse: theory.CoarseTheory,
    one_d_scores: dict[str, float], two_d_scores: dict[str, float],
    ranked: list[dict[str, Any]], all_points: int, retained_points: int,
) -> dict[str, Any]:
    old_key = _target_key(old)
    is_ep = old_key[0] == "ep"
    retained_labels = ([f"TP1D-{dim.upper()}" for dim in coarse.retained_one_d_dims]
                       + [f"TP2D-{flow.upper()}" for flow in coarse.retained_two_d_flows])
    key_to_rank = {item["key"]: rank for rank, item in enumerate(ranked, 1)}
    target_rank = key_to_rank.get(old_key)
    hit1 = target_rank == 1 if not is_ep else None
    hit5 = target_rank is not None and target_rank <= 5 if not is_ep else None
    hit10 = target_rank is not None and target_rank <= 10 if not is_ep else None
    row_mesh = f"{rows}x{cols}"
    local_bw_gbps = regime["memory_bw_bytes_per_s_per_die"] / 1e9
    sigma_1d = min(one_d_scores.values())
    sigma_2d = min(two_d_scores.values())
    best_item = ranked[0] if ranked else None
    prune_percent = (100.0 * (all_points - retained_points) / all_points
                     if all_points else 0.0)
    target_name = theory.family_label(old_key)
    actual_bound = old.get("实际瓶颈", "")
    formula_scope = (
        "EP个性化A2A：论文AG/RS/AR粗剪枝公式不覆盖" if is_ep else
        ("TP1D按新版M→KN、N→MK、K→MN；TP2D按OS/IS/WS映射；二维连续分配下界，"
         "2x3矩形网格近似，细粒度使用真实轴网格" if rows != cols else
         "TP1D按新版M→KN、N→MK、K→MN；TP2D按OS/IS/WS映射；"
         "1D max-plus与2D依赖流水估算")
    )
    if is_ep:
        # Retain the row for completeness, but do not invent an A2A score from
        # equations whose stated communication model excludes personalization.
        best_label, best_ns, rank_text = "不适用（A2A公式未覆盖）", "", "不纳入"
        hit1_text = hit5_text = hit10_text = "不纳入"
        list_json = "[]"
    else:
        best_label = theory.family_label(best_item["key"]) if best_item else "无可行候选"
        best_ns = best_item["score_s"] * 1e9 if best_item else ""
        rank_text = target_rank if target_rank is not None else "已剪枝/候选缺失"
        hit1_text = "是" if hit1 else "否"
        hit5_text = "是" if hit5 else "否"
        hit10_text = "是" if hit10 else "否"
        list_json = _top_plan_json(ranked)

    v1_hint = "；".join(f"切{dim.upper()} {one_d_scores[dim]*1e9:.1f}ns"
                        for dim in theory.DIMENSIONS)
    v2_hint = "；".join(f"{flow.upper()} {two_d_scores[flow]*1e9:.1f}ns"
                        for flow in theory.TP2D_CUTS)
    # Show both the coarse threshold suggestion and the fine candidates retained
    # by the 20% lower-bound margin; the two have distinct meanings.
    threshold_advice = f"阈值倾向{coarse.threshold_preference.upper()}；20%下界筛选决定最终保留集"
    ratio = "" if is_ep else prune_percent
    return {
        "序号": index,
        "测试ID": old["测试ID"],
        "参数情景": regime["name"],
        "实际瓶颈": actual_bound,
        "模型": old.get("模型", ""), "模型ID": old.get("模型ID", ""),
        "工作负载": old.get("工作负载", ""), "矩阵算子": old.get("矩阵算子", ""),
        "M": _effective_shape(case)[0], "N": _effective_shape(case)[1], "K": _effective_shape(case)[2],
        "网格": row_mesh, "芯片数": rows * cols,
        "本地内存带宽_GBps每芯片": round(local_bw_gbps, 3),
        "公式范围": formula_scope,
        "P1": round(coarse.p1, 4), "P2": round(coarse.p2, 4), "P×": round(coarse.p_cross, 4),
        "消息延迟阈值_KB": round(coarse.message_threshold_bytes / 1024.0, 3),
        "阈值建议σ": threshold_advice,
        "1D理论下界_ns": round(sigma_1d * 1e9, 3),
        "2D理论下界_ns": round(sigma_2d * 1e9, 3),
        "全局理论最优下界_ns": round(coarse.theoretical_best_s * 1e9, 3),
        "高粒度保留σ": "、".join((
            (["TP1D"] if coarse.retained_one_d_dims else [])
            + (["TP2D"] if coarse.retained_two_d_flows else [])
        )),
        "细粒度保留切分或数据流": "、".join(retained_labels),
        "全候选点数": all_points, "剪枝后候选点数": retained_points,
        "理论候选剪枝率_百分比": round(ratio, 3) if ratio != "" else "",
        "基准正确策略族": target_name,
        "理论排名": rank_text,
        "理论Top1策略": best_label,
        "理论Top1时间_ns": round(best_ns, 3) if best_ns != "" else "",
        "命中Top1": hit1_text, "命中Top5": hit5_text, "命中Top10": hit10_text,
        "Top10理论策略_JSON": list_json,
        "命中率口径": ("不适用：A2A未建模" if is_ep else
                      "命中历史V3所选策略族；仅为解析模型基线，不是硬件实测真值"),
    }


def _summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calculate Top-K rates without counting EP or unsupported rows."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["命中率口径"] == "不适用：A2A未建模":
            continue
        groups = [
            ("总体", "全部", "全部", "全部"),
            ("按参数情景", row["参数情景"], "全部", "全部"),
            ("按网格", "全部", row["网格"], "全部"),
            ("按基准σ", "全部", "全部", row["基准正确策略族"].split("·", 1)[0]),
            ("按情景和网格", row["参数情景"], row["网格"], "全部"),
        ]
        for group in groups:
            grouped[group].append(row)

    output = []
    for (scope, regime, mesh, sigma), subset in grouped.items():
        count = len(subset)
        pruned = sum(not isinstance(row["理论排名"], int) for row in subset)
        hits = {}
        for k in (1, 5, 10):
            hits[k] = sum(row[f"命中Top{k}"] == "是" for row in subset)
        output.append({
            "统计范围": scope, "参数情景": regime, "网格": mesh,
            "基准策略σ": sigma, "有效样本数": count, "被剪枝样本数": pruned,
            "Top1命中数": hits[1], "Top1命中率_百分比": round(100 * hits[1] / count, 2) if count else 0,
            "Top5命中数": hits[5], "Top5命中率_百分比": round(100 * hits[5] / count, 2) if count else 0,
            "Top10命中数": hits[10], "Top10命中率_百分比": round(100 * hits[10] / count, 2) if count else 0,
            "候选平均剪枝率_百分比": round(
                sum(float(row["理论候选剪枝率_百分比"]) for row in subset)
                / count, 2,
            ) if count else 0,
        })
    return output


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_CSV,
                        help="历史V3结果CSV，用其策略族作命中率基线")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="V4 CSV输出目录")
    args = parser.parse_args()

    reference = _read_reference(args.reference)
    models = base._model_table()
    scenarios = [base._expanded_scenario(model, spec)
                 for model in models for spec in base._scenario_specs()]
    cases = base._select_test_cases(scenarios, models)
    expected = len(cases) * len(base.MESHES) * len(bound.ROOFLINE_REGIMES)
    if expected > 500:
        raise RuntimeError(f"拒绝生成 {expected} 行，V4 CSV上限为500")

    detail_rows: list[dict[str, Any]] = []
    serial = 0
    cache: dict[tuple[Any, ...], tuple[list[dict[str, Any]], int, int]] = {}
    print(f"V4 分层剪枝开始：{len(cases)} 个矩阵 × {len(base.MESHES)} 个网格 × "
          f"{len(bound.ROOFLINE_REGIMES)} 个内存情景 = {expected} 行；"
          f"Top-K参照：历史V3解析模型策略族。", flush=True)

    for case_index, case in enumerate(cases, 1):
        m, n, k = _effective_shape(case)
        memory_bytes = _profile_memory_bytes(case)
        for regime in bound.ROOFLINE_REGIMES:
            for rows, cols in base.MESHES:
                serial += 1
                test_id = _test_id(case, regime["id"], rows, cols)
                old = reference.get(test_id)
                if old is None:
                    raise KeyError(f"V3参考CSV缺少测试ID：{test_id}")
                if old.get("并行策略σ", "").strip().lower() == "ep":
                    # EP is explicitly outside the paper equations; no fictitious
                    # pruning run or hit score is reported for personalized A2A.
                    mesh = replace(base._make_mesh(rows, cols),
                                   memory_bw_bytes_per_s_per_die=regime["memory_bw_bytes_per_s_per_die"])
                    dummy = theory.compute_coarse_theory(
                        m=m, n=n, k=k, mesh_size=mesh.size,
                        peak_flops_per_die=mesh.peak_flops,
                        d2d_bandwidth_bytes_per_s=D2D_BW, element_bytes=ELEMENT_BYTES,
                        startup_s=mesh.startup_s,
                        fixed_round_overhead_s=(mesh.per_hop_latency_s + mesh.arbitration_latency_s
                                                + mesh.backpressure_latency_s),
                        memory_bytes_total=memory_bytes,
                        local_memory_bandwidth_per_die=mesh.memory_bw_bytes_per_s_per_die,
                    )
                    row = _detail_row(serial, case, old, rows, cols, regime,
                                      dummy, dict(dummy.one_d_scores_s),
                                      dict(dummy.two_d_scores_s), [], 0, 0)
                    detail_rows.append(row)
                    continue

                coarse, one_d_scores, two_d_scores = _coarse(case, rows, cols, regime)
                mesh = replace(base._make_mesh(rows, cols),
                               memory_bw_bytes_per_s_per_die=regime["memory_bw_bytes_per_s_per_die"])
                cache_key = (
                    m, n, k, round(memory_bytes), rows, cols,
                    regime["memory_bw_bytes_per_s_per_die"],
                    coarse.retained_one_d_dims, coarse.retained_two_d_flows,
                )
                if cache_key not in cache:
                    all_candidates = _all_candidates(case, rows, cols, regime)
                    cache[cache_key] = _score_families(
                        all_candidates, coarse.retained_one_d_dims,
                        coarse.retained_two_d_flows, mesh,
                    )
                ranked, all_points, retained_points = cache[cache_key]
                row = _detail_row(
                    serial, case, old, rows, cols, regime, coarse,
                    one_d_scores, two_d_scores, ranked, all_points, retained_points,
                )
                detail_rows.append(row)
        if case_index % 4 == 0 or case_index == len(cases):
            print(f"V4 进度：矩阵 {case_index}/{len(cases)}；已产出 {len(detail_rows)}/{expected} 行；"
                  f"唯一细粒度搜索缓存 {len(cache)} 项。", flush=True)

    if len(detail_rows) != expected:
        raise AssertionError(f"CSV行数 {len(detail_rows)}，预期 {expected}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "v4-v1.csv"
    summary_path = args.output_dir / "v4-v1-summary.csv"
    with detail_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DETAIL_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(detail_rows)
    summary_rows = _summary_rows(detail_rows)
    with summary_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(summary_rows)

    overall = next(row for row in summary_rows if row["统计范围"] == "总体")
    print("V4 完成。Top-K 基线为历史 V3 解析模型策略族（EP/A2A不纳入）。", flush=True)
    print(f"有效样本：{overall['有效样本数']}；被剪枝样本：{overall['被剪枝样本数']}；"
          f"Top1={overall['Top1命中率_百分比']:.2f}% "
          f"({overall['Top1命中数']}/{overall['有效样本数']})；"
          f"Top5={overall['Top5命中率_百分比']:.2f}% "
          f"({overall['Top5命中数']}/{overall['有效样本数']})；"
          f"Top10={overall['Top10命中率_百分比']:.2f}% "
          f"({overall['Top10命中数']}/{overall['有效样本数']})", flush=True)
    print(f"明细：{detail_path}\n汇总：{summary_path}", flush=True)


if __name__ == "__main__":
    main()
