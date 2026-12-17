"""V4-1: sigma-only pruning using the revised cross-die lower bounds.

Run from the verify04 workspace root::

    python .\\python\\v4.py

The estimator first computes a physical-mesh-aware lower bound for each
non-personalized TP sigma. It calibrates one conservative residual from the
minimum per-sigma reference time in each matching workload/mesh/bandwidth
context, then prunes only sigma families. Phi, mechanism, tile, slice count,
and axis order remain in the fine search.

The available default reference is the prior V3-V4 analytical-model CSV. It is
not hardware measurement data. A measurement CSV with the same columns can be
passed with --reference; the report records the source and provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
    import mesh_overlap_v3 as v3
    import mesh_overlap_v4 as theory_helpers
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import mesh_overlap_v3 as v3
    from python import mesh_overlap_v4 as theory_helpers


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "outputs" / "v3_v4" / "v3-v4.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "v4-1output"
PEAK_FLOPS_PER_DIE = 131.072e12
ELEMENT_BYTES = base.ELEMENT_BYTES

DETAIL_HEADERS = [
    "序号", "对照组ID", "用例ID", "工作负载", "矩阵算子", "通信语义",
    "M", "N", "K", "网格", "芯片数", "D2D带宽_TBps每边每方向",
    "计算下界C0_ns", "1D通信量_V1_bytes", "1D_eta最大值",
    "1D理论下界_ns", "2D流量X_bytes", "2D流量Y_bytes", "2D_eta总",
    "2D理论下界_ns", "1D参考最短时间x_ns", "1D残差r",
    "2D参考最短时间x_ns", "2D残差r", "全局最大残差r",
    "理论最低下界σ", "保留σ", "被剪枝σ", "全候选数", "保留候选数",
    "σ剪枝候选率_百分比", "基准最优策略族", "剪枝搜索Top1策略族",
    "基准策略排名", "Top1重合", "Top5重合", "保留搜索Top5_JSON",
    "命中率口径",
]

SUMMARY_HEADERS = [
    "统计范围", "有效TP样本数", "全候选数", "保留候选数",
    "被剪枝候选数", "σ候选剪枝率_百分比", "保留两种σ的样本数",
    "仅保留1D的样本数", "仅保留2D的样本数", "Top1命中数",
    "Top1重合率_百分比", "Top5命中数", "Top5重合率_百分比",
    "全局最大残差r", "理论下界高于参考时间的点数",
]


def _read_reference(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"找不到参考数据 CSV：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"参考 CSV 没有数据行：{path}")
    required = {
        "对照组ID", "用例ID", "M", "N", "K", "网格行数", "网格列数",
        "D2D带宽_TBps每边每方向", "搜索σ维数", "估算端到端_ns",
        "工作负载通信类型",
    }
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError("参考 CSV 缺少列：" + ", ".join(missing))
    return rows


def _row_strategy_key(row: dict[str, str]) -> tuple[str, str, int, str, str]:
    """Convert one selected TP result into a tile-independent strategy family."""
    sigma_dim = row["搜索σ维数"].strip()
    sigma = "tp1d" if sigma_dim == "1D" else "tp2d"
    axis = (row.get("切分维度", "") if sigma == "tp1d"
            else row.get("GEMM数据流", ""))
    if not axis or axis == "-":
        axis = row.get("切分维度", "")
    phi_text = row.get("GEMM映射Φ", "1")
    phi = int(float(phi_text)) if phi_text not in ("", "-") else 1
    mu_x = row.get("GEMM机制μx", "").strip().lower()
    mu_y = row.get("GEMM机制μy", "").strip().lower()
    if mu_x == "-":
        mu_x = ""
    if mu_y == "-":
        mu_y = ""
    return sigma, axis.strip().lower(), phi, mu_x, mu_y


def _theoretical_bounds(row: dict[str, str]) -> dict[str, float | str]:
    """Implement revised-document LB(Sigma), maximizing legal Phi analytically.

    Let a <= b <= c be the sorted GEMM dimensions and X >= Y the mesh axes.
    For 1D, cut c and communicate V1=e*a*b; the document's best legal mapping
    has eta_max=2. For 2D, cut b and c, and compare the two Phi orientations.
    Each axis is an open line with eta_axis=1; combining two independent flows
    gives eta_total=(Vx+Vy)/max(Vx,Vy), so communication time is the slower
    axis's bytes divided by link bandwidth.
    """
    m, n, k = (int(row[name]) for name in ("M", "N", "K"))
    mesh_rows, mesh_cols = (int(row[name]) for name in ("网格行数", "网格列数"))
    p = mesh_rows * mesh_cols
    bandwidth = float(row["D2D带宽_TBps每边每方向"]) * 1e12
    if min(m, n, k, p, bandwidth, PEAK_FLOPS_PER_DIE, ELEMENT_BYTES) <= 0:
        raise ValueError(f"输入物理量必须为正数：{row['对照组ID']}")

    a, b, c = sorted((m, n, k))
    x_axis, y_axis = max(mesh_rows, mesh_cols), min(mesh_rows, mesh_cols)
    c0 = 2.0 * m * n * k / (p * PEAK_FLOPS_PER_DIE)

    v1 = ELEMENT_BYTES * a * b
    eta1 = 2.0
    comm1 = v1 / (eta1 * bandwidth)
    lb1 = max(c0, comm1)

    # Phi's legal axis orientation is optimized inside the lower bound. Pair
    # the longer tensor cut with the longer physical axis when that balances
    # the two line loads; still compare the transpose rather than assuming it.
    orientations = [
        (ELEMENT_BYTES * a * c / x_axis,
         ELEMENT_BYTES * a * b / y_axis,
         "c映射长轴"),
        (ELEMENT_BYTES * a * b / x_axis,
         ELEMENT_BYTES * a * c / y_axis,
         "b映射长轴"),
    ]
    vx, vy, orientation = min(orientations, key=lambda item: max(item[0], item[1]))
    eta2 = (vx + vy) / max(vx, vy) if max(vx, vy) > 0 else 1.0
    comm2 = (vx + vy) / (eta2 * bandwidth)
    lb2 = max(c0, comm2)

    return {
        "c0_s": c0, "v1_bytes": v1, "eta1": eta1,
        "lb1_s": lb1, "vx_bytes": vx, "vy_bytes": vy,
        "eta2": eta2, "lb2_s": lb2, "orientation": orientation,
        "a": a, "b": b, "c": c, "mesh_x": x_axis, "mesh_y": y_axis,
    }


def _group_reference(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    grouped: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        sigma = row["搜索σ维数"].strip()
        if sigma not in ("1D", "2D"):
            continue
        grouped[row["对照组ID"]][sigma].append(row)
    return grouped


def _reference_min(group: dict[str, list[dict[str, str]]], sigma: str
                   ) -> tuple[float | None, dict[str, str] | None]:
    points = group.get(sigma, [])
    if not points:
        return None, None
    # A measurement CSV may contain multiple plans/repeats for one sigma.
    # The requested x is the minimum time in that matching Sigma/context.
    selected = min(points, key=lambda row: float(row["估算端到端_ns"]))
    return float(selected["估算端到端_ns"]) * 1e-9, selected


def _build_calibration(
    grouped: dict[str, dict[str, list[dict[str, str]]]],
) -> tuple[float, list[dict[str, Any]], int]:
    points: list[dict[str, Any]] = []
    negative = 0
    for group_id, sigma_rows in grouped.items():
        first = next(iter(sigma_rows.values()))[0]
        # The attached lower-bound equations cover non-personalized AG/RS/AR.
        # Personalized A2A has a different bisection-bandwidth model.
        if first.get("工作负载通信类型", "").startswith("EP"):
            continue
        bounds = _theoretical_bounds(first)
        for sigma, bound_key in (("1D", "lb1_s"), ("2D", "lb2_s")):
            x_s, _source_row = _reference_min(sigma_rows, sigma)
            if x_s is None:
                continue
            lower_s = float(bounds[bound_key])
            residual = (x_s - lower_s) / lower_s
            if residual < 0:
                negative += 1
            points.append({
                "group_id": group_id, "sigma": sigma,
                "x_s": x_s, "lower_s": lower_s, "r": residual,
            })
    if not points:
        raise ValueError("没有可用于 Sigma 下界校准的 TP 数据")
    return max(float(point["r"]) for point in points), points, negative


def _all_tp_candidates(
    mesh: v3.Mesh, m: int, n: int, k: int,
) -> dict[str, list[tuple[v3.Workload, v3.Candidate]]]:
    """Enumerate every legal V3 TP point; this function prunes no Phi or M."""
    by_sigma: dict[str, list[tuple[v3.Workload, v3.Candidate]]] = {
        "1D": [], "2D": [],
    }
    for dim in ("m", "n", "k"):
        workload = v3.Workload(
            f"v4_1_tp1d_{dim}_{m}_{n}_{k}", v3.Sigma.TP1D, m, n, k,
            element_bytes=ELEMENT_BYTES, split_dim=dim,
            collective_kind=v3.CollectiveKind.AUTO,
        )
        by_sigma["1D"].extend(
            (workload, candidate)
            for candidate in v3.generate_candidates_v3(mesh, workload)
        )
    for dataflow in (v3.Dataflow.OS, v3.Dataflow.IS, v3.Dataflow.WS):
        workload = v3.Workload(
            f"v4_1_tp2d_{dataflow.value}_{m}_{n}_{k}", v3.Sigma.TP2D,
            m, n, k, element_bytes=ELEMENT_BYTES, dataflow=dataflow,
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
        )
        by_sigma["2D"].extend(
            (workload, candidate)
            for candidate in v3.generate_candidates_v3(mesh, workload)
        )
    return by_sigma


def _plan_family(workload: v3.Workload,
                 candidate: v3.Candidate) -> tuple[str, str, int, str, str]:
    sigma = workload.sigma.value
    axis = (candidate.split_dim if workload.sigma == v3.Sigma.TP1D
            else workload.dataflow.value)
    mu_x = candidate.mu_x.value
    mu_y = candidate.mu_y.value if candidate.mu_y is not None else ""
    return sigma, axis, candidate.phi, mu_x, mu_y


def _search_one_context(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all fine-grain plans inside the theory-retained Sigma set."""
    row = payload["reference_row"]
    mesh_rows, mesh_cols = int(row["网格行数"]), int(row["网格列数"])
    bandwidth = float(row["D2D带宽_TBps每边每方向"]) * 1e12
    mesh = base._make_mesh(mesh_rows, mesh_cols)
    from dataclasses import replace
    mesh = replace(mesh, link_bw=bandwidth, link_bw_x=bandwidth,
                   link_bw_y=bandwidth)
    all_by_sigma = _all_tp_candidates(
        mesh, int(row["M"]), int(row["N"]), int(row["K"]),
    )
    full_count = sum(len(points) for points in all_by_sigma.values())
    retained_sigmas = set(payload["retained_sigmas"])
    evaluated_count = 0
    feasible_count = 0
    best_by_family: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for sigma in ("1D", "2D"):
        if sigma not in retained_sigmas:
            continue
        for workload, candidate in all_by_sigma[sigma]:
            evaluated_count += 1
            plan = v3.evaluate_candidate_v3(mesh, workload, candidate)
            if not plan.feasible:
                continue
            feasible_count += 1
            family = _plan_family(workload, candidate)
            previous = best_by_family.get(family)
            # The revised equations predict elapsed time T. The former V3
            # heuristic score is deliberately not used for this ranking.
            if previous is None or plan.total_time_s < previous["time_s"]:
                best_by_family[family] = {
                    "key": family,
                    "time_s": plan.total_time_s,
                    "phi": plan.phi,
                    "mu_x": plan.mechanisms[0],
                    "mu_y": plan.mechanisms[1] if len(plan.mechanisms) > 1 else "",
                    "split_or_flow": axis if (axis := family[1]) else "",
                    "tile": plan.tile,
                    "slices": plan.slices,
                    "axis_order": plan.axis_order,
                    "algorithm": plan.collective_algorithm,
                }
    ranked = sorted(best_by_family.values(), key=lambda item: item["time_s"])
    target_key = tuple(payload["target_key"])
    target_rank = next((i for i, item in enumerate(ranked, 1)
                        if tuple(item["key"]) == target_key), None)
    top5 = [{
        "rank": index,
        "strategy_family": theory_helpers.family_label(tuple(item["key"])),
        "elapsed_ns": round(item["time_s"] * 1e9, 3),
        "phi": item["phi"], "mu_x": item["mu_x"], "mu_y": item["mu_y"],
        "tile": item["tile"], "slices": item["slices"],
        "axis_order": item["axis_order"], "algorithm": item["algorithm"],
    } for index, item in enumerate(ranked[:5], 1)]
    return {
        "group_id": payload["group_id"], "full_count": full_count,
        "evaluated_count": evaluated_count, "feasible_count": feasible_count,
        "best": ranked[0] if ranked else None, "target_rank": target_rank,
        "top5": top5,
    }


def _detail_record(
    serial: int,
    group_id: str,
    sigma_rows: dict[str, list[dict[str, str]]],
    r_global: float,
    raw_r_global: float,
    search: dict[str, Any] | None,
    lower_bound_violations: int,
) -> dict[str, Any]:
    first = next(iter(sigma_rows.values()))[0]
    is_ep = first.get("工作负载通信类型", "").startswith("EP")
    mode = first.get("工作负载", "")
    mesh = f"{first['网格行数']}x{first['网格列数']}"
    m, n, k = (int(first[name]) for name in ("M", "N", "K"))
    count_dies = int(first["网格行数"]) * int(first["网格列数"])
    bandwidth_tbps = float(first["D2D带宽_TBps每边每方向"])
    if is_ep:
        return {
            "序号": serial, "对照组ID": group_id, "用例ID": first.get("用例ID", ""),
            "工作负载": mode, "矩阵算子": first.get("矩阵算子", ""),
            "通信语义": first.get("工作负载通信类型", ""),
            "M": m, "N": n, "K": k, "网格": mesh, "芯片数": count_dies,
            "D2D带宽_TBps每边每方向": bandwidth_tbps,
            "命中率口径": "不适用：文档指出个性化A2A不适用AG/RS/AR下界",
        }

    bounds = _theoretical_bounds(first)
    lower1, lower2 = float(bounds["lb1_s"]), float(bounds["lb2_s"])
    x1, ref1 = _reference_min(sigma_rows, "1D")
    x2, ref2 = _reference_min(sigma_rows, "2D")
    r1 = (x1 - lower1) / lower1 if x1 is not None else None
    r2 = (x2 - lower2) / lower2 if x2 is not None else None
    best_lb = min(lower1, lower2)
    margin_threshold = best_lb * (1.0 + r_global)
    retained = [sigma for sigma, lb in (("1D", lower1), ("2D", lower2))
                if lb <= margin_threshold + 1e-18]
    pruned = [sigma for sigma in ("1D", "2D") if sigma not in retained]

    target_row = min(
        [row for row in (ref1, ref2) if row is not None],
        key=lambda row: float(row["估算端到端_ns"]),
    )
    target_key = _row_strategy_key(target_row)
    target_label = theory_helpers.family_label(target_key)
    best_plan = search["best"] if search else None
    top1_label = (theory_helpers.family_label(tuple(best_plan["key"]))
                  if best_plan else "无可行候选")
    target_rank = search.get("target_rank") if search else None
    top5 = search.get("top5", []) if search else []
    full_count = int(search["full_count"]) if search else 0
    kept_count = int(search["evaluated_count"]) if search else 0
    prune_rate = 100.0 * (full_count - kept_count) / full_count if full_count else 0.0
    result: dict[str, Any] = {
        "序号": serial, "对照组ID": group_id, "用例ID": first.get("用例ID", ""),
        "工作负载": mode, "矩阵算子": first.get("矩阵算子", ""),
        "通信语义": first.get("工作负载通信类型", ""),
        "M": m, "N": n, "K": k, "网格": mesh, "芯片数": count_dies,
        "D2D带宽_TBps每边每方向": bandwidth_tbps,
        "计算下界C0_ns": bounds["c0_s"] * 1e9,
        "1D通信量_V1_bytes": bounds["v1_bytes"],
        "1D_eta最大值": bounds["eta1"],
        "1D理论下界_ns": lower1 * 1e9,
        "2D流量X_bytes": bounds["vx_bytes"],
        "2D流量Y_bytes": bounds["vy_bytes"],
        "2D_eta总": bounds["eta2"],
        "2D理论下界_ns": lower2 * 1e9,
        "1D参考最短时间x_ns": x1 * 1e9 if x1 is not None else "",
        "1D残差r": r1 if r1 is not None else "",
        "2D参考最短时间x_ns": x2 * 1e9 if x2 is not None else "",
        "2D残差r": r2 if r2 is not None else "",
        "全局最大残差r": r_global,
        "理论最低下界σ": "1D" if lower1 <= lower2 else "2D",
        "保留σ": "、".join(retained), "被剪枝σ": "、".join(pruned),
        "全候选数": full_count, "保留候选数": kept_count,
        "σ剪枝候选率_百分比": prune_rate,
        "基准最优策略族": target_label,
        "剪枝搜索Top1策略族": top1_label,
        "基准策略排名": target_rank if target_rank is not None else "未出现在保留候选中",
        "Top1重合": "是" if target_rank == 1 else "否",
        "Top5重合": "是" if target_rank is not None and target_rank <= 5 else "否",
        "保留搜索Top5_JSON": json.dumps(top5, ensure_ascii=False, separators=(",", ":")),
        "命中率口径": "V3-V4每σ历史最优时间为参考；命中=参考策略族进入本次按端到端时间排序的Top-K；非硬件实测",
    }
    # Keep the raw global maximum visible if it was negative; the applied
    # margin is nonnegative so the minimum-theory Sigma can never be removed.
    result["全局最大残差r"] = raw_r_global
    return result


def _summary_row(scope: str, rows: list[dict[str, Any]], r_global: float,
                 violations: int) -> dict[str, Any]:
    valid = [row for row in rows if row.get("通信语义") == "TP非个性化集合通信"]
    all_candidates = sum(int(row.get("全候选数", 0) or 0) for row in valid)
    kept_candidates = sum(int(row.get("保留候选数", 0) or 0) for row in valid)
    top1 = sum(row.get("Top1重合") == "是" for row in valid)
    top5 = sum(row.get("Top5重合") == "是" for row in valid)
    both = sum(row.get("保留σ") == "1D、2D" for row in valid)
    only1 = sum(row.get("保留σ") == "1D" for row in valid)
    only2 = sum(row.get("保留σ") == "2D" for row in valid)
    count = len(valid)
    return {
        "统计范围": scope, "有效TP样本数": count,
        "全候选数": all_candidates, "保留候选数": kept_candidates,
        "被剪枝候选数": all_candidates - kept_candidates,
        "σ候选剪枝率_百分比": (100.0 * (all_candidates - kept_candidates)
                             / all_candidates if all_candidates else 0.0),
        "保留两种σ的样本数": both, "仅保留1D的样本数": only1,
        "仅保留2D的样本数": only2,
        "Top1命中数": top1, "Top1重合率_百分比": 100.0 * top1 / count if count else 0.0,
        "Top5命中数": top5, "Top5重合率_百分比": 100.0 * top5 / count if count else 0.0,
        "全局最大残差r": r_global,
        "理论下界高于参考时间的点数": violations,
    }


def _summary(rows: list[dict[str, Any]], r_global: float,
             violations: int) -> list[dict[str, Any]]:
    output = [_summary_row("总体", rows, r_global, violations)]
    for label, key in (("按工作负载", "工作负载"), ("按网格", "网格"),
                       ("按D2D带宽", "D2D带宽_TBps每边每方向")):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get("通信语义") == "TP非个性化集合通信":
                groups[str(row.get(key, ""))].append(row)
        for value, subset in sorted(groups.items()):
            output.append(_summary_row(f"{label}={value}", subset,
                                       r_global, violations))
    return output


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return json.dumps(str(value), ensure_ascii=False)
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _write_yaml(path: Path, rows: list[dict[str, Any]],
                summaries: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    lines = [
        "report_version: 1",
        "report_title: \"V4-1：基于新版理论下界的 Sigma-only 剪枝\"",
        "status: \"completed\"",
        f"reference_file: {_yaml_scalar(metadata['reference_file'])}",
        f"reference_provenance: {_yaml_scalar(metadata['provenance'])}",
        "reference_is_hardware_measurement: false",
        "scope: \"只剪枝 Sigma；保留 Sigma 内全部合法 Phi、机制、tile、S 与轴顺序候选\"",
        "excluded_scope: \"EP 个性化 A2A；新版文档说明 AG/RS/AR 下界不适用 A2A\"",
        "formulas:",
        "  compute_floor: \"C0 = 2*M*N*K/(P*F_peak_per_die)\"",
        "  sigma_1d: \"LB1D = max(C0, e*a*b/(eta1*BW)); a<=b<=c; eta1_max=2\"",
        "  sigma_2d: \"LB2D = max(C0, (Vx+Vy)/(eta2*BW)); eta2=(Vx+Vy)/max(Vx,Vy)\"",
        "  sigma_2d_axis_bytes: \"compare (Vx,Vy)=(e*a*c/X,e*a*b/Y) and transpose; X>=Y\"",
        "  calibration_residual: \"r=(x-LB)/LB; x is minimum reference time for the same context and Sigma\"",
        "  global_margin: \"R=max(r); apply max(0,R) for a nonnegative safety margin\"",
        "  sigma_retention: \"keep Sigma when LB_sigma <= min(LB_1D,LB_2D)*(1+max(0,R))\"",
        "  topk_overlap: \"reference family is present in the fine-search ranking by estimated end-to-end time\"",
        "hardware:",
        f"  peak_flops_per_die: {PEAK_FLOPS_PER_DIE}",
        f"  element_bytes: {ELEMENT_BYTES}",
        f"  global_max_r_raw: {_yaml_scalar(metadata['r_global_raw'])}",
        f"  global_max_r_applied: {_yaml_scalar(metadata['r_global'])}",
        f"  calibration_sample_count: {metadata['calibration_count']}",
        f"  lower_bound_violation_count: {metadata['lower_bound_violations']}",
        "summary:",
    ]
    for summary in summaries:
        lines.append("  -")
        for key, value in summary.items():
            lines.append(f"    {_yaml_scalar(key)}: {_yaml_scalar(value)}")
    lines.append("results:")
    for row in rows:
        lines.append("  -")
        for key, value in row.items():
            lines.append(f"    {_yaml_scalar(key)}: {_yaml_scalar(value)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="含逐Sigma参考时间的CSV；默认使用历史V3-V4结果")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="默认写入 outputs/v4-1output")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    reference_rows = _read_reference(args.reference)
    grouped = _group_reference(reference_rows)
    r_global_raw, calibration_points, violations = _build_calibration(grouped)
    r_global = max(0.0, r_global_raw)

    contexts: list[dict[str, Any]] = []
    for group_id, sigma_rows in grouped.items():
        first = next(iter(sigma_rows.values()))[0]
        if first.get("工作负载通信类型", "").startswith("EP"):
            contexts.append({"group_id": group_id, "sigma_rows": sigma_rows,
                             "reference_row": first, "is_ep": True})
            continue
        bounds = _theoretical_bounds(first)
        lower = {"1D": float(bounds["lb1_s"]), "2D": float(bounds["lb2_s"])}
        threshold = min(lower.values()) * (1.0 + r_global)
        retained = [sigma for sigma in ("1D", "2D")
                    if lower[sigma] <= threshold + 1e-18]
        x1, ref1 = _reference_min(sigma_rows, "1D")
        x2, ref2 = _reference_min(sigma_rows, "2D")
        reference_choices = [(x, ref) for x, ref in ((x1, ref1), (x2, ref2))
                             if x is not None and ref is not None]
        if not reference_choices:
            raise ValueError(f"{group_id} 缺少 1D/2D 参考时间")
        _target_x, target_row = min(reference_choices, key=lambda item: item[0])
        contexts.append({
            "group_id": group_id, "sigma_rows": sigma_rows,
            "reference_row": first, "is_ep": False, "bounds": bounds,
            "retained_sigmas": retained,
            "target_key": _row_strategy_key(target_row),
        })

    tp_contexts = [context for context in contexts if not context["is_ep"]]
    payloads = [{
        "group_id": item["group_id"],
        "reference_row": item["reference_row"],
        "retained_sigmas": item["retained_sigmas"],
        "target_key": item["target_key"],
    } for item in tp_contexts]
    print(f"V4-1 开始：{len(tp_contexts)} 个 TP 上下文；"
          f"校准点 {len(calibration_points)}；全局最大 r={r_global_raw:.6g}；"
          f"仅搜索保留的 Sigma，Phi/机制/tile/S/轴顺序不剪。", flush=True)

    search_results: dict[str, dict[str, Any]] = {}
    worker_count = max(1, min(args.workers, len(payloads) or 1))
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_search_one_context, payload) for payload in payloads]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            search_results[result["group_id"]] = result
            if done % 20 == 0 or done == len(futures):
                print(f"V4-1 进度：{done}/{len(futures)} TP 上下文。", flush=True)

    detail_rows: list[dict[str, Any]] = []
    for serial, context in enumerate(contexts, 1):
        search = None if context["is_ep"] else search_results[context["group_id"]]
        detail_rows.append(_detail_record(
            serial, context["group_id"], context["sigma_rows"],
            r_global, r_global_raw, search, violations,
        ))

    summaries = _summary(detail_rows, r_global_raw, violations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "v4-1.csv"
    summary_path = args.output_dir / "v4-1-summary.csv"
    report_path = args.output_dir / "v4-1-report.yaml"
    with detail_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DETAIL_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(detail_rows)
    with summary_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(summaries)
    provenance = sorted({row.get("结果性质", "未声明") for row in reference_rows})
    _write_yaml(report_path, detail_rows, summaries, {
        "reference_file": str(args.reference.resolve()),
        "provenance": "；".join(provenance),
        "r_global_raw": r_global_raw,
        "r_global": r_global,
        "calibration_count": len(calibration_points),
        "lower_bound_violations": violations,
    })

    overall = summaries[0]
    print(
        "V4-1 完成："
        f"Top1={overall['Top1重合率_百分比']:.2f}% "
        f"({overall['Top1命中数']}/{overall['有效TP样本数']})，"
        f"Top5={overall['Top5重合率_百分比']:.2f}% "
        f"({overall['Top5命中数']}/{overall['有效TP样本数']})，"
        f"Sigma 候选剪枝率={overall['σ候选剪枝率_百分比']:.2f}%。",
        flush=True,
    )
    print(f"明细：{detail_path}\n汇总：{summary_path}\n报告：{report_path}", flush=True)


if __name__ == "__main__":
    main()
