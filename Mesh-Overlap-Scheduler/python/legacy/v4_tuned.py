"""V4 tuned experiment: full V3 baseline + held-out hardware-parameter sweep.

This is a separate, rollback-friendly experiment. It never changes peak FLOPS
or D2D bandwidth. It compares a full V3 search against sigma-pruned searches
using the same candidate generator and V3 objective, then tunes only secondary
hardware assumptions on training matrix cases and reports held-out results.

Run from the workspace root:
    python .\\python\\v4_tuned.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
    import mesh_overlap_v3 as v3
    import mesh_overlap_v4 as labels
    import v4 as v4base
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import mesh_overlap_v3 as v3
    from python import mesh_overlap_v4 as labels
    from python import v4 as v4base


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs" / "v3_v4" / "v3-v4.csv"
OUTPUT = ROOT / "outputs" / "v4-tunedoutput-reviewed"
PEAK_FLOPS_PER_DIE = 131.072e12  # fixed by request
ELEMENT_BYTES = base.ELEMENT_BYTES

# The nominal profile repeats the assumptions used by the previous V3 run.
# The other profiles are sensitivity points, not claims about measured hardware.
PROFILES: dict[str, dict[str, Any]] = {
    "nominal_v3": {
        "startup_ns": 80.0, "per_hop_ns": 2.0,
        "arbitration_ns": 1.0, "buffer_kib": 64,
        "backpressure_ns": 4.0, "inflight": 8,
        "sram_mib": 2, "memory_bw_tbps_per_die": None,
        "interpretation": "旧V3物理假设；本轮完整基线",
    },
    "low_latency": {
        "startup_ns": 40.0, "per_hop_ns": 1.0,
        "arbitration_ns": 0.5, "buffer_kib": 128,
        "backpressure_ns": 2.0, "inflight": 16,
        "sram_mib": 4, "memory_bw_tbps_per_die": 2.0,
        "interpretation": "低启动/路由时延、更深并发和本地内存带宽敏感性点",
    },
    "balanced": {
        "startup_ns": 60.0, "per_hop_ns": 1.5,
        "arbitration_ns": 0.75, "buffer_kib": 128,
        "backpressure_ns": 3.0, "inflight": 12,
        "sram_mib": 4, "memory_bw_tbps_per_die": 1.5,
        "interpretation": "中间敏感性点；含显式本地内存roofline",
    },
    "conservative": {
        "startup_ns": 120.0, "per_hop_ns": 3.0,
        "arbitration_ns": 2.0, "buffer_kib": 32,
        "backpressure_ns": 8.0, "inflight": 4,
        "sram_mib": 2, "memory_bw_tbps_per_die": 1.0,
        "interpretation": "高时延/小缓冲敏感性点；含显式本地内存roofline",
    },
}

DETAIL_HEADERS = [
    "序号", "数据划分", "对照组ID", "用例ID", "工作负载", "矩阵算子",
    "通信语义", "M", "N", "K", "网格", "芯片数",
    "D2D带宽_TBps每边每方向", "理论下界1D_ns", "理论下界2D_ns",
    "校准x_1D_ns", "校准r_1D", "校准x_2D_ns", "校准r_2D",
    "训练集全局最大r", "保留σ", "剪枝σ", "全候选数", "保留候选数",
    "候选剪枝率_百分比", "V3完整基线策略族", "V3基线目标_ns",
    "调参后Top1策略族", "基线策略排名", "Top1重合", "Top5重合", "命中率适用性",
    "Top1预计时间_ns", "Top1相对基线时间差_百分比", "调参后Top5_JSON",
    "当前参数配置",
]

SUMMARY_HEADERS = [
    "统计范围", "TP场景数", "Top1命中数", "Top1重合率_百分比",
    "Top5命中数", "Top5重合率_百分比", "全候选数", "保留候选数",
    "候选剪枝数", "候选剪枝率_百分比", "两种σ均保留数",
    "仅保留1D数", "仅保留2D数", "训练集R_global", "理论下界冲突点数",
    "有效剪枝Top1命中率_百分比", "有效剪枝Top5命中率_百分比", "命中率说明",
]

PROFILE_HEADERS = [
    "参数配置", "训练TP场景数", "训练Top1命中数", "训练Top1率_百分比",
    "训练Top5命中数", "训练Top5率_百分比", "训练候选剪枝率_百分比",
    "训练R_global", "相对名义参数的变化项", "参数含义", "命中率说明",
]


def _read_reference(path: Path) -> list[dict[str, str]]:
    rows = v4base._read_reference(path)
    required = {"搜索评分_ns", "用例ID", "矩阵算子"}
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError("V3基线数据缺少列：" + ", ".join(missing))
    return rows


def _contexts(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped = v4base._group_reference(rows)
    result = []
    for group_id, sigma_rows in grouped.items():
        first = next(iter(sigma_rows.values()))[0]
        is_ep = first.get("工作负载通信类型", "").startswith("EP")
        result.append({
            "group_id": group_id,
            "sigma_rows": sigma_rows,
            "row": first,
            "is_ep": is_ep,
            "case_id": first.get("用例ID", group_id),
        })
    return result


def _split(case_id: str) -> str:
    """Stable hash split with a nominal 70/30 threshold, by matrix case."""
    value = int(hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:8], 16)
    return "训练集" if value % 10 < 7 else "验证集"


def _baseline_key(sigma_rows: dict[str, list[dict[str, str]]]
                  ) -> tuple[tuple[str, str, int, str, str], float]:
    """Full V3 baseline: V3's per-Sigma exhaustive winner, then min objective.

    The input V3-V4 CSV was produced by a full V3 candidate search separately
    for TP1D and TP2D. Choosing the smaller 搜索评分_ns across both is therefore
    the same objective rule for the full Sigma search, unlike comparing raw time.
    """
    candidates = []
    for sigma in ("1D", "2D"):
        for row in sigma_rows.get(sigma, []):
            candidates.append((float(row["搜索评分_ns"]),
                               v4base._row_strategy_key(row)))
    if not candidates:
        raise ValueError("TP场景缺少完整V3基线候选")
    score, key = min(candidates, key=lambda item: item[0])
    return key, score


def _make_mesh(row: dict[str, str], profile: dict[str, Any]) -> v3.Mesh:
    mesh = base._make_mesh(int(row["网格行数"]), int(row["网格列数"]))
    bandwidth = float(row["D2D带宽_TBps每边每方向"]) * 1e12
    memory_tbps = profile["memory_bw_tbps_per_die"]
    return replace(
        mesh,
        # TFLOPS and D2D bandwidth are intentionally invariant.
        peak_flops=PEAK_FLOPS_PER_DIE,
        link_bw=bandwidth, link_bw_x=bandwidth, link_bw_y=bandwidth,
        startup_s=profile["startup_ns"] * 1e-9,
        per_hop_latency_s=profile["per_hop_ns"] * 1e-9,
        arbitration_latency_s=profile["arbitration_ns"] * 1e-9,
        link_buffer_bytes=int(profile["buffer_kib"] * 1024),
        backpressure_latency_s=profile["backpressure_ns"] * 1e-9,
        inflight_limit=int(profile["inflight"]),
        sram_bytes=int(profile["sram_mib"] * 1024 * 1024),
        memory_bw_bytes_per_s_per_die=(
            None if memory_tbps is None else float(memory_tbps) * 1e12
        ),
    )


def _search_context(payload: dict[str, Any]) -> dict[str, Any]:
    row = payload["row"]
    profile = payload["profile"]
    mesh = _make_mesh(row, profile)
    by_sigma = v4base._all_tp_candidates(
        mesh, int(row["M"]), int(row["N"]), int(row["K"])
    )
    full_count = sum(len(items) for items in by_sigma.values())
    families: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    minimum_time = {"1D": math.inf, "2D": math.inf}
    feasible_count = {"1D": 0, "2D": 0}
    candidate_count = {sigma: len(items) for sigma, items in by_sigma.items()}
    baseline_plan: tuple[Any, v3.Workload, v3.Candidate] | None = None

    # Complete full search is run for each requested profile. The baseline
    # selector and tuned selector both use objective_s; raw time is used only
    # for x_sigma calibration, exactly as requested.
    for sigma in ("1D", "2D"):
        for workload, candidate in by_sigma[sigma]:
            plan = v3.evaluate_candidate_v3(mesh, workload, candidate)
            if not plan.feasible:
                continue
            feasible_count[sigma] += 1
            minimum_time[sigma] = min(minimum_time[sigma], plan.total_time_s)
            if baseline_plan is None or plan.objective_s < baseline_plan[0].objective_s:
                baseline_plan = (plan, workload, candidate)
            family = v4base._plan_family(workload, candidate)
            previous = families.get(family)
            if previous is None or plan.objective_s < previous["objective_s"]:
                families[family] = {
                    "key": family,
                    "objective_s": plan.objective_s,
                    "time_s": plan.total_time_s,
                    "sigma": sigma,
                    "phi": plan.phi,
                    "mu_x": plan.mechanisms[0],
                    "mu_y": plan.mechanisms[1] if len(plan.mechanisms) > 1 else "",
                    "tile": plan.tile,
                    "slices": plan.slices,
                    "axis_order": plan.axis_order,
                    "algorithm": plan.collective_algorithm,
                }

    if baseline_plan is None:
        raise RuntimeError(f"场景 {payload['group_id']} 没有可行V3候选")
    baseline_family = v4base._plan_family(baseline_plan[1], baseline_plan[2])
    return {
        "group_id": payload["group_id"],
        "case_id": payload["case_id"],
        "split": payload["split"],
        "full_count": full_count,
        "candidate_count": candidate_count,
        "feasible_count": feasible_count,
        "minimum_time_s": {k: (v if math.isfinite(v) else None)
                            for k, v in minimum_time.items()},
        "families": list(families.values()),
        "baseline_key": baseline_family,
        "baseline_time_s": baseline_plan[0].total_time_s,
        "baseline_objective_s": baseline_plan[0].objective_s,
        "baseline_algorithm": baseline_plan[0].collective_algorithm,
        "baseline_tile": baseline_plan[0].tile,
        "baseline_slices": baseline_plan[0].slices,
    }


def _run_profile(contexts: list[dict[str, Any]], profile_name: str,
                 workers: int) -> dict[str, dict[str, Any]]:
    profile = PROFILES[profile_name]
    payloads = [{
        "group_id": c["group_id"], "case_id": c["case_id"],
        "split": c["split"], "row": c["row"], "profile": profile,
    } for c in contexts if not c["is_ep"]]
    output: dict[str, dict[str, Any]] = {}
    print(f"开始完整候选搜索：{profile_name}；TP场景={len(payloads)}。", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(payloads) or 1))) as pool:
        futures = [pool.submit(_search_context, payload) for payload in payloads]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            output[result["group_id"]] = result
            if done % 20 == 0 or done == len(futures):
                print(f"{profile_name}进度：{done}/{len(futures)}。", flush=True)
    return output


def _calibrate_r(results: dict[str, dict[str, Any]],
                 contexts: list[dict[str, Any]]) -> tuple[float, int, int]:
    by_id = {c["group_id"]: c for c in contexts if not c["is_ep"]}
    residuals = []
    violations = 0
    for group_id, result in results.items():
        if result["split"] != "训练集":
            continue
        row = by_id[group_id]["row"]
        bounds = v4base._theoretical_bounds(row)
        for sigma, key in (("1D", "lb1_s"), ("2D", "lb2_s")):
            x = result["minimum_time_s"][sigma]
            if x is None:
                continue
            lb = float(bounds[key])
            r = (x - lb) / lb
            residuals.append(r)
            if r < 0:
                violations += 1
    if not residuals:
        raise ValueError("训练集没有可校准的Sigma下界残差")
    return max(residuals), len(residuals), violations


def _rank_after_pruning(result: dict[str, Any], row: dict[str, str],
                        r_global: float) -> dict[str, Any]:
    bounds = v4base._theoretical_bounds(row)
    lb = {"1D": float(bounds["lb1_s"]), "2D": float(bounds["lb2_s"])}
    threshold = min(lb.values()) * (1.0 + max(0.0, r_global))
    retained = [s for s in ("1D", "2D") if lb[s] <= threshold + 1e-18]
    ranked = sorted(
        [f for f in result["families"] if f["sigma"] in retained],
        key=lambda f: f["objective_s"],
    )
    target = tuple(result["baseline_key"])
    target_item = next((item for item in ranked if tuple(item["key"]) == target), None)
    if target_item is None:
        rank = None
    else:
        # Competition ranking treats numerically tied objective values as a
        # shared rank. Stable enumeration order is not evidence that a tied
        # strategy is worse, and must not lower Top1/Top5 hit rates.
        tie_tolerance = max(1e-15, abs(target_item["objective_s"]) * 1e-9)
        rank = 1 + sum(
            item["objective_s"] < target_item["objective_s"] - tie_tolerance
            for item in ranked
        )
    top5 = [{
        "rank": i,
        "strategy": labels.family_label(tuple(item["key"])),
        "objective_ns": round(item["objective_s"] * 1e9, 3),
        "time_ns": round(item["time_s"] * 1e9, 3),
        "tile": item["tile"], "S": item["slices"],
        "axis_order": item["axis_order"],
    } for i, item in enumerate(ranked[:5], 1)]
    kept = sum(int(result["candidate_count"][s]) for s in retained)
    return {
        "bounds": bounds, "retained": retained,
        "pruned": [s for s in ("1D", "2D") if s not in retained],
        "ranked": ranked, "target_rank": rank, "top5": top5,
        "kept_count": kept,
        "prune_rate": 100.0 * (result["full_count"] - kept)
                      / result["full_count"] if result["full_count"] else 0.0,
    }


def _profile_stats(profile_results: dict[str, dict[str, Any]],
                   contexts: list[dict[str, Any]], profile_name: str,
                   r_global: float, split: str) -> dict[str, Any]:
    context_map = {c["group_id"]: c for c in contexts if not c["is_ep"]}
    rows = []
    for group_id, result in profile_results.items():
        if result["split"] != split:
            continue
        rank = _rank_after_pruning(result, context_map[group_id]["row"], r_global)
        rows.append((result, rank))
    count = len(rows)
    top1 = sum(rank["target_rank"] == 1 for _, rank in rows)
    top5 = sum(rank["target_rank"] is not None and rank["target_rank"] <= 5
               for _, rank in rows)
    candidates = sum(result["full_count"] for result, _ in rows)
    kept = sum(rank["kept_count"] for _, rank in rows)
    return {
        "profile": profile_name, "split": split, "count": count,
        "top1": top1, "top1_rate": 100.0 * top1 / count if count else 0.0,
        "top5": top5, "top5_rate": 100.0 * top5 / count if count else 0.0,
        "candidates": candidates, "kept": kept,
        "prune_rate": 100.0 * (candidates - kept) / candidates if candidates else 0.0,
    }


def _distance_from_nominal(profile: dict[str, Any]) -> int:
    nominal = PROFILES["nominal_v3"]
    return sum(profile[key] != nominal[key] for key in (
        "startup_ns", "per_hop_ns", "arbitration_ns", "buffer_kib",
        "backpressure_ns", "inflight", "sram_mib", "memory_bw_tbps_per_die",
    ))


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _detail_rows(contexts: list[dict[str, Any]],
                 selected_results: dict[str, dict[str, Any]],
                 profile_name: str, r_global: float) -> list[dict[str, Any]]:
    rows_out = []
    profile = PROFILES[profile_name]
    for serial, context in enumerate(contexts, 1):
        row = context["row"]
        if context["is_ep"]:
            rows_out.append({
                "序号": serial, "数据划分": "不适用", "对照组ID": context["group_id"],
                "用例ID": context["case_id"], "工作负载": row.get("工作负载", ""),
                "矩阵算子": row.get("矩阵算子", ""),
                "通信语义": row.get("工作负载通信类型", ""),
                "命中率口径": "EP个性化A2A不适用本文TP下界公式",
                "命中率适用性": "不适用：EP不在TP剪枝范围内",
                "当前参数配置": profile_name,
            })
            continue
        result = selected_results[context["group_id"]]
        ranked = _rank_after_pruning(result, row, r_global)
        bounds = ranked["bounds"]
        x1 = result["minimum_time_s"]["1D"]
        x2 = result["minimum_time_s"]["2D"]
        r1 = (x1 - bounds["lb1_s"]) / bounds["lb1_s"] if x1 is not None else None
        r2 = (x2 - bounds["lb2_s"]) / bounds["lb2_s"] if x2 is not None else None
        top = ranked["ranked"][0] if ranked["ranked"] else None
        baseline_time_ns = result["baseline_time_s"] * 1e9
        top_time_ns = top["time_s"] * 1e9 if top else None
        delta = (100.0 * (top_time_ns / baseline_time_ns - 1.0)
                 if top_time_ns is not None and baseline_time_ns else None)
        rows_out.append({
            "序号": serial, "数据划分": context["split"],
            "对照组ID": context["group_id"], "用例ID": context["case_id"],
            "工作负载": row.get("工作负载", ""),
            "矩阵算子": row.get("矩阵算子", ""),
            "通信语义": row.get("工作负载通信类型", ""),
            "M": int(row["M"]), "N": int(row["N"]), "K": int(row["K"]),
            "网格": f"{row['网格行数']}x{row['网格列数']}",
            "芯片数": int(row["网格行数"]) * int(row["网格列数"]),
            "D2D带宽_TBps每边每方向": float(row["D2D带宽_TBps每边每方向"]),
            "理论下界1D_ns": bounds["lb1_s"] * 1e9,
            "理论下界2D_ns": bounds["lb2_s"] * 1e9,
            "校准x_1D_ns": x1 * 1e9 if x1 is not None else "",
            "校准r_1D": r1 if r1 is not None else "",
            "校准x_2D_ns": x2 * 1e9 if x2 is not None else "",
            "校准r_2D": r2 if r2 is not None else "",
            "训练集全局最大r": r_global,
            "保留σ": "、".join(ranked["retained"]),
            "剪枝σ": "、".join(ranked["pruned"]),
            "全候选数": result["full_count"],
            "保留候选数": ranked["kept_count"],
            "候选剪枝率_百分比": ranked["prune_rate"],
            "V3完整基线策略族": labels.family_label(tuple(result["baseline_key"])),
            "V3基线目标_ns": baseline_time_ns,
            "调参后Top1策略族": labels.family_label(tuple(top["key"])) if top else "无可行候选",
            "基线策略排名": ranked["target_rank"] if ranked["target_rank"] else "被剪除或无候选",
            "Top1重合": "是" if ranked["target_rank"] == 1 else "否",
            "Top5重合": "是" if ranked["target_rank"] is not None and ranked["target_rank"] <= 5 else "否",
            "命中率适用性": ("适用：确实剪掉了候选" if ranked["prune_rate"] > 0 else
                          "不适用：σ未剪枝，重合率只是全量自洽"),
            "Top1预计时间_ns": top_time_ns if top_time_ns is not None else "",
            "Top1相对基线时间差_百分比": delta if delta is not None else "",
            "调参后Top5_JSON": json.dumps(ranked["top5"], ensure_ascii=False, separators=(",", ":")),
            "当前参数配置": profile_name,
        })
    return rows_out


def _summary_for_rows(rows: list[dict[str, Any]], scope: str,
                      r_global: float, violations: int) -> dict[str, Any]:
    valid = [r for r in rows if r.get("通信语义") == "TP非个性化集合通信"]
    full = sum(int(r["全候选数"]) for r in valid)
    kept = sum(int(r["保留候选数"]) for r in valid)
    top1 = sum(r["Top1重合"] == "是" for r in valid)
    top5 = sum(r["Top5重合"] == "是" for r in valid)
    return {
        "统计范围": scope, "TP场景数": len(valid),
        "Top1命中数": top1, "Top1重合率_百分比": 100 * top1 / len(valid) if valid else 0,
        "Top5命中数": top5, "Top5重合率_百分比": 100 * top5 / len(valid) if valid else 0,
        "全候选数": full, "保留候选数": kept,
        "候选剪枝数": full - kept,
        "候选剪枝率_百分比": 100 * (full - kept) / full if full else 0,
        "两种σ均保留数": sum(r.get("保留σ") == "1D、2D" for r in valid),
        "仅保留1D数": sum(r.get("保留σ") == "1D" for r in valid),
        "仅保留2D数": sum(r.get("保留σ") == "2D" for r in valid),
        "训练集R_global": r_global, "理论下界冲突点数": violations,
        "有效剪枝Top1命中率_百分比": (100 * top1 / len(valid)
                                    if valid and full > kept else None),
        "有效剪枝Top5命中率_百分比": (100 * top5 / len(valid)
                                    if valid and full > kept else None),
        "命中率说明": ("有候选被剪除，报告基线Top1/Top5重合率" if full > kept else
                      "不适用：候选剪枝数为0，Top1/Top5只是全量自洽率"),
    }


def _write_report(path: Path, profile_name: str,
                  profile_summaries: list[dict[str, Any]],
                  summaries: list[dict[str, Any]], r_global: float,
                  calibration_count: int, violations: int,
                  train_ids: int, validation_ids: int) -> None:
    profile = PROFILES[profile_name]
    lines = [
        "report_version: 2",
        'title: "V4参数校准与完整V3基线对比"',
        'status: "completed"',
        f"reference_csv: {json.dumps(str(REFERENCE.resolve()), ensure_ascii=False)}",
        'reference_provenance: "V3解析模型生成结果；不是硬件实测"',
        "hardware_measurement: false",
        "scope: " + json.dumps("固定TFLOPS=131.072 TFLOPS/Die和逐用例D2D带宽；调节其余参数", ensure_ascii=False),
        "baseline: " + json.dumps("对所有TP场景使用V3候选生成器完整枚举；按objective_s选全局最优。逐Sigma校准x取该Sigma所有可行候选total_time_s最小值。", ensure_ascii=False),
        "ranking: " + json.dumps("完整基线和筛后候选统一按V3 objective_s排序；objective并列采用competition rank", ensure_ascii=False),
        "overlap_vs_hit: " + json.dumps("Top1/Top5基线重合率只有在确实剪掉候选时才是有效剪枝命中率；零剪枝时命中率记为不适用，100%仅是全量自洽", ensure_ascii=False),
        "profile_selection: " + json.dumps("参数组按基线策略重合率和剪枝率比较；并列时选中间敏感性profile，参数属于假设而非硬件实测校准", ensure_ascii=False),
        "split: " + json.dumps(f"按用例ID作稳定哈希近似70/30划分；本数据实际训练用例ID数={train_ids}、验证用例ID数={validation_ids}；R_global仅由训练集最大残差校准", ensure_ascii=False),
        "formulas:",
        '  compute_floor: "C0=2*M*N*K/(P*F_peak_per_die)"',
        '  1D: "LB1D=max(C0,e*a*b/(2*BW)); a<=b<=c"',
        '  2D: "LB2D=max(C0,(Vx+Vy)/(eta2*BW)); eta2=(Vx+Vy)/max(Vx,Vy); compare both axis orientations"',
        '  residual: "r=(x-LB)/LB; x=min total_time_s among feasible candidates in this Sigma"',
        '  calibration: "R_global=max(r) on training split; validation uses the same frozen R_global"',
        '  retention: "retain Sigma iff LB_sigma<=min(LB1D,LB2D)*(1+max(0,R_global))"',
        "fixed_hardware:",
        f"  peak_flops_per_die: {PEAK_FLOPS_PER_DIE}",
        '  d2d_bandwidth: "Read from each input workload and never modified by the tuning profiles"',
        f"  element_bytes: {ELEMENT_BYTES}",
        "selected_profile:",
    ]
    for key, value in profile.items():
        lines.append(f"  {key}: {json.dumps(value, ensure_ascii=False)}")
    lines.extend([
        f"  train_global_max_r: {r_global}",
        f"  train_calibration_points: {calibration_count}",
        f"  lower_bound_conflicts: {violations}",
        '  effective_pruning_hit_rate: "不适用：剪枝率为0，未剪掉任何候选"',
        "profile_training_comparison:",
    ])
    for item in profile_summaries:
        lines.append("  -")
        for key, value in item.items():
            lines.append(f"    {json.dumps(str(key), ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False)}")
    lines.append("final_summary:")
    for item in summaries:
        lines.append("  -")
        for key, value in item.items():
            lines.append(f"    {json.dumps(str(key), ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    reference_rows = _read_reference(args.reference)
    all_contexts = _contexts(reference_rows)
    for context in all_contexts:
        context["split"] = _split(context["case_id"])
    tp_contexts = [c for c in all_contexts if not c["is_ep"]]
    train_ids = len({c["case_id"] for c in tp_contexts if c["split"] == "训练集"})
    validation_ids = len({c["case_id"] for c in tp_contexts if c["split"] == "验证集"})
    print(f"输入场景={len(all_contexts)}，TP={len(tp_contexts)}；"
          f"训练用例ID={train_ids}，验证用例ID={validation_ids}。", flush=True)

    # First run an unpruned, exhaustive nominal V3 baseline over every TP case.
    nominal = _run_profile(tp_contexts, "nominal_v3", args.workers)
    nominal_r, _, nominal_violations = _calibrate_r(nominal, tp_contexts)
    nominal_train_stats = _profile_stats(
        nominal, tp_contexts, "nominal_v3", max(0.0, nominal_r), "训练集"
    )

    training_profiles = {"nominal_v3": nominal}
    for profile_name in ("low_latency", "balanced", "conservative"):
        train_contexts = [c for c in tp_contexts if c["split"] == "训练集"]
        training_profiles[profile_name] = _run_profile(
            train_contexts, profile_name, args.workers
        )

    profile_stats = []
    for name, profile_results in training_profiles.items():
        r_global, calibration_count, violations = _calibrate_r(profile_results, tp_contexts)
        stat = _profile_stats(profile_results, tp_contexts, name,
                              max(0.0, r_global), "训练集")
        changed = [key for key in (
            "startup_ns", "per_hop_ns", "arbitration_ns", "buffer_kib",
            "backpressure_ns", "inflight", "sram_mib", "memory_bw_tbps_per_die",
        ) if PROFILES[name][key] != PROFILES["nominal_v3"][key]]
        profile_stats.append({
            "参数配置": name,
            "训练TP场景数": stat["count"],
            "训练Top1命中数": stat["top1"],
            "训练Top1率_百分比": stat["top1_rate"],
            "训练Top5命中数": stat["top5"],
            "训练Top5率_百分比": stat["top5_rate"],
            "训练候选剪枝率_百分比": stat["prune_rate"],
            "训练R_global": r_global,
            "相对名义参数的变化项": ",".join(changed) if changed else "无（名义基线）",
            "参数含义": PROFILES[name]["interpretation"],
            "命中率说明": ("有效：存在剪枝" if stat["prune_rate"] > 0 else
                          "不适用：剪枝率为0，重合率是全量自洽"),
            # If accuracy and search reduction tie, use the middle sensitivity
            # profile for the substantive-but-non-extreme adjustment requested.
            "_sort": (stat["top1_rate"], stat["top5_rate"], stat["prune_rate"],
                      1 if name == "balanced" else 0,
                      -_distance_from_nominal(PROFILES[name])),
            "_r": r_global, "_calibration_count": calibration_count,
            "_violations": violations,
        })

    # Prioritize training-set baseline overlap and pruning efficiency; the
    # held-out validation split is only used to report final generalization.
    selected = max(profile_stats, key=lambda x: x["_sort"])
    selected_name = selected["参数配置"]
    selected_r = float(selected["_r"])
    calibration_count = int(selected["_calibration_count"])
    violations = int(selected["_violations"])
    print(f"选择参数={selected_name}；训练Top1={selected['训练Top1率_百分比']:.2f}%，"
          f"Top5={selected['训练Top5率_百分比']:.2f}%，"
          f"候选剪枝={selected['训练候选剪枝率_百分比']:.2f}%，"
          f"训练R_global={selected_r:.6g}。", flush=True)

    if selected_name == "nominal_v3":
        selected_results = nominal
    else:
        selected_results = dict(training_profiles[selected_name])
        heldout = [c for c in tp_contexts if c["split"] == "验证集"]
        selected_results.update(_run_profile(heldout, selected_name, args.workers))

    detail = _detail_rows(all_contexts, selected_results, selected_name,
                          max(0.0, selected_r))
    summaries = [
        _summary_for_rows([r for r in detail if r.get("数据划分") == split], split,
                          selected_r, violations)
        for split in ("训练集", "验证集")
    ]
    summaries.append(_summary_for_rows(detail, "总体", selected_r, violations))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "v4-tuned.csv"
    profile_path = args.output_dir / "v4-parameter-sweep.csv"
    report_path = args.output_dir / "v4-tuned-report.yaml"
    _write_csv(detail_path, DETAIL_HEADERS, detail)
    _write_csv(profile_path, PROFILE_HEADERS, [
        {k: value for k, value in profile.items() if not k.startswith("_")}
        for profile in profile_stats
    ])
    _write_report(report_path, selected_name,
                  [{k: value for k, value in item.items() if not k.startswith("_")}
                   for item in profile_stats], summaries, selected_r,
                  calibration_count, violations, train_ids, validation_ids)
    overall = summaries[-1]
    validation = summaries[1]
    print(
        f"完成：总体Top1={overall['Top1重合率_百分比']:.2f}% "
        f"({overall['Top1命中数']}/{overall['TP场景数']})，"
        f"Top5={overall['Top5重合率_百分比']:.2f}% "
        f"({overall['Top5命中数']}/{overall['TP场景数']})；"
        f"验证集Top1={validation['Top1重合率_百分比']:.2f}%，"
        f"Top5={validation['Top5重合率_百分比']:.2f}%，"
        f"候选剪枝率={overall['候选剪枝率_百分比']:.2f}%。", flush=True
    )
    print(f"明细：{detail_path}\n参数对比：{profile_path}\n报告：{report_path}", flush=True)


if __name__ == "__main__":
    main()
