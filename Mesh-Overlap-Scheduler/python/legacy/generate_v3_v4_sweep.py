"""Run a shape-first V3 search over sigma, Phi, mu, and D2D bandwidth.

Run from the workspace root::

    python .\python\generate_v3_v4_sweep.py

The input cases carry workload identity and GEMM M/N/K only.  Historical
TP1D/TP2D labels and fixed dataflows are intentionally ignored: TP searches
all legal one- and two-dimensional plans, while routed-expert dispatch cases
search legal EP sigma/Phi/mu plans and compare one-dimensional dispatch with
fixed-M plus two-dimensional M+N/M+K GEMM execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
    import mesh_overlap_v3 as v3
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import mesh_overlap_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "v3_v4"
D2D_BANDWIDTH_TBPS = (0.25, 1.0, 2.0)
MAX_OUTPUT_ROWS = 1000
MECHANISMS = (v3.Mu.RHO, v3.Mu.PI, v3.Mu.EPSILON)
DATAFLOWS = (
    ("os", v3.Dataflow.OS),
    ("is", v3.Dataflow.IS),
    ("ws", v3.Dataflow.WS),
)

CSV_HEADERS = [
    "序号", "对照组ID", "用例ID", "模型", "工作负载", "矩阵算子",
    "工作负载通信类型", "M", "N", "K", "网格行数", "网格列数",
    "D2D带宽_TBps每边每方向", "搜索σ维数", "是否该组总体最优",
    "高于该组最优_百分比", "切分维度", "GEMM数据流", "GEMM映射Φ",
    "GEMM机制μx", "GEMM机制μy", "EP分发映射Φ", "EP分发机制μx",
    "EP分发机制μy", "EP分发算法", "GEMM分块tile", "GEMM切片数S",
    "GEMM轴顺序", "EP分发切片数S", "EP分发轴顺序", "估算端到端_ns",
    "搜索评分_ns", "计算_ns", "集合通信_ns", "启动同步_ns", "网络带宽_ns",
    "每跳_ns", "路由仲裁_ns", "背压_ns", "平均跳数", "候选数",
    "可行候选数", "结果性质",
]


def _unique_shape_cases() -> list[dict[str, Any]]:
    """Remove legacy duplicates that existed only to force a TP1D test."""
    models = base._model_table()
    scenarios = [base._expanded_scenario(model, spec)
                 for model in models for spec in base._scenario_specs()]
    cases = base._select_test_cases(scenarios, models)
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        matrix = case["matrix"]
        scenario = case["scenario"]
        key = (
            scenario["model_id"], scenario["mode"], scenario["batch"],
            scenario["sequence_length"], scenario["context_length"],
            matrix["operation"], matrix["M"], matrix["N"], matrix["K"],
            matrix.get("route_kind"),
        )
        grouped[key].append(case)

    # When the same matrix was listed once as baseline and once as an explicit
    # TP1D example, keep the baseline identity and search sigma from scratch.
    result = []
    for group in grouped.values():
        selected = dict(min(group, key=lambda case: case["profile"].startswith("TP1D-")))
        # Drop the old fixed dataflow or TP1D suffix from the ID as well as
        # from the search inputs, so the report itself is sigma-neutral.
        suffix = selected["test_case_id"].rsplit(".", 1)[-1]
        if suffix in {"os", "is", "ws"} or suffix.startswith("tp1d_split-"):
            selected["test_case_id"] = selected["test_case_id"].rsplit(".", 1)[0]
        result.append(selected)
    return sorted(result, key=lambda case: case["test_case_id"])


def _mesh(rows: int, cols: int, bandwidth_tbps: float) -> v3.Mesh:
    bandwidth = bandwidth_tbps * 1e12
    return replace(
        base._make_mesh(rows, cols),
        link_bw=bandwidth,
        link_bw_x=bandwidth,
        link_bw_y=bandwidth,
    )


def _plan_set(mesh: v3.Mesh, workload: v3.Workload,
              candidates: list[v3.Candidate]) -> tuple[list[v3.PlanEvaluation], int]:
    plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
             for candidate in candidates]
    feasible = [plan for plan in plans if plan.feasible]
    return feasible, len(candidates)


def _ep_candidates(mesh: v3.Mesh, workload: v3.Workload,
                    sigma_dimensions: tuple[int, ...]) -> list[v3.Candidate]:
    """Enumerate legal EP A2A candidates using the updated sigma→Phi→mu rules."""
    core = v3.core
    axes = ("xy", "yx") if mesh.rows != mesh.cols else ("xy",)
    tiles = core._tile_options(workload, "m")
    slices = core._slice_options(mesh, workload)
    has_ring = core.hamiltonian_ring(mesh.rows, mesh.cols) is not None
    candidates: list[v3.Candidate] = []

    for sigma_dimension in sigma_dimensions:
        # Sigma=2D requires Phi=2. Sigma=1D may use Phi=1 or Phi=2.
        phis = (1, 2) if sigma_dimension == 1 else (2,)
        for phi in phis:
            if phi == 1:
                # rho is an open Hamiltonian path and works on odd-area meshes.
                # pi/epsilon need the closed Phi=1 ring in this prototype.
                legal_mu = [v3.Mu.RHO]
                if has_ring:
                    legal_mu.extend((v3.Mu.PI, v3.Mu.EPSILON))
                for mechanism in legal_mu:
                    s_values = slices if mechanism == v3.Mu.EPSILON else (1,)
                    for tile in tiles:
                        for slice_count in s_values:
                            candidates.append(v3.Candidate(
                                1, mechanism, None, "m", tile, slice_count,
                                "xy", True,
                            ))
                continue

            # Phi=2 exposes two independent mechanisms, one for each axis.
            for axis_order in axes:
                for mu_x in MECHANISMS:
                    for mu_y in MECHANISMS:
                        s_values = (slices if v3.Mu.EPSILON in (mu_x, mu_y)
                                    else (1,))
                        for tile in tiles:
                            for slice_count in s_values:
                                candidates.append(v3.Candidate(
                                    2, mu_x, mu_y, "m", tile, slice_count,
                                    axis_order, True,
                                ))
    return list(dict.fromkeys(candidates))


def _best_plans(mesh: v3.Mesh, workload: v3.Workload,
                candidates: list[v3.Candidate]) -> tuple[v3.PlanEvaluation, int, int]:
    feasible, count = _plan_set(mesh, workload, candidates)
    if not feasible:
        raise RuntimeError(f"没有可行候选：{workload.name} / {workload.sigma}")
    return min(feasible, key=lambda plan: plan.objective_s), count, len(feasible)


def _ep_dispatch_workload(case: dict[str, Any], m: int, n: int, k: int,
                          payload_bytes: float) -> v3.Workload:
    return v3.Workload(
        f"v4_ep_dispatch_{case['test_case_id']}", v3.Sigma.EP,
        m, n, k, element_bytes=base.ELEMENT_BYTES, ep_role="dispatch",
        payload_bytes=payload_bytes,
        collective_kind=v3.CollectiveKind.ALL_TO_ALL,
    )


def _matrix_memory_bytes(case: dict[str, Any]) -> float:
    matrix = case["matrix"]
    independent = max(1, int(matrix["batch_gemms"]))
    experts = (max(1, int(matrix["expert_instances_per_layer"]))
               if matrix.get("route_kind") == "routed" else 1)
    one_gemm = (
        int(matrix["M"]) * int(matrix["K"])
        + int(matrix["K"]) * int(matrix["N"])
        + int(matrix["M"]) * int(matrix["N"])
    ) * base.ELEMENT_BYTES
    return float(one_gemm * independent * experts)


def _plan_metrics(plan: v3.PlanEvaluation) -> dict[str, float]:
    return {
        "elapsed_s": plan.total_time_s,
        "score_s": plan.objective_s,
        "compute_s": plan.compute_time_s,
        "communication_s": plan.communication_time_s,
        "startup_s": plan.startup_time_s,
        "bandwidth_s": plan.network_bandwidth_time_s,
        "per_hop_s": plan.per_hop_latency_time_s,
        "arbitration_s": plan.arbitration_time_s,
        "backpressure_s": plan.backpressure_time_s,
        "average_hops": plan.average_hops,
    }


def _composite_ep_sigma2(
    mesh: v3.Mesh,
    m: int,
    n: int,
    k: int,
    memory_bytes: float,
    dispatch_plan: v3.PlanEvaluation,
    dispatch_candidates: list[v3.Candidate],
    dispatch_feasible_count: int,
) -> tuple[dict[str, Any], int, int]:
    """Compose EP dispatch communication with M+N or M+K TP2D GEMM plans."""
    choices: list[dict[str, Any]] = []
    candidate_count = len(dispatch_candidates)
    feasible_count = dispatch_feasible_count
    for second_dim, dataflow in (("n", v3.Dataflow.OS), ("k", v3.Dataflow.WS)):
        workload = v3.Workload(
            f"v4_ep_sigma2_m{second_dim}_{m}_{n}_{k}", v3.Sigma.TP2D,
            m, n, k, element_bytes=base.ELEMENT_BYTES, dataflow=dataflow,
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
            memory_bytes=memory_bytes,
        )
        candidates = v3.generate_candidates_v3(mesh, workload)
        plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
                 for candidate in candidates]
        feasible = [plan for plan in plans if plan.feasible]
        candidate_count += len(candidates)
        feasible_count += len(feasible)
        if not feasible:
            continue
        gemm_plan = min(feasible, key=lambda plan: plan.objective_s)
        dispatch_s = dispatch_plan.communication_time_s
        choices.append({
            "second_dim": second_dim,
            "dispatch_plan": dispatch_plan,
            "gemm_plan": gemm_plan,
            "candidate_count": len(candidates),
            "feasible_count": len(feasible),
            "metrics": {
                "elapsed_s": dispatch_s + gemm_plan.total_time_s,
                "score_s": dispatch_s + gemm_plan.objective_s,
                "compute_s": gemm_plan.compute_time_s,
                "communication_s": dispatch_s + gemm_plan.communication_time_s,
                "startup_s": dispatch_plan.startup_time_s + gemm_plan.startup_time_s,
                "bandwidth_s": dispatch_plan.network_bandwidth_time_s + gemm_plan.network_bandwidth_time_s,
                "per_hop_s": dispatch_plan.per_hop_latency_time_s + gemm_plan.per_hop_latency_time_s,
                "arbitration_s": dispatch_plan.arbitration_time_s + gemm_plan.arbitration_time_s,
                "backpressure_s": dispatch_plan.backpressure_time_s + gemm_plan.backpressure_time_s,
                "average_hops": (
                    (dispatch_plan.average_hops * dispatch_plan.communication_bytes_per_die
                     + gemm_plan.average_hops * gemm_plan.communication_bytes_per_die)
                    / max(1e-30, dispatch_plan.communication_bytes_per_die
                          + gemm_plan.communication_bytes_per_die)
                ),
            },
        })
    if not choices:
        raise RuntimeError("EP σ=2 的 M+N/M+K 组合没有可行 GEMM 方案")
    return min(choices, key=lambda item: item["metrics"]["score_s"]), candidate_count, feasible_count


def _tp_sigma_plans(mesh: v3.Mesh, m: int, n: int, k: int,
                    memory_bytes: float) -> tuple[dict[str, Any], dict[str, Any]]:
    one_d_plans: list[v3.PlanEvaluation] = []
    one_d_count = one_d_feasible = 0
    for split_dim in ("m", "n", "k"):
        workload = v3.Workload(
            f"v4_tp1d_{split_dim}_{m}_{n}_{k}", v3.Sigma.TP1D,
            m, n, k, element_bytes=base.ELEMENT_BYTES,
            split_dim=split_dim, collective_kind=v3.CollectiveKind.AUTO,
            memory_bytes=memory_bytes,
        )
        candidates = v3.generate_candidates_v3(mesh, workload)
        plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
                 for candidate in candidates]
        one_d_count += len(candidates)
        feasible = [plan for plan in plans if plan.feasible]
        one_d_feasible += len(feasible)
        one_d_plans.extend(feasible)
    if not one_d_plans:
        raise RuntimeError(f"TP1D 没有可行策略：{m}x{n}x{k}")

    two_d_plans: list[v3.PlanEvaluation] = []
    two_d_count = two_d_feasible = 0
    for flow_name, dataflow in DATAFLOWS:
        workload = v3.Workload(
            f"v4_tp2d_{flow_name}_{m}_{n}_{k}", v3.Sigma.TP2D,
            m, n, k, element_bytes=base.ELEMENT_BYTES,
            dataflow=dataflow,
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
            memory_bytes=memory_bytes,
        )
        candidates = v3.generate_candidates_v3(mesh, workload)
        plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
                 for candidate in candidates]
        two_d_count += len(candidates)
        feasible = [plan for plan in plans if plan.feasible]
        two_d_feasible += len(feasible)
        two_d_plans.extend(feasible)
    if not two_d_plans:
        raise RuntimeError(f"TP2D 没有可行策略：{m}x{n}x{k}")

    return (
        {"plan": min(one_d_plans, key=lambda plan: plan.objective_s),
         "candidate_count": one_d_count, "feasible_count": one_d_feasible},
        {"plan": min(two_d_plans, key=lambda plan: plan.objective_s),
         "candidate_count": two_d_count, "feasible_count": two_d_feasible},
    )


def _case_result(case: dict[str, Any], mesh_rows: int, mesh_cols: int,
                 bandwidth_tbps: float, context_index: int) -> tuple[int, list[dict[str, Any]]]:
    profile, _dataflow, _r, _c, m, n, k, payload_bytes, _split = (
        base._matrix_test_signature(case, mesh_rows, mesh_cols)
    )
    mesh = _mesh(mesh_rows, mesh_cols, bandwidth_tbps)
    matrix = case["matrix"]
    memory_bytes = _matrix_memory_bytes(case)

    if profile == "EP-Dispatch":
        ep_workload = _ep_dispatch_workload(case, int(m), int(n), int(k), float(payload_bytes))
        sigma1_candidates = _ep_candidates(mesh, ep_workload, (1,))
        sigma1, sigma1_count, sigma1_feasible = _best_plans(
            mesh, ep_workload, sigma1_candidates,
        )

        sigma2_candidates = _ep_candidates(mesh, ep_workload, (2,))
        sigma2_dispatch_plans = [
            v3.evaluate_candidate_v3(mesh, ep_workload, candidate)
            for candidate in sigma2_candidates
        ]
        sigma2_dispatch_feasible = [plan for plan in sigma2_dispatch_plans if plan.feasible]
        if not sigma2_dispatch_feasible:
            raise RuntimeError(f"EP σ=2 dispatch没有可行候选：{case['test_case_id']}")
        dispatch_plan = min(
            sigma2_dispatch_feasible,
            key=lambda plan: (plan.communication_time_s, plan.objective_s),
        )
        sigma2, sigma2_count, sigma2_feasible = _composite_ep_sigma2(
            mesh, int(m), int(n), int(k), memory_bytes,
            dispatch_plan, sigma2_candidates, len(sigma2_dispatch_feasible),
        )
        sigma_results = [
            {
                "sigma_dimension": 1,
                "plan": sigma1,
                "metrics": _plan_metrics(sigma1),
                "candidate_count": sigma1_count,
                "feasible_count": sigma1_feasible,
                "ep_dispatch_plan": sigma1,
                "gemm_plan": None,
                "second_dim": "m",
            },
            {
                "sigma_dimension": 2,
                "plan": sigma2["gemm_plan"],
                "metrics": sigma2["metrics"],
                "candidate_count": sigma2_count,
                "feasible_count": sigma2_feasible,
                "ep_dispatch_plan": sigma2["dispatch_plan"],
                "gemm_plan": sigma2["gemm_plan"],
                "second_dim": sigma2["second_dim"],
            },
        ]
    else:
        sigma1, sigma2 = _tp_sigma_plans(
            mesh, int(m), int(n), int(k), memory_bytes,
        )
        sigma_results = [
            {
                "sigma_dimension": 1, "plan": sigma1["plan"],
                "metrics": _plan_metrics(sigma1["plan"]),
                "candidate_count": sigma1["candidate_count"],
                "feasible_count": sigma1["feasible_count"],
                "ep_dispatch_plan": None, "gemm_plan": sigma1["plan"],
                "second_dim": sigma1["plan"].split_dim,
            },
            {
                "sigma_dimension": 2, "plan": sigma2["plan"],
                "metrics": _plan_metrics(sigma2["plan"]),
                "candidate_count": sigma2["candidate_count"],
                "feasible_count": sigma2["feasible_count"],
                "ep_dispatch_plan": None, "gemm_plan": sigma2["plan"],
                "second_dim": sigma2["plan"].dataflow,
            },
        ]

    best_score = min(item["metrics"]["score_s"] for item in sigma_results)
    output_rows: list[dict[str, Any]] = []
    for item in sigma_results:
        selected = item["plan"]
        ep_plan = item["ep_dispatch_plan"]
        gemm_plan = item["gemm_plan"]
        metrics = item["metrics"]
        is_ep = profile == "EP-Dispatch"
        output_rows.append({
            "对照组内部序号": context_index,
            "对照组ID": f"{case['test_case_id']}.{mesh_rows}x{mesh_cols}.d2d{bandwidth_tbps:g}",
            "用例ID": case["test_case_id"],
            "模型": case["scenario"]["model_name"],
            "工作负载": case["scenario"]["mode"],
            "矩阵算子": matrix["operation"],
            "工作负载通信类型": "EP个性化A2A" if is_ep else "TP非个性化集合通信",
            "M": int(m), "N": int(n), "K": int(k),
            "网格行数": mesh_rows, "网格列数": mesh_cols,
            "D2D带宽_TBps每边每方向": bandwidth_tbps,
            "搜索σ维数": f"{item['sigma_dimension']}D",
            "是否该组总体最优": abs(metrics["score_s"] - best_score) < 1e-18,
            "高于该组最优_百分比": ((metrics["score_s"] / best_score - 1.0) * 100.0
                                     if best_score else 0.0),
            "切分维度": item["second_dim"],
            "GEMM数据流": (gemm_plan.dataflow or "-") if gemm_plan else "-",
            "GEMM映射Φ": gemm_plan.phi if gemm_plan else "-",
            "GEMM机制μx": gemm_plan.mechanisms[0] if gemm_plan else "-",
            "GEMM机制μy": (gemm_plan.mechanisms[1]
                            if gemm_plan and len(gemm_plan.mechanisms) > 1 else "-"),
            "EP分发映射Φ": ep_plan.phi if ep_plan else "-",
            "EP分发机制μx": ep_plan.mechanisms[0] if ep_plan else "-",
            "EP分发机制μy": (ep_plan.mechanisms[1]
                             if ep_plan and len(ep_plan.mechanisms) > 1 else "-"),
            "EP分发算法": ep_plan.collective_algorithm if ep_plan else "-",
            "GEMM分块tile": gemm_plan.tile if gemm_plan else selected.tile,
            "GEMM切片数S": gemm_plan.slices if gemm_plan else selected.slices,
            "GEMM轴顺序": gemm_plan.axis_order if gemm_plan else selected.axis_order,
            "EP分发切片数S": ep_plan.slices if ep_plan else "-",
            "EP分发轴顺序": ep_plan.axis_order if ep_plan else "-",
            "估算端到端_ns": metrics["elapsed_s"] * 1e9,
            "搜索评分_ns": metrics["score_s"] * 1e9,
            "计算_ns": metrics["compute_s"] * 1e9,
            "集合通信_ns": metrics["communication_s"] * 1e9,
            "启动同步_ns": metrics["startup_s"] * 1e9,
            "网络带宽_ns": metrics["bandwidth_s"] * 1e9,
            "每跳_ns": metrics["per_hop_s"] * 1e9,
            "路由仲裁_ns": metrics["arbitration_s"] * 1e9,
            "背压_ns": metrics["backpressure_s"] * 1e9,
            "平均跳数": metrics["average_hops"],
            "候选数": item["candidate_count"],
            "可行候选数": item["feasible_count"],
            "结果性质": "V3解析模型穷举合法候选估算，不是硬件实测",
        })
    return context_index, output_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    cases = _unique_shape_cases()
    meshes = base.MESHES
    context_count = len(cases) * len(meshes) * len(D2D_BANDWIDTH_TBPS)
    expected_rows = context_count * 2  # keep the best legal 1D and 2D plan
    if expected_rows > MAX_OUTPUT_ROWS:
        raise RuntimeError(f"预计 {expected_rows} 行，超过 {MAX_OUTPUT_ROWS} 行上限")

    tasks = []
    context_index = 0
    for case in cases:
        for mesh_rows, mesh_cols in meshes:
            for bandwidth_tbps in D2D_BANDWIDTH_TBPS:
                context_index += 1
                tasks.append((case, mesh_rows, mesh_cols, bandwidth_tbps, context_index))

    print(
        f"V3-V4 开始：{len(cases)} 个去重矩阵用例 × {len(meshes)} 种网格 × "
        f"{len(D2D_BANDWIDTH_TBPS)} 种 D2D 带宽；每组保留 σ=1D/2D 最优策略，"
        f"预计 {expected_rows} 行（上限 {MAX_OUTPUT_ROWS}）。",
        flush=True,
    )
    all_rows: list[dict[str, Any]] = []
    completed = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_case_result, *task) for task in tasks]
        for future in as_completed(futures):
            _index, result_rows = future.result()
            all_rows.extend(result_rows)
            completed += 1
            if completed % 20 == 0 or completed == context_count:
                print(f"已完成 {completed}/{context_count} 组；输出 {len(all_rows)}/{expected_rows} 行。",
                      flush=True)

    all_rows.sort(key=lambda row: (
        row["对照组内部序号"], 0 if row["搜索σ维数"] == "1D" else 1,
    ))
    if len(all_rows) != expected_rows:
        raise AssertionError(f"生成 {len(all_rows)} 行，预期 {expected_rows} 行")

    # Remove the private sort key before schema validation and serialization.
    for row_number, row in enumerate(all_rows, 1):
        row.pop("对照组内部序号")
        row["序号"] = row_number
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "v3-v4.csv"
    yaml_path = output_dir / "v3-v4-report.yaml"
    readme_path = output_dir / "说明.md"
    _write_csv(csv_path, all_rows)

    winners = [row for row in all_rows if row["是否该组总体最优"]]
    summary_by_sigma = Counter(row["搜索σ维数"] for row in winners)
    summary_by_type_sigma = Counter(
        (row["工作负载通信类型"], row["搜索σ维数"]) for row in winners
    )
    summary_by_bandwidth = Counter(
        (row["D2D带宽_TBps每边每方向"], row["搜索σ维数"]) for row in winners
    )
    summary_by_grid_bandwidth = Counter(
        (f"{row['网格行数']}x{row['网格列数']}",
         row["D2D带宽_TBps每边每方向"], row["搜索σ维数"])
        for row in winners
    )
    report = {
        "yaml_version": 1,
        "report_title": "V3-V4：从 GEMM 形状搜索 σ/Φ/μ 的 D2D 带宽实验",
        "report_status": "completed",
        "result_type": "V3 解析模型估算，不是目标硬件实测",
        "experiment": {
            "input_policy": "输入矩阵形状与工作负载通信语义；不沿用旧测试用例中固定的 TP1D/TP2D、切分维度或数据流标签。",
            "unique_matrix_case_count": len(cases),
            "duplicate_legacy_cases_removed": 52 - len(cases),
            "mesh_count": len(meshes),
            "mesh_rows_by_cols": [list(mesh) for mesh in meshes],
            "d2d_bandwidth_tbps_per_edge_per_direction": list(D2D_BANDWIDTH_TBPS),
            "comparison_context_count": context_count,
            "sigma_rows_per_context": 2,
            "actual_csv_rows": len(all_rows),
            "maximum_csv_rows": MAX_OUTPUT_ROWS,
            "candidate_pruning": "未剪枝；穷举当前模型生成的合法候选，再分别保留每组 σ=1D 和 σ=2D 的最优方案。",
        },
        "search_policy": {
            "tp_sigma_1d": "分别搜索 M/N/K 切分；对每个维度遍历 V3 合法 Φ/μ/tile/S/axis 候选。",
            "tp_sigma_2d": "遍历 OS/IS/WS；Φ=2；分别搜索全部合法 μx/μy、tile、S 与轴顺序。",
            "ep_sigma_1d": "dispatch A2A 与 GEMM 一起估算；Φ=1/2，按映射规则搜索合法 μ。",
            "ep_sigma_2d": "Φ=2；先搜索 personalized dispatch A2A 的 μx/μy，再比较固定 M 的 M+N/OS 与 M+K/WS GEMM 组合。",
            "phi_mu_legality": "σ=2D 强制 Φ=2；σ=1D 可用 Φ=1 或 Φ=2。Φ=1 搜索单个 μ；Φ=2 搜索 μx/μy。EP 的 μ 分别以开链邻移ρ、路由端点π、切片 A2A ε 建模。",
            "epsilon_slices": "S 使用 V3 的合法切片集合；ρ/π 使用 S=1。",
            "winner_policy": "每个矩阵/网格/D2D组合分别输出 σ=1D、σ=2D 最优候选，并标记跨两者的总体最优。",
        },
        "hardware_assumptions": {
            "per_die_peak_compute_flops_per_second": 131072000000000,
            "d2d_bandwidth": "每条边、每个方向分别取本报告列出的 0.25、1、2 TB/s。",
            "other_mesh_parameters": "沿用 V3 基线网格配置中的启动延迟、每跳、仲裁、背压、SRAM 与在途限制。",
            "local_memory_roofline": "本实验不扫本地 HBM 带宽；只改变 D2D 链路带宽。",
        },
        "summary": {
            "global_winners_by_sigma": dict(summary_by_sigma),
            "global_winners_by_workload_type_and_sigma": {
                f"{kind}|{sigma}": count
                for (kind, sigma), count in sorted(summary_by_type_sigma.items())
            },
            "global_winners_by_d2d_bandwidth_and_sigma": {
                f"{bandwidth:g}TBps|{sigma}": count
                for (bandwidth, sigma), count in sorted(summary_by_bandwidth.items())
            },
            "global_winners_by_mesh_bandwidth_and_sigma": {
                f"{mesh}|{bandwidth:g}TBps|{sigma}": count
                for (mesh, bandwidth, sigma), count in sorted(summary_by_grid_bandwidth.items())
            },
        },
        "results": all_rows,
        "provenance": {
            "matrix_shapes": "从 V3 生成器的模型/工作负载 GEMM shape manifest 重新构建；不读取任何实测 CSV。",
            "source_data_policy": "旧结果仅用于复用用例形状与模型标识；旧的 σ/Φ/μ 选择不作为本轮输入或答案。",
        },
    }
    yaml_path.write_text("\n".join(base._yaml_lines(report)) + "\n", encoding="utf-8")
    readme_path.write_text(
        "# V3-V4 搜索结果\n\n"
        f"用例 {len(cases)} 个，网格 {len(meshes)} 种，D2D 带宽 {list(D2D_BANDWIDTH_TBPS)} TB/s，"
        f"输出 {len(all_rows)} 行（上限 {MAX_OUTPUT_ROWS}）。每个用例分别保留 σ=1D/2D 最优方案。\n\n"
        "TP 搜索 1D 的 M/N/K 与 2D 的 OS/IS/WS；EP 搜索个性化 A2A 映射和机制，并将 σ=2D 结果与固定 M 的 M+N/M+K GEMM 组合。"
        "所有数据均由 V3 解析模型生成，不是硬件实测。\n\n"
        "运行：`python .\\python\\generate_v3_v4_sweep.py`。\n",
        encoding="utf-8",
    )
    print(f"完成：{len(all_rows)} 行；CSV={csv_path}；YAML={yaml_path}；说明={readme_path}")


if __name__ == "__main__":
    main()
