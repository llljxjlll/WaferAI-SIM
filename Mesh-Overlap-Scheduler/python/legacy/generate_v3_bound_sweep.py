"""Generate a V3 compute-roofline vs local-memory-pressure comparison.

Run from the workspace root:
    python .\python\generate_v3_bound_sweep.py

This is a separate sensitivity experiment. It keeps the user-specified
131.072 TFLOP/s per die and 1 TB/s per directed D2D edge, adds an explicit
per-die local-memory roofline, and runs the same selected matrices under two
local-memory-bandwidth settings. All hardware timings remain analytical.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
except ModuleNotFoundError:  # pragma: no cover - package-style import path
    from python import generate_v3_v1_artifacts as base

v3 = base.v3
DEFAULT_OUTPUT = base.ROOT / "outputs" / "v3_bound_v1"
MAX_OUTPUT_ROWS = 500

# Keep compute peak and D2D properties fixed. Only local DRAM/HBM bandwidth
# changes, so the comparison isolates a roofline sensitivity knob.
ROOFLINE_REGIMES = (
    {
        "id": "compute_favorable",
        "name": "较高本地带宽（算力倾向）",
        "memory_bw_bytes_per_s_per_die": 2.0e12,
        "description": "本地内存带宽 2 TB/s/die；高算术强度 GEMM 更容易由计算吞吐限制。",
    },
    {
        "id": "memory_stressed",
        "name": "较低本地带宽（内存压力）",
        "memory_bw_bytes_per_s_per_die": 0.25e12,
        "description": "本地内存带宽 0.25 TB/s/die；低算术强度 GEMM 更容易由数据供给限制。",
    },
)

EXTRA_HEADERS = [
    "参数情景", "本地内存带宽_GBps每芯片", "实际瓶颈",
    "纯计算下界_ns", "本地内存下界_ns", "算术强度_FLOPs每Byte",
]
CSV_HEADERS = base.CSV_HEADERS + EXTRA_HEADERS


def _matrix_memory_bytes(case: dict[str, Any]) -> float:
    """Count one A read, one B read, and one C write per independent GEMM.

    Attention heads and routed experts are distinct GEMMs. Their weight and
    output tensors therefore count once per instance, even though the V3
    optimizer folds their M dimensions together to preserve total FLOPs.
    """
    matrix = case["matrix"]
    independent = max(1, int(matrix["batch_gemms"]))
    experts = (max(1, int(matrix["expert_instances_per_layer"]))
               if matrix.get("route_kind") == "routed" else 1)
    one_gemm_bytes = (
        int(matrix["M"]) * int(matrix["K"])
        + int(matrix["K"]) * int(matrix["N"])
        + int(matrix["M"]) * int(matrix["N"])
    ) * base.ELEMENT_BYTES
    return float(one_gemm_bytes * independent * experts)


def _signature(case: dict[str, Any], rows: int, cols: int,
               regime: dict[str, Any]) -> tuple[Any, ...]:
    profile, dataflow, _, _, m, n, k, payload, split_dim = (
        base._matrix_test_signature(case, rows, cols)
    )
    return (
        profile, dataflow, rows, cols, m, n, k, payload, split_dim,
        _matrix_memory_bytes(case), regime["id"],
        regime["memory_bw_bytes_per_s_per_die"],
    )


def _optimize_task(task: tuple[int, tuple[Any, ...]]) -> tuple[int, dict[str, Any]]:
    index, signature = task
    (profile, dataflow, rows, cols, m, n, k, payload_bytes, split_dim,
     memory_bytes, regime_id, local_memory_bw) = signature
    mesh = replace(
        base._make_mesh(rows, cols),
        memory_bw_bytes_per_s_per_die=float(local_memory_bw),
    )
    common = {
        "element_bytes": base.ELEMENT_BYTES,
        "memory_bytes": float(memory_bytes),
    }
    if profile == "EP-Dispatch":
        workload = v3.Workload(
            f"roofline_ep_{m}_{n}_{k}_{regime_id}", v3.Sigma.EP, m, n, k,
            ep_role="dispatch", payload_bytes=float(payload_bytes), **common,
        )
    elif profile.startswith("TP1D-"):
        workload = v3.Workload(
            f"roofline_tp1d_{split_dim}_{m}_{n}_{k}_{regime_id}",
            v3.Sigma.TP1D, m, n, k, split_dim=split_dim,
            collective_kind=v3.CollectiveKind.AUTO, **common,
        )
    else:
        workload = v3.Workload(
            f"roofline_tp2d_{dataflow}_{m}_{n}_{k}_{regime_id}",
            v3.Sigma.TP2D, m, n, k,
            dataflow=getattr(v3.Dataflow, dataflow.upper()),
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER, **common,
        )

    best, candidates = v3.optimize_v3(mesh, workload)
    feasible = [candidate for candidate in candidates if candidate.feasible]
    top = sorted(feasible, key=lambda candidate: candidate.objective_s)[:3]
    flops = workload.flops
    total_ns = best.total_time_s * 1e9
    return index, {
        "status": "completed",
        "profile": profile,
        "regime_id": regime_id,
        "memory_bw_bytes_per_s_per_die": local_memory_bw,
        "mesh": {"rows": rows, "cols": cols, "dies": mesh.size},
        "effective_test_matrix": {"M": m, "N": n, "K": k},
        "memory_bytes_total": memory_bytes,
        "candidate_count": len(candidates),
        "feasible_candidate_count": len(feasible),
        "selected_plan": base._candidate_row(best),
        "top_candidates": [base._candidate_row(candidate) for candidate in top],
        "timing_ns": {
            "compute": best.compute_time_s * 1e9,
            "compute_service": best.compute_time_s * 1e9,
            "compute_only_lower_bound": best.compute_only_time_s * 1e9,
            "local_memory_lower_bound": best.memory_time_s * 1e9,
            "communication_accumulated": best.communication_time_s * 1e9,
            "startup_sync": best.startup_time_s * 1e9,
            "bandwidth": best.network_bandwidth_time_s * 1e9,
            "per_hop": best.per_hop_latency_time_s * 1e9,
            "arbitration": best.arbitration_time_s * 1e9,
            "backpressure": best.backpressure_time_s * 1e9,
            "end_to_end": total_ns,
            "objective": best.objective_s * 1e9,
        },
        "arithmetic_intensity_flops_per_byte": best.arithmetic_intensity_flops_per_byte,
        "bound_type": best.bound_type,
        "estimated_flops": flops,
        "aggregate_effective_tflops": flops / total_ns / 1000.0 if total_ns else 0.0,
        "feasible": bool(best.feasible),
        "average_hops": best.average_hops,
        "sync_count": best.sync_count,
        "working_set_bytes_per_die": best.working_set_bytes_per_die,
        "initial_memory_bytes_per_die": best.initial_memory_bytes_per_die,
        "notes": list(best.notes),
    }


def _yaml_result(index: int, case: dict[str, Any], result: dict[str, Any],
                 regime: dict[str, Any]) -> dict[str, Any]:
    row = base._yaml_result_row(index, case, result)
    row["计算内存Roofline"] = {
        "参数情景": regime["name"],
        "每芯片本地内存带宽_字节每秒": regime["memory_bw_bytes_per_s_per_die"],
        "实际瓶颈": result["bound_type"],
        "纯计算下界_ns": result["timing_ns"]["compute_only_lower_bound"],
        "本地内存下界_ns": result["timing_ns"]["local_memory_lower_bound"],
        "算术强度_FLOPs每Byte": result["arithmetic_intensity_flops_per_byte"],
        "总本地内存流量_字节": result["memory_bytes_total"],
    }
    return row


def _summaries(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    bound_counts: dict[str, Any] = {}
    for regime in ROOFLINE_REGIMES:
        reg_rows = [row for row in rows if row["情景ID"] == regime["id"]]
        bounds: dict[str, int] = {}
        for row in reg_rows:
            bounds[row["实际瓶颈"]] = bounds.get(row["实际瓶颈"], 0) + 1
        bound_counts[regime["id"]] = bounds
        for sigma in ("tp1d", "tp2d", "ep"):
            subset = [row for row in reg_rows if row["并行策略σ"] == sigma]
            if not subset:
                continue
            summaries.append({
                "参数情景": regime["name"],
                "σ": sigma,
                "测试数": len(subset),
                "算力受限数": sum(row["实际瓶颈"] == "compute-bound" for row in subset),
                "内存带宽受限数": sum(row["实际瓶颈"] == "memory-bound" for row in subset),
                "最常见映射Φ": max(
                    {row["映射Φ"] for row in subset},
                    key=lambda value: sum(row["映射Φ"] == value for row in subset),
                ),
                "最常见机制对": "/".join(max(
                    {(row["机制μx"], row["机制μy"]) for row in subset},
                    key=lambda pair: sum((row["机制μx"], row["机制μy"]) == pair for row in subset),
                )),
            })
    return summaries, bound_counts


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="roofline 对照实验输出目录")
    args = parser.parse_args()

    models = base._model_table()
    scenarios = [base._expanded_scenario(model, spec)
                 for model in models for spec in base._scenario_specs()]
    cases = base._select_test_cases(scenarios, models)
    expected_rows = len(cases) * len(base.MESHES) * len(ROOFLINE_REGIMES)
    if expected_rows > MAX_OUTPUT_ROWS:
        raise RuntimeError(f"预计 {expected_rows} 行，超过上限 {MAX_OUTPUT_ROWS}")

    task_rows: list[tuple[int, tuple[Any, ...]]] = []
    task_meta: dict[int, tuple[int, dict[str, Any]]] = {}
    task_index = 0
    for case_index, case in enumerate(cases):
        for regime in ROOFLINE_REGIMES:
            for rows, cols in base.MESHES:
                task_index += 1
                task_rows.append((task_index, _signature(case, rows, cols, regime)))
                task_meta[task_index] = (case_index, regime)

    workers = min(4, max(1, os.cpu_count() or 1))
    print(f"开始 Roofline 对照：{len(cases)} 个矩阵 × {len(ROOFLINE_REGIMES)} 种本地带宽情景 "
          f"× {len(base.MESHES)} 种网格 = {len(task_rows)} 项（上限 {MAX_OUTPUT_ROWS}）；worker={workers}",
          flush=True)
    computed: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_optimize_task, task) for task in task_rows]
        for done, future in enumerate(as_completed(futures), 1):
            index, result = future.result()
            computed[index] = result
            if done % 24 == 0 or done == len(futures):
                print(f"Roofline 搜索进度：{done}/{len(futures)}", flush=True)

    csv_rows: list[dict[str, Any]] = []
    yaml_rows: list[dict[str, Any]] = []
    output_index = 0
    for task_id in range(1, len(task_rows) + 1):
        case_index, regime = task_meta[task_id]
        case = dict(cases[case_index])
        case["test_case_id"] = f"{case['test_case_id']}.{regime['id']}"
        result = computed[task_id]
        output_index += 1
        csv_row = base._csv_row(output_index, case, result)
        csv_row["测试ID"] = f"{case['test_case_id']}.{result['mesh']['rows']}x{result['mesh']['cols']}"
        csv_row["参数情景"] = regime["name"]
        csv_row["本地内存带宽_GBps每芯片"] = regime["memory_bw_bytes_per_s_per_die"] / 1e9
        csv_row["实际瓶颈"] = {"compute-bound": "算力受限", "memory-bound": "内存带宽受限"}[result["bound_type"]]
        csv_row["纯计算下界_ns"] = result["timing_ns"]["compute_only_lower_bound"]
        csv_row["本地内存下界_ns"] = result["timing_ns"]["local_memory_lower_bound"]
        csv_row["算术强度_FLOPs每Byte"] = result["arithmetic_intensity_flops_per_byte"]
        csv_rows.append(csv_row)
        yaml_rows.append(_yaml_result(output_index, case, result, regime))

    if len(csv_rows) != expected_rows or len(csv_rows) > MAX_OUTPUT_ROWS:
        raise AssertionError(f"输出行数异常：{len(csv_rows)}（预期 {expected_rows}，上限 {MAX_OUTPUT_ROWS}）")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "model_matrix_v3_bound_results_v1.csv"
    yaml_path = args.output_dir / "model_matrix_v3_bound_report_v1.yaml"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(csv_rows)

    summaries, bounds = _summaries([
        {**row, "情景ID": ROOFLINE_REGIMES[
            0 if row["参数情景"] == ROOFLINE_REGIMES[0]["name"] else 1
        ]["id"]}
        for row in csv_rows
    ])
    mechanism_counts: dict[str, dict[str, int]] = {}
    for regime in ROOFLINE_REGIMES:
        subset = [row for row in csv_rows if row["参数情景"] == regime["name"]]
        counts: dict[str, int] = {}
        for row in subset:
            pair = f"{row['机制μx']}/{row['机制μy']}"
            counts[pair] = counts.get(pair, 0) + 1
        mechanism_counts[regime["id"]] = counts

    report = {
        "yaml_version": 1,
        "report_title": "V3 算力受限与本地内存带宽压力对照报告",
        "report_status": "completed",
        "result_type": "V3 roofline + 集合通信解析估算，不是硬件实测",
        "experiment": {
            "matrix_case_count": len(cases),
            "mesh_count": len(base.MESHES),
            "roofline_regime_count": len(ROOFLINE_REGIMES),
            "expected_result_count": expected_rows,
            "actual_result_count": len(csv_rows),
            "csv_row_limit": MAX_OUTPUT_ROWS,
            "all_selected_plans_feasible": all(row["是否可行"] == "是" for row in csv_rows),
            "result_count_by_sigma": {
                sigma: sum(row["并行策略σ"] == sigma for row in csv_rows)
                for sigma in sorted({row["并行策略σ"] for row in csv_rows})
            },
        },
        "fixed_hardware_parameters": {
            "peak_compute_flops_per_second_per_die": int(base.PEAK_FLOPS_PER_DIE),
            "d2d_bandwidth_bytes_per_second_per_edge_per_direction": int(base.LINK_BW_PER_DIRECTION),
            "d2d_startup_ns": base.STARTUP_NS,
            "d2d_hop_ns": base.D2D_HOP_NS,
            "router_arbitration_ns": base.ROUTER_ARBITRATION_NS,
            "link_buffer_bytes": base.LINK_BUFFER_BYTES,
            "credit_return_ns": base.CREDIT_RETURN_NS,
        },
        "roofline_method": {
            "compute_time": "FLOPs / (每die峰值算力 × V3 tile效率eta)",
            "memory_time": "本地A读取 + B读取 + C写回字节 / 每die本地内存带宽",
            "effective_gemm_service_time": "max(纯计算下界, 本地内存下界)",
            "arithmetic_intensity": "总FLOPs / 聚合本地内存流量字节",
            "classification": "选中tile下，memory_time大于compute_time标为memory-bound，否则标为compute-bound。",
            "independent_gemm_traffic": "独立attention heads和MoE experts分别计数；不将不同权重错误合并成一次B读取。",
            "limitations": "未计入缓存复用、HBM读写并发细节、激活重计算和KV cache流量；带宽情景是敏感性参数，不代表目标设备实测规格。",
        },
        "roofline_regimes": [
            {key: value for key, value in regime.items()}
            for regime in ROOFLINE_REGIMES
        ],
        "workload_and_meshes": {
            "models": models,
            "scenarios": scenarios,
            "mesh_rows_by_cols": [list(shape) for shape in base.MESHES],
            "selected_test_policy": "52个矩阵案例 × 2个本地内存带宽情景 × 3种网格 = 312条；不超过500条。",
            "sigma_tested": ["TP1D", "TP2D", "EP"],
            "tp2d_axis_modes": ["rho", "pi", "epsilon"],
        },
        "bound_counts_by_regime": bounds,
        "selection_summary_by_regime_and_sigma": summaries,
        "selected_mu_pair_counts_by_regime": mechanism_counts,
        "summary_by_mesh_and_regime": [
            {
                "参数情景": regime["name"], "网格": f"{rows}x{cols}",
                "测试数": sum(row["参数情景"] == regime["name"]
                              and row["网格行数"] == rows and row["网格列数"] == cols
                              for row in csv_rows),
                "算力受限数": sum(row["参数情景"] == regime["name"]
                                  and row["网格行数"] == rows and row["网格列数"] == cols
                                  and row["实际瓶颈"] == "算力受限" for row in csv_rows),
                "内存带宽受限数": sum(row["参数情景"] == regime["name"]
                                      and row["网格行数"] == rows and row["网格列数"] == cols
                                      and row["实际瓶颈"] == "内存带宽受限" for row in csv_rows),
            }
            for regime in ROOFLINE_REGIMES for rows, cols in base.MESHES
        ],
        "test_results": yaml_rows,
        "provenance": {
            "compute_peak_and_d2d_bandwidth": "固定为用户提供的实验参数。",
            "local_memory_bandwidth": "只用于构造高/低本地带宽压力情景；未读取任何性能样本作为输入。",
            "timings": "所有结果由V3解析模型和roofline下界计算得到，不是实机测量。",
        },
    }
    yaml_path.write_text("\n".join(base._yaml_lines(report)) + "\n", encoding="utf-8")
    print(f"已写入：{csv_path}（{len(csv_rows)} 条；上限 {MAX_OUTPUT_ROWS}）")
    print(f"已写入：{yaml_path}（含完整形状、roofline 分类、搜索结果和参数汇总）")
    print(f"实际瓶颈计数：{json.dumps(bounds, ensure_ascii=False)}")
    print(f"各情景机制组合：{json.dumps(mechanism_counts, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
