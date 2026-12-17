"""Append EP and routed-expert training M+N/M+K experiments to V3-V3.

Run from the workspace root::

    python .\python\generate_v3_v3_ep2d.py

The source is the complete V3 roofline CSV.  This script never writes to that
source folder: it copies the old rows into ``outputs/v3_v3_with_training`` and appends two
new 2D choices for each routed-expert dispatch and weight-gradient case, mesh,
and memory regime.

Interpretation used for the requested decomposition:
  * EP dispatch keeps the token/output-row M partition fixed and uses V3's
    Phi=2 personalized all-to-all model.
  * The second GEMM partition is either N (M+N, TP2D OS) or K (M+K, TP2D WS).
  * Dispatch communication is placed before the 2D GEMM pipeline.  The two
    phases are added sequentially, a conservative assumption because the V3
    prototype does not model overlap between EP dispatch and TP2D collectives.
  * Routed-expert weight-gradient GEMMs are added as training workloads.  Since
    token routing has already happened before dW=X^T@dY, no extra dispatch A2A
    is charged at this operator boundary; their TP2D OS/WS collectives remain.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import generate_v3_v1_artifacts as base
    import generate_v3_bound_sweep as bound
    import mesh_overlap_v3 as v3
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import generate_v3_bound_sweep as bound
    from python import mesh_overlap_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "v3_v3_with_training"
SOURCE_CSV = ROOT / "outputs" / "v3_bound_v1" / "model_matrix_v3_bound_results_v1.csv"
MAX_COMBINED_ROWS = 500

EP_HEADERS = [
    "EP二维切分方案", "EP分发集合通信算法", "EP分发映射Φ", "EP分发机制μ",
    "EP分发通信估算_ns", "二维GEMM流水估算_ns", "组合端到端估算_ns",
]

CHOICE_HEADERS = [
    "序号", "原V3基准测试ID", "模型", "工作负载", "矩阵算子", "M", "N", "K",
    "网格", "参数情景", "EP分发通信估算_ns",
    "M+N_OS组合端到端_ns", "M+N_OS组合目标_ns",
    "M+K_WS组合端到端_ns", "M+K_WS组合目标_ns",
    "推荐第二切分维度", "预计端到端差异_百分比", "推荐机制μx/μy",
]


def _effective_matrix(case: dict[str, Any], rows: int, cols: int) -> tuple[int, int, int, float]:
    """Use the same effective M/N/K and payload convention as the old V3 run."""
    profile, _dataflow, _r, _c, m, n, k, payload_bytes, _split = (
        base._matrix_test_signature(case, rows, cols)
    )
    return int(m), int(n), int(k), float(payload_bytes)


def _mesh(rows: int, cols: int, regime: dict[str, Any]) -> v3.Mesh:
    """Match the original experiment's network and vary only local HBM BW."""
    return replace(
        base._make_mesh(rows, cols),
        memory_bw_bytes_per_s_per_die=regime["memory_bw_bytes_per_s_per_die"],
    )


def _ep_dispatch_cost(
    mesh: v3.Mesh, m: int, n: int, k: int, payload_bytes: float,
    memory_bytes: float,
) -> tuple[v3.PlanEvaluation, int, int]:
    """Find the best feasible Phi=2 EP dispatch plan, fixed on M tokens.

    Only its communication service time is charged here.  The GEMM compute is
    charged once in the following TP2D plan, avoiding double-counting it.
    """
    workload = v3.Workload(
        f"ep_sigma2_dispatch_{m}_{n}_{k}", v3.Sigma.EP, m, n, k,
        element_bytes=base.ELEMENT_BYTES,
        ep_role="dispatch",
        payload_bytes=payload_bytes,
        collective_kind=v3.CollectiveKind.ALL_TO_ALL,
        memory_bytes=memory_bytes,
    )
    phi2_candidates = [candidate for candidate in v3.generate_candidates_v3(mesh, workload)
                       if candidate.phi == 2 and candidate.split_dim == "m"]
    plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
             for candidate in phi2_candidates]
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise RuntimeError("EP Φ=2 dispatch没有可行候选")
    # The downstream 2D GEMM accounts for compute, so choose the dispatch plan
    # by communication cost, using V3's objective only as a tie breaker.
    selected = min(feasible, key=lambda plan: (plan.communication_time_s,
                                               plan.objective_s))
    return selected, len(phi2_candidates), len(feasible)


def _plan_row(plan: v3.PlanEvaluation, *, score_s: float,
              end_to_end_s: float, scheme: str, case_type: str) -> dict[str, Any]:
    """Represent a composite strategy while retaining the GEMM plan's μ pair."""
    flow = (plan.dataflow or "").lower()
    return {
        "并行策略σ": "ep_sigma2_train" if case_type == "training_gradient" else "ep_sigma2",
        "数据流": flow,
        "映射Φ": 2,
        "机制μx": plan.mechanisms[0],
        "机制μy": plan.mechanisms[1] if len(plan.mechanisms) > 1 else None,
        "通信算法": (
            f"routed-expert dW TP2D-{flow.upper()}"
            if case_type == "training_gradient"
            else f"EP Phi=2 personalized A2A + TP2D-{flow.upper()}"
        ),
        "分块tile": plan.tile,
        "切片数S": plan.slices,
        "轴顺序": plan.axis_order,
        "评分估算_ns": score_s * 1e9,
        "端到端估算_ns": end_to_end_s * 1e9,
        "可行": bool(plan.feasible),
        "EP二维切分方案": scheme,
    }


def _evaluate_second_split(
    *, mesh: v3.Mesh, m: int, n: int, k: int, memory_bytes: float,
    second_dim: str, case_type: str,
    dispatch_plan: v3.PlanEvaluation | None = None,
    dispatch_candidate_count: int = 0,
    dispatch_feasible_count: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate N or K as the second cut, with M fixed on the other axis.

    Dispatch cases pay the EP A2A before the GEMM. Training weight-gradient
    cases start at the expert dW GEMM boundary, so they pay only the 2D GEMM
    and its OS/WS collective costs.
    """
    flow_name = "os" if second_dim == "n" else "ws"
    dataflow = getattr(v3.Dataflow, flow_name.upper())
    split_label = "M+N（固定M，第二维切N）" if second_dim == "n" else "M+K（固定M，第二维切K）"
    scheme = (f"训练EP-dW：{split_label}" if case_type == "training_gradient"
              else split_label)
    workload = v3.Workload(
        f"ep_sigma2_m{second_dim}_{m}_{n}_{k}", v3.Sigma.TP2D, m, n, k,
        element_bytes=base.ELEMENT_BYTES,
        dataflow=dataflow,
        collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
        memory_bytes=memory_bytes,
    )
    candidates = v3.generate_candidates_v3(mesh, workload)
    plans = [v3.evaluate_candidate_v3(mesh, workload, candidate)
             for candidate in candidates]
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise RuntimeError(f"EP σ=2 M+{second_dim.upper()}没有可行二维GEMM候选")

    dispatch_s = dispatch_plan.communication_time_s if dispatch_plan else 0.0
    ranked = sorted(
        feasible,
        key=lambda plan: dispatch_s + plan.objective_s,
    )
    selected = ranked[0]
    composite_elapsed_s = dispatch_s + selected.total_time_s
    composite_score_s = dispatch_s + selected.objective_s
    dispatch_bytes = (max(0.0, dispatch_plan.communication_bytes_per_die)
                      if dispatch_plan else 0.0)
    gemm_bytes = max(0.0, selected.communication_bytes_per_die)
    avg_hops = (
        ((dispatch_plan.average_hops if dispatch_plan else 0.0) * dispatch_bytes
         + selected.average_hops * gemm_bytes)
        / max(dispatch_bytes + gemm_bytes, 1e-30)
    )
    selected_plan = _plan_row(
        selected, score_s=composite_score_s,
        end_to_end_s=composite_elapsed_s, scheme=scheme, case_type=case_type,
    )
    top_candidates = []
    for plan in ranked[:3]:
        total_score_s = dispatch_s + plan.objective_s
        total_elapsed_s = dispatch_s + plan.total_time_s
        row = base._candidate_row(plan)
        row.update({
            "EP二维切分方案": scheme,
            "EP分发通信估算_ns": round(dispatch_s * 1e9, 3),
            "组合评分估算_ns": round(total_score_s * 1e9, 3),
            "组合端到端估算_ns": round(total_elapsed_s * 1e9, 3),
        })
        top_candidates.append(row)

    effective_flops = workload.flops
    result = {
        "status": "completed",
        "mesh": {"rows": mesh.rows, "cols": mesh.cols, "dies": mesh.size},
        "effective_test_matrix": {"M": m, "N": n, "K": k},
        "candidate_count": dispatch_candidate_count + len(candidates),
        "feasible_candidate_count": dispatch_feasible_count + len(feasible),
        "selected_plan": selected_plan,
        "top_candidates": top_candidates,
        "timing_ns": {
            "compute": selected.compute_time_s * 1e9,
            "communication_accumulated": (dispatch_s + selected.communication_time_s) * 1e9,
            "startup_sync": ((dispatch_plan.startup_time_s if dispatch_plan else 0.0)
                             + selected.startup_time_s) * 1e9,
            "bandwidth": ((dispatch_plan.network_bandwidth_time_s if dispatch_plan else 0.0)
                          + selected.network_bandwidth_time_s) * 1e9,
            "per_hop": ((dispatch_plan.per_hop_latency_time_s if dispatch_plan else 0.0)
                        + selected.per_hop_latency_time_s) * 1e9,
            "arbitration": ((dispatch_plan.arbitration_time_s if dispatch_plan else 0.0)
                            + selected.arbitration_time_s) * 1e9,
            "backpressure": ((dispatch_plan.backpressure_time_s if dispatch_plan else 0.0)
                             + selected.backpressure_time_s) * 1e9,
            "end_to_end": composite_elapsed_s * 1e9,
            "objective": composite_score_s * 1e9,
            "ep_dispatch_communication": dispatch_s * 1e9,
            "tp2d_gemm_pipeline": selected.total_time_s * 1e9,
        },
        "estimated_flops": effective_flops,
        "aggregate_effective_tflops": (effective_flops / composite_elapsed_s / 1e12
                                        if composite_elapsed_s else 0.0),
        "feasible": bool(selected.feasible),
        "average_hops": avg_hops,
        "sync_count": (dispatch_plan.sync_count if dispatch_plan else 0) + selected.sync_count,
        "working_set_bytes_per_die": selected.working_set_bytes_per_die,
        "initial_memory_bytes_per_die": selected.initial_memory_bytes_per_die,
        "arithmetic_intensity_flops_per_byte": selected.arithmetic_intensity_flops_per_byte,
        "bound_type": selected.bound_type,
        "notes": ([
            "训练EP σ=2：routed-expert dW GEMM固定M，比较N/K第二切分；",
            "dW算子边界不重复计入token dispatch A2A。",
            "二维GEMM映射为M+N/OS或M+K/WS。",
        ] if case_type == "training_gradient" else [
            "前向EP σ=2：固定M/token分发，第二维候选N或K。",
            "EP分发使用Φ=2个性化A2A；二维GEMM映射为M+N/OS或M+K/WS。",
            "复合时间按EP分发通信后接TP2D流水计算；阶段间重叠未建模，属于保守估算。",
        ]),
        "dispatch_time_s": dispatch_s,
        "gemm_time_s": selected.total_time_s,
        "composite_score_s": composite_score_s,
        "dataflow": flow_name,
        "second_dim": second_dim,
        "scheme": scheme,
        "case_type": case_type,
        "selected_plan_object": selected,
    }
    return result, top_candidates


def _append_result_row(
    index: int, case: dict[str, Any], regime: dict[str, Any], rows: int, cols: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Use the established V3 Chinese schema, adding EP-composition columns."""
    derived_case = dict(case)
    scheme_suffix = "mn" if result["second_dim"] == "n" else "mk"
    case_prefix = "ep_sigma2_train" if result["case_type"] == "training_gradient" else "ep_sigma2"
    derived_case["test_case_id"] = f"{case['test_case_id']}.{case_prefix}_{scheme_suffix}.{regime['id']}"
    row = base._csv_row(index, derived_case, result)
    row["测试ID"] = f"{derived_case['test_case_id']}.{rows}x{cols}"
    row["参数情景"] = regime["name"]
    row["本地内存带宽_GBps每芯片"] = regime["memory_bw_bytes_per_s_per_die"] / 1e9
    row["实际瓶颈"] = {"compute-bound": "算力受限", "memory-bound": "内存带宽受限"}.get(
        result["bound_type"], result["bound_type"]
    )
    row["纯计算下界_ns"] = result["selected_plan_object"].compute_only_time_s * 1e9
    row["本地内存下界_ns"] = result["selected_plan_object"].memory_time_s * 1e9
    row["算术强度_FLOPs每Byte"] = result["arithmetic_intensity_flops_per_byte"]
    row["EP二维切分方案"] = result["scheme"]
    if result["case_type"] == "training_gradient":
        row["EP分发集合通信算法"] = "不适用：dW算子边界不包含token dispatch"
        row["EP分发映射Φ"] = "-"
        row["EP分发机制μ"] = "-"
    else:
        row["EP分发集合通信算法"] = "V3 Φ=2 route-aware personalized A2A"
        row["EP分发映射Φ"] = 2
        row["EP分发机制μ"] = "π/π"
    row["EP分发通信估算_ns"] = result["dispatch_time_s"] * 1e9
    row["二维GEMM流水估算_ns"] = result["gemm_time_s"] * 1e9
    row["组合端到端估算_ns"] = result["timing_ns"]["end_to_end"]
    if result["case_type"] == "training_gradient":
        row["结果性质"] = "V3 routed-expert训练dW+TP2D解析估算，不是硬件实测"
        row["备注"] = (
            f"{row['备注']} 训练EP σ=2扩展：固定M；第二维为{result['second_dim'].upper()}；"
            "dW算子边界不重复计token dispatch A2A。"
        ).strip()
    else:
        row["结果性质"] = "V3 EP+A2A与TP2D解析模型串接估算，不是硬件实测"
        row["备注"] = (
            f"{row['备注']} EP σ=2扩展：固定M；第二维为{result['second_dim'].upper()}；"
            "Phi=2个性化A2A后接二维GEMM，阶段间不计重叠。"
        ).strip()
    return row


def _choice_row(index: int, base_row: dict[str, str],
                n_result: dict[str, Any], k_result: dict[str, Any]) -> dict[str, Any]:
    n_total = n_result["timing_ns"]["end_to_end"]
    k_total = k_result["timing_ns"]["end_to_end"]
    n_score = n_result["timing_ns"]["objective"]
    k_score = k_result["timing_ns"]["objective"]
    chosen = n_result if n_score <= k_score else k_result
    cheaper = min(n_total, k_total)
    delta = (abs(n_total - k_total) / cheaper * 100.0) if cheaper else 0.0
    return {
        "序号": index,
        "原V3基准测试ID": base_row["测试ID"],
        "模型": base_row.get("模型", ""),
        "工作负载": base_row.get("工作负载", ""),
        "矩阵算子": base_row.get("矩阵算子", ""),
        "M": base_row.get("V3等效测试M", base_row.get("原始矩阵M", "")),
        "N": base_row.get("矩阵N", ""), "K": base_row.get("矩阵K", ""),
        "网格": f"{base_row['网格行数']}x{base_row['网格列数']}",
        "参数情景": base_row["参数情景"],
        "EP分发通信估算_ns": n_result["dispatch_time_s"] * 1e9,
        "M+N_OS组合端到端_ns": n_total,
        "M+N_OS组合目标_ns": n_score,
        "M+K_WS组合端到端_ns": k_total,
        "M+K_WS组合目标_ns": k_score,
        "推荐第二切分维度": chosen["second_dim"].upper(),
        "预计端到端差异_百分比": delta,
        "推荐机制μx/μy": "/".join(
            (chosen["selected_plan_object"].mechanisms + ("",))[:2]
        ).strip("/"),
    }


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_CSV,
                        help="历史 V3 roofline CSV；只读，不修改")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="新 v3-v3 输出目录")
    args = parser.parse_args()
    if not args.source.exists():
        raise FileNotFoundError(f"找不到基线 CSV：{args.source}")

    with args.source.open("r", encoding="utf-8-sig", newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    models = base._model_table()
    scenarios = [base._expanded_scenario(model, spec)
                 for model in models for spec in base._scenario_specs()]
    cases = base._select_test_cases(scenarios, models)
    ep_cases = [case for case in cases if case["profile"] == "EP-Dispatch"]
    training_cases = [
        case for case in cases
        if case["scenario"]["mode"] == "training"
        and case["matrix"].get("route_kind") == "routed"
        and case["matrix"]["operation"] == "training_weight_gradient"
    ]
    new_cases = ([ ("dispatch", case) for case in ep_cases ]
                 + [ ("training_gradient", case) for case in training_cases ])

    expected_additions = len(new_cases) * len(base.MESHES) * len(bound.ROOFLINE_REGIMES) * 2
    expected_combined = len(old_rows) + expected_additions
    if expected_combined > MAX_COMBINED_ROWS:
        raise RuntimeError(
            f"合并后预计 {expected_combined} 行，超过实验上限 {MAX_COMBINED_ROWS}"
        )
    # Each historical EP row should have one matching input case; this detects
    # accidental version drift before any combined output is written.
    expected_old_ep = len(ep_cases) * len(base.MESHES) * len(bound.ROOFLINE_REGIMES)
    old_ep_rows = [row for row in old_rows
                   if row.get("并行策略σ", "").strip().lower() == "ep"]
    if len(old_ep_rows) != expected_old_ep:
        raise ValueError(
            f"源 CSV 中 EP 基线有 {len(old_ep_rows)} 行，按当前 V3 场景应为 {expected_old_ep} 行"
        )

    # Dispatch rows and training dW rows both match the original test-case ID;
    # the source table is read-only and supplies the descriptive metadata.
    by_source_id = {row["测试ID"]: row for row in old_rows}
    combined_rows = list(old_rows)
    choice_rows: list[dict[str, Any]] = []
    next_index = len(old_rows)
    print(
        f"V3-V3 EP σ=2 实验开始：基线 {len(old_rows)} 行，"
        f"{len(ep_cases)} 个 dispatch + {len(training_cases)} 个 routed-expert 训练dW矩阵 × "
        f"{len(base.MESHES)} 个网格 × "
        f"{len(bound.ROOFLINE_REGIMES)} 个本地带宽情景 × 2 种第二维，"
        f"预计新增 {expected_additions} 行、合并 {expected_combined} 行。",
        flush=True,
    )

    # Keep one row per old dispatch/training case, regime and mesh, then append
    # both M+N/M+K alternatives. Reuse the historical row for descriptions.
    for case_index, (case_type, case) in enumerate(new_cases, 1):
        m, n, k, payload_bytes = _effective_matrix(case, *base.MESHES[0])
        memory_bytes = bound._matrix_memory_bytes(case)
        for regime in bound.ROOFLINE_REGIMES:
            for rows, cols in base.MESHES:
                source_id = f"{case['test_case_id']}.{regime['id']}.{rows}x{cols}"
                source_row = by_source_id.get(source_id)
                if source_row is None:
                    raise KeyError(f"历史 V3 CSV 缺少新增场景的基线行：{source_id}")
                mesh = _mesh(rows, cols, regime)
                if case_type == "dispatch":
                    dispatch, dispatch_count, dispatch_feasible = _ep_dispatch_cost(
                        mesh, int(m), int(n), int(k), float(payload_bytes), memory_bytes,
                    )
                else:
                    dispatch, dispatch_count, dispatch_feasible = None, 0, 0
                selected_by_dim: dict[str, dict[str, Any]] = {}
                for second_dim in ("n", "k"):
                    result, _top = _evaluate_second_split(
                        mesh=mesh, m=int(m), n=int(n), k=int(k),
                        memory_bytes=memory_bytes,
                        case_type=case_type,
                        dispatch_plan=dispatch,
                        dispatch_candidate_count=dispatch_count,
                        dispatch_feasible_count=dispatch_feasible,
                        second_dim=second_dim,
                    )
                    next_index += 1
                    combined_rows.append(_append_result_row(
                        next_index, case, regime, rows, cols, result,
                    ))
                    selected_by_dim[second_dim] = result
                choice_rows.append(_choice_row(
                    len(choice_rows) + 1, source_row,
                    selected_by_dim["n"], selected_by_dim["k"],
                ))
        print(f"EP/训练矩阵进度：{case_index}/{len(new_cases)}；"
              f"新增行 {len(combined_rows) - len(old_rows)}/{expected_additions}。",
              flush=True)

    if len(combined_rows) != expected_combined:
        raise AssertionError(f"合并行数 {len(combined_rows)}，预期 {expected_combined}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = args.output_dir / "v3-v3.csv"
    choices_path = args.output_dir / "v3-v3-ep-choice.csv"
    readme_path = args.output_dir / "说明.md"
    headers = bound.CSV_HEADERS + EP_HEADERS
    _write_csv(combined_path, headers, combined_rows)
    _write_csv(choices_path, CHOICE_HEADERS, choice_rows)
    readme_path.write_text(
        "# V3-V3：MoE EP 与训练 dW 二维切分增量实验\n\n"
        "运行：`python .\\python\\generate_v3_v3_ep2d.py`。\n\n"
        f"基线只读自 `{args.source}`；本轮没有写入或覆盖原 V3 文件。基线 {len(old_rows)} 行，"
        f"新增 {expected_additions} 行，合并 {len(combined_rows)} 行。\n\n"
        "前向/推理 EP σ=2 方案固定 M/token 维分发，比较第二切分维 N 与 K：M+N 映射为 TP2D OS，"
        "M+K 映射为 TP2D WS。EP 分发阶段使用 V3 Φ=2 的 personalized A2A 候选，"
        "选择通信耗时较低的 dispatch 计划；其通信耗时再加上各自二维 GEMM 流水估算。"
        "为避免重复计算 GEMM，dispatch 阶段只计通信，二维阶段计一次 GEMM 与其 TP2D 通信。"
        "两阶段之间暂不建模重叠，所以组合时间是保守串接估算，不是硬件实测。\n\n"
        f"另外加入 {len(training_cases)} 个已有 V3 routed-expert 训练 dW 矩阵。dW GEMM 的 token 已在前向路由，"
        "所以训练行不重复增加 dispatch A2A，只比较二维 OS/WS GEMM 与规约通信。\n\n"
        "`v3-v3-ep-choice.csv` 对每个 dispatch/训练 dW 基准用例给出 M+N 与 M+K 的比较及推荐第二维。"
        "旧 V3 行的新增列留空。\n",
        encoding="utf-8",
    )
    print(f"完成：基线 {len(old_rows)} 行 + 新增 {expected_additions} 行 = {len(combined_rows)} 行。")
    print(f"组合 CSV：{combined_path}\nN/K 对照：{choices_path}\n说明：{readme_path}")


if __name__ == "__main__":
    main()
