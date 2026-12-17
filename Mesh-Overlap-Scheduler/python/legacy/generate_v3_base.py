"""Write every V3 candidate for a small, representative workload suite.

Run from the workspace root with:
    python .\python\generate_v3_base.py

Unlike the v3-v4 sweep, this report does not discard non-winning candidates.
It keeps every legal TP plan and every complete EP dispatch/GEMM combination
for five representative matrix shapes, three mesh sizes, and three D2D rates.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Iterator

try:
    import generate_v3_v1_artifacts as base
    import generate_v3_v4_sweep as sweep
    import mesh_overlap_v3 as v3
except ModuleNotFoundError:  # package-style import
    from python import generate_v3_v1_artifacts as base
    from python import generate_v3_v4_sweep as sweep
    from python import mesh_overlap_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output" / "v3-base"
OUTPUT_CSV = OUTPUT_DIR / "v3-base.csv"

# A compact suite spanning tiny and large decode batches, routed and dense
# traffic, long prefill, and weight-gradient training. These IDs come from the
# V3-V4 input set; no historical measured CSV is read by this script.
REPRESENTATIVE_CASE_IDS = (
    "deepseek_v3.decode.b1.s1.kv2048.routed_expert_up_gate_fused",
    "llama2_7b.decode.b1.s1.kv2048.attention_q_proj",
    "llama31_405b.prefill.b1.s32768.kv32768.attention_qk_scores",
    "llama3_8b.training.b1.s32768.kv32768.mlp_down_proj_grad_weight",
)

DATAFLOWS = (
    ("n", v3.Dataflow.OS),  # fixed M + N partition
    ("k", v3.Dataflow.WS),  # fixed M + K partition
)

CSV_HEADERS = [
    *sweep.CSV_HEADERS,
    "候选阶段", "候选ID", "GEMM集合通信算法", "候选是否可行",
]


def _representative_cases() -> list[dict[str, Any]]:
    """Resolve the documented representative IDs from the canonical suite."""
    by_id = {case["test_case_id"]: case for case in sweep._unique_shape_cases()}
    missing = [case_id for case_id in REPRESENTATIVE_CASE_IDS if case_id not in by_id]
    if missing:
        raise RuntimeError(f"找不到代表用例：{missing}")
    return [by_id[case_id] for case_id in REPRESENTATIVE_CASE_IDS]


def _tp_candidates(
    mesh: v3.Mesh, m: int, n: int, k: int, memory_bytes: float,
) -> list[tuple[int, v3.Candidate, v3.PlanEvaluation]]:
    """Evaluate all legal TP candidates without ranking or pruning them."""
    records: list[tuple[int, v3.Candidate, v3.PlanEvaluation]] = []
    candidate_index = 0

    # Sigma=1D searches each matrix split dimension and every legal Phi/mu,
    # tile, slice count, and axis order emitted by the V3 candidate generator.
    for split_dim in ("m", "n", "k"):
        workload = v3.Workload(
            f"v3base_tp1d_{split_dim}_{m}_{n}_{k}", v3.Sigma.TP1D,
            m, n, k, element_bytes=base.ELEMENT_BYTES,
            split_dim=split_dim, collective_kind=v3.CollectiveKind.AUTO,
            memory_bytes=memory_bytes,
        )
        for candidate in v3.generate_candidates_v3(mesh, workload):
            candidate_index += 1
            plan = v3.evaluate_candidate_v3(mesh, workload, candidate)
            records.append((candidate_index, candidate, plan))

    # Sigma=2D fixes Phi=2 but searches OS/IS/WS and all axis-local mu pairs.
    for dataflow in (v3.Dataflow.OS, v3.Dataflow.IS, v3.Dataflow.WS):
        workload = v3.Workload(
            f"v3base_tp2d_{dataflow.value}_{m}_{n}_{k}", v3.Sigma.TP2D,
            m, n, k, element_bytes=base.ELEMENT_BYTES,
            dataflow=dataflow,
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
            memory_bytes=memory_bytes,
        )
        for candidate in v3.generate_candidates_v3(mesh, workload):
            candidate_index += 1
            plan = v3.evaluate_candidate_v3(mesh, workload, candidate)
            records.append((candidate_index, candidate, plan))

    return records


def _composite_ep_metrics(
    dispatch: v3.PlanEvaluation, gemm: v3.PlanEvaluation,
) -> dict[str, float]:
    """Match the V3-V4 EP sigma=2 composition, retaining each candidate pair."""
    dispatch_s = dispatch.communication_time_s
    weighted_bytes = (
        dispatch.communication_bytes_per_die + gemm.communication_bytes_per_die
    )
    average_hops = (
        (dispatch.average_hops * dispatch.communication_bytes_per_die
         + gemm.average_hops * gemm.communication_bytes_per_die)
        / max(1e-30, weighted_bytes)
    )
    return {
        "elapsed_s": dispatch_s + gemm.total_time_s,
        "score_s": dispatch_s + gemm.objective_s,
        "compute_s": gemm.compute_time_s,
        "communication_s": dispatch_s + gemm.communication_time_s,
        "startup_s": dispatch.startup_time_s + gemm.startup_time_s,
        "bandwidth_s": (dispatch.network_bandwidth_time_s
                        + gemm.network_bandwidth_time_s),
        "per_hop_s": (dispatch.per_hop_latency_time_s
                      + gemm.per_hop_latency_time_s),
        "arbitration_s": (dispatch.arbitration_time_s
                           + gemm.arbitration_time_s),
        "backpressure_s": (dispatch.backpressure_time_s
                           + gemm.backpressure_time_s),
        "average_hops": average_hops,
    }


def _row(
    *, case: dict[str, Any], profile: str, mesh_rows: int, mesh_cols: int,
    bandwidth_tbps: float, sigma: int, candidate_id: str, stage: str,
    candidate_count: int, feasible_count: int, metrics: dict[str, float],
    feasible: bool, selected: v3.PlanEvaluation,
    gemm: v3.PlanEvaluation | None, dispatch: v3.PlanEvaluation | None,
    second_dim: str, gemm_algorithm: str = "-",
) -> dict[str, Any]:
    """Map one fully specified candidate to the familiar v3-v4 CSV schema."""
    matrix = case["matrix"]
    scenario = case["scenario"]
    _profile, _flow, _r, _c, m, n, k, _payload, _split = (
        base._matrix_test_signature(case, mesh_rows, mesh_cols)
    )
    is_ep = profile == "EP-Dispatch"
    row = {
        "序号": "",  # Assigned by the streaming CSV writer.
        "对照组ID": (f"{case['test_case_id']}.{mesh_rows}x{mesh_cols}."
                    f"d2d{bandwidth_tbps:g}"),
        "用例ID": case["test_case_id"],
        "模型": scenario["model_name"],
        "工作负载": scenario["mode"],
        "矩阵算子": matrix["operation"],
        "工作负载通信类型": "EP个性化A2A" if is_ep else "TP非个性化集合通信",
        "M": int(m), "N": int(n), "K": int(k),
        "网格行数": mesh_rows, "网格列数": mesh_cols,
        "D2D带宽_TBps每边每方向": bandwidth_tbps,
        "搜索σ维数": f"{sigma}D",
        # This is an all-candidate table: no minimum is computed or marked.
        "是否该组总体最优": "",
        "高于该组最优_百分比": "",
        "切分维度": second_dim,
        "GEMM数据流": (gemm.dataflow or "-") if gemm else "-",
        "GEMM映射Φ": gemm.phi if gemm else "-",
        "GEMM机制μx": gemm.mechanisms[0] if gemm else "-",
        "GEMM机制μy": (gemm.mechanisms[1]
                        if gemm and len(gemm.mechanisms) > 1 else "-"),
        "EP分发映射Φ": dispatch.phi if dispatch else "-",
        "EP分发机制μx": dispatch.mechanisms[0] if dispatch else "-",
        "EP分发机制μy": (dispatch.mechanisms[1]
                         if dispatch and len(dispatch.mechanisms) > 1 else "-"),
        "EP分发算法": dispatch.collective_algorithm if dispatch else "-",
        "GEMM分块tile": gemm.tile if gemm else selected.tile,
        "GEMM切片数S": gemm.slices if gemm else selected.slices,
        "GEMM轴顺序": gemm.axis_order if gemm else selected.axis_order,
        "EP分发切片数S": dispatch.slices if dispatch else "-",
        "EP分发轴顺序": dispatch.axis_order if dispatch else "-",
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
        "候选数": candidate_count,
        "可行候选数": feasible_count,
        "结果性质": "V3解析模型单候选估算；保留全部候选，不做最优筛选；不是硬件实测",
        "候选阶段": stage,
        "候选ID": candidate_id,
        "GEMM集合通信算法": gemm_algorithm,
        "候选是否可行": feasible,
    }
    return row


def _context_rows(
    case: dict[str, Any], mesh_rows: int, mesh_cols: int,
    bandwidth_tbps: float,
) -> Iterator[dict[str, Any]]:
    """Yield all strategy records for one workload/topology/bandwidth context."""
    profile, _flow, _r, _c, m, n, k, payload_bytes, _split = (
        base._matrix_test_signature(case, mesh_rows, mesh_cols)
    )
    mesh = sweep._mesh(mesh_rows, mesh_cols, bandwidth_tbps)
    memory_bytes = sweep._matrix_memory_bytes(case)

    if profile != "EP-Dispatch":
        records = _tp_candidates(
            mesh, int(m), int(n), int(k), memory_bytes,
        )
        counts_by_sigma: dict[int, list[int]] = {1: [0, 0], 2: [0, 0]}
        for _index, _candidate, plan in records:
            sigma = 1 if plan.sigma == v3.Sigma.TP1D.value else 2
            counts_by_sigma[sigma][0] += 1
            counts_by_sigma[sigma][1] += int(plan.feasible)
        for index, candidate, plan in records:
            sigma = 1 if plan.sigma == v3.Sigma.TP1D.value else 2
            metrics = sweep._plan_metrics(plan)
            yield _row(
                case=case, profile=profile, mesh_rows=mesh_rows,
                mesh_cols=mesh_cols, bandwidth_tbps=bandwidth_tbps,
                sigma=sigma,
                candidate_id=f"tp-{index:05d}", stage="TP集合通信候选",
                candidate_count=counts_by_sigma[sigma][0],
                feasible_count=counts_by_sigma[sigma][1],
                metrics=metrics, feasible=plan.feasible, selected=plan,
                gemm=plan, dispatch=None,
                second_dim=plan.split_dim if plan.sigma == v3.Sigma.TP1D.value
                else (plan.dataflow or plan.split_dim),
                gemm_algorithm=plan.collective_algorithm,
            )
        return

    dispatch_workload = sweep._ep_dispatch_workload(
        case, int(m), int(n), int(k), float(payload_bytes),
    )
    sigma1_candidates = sweep._ep_candidates(mesh, dispatch_workload, (1,))
    sigma1_plans = [
        (index, candidate,
         v3.evaluate_candidate_v3(mesh, dispatch_workload, candidate))
        for index, candidate in enumerate(sigma1_candidates, start=1)
    ]
    sigma1_feasible = sum(plan.feasible for _i, _c, plan in sigma1_plans)
    for index, _candidate, plan in sigma1_plans:
        yield _row(
            case=case, profile=profile, mesh_rows=mesh_rows,
            mesh_cols=mesh_cols, bandwidth_tbps=bandwidth_tbps,
            sigma=1, candidate_id=f"ep1-{index:05d}",
            stage="EP σ=1 A2A候选", candidate_count=len(sigma1_plans),
            feasible_count=sigma1_feasible, metrics=sweep._plan_metrics(plan),
            feasible=plan.feasible, selected=plan, gemm=None,
            dispatch=plan, second_dim="m",
        )

    # Keep every sigma=2 dispatch candidate and every permitted M+N/OS or
    # M+K/WS GEMM candidate. Emit their Cartesian product so each row is a
    # complete runnable policy rather than an isolated stage estimate.
    sigma2_candidates = sweep._ep_candidates(mesh, dispatch_workload, (2,))
    sigma2_dispatch_plans = [
        (index, candidate,
         v3.evaluate_candidate_v3(mesh, dispatch_workload, candidate))
        for index, candidate in enumerate(sigma2_candidates, start=1)
    ]
    gemm_records: list[tuple[str, int, v3.Candidate, v3.PlanEvaluation]] = []
    for second_dim, dataflow in DATAFLOWS:
        gemm_workload = v3.Workload(
            f"v3base_ep_sigma2_m{second_dim}_{m}_{n}_{k}", v3.Sigma.TP2D,
            int(m), int(n), int(k), element_bytes=base.ELEMENT_BYTES,
            dataflow=dataflow,
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
            memory_bytes=memory_bytes,
        )
        for index, candidate in enumerate(
            v3.generate_candidates_v3(mesh, gemm_workload), start=1,
        ):
            plan = v3.evaluate_candidate_v3(mesh, gemm_workload, candidate)
            gemm_records.append((second_dim, index, candidate, plan))

    full_candidate_count = len(sigma2_dispatch_plans) * len(gemm_records)
    full_feasible_count = sum(
        dispatch_plan.feasible and gemm_plan.feasible
        for _di, _dc, dispatch_plan in sigma2_dispatch_plans
        for _dim, _gi, _gc, gemm_plan in gemm_records
    )
    for dispatch_index, _dispatch_candidate, dispatch_plan in sigma2_dispatch_plans:
        for second_dim, gemm_index, _gemm_candidate, gemm_plan in gemm_records:
            stage_name = "EP σ=2 A2A×M+N/OS" if second_dim == "n" else "EP σ=2 A2A×M+K/WS"
            yield _row(
                case=case, profile=profile, mesh_rows=mesh_rows,
                mesh_cols=mesh_cols, bandwidth_tbps=bandwidth_tbps,
                sigma=2,
                candidate_id=f"ep2-d{dispatch_index:04d}-g{second_dim}{gemm_index:04d}",
                stage=stage_name, candidate_count=full_candidate_count,
                feasible_count=full_feasible_count,
                metrics=_composite_ep_metrics(dispatch_plan, gemm_plan),
                feasible=dispatch_plan.feasible and gemm_plan.feasible,
                selected=gemm_plan, gemm=gemm_plan, dispatch=dispatch_plan,
                second_dim=second_dim,
                gemm_algorithm=gemm_plan.collective_algorithm,
            )


def main() -> None:
    """Stream the full candidate table to output/v3-base/v3-base.csv."""
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cases = _representative_cases()
    meshes = base.MESHES
    bandwidths = sweep.D2D_BANDWIDTH_TBPS
    context_count = len(cases) * len(meshes) * len(bandwidths)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_HEADERS, extrasaction="raise")
        writer.writeheader()
        for case in cases:
            for mesh_rows, mesh_cols in meshes:
                for bandwidth_tbps in bandwidths:
                    context_rows = _context_rows(
                        case, mesh_rows, mesh_cols, bandwidth_tbps,
                    )
                    for row in context_rows:
                        total_rows += 1
                        row["序号"] = total_rows
                        writer.writerow(row)
                    stream.flush()
                    print(
                        f"已完成 {case['test_case_id']} / {mesh_rows}x{mesh_cols} / "
                        f"{bandwidth_tbps:g} TB/s；累计 {total_rows:,} 条候选。",
                        flush=True,
                    )

    readme = OUTPUT_DIR / "说明.md"
    readme.write_text(
        "# V3 Base 全候选表\n\n"
        "本目录保留代表性矩阵用例在 V3 搜索空间中的全部合法候选，"
        "不只保留最优方案。`是否该组总体最优` 与相对最优百分比留空，"
        "避免先做最优筛选。`候选是否可行` 标明 SRAM 等硬约束检查结果。\n\n"
        "案例覆盖：DeepSeek-V3 小批量 decode EP、"
        "LLaMA2-7B 小批量 dense decode、LLaMA3.1-405B 长序列 prefill、"
        "LLaMA3-8B 长序列 training weight-gradient。每个案例使用 2x3、3x3、6x6 网格，"
        "D2D 带宽为 0.25、1、2 TB/s。EP σ=2 行枚举全部 A2A dispatch 候选与"
        "M+N/OS、M+K/WS GEMM 候选的组合。\n\n"
        "所有时间均为 V3 解析模型估算，不是硬件实测。运行命令："
        "`python .\\python\\generate_v3_base.py`。\n",
        encoding="utf-8",
    )
    print(f"完成：{total_rows:,} 条候选；CSV={OUTPUT_CSV}；说明={readme}")


if __name__ == "__main__":
    main()
