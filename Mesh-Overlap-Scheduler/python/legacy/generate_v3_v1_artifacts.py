"""Run the V3 model-matrix sweep and generate CSV/YAML v1 outputs.

Run from the repository root:
    python .\python\generate_v3_v1_artifacts.py

Only Python's standard library and the standalone mesh_overlap_v3 module are
used. The YAML output is a complete standalone report: architecture-derived
matrix shapes, explicit hardware assumptions, and every selected V3 analytical result.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:  # Support both direct execution and `import python.generate_v3_v1_artifacts`.
    import mesh_overlap_v3 as v3
except ModuleNotFoundError:  # pragma: no cover - package-style import path
    from python import mesh_overlap_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "v3_v1"

PEAK_FLOPS_PER_DIE = 131.072e12
LINK_BW_PER_DIRECTION = 1.0e12
ELEMENT_BYTES = 2  # BF16/FP16 tensor payload assumption for communication sizes.
MESHES = ((2, 3), (3, 3), (6, 6))
SEQUENCE_LENGTHS = (2048, 32768)  # requested training sequence lengths
DECODE_CONTEXT_LENGTHS = (2048, 8192, 32768)
PREFILL_SEQUENCE_LENGTHS = (2048, 8192, 32768)
DECODE_BATCHES = (1, 16, 64)

# Explicit assumptions for this standalone wafer-mesh experiment.
STARTUP_NS = 80.0
D2D_HOP_NS = 2.0
ROUTER_ARBITRATION_NS = 1.0  # one cycle at an assumed 1 GHz router clock
LINK_BUFFER_BYTES = 64 * 1024
CREDIT_RETURN_NS = 4.0
LOCAL_TILE_SRAM_BYTES = 2 * 1024 * 1024
MAX_CSV_CASES = 500


def _linear(name: str, k: int, n: int, layers: int, *, route: str = "dense",
            instances_per_layer: int = 1) -> dict[str, Any]:
    return {
        "name": name,
        "k": k,
        "n": n,
        "layers": layers,
        "instances_per_layer": instances_per_layer,
        "route": route,
    }


def _model_table() -> list[dict[str, Any]]:
    """Architecture dimensions and parameterized learned GEMMs."""
    h7, h8, h175, h405, hmix, hds = 4096, 4096, 12288, 16384, 4096, 7168
    models: list[dict[str, Any]] = [
        {
            "id": "llama2_7b", "name": "LLaMA 2 7B", "attention": "MHA",
            "hidden": h7, "layers": 32, "heads": 32, "kv_heads": 32,
            "head_dim": 128, "value_dim": 128, "intermediate": 11008,
            "vocab": 32000, "max_context": 4096, "dense_layers": 32,
            "moe_layers": 0, "experts": 0, "top_k": 0, "shared_experts": 0,
            "source": "https://huggingface.co/meta-llama/Llama-2-7b-hf",
        },
        {
            "id": "gpt3_175b", "name": "GPT-3 175B", "attention": "MHA",
            "hidden": h175, "layers": 96, "heads": 96, "kv_heads": 96,
            "head_dim": 128, "value_dim": 128, "intermediate": 49152,
            "vocab": 50257, "max_context": 2048, "dense_layers": 96,
            "moe_layers": 0, "experts": 0, "top_k": 0, "shared_experts": 0,
            "source": "https://arxiv.org/abs/2005.14165",
        },
        {
            "id": "llama3_8b", "name": "LLaMA 3 8B", "attention": "GQA",
            "hidden": h8, "layers": 32, "heads": 32, "kv_heads": 8,
            "head_dim": 128, "value_dim": 128, "intermediate": 14336,
            "vocab": 128256, "max_context": 8192, "dense_layers": 32,
            "moe_layers": 0, "experts": 0, "top_k": 0, "shared_experts": 0,
            "source": "https://huggingface.co/meta-llama/Meta-Llama-3-8B",
        },
        {
            "id": "llama31_405b", "name": "LLaMA 3.1 405B", "attention": "GQA",
            "hidden": h405, "layers": 126, "heads": 128, "kv_heads": 8,
            "head_dim": 128, "value_dim": 128, "intermediate": 53248,
            "vocab": 128256, "max_context": 131072, "dense_layers": 126,
            "moe_layers": 0, "experts": 0, "top_k": 0, "shared_experts": 0,
            "source": "https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py",
        },
        {
            "id": "mixtral_8x7b", "name": "Mixtral 8x7B", "attention": "GQA",
            "hidden": hmix, "layers": 32, "heads": 32, "kv_heads": 8,
            "head_dim": 128, "value_dim": 128, "intermediate": 14336,
            "vocab": 32000, "max_context": 32768, "dense_layers": 0,
            "moe_layers": 32, "experts": 8, "top_k": 2, "shared_experts": 0,
            "source": "https://huggingface.co/mistralai/Mixtral-8x7B-v0.1",
        },
        {
            "id": "deepseek_v3", "name": "DeepSeek-V3", "attention": "MLA",
            "hidden": hds, "layers": 61, "heads": 128, "kv_heads": 128,
            "head_dim": 192, "value_dim": 128, "intermediate": 18432,
            "vocab": 129280, "max_context": 163840, "dense_layers": 3,
            "moe_layers": 58, "experts": 256, "top_k": 8, "shared_experts": 1,
            "q_lora_rank": 1536, "kv_lora_rank": 512,
            "qk_nope_dim": 128, "qk_rope_dim": 64,
            "moe_intermediate": 2048,
            "source": "https://huggingface.co/deepseek-ai/DeepSeek-V3",
        },
    ]

    # Append per-model projection definitions. K is input width and N is output
    # width for X[M,K] @ W[K,N]. Route identifies dynamic expert token rows.
    for model in models:
        h, layers = model["hidden"], model["layers"]
        if model["id"] == "gpt3_175b":
            ops = [
                _linear("attention_qkv_fused", h, 3 * h, layers),
                _linear("attention_o_proj", h, h, layers),
                _linear("mlp_up_fused", h, 4 * h, layers),
                _linear("mlp_down", 4 * h, h, layers),
            ]
        elif model["id"] == "deepseek_v3":
            heads = model["heads"]
            dense_layers = model["dense_layers"]
            moe_layers = model["moe_layers"]
            qrank, kv_rank = model["q_lora_rank"], model["kv_lora_rank"]
            qk = model["qk_nope_dim"] + model["qk_rope_dim"]
            vd = model["value_dim"]
            expert_i = model["moe_intermediate"]
            ops = [
                _linear("attention_q_a_proj", h, qrank, layers),
                _linear("attention_q_b_proj", qrank, heads * qk, layers),
                _linear("attention_kv_a_proj_with_mqa", h, kv_rank + model["qk_rope_dim"], layers),
                _linear("attention_kv_b_proj", kv_rank, heads * (model["qk_nope_dim"] + vd), layers),
                _linear("attention_o_proj", heads * vd, h, layers),
                _linear("dense_mlp_up_fused", h, 2 * model["intermediate"], dense_layers),
                _linear("dense_mlp_down", model["intermediate"], h, dense_layers),
                _linear("moe_router", h, model["experts"], moe_layers),
                _linear("routed_expert_up_gate_fused", h, 2 * expert_i, moe_layers, route="routed"),
                _linear("routed_expert_down", expert_i, h, moe_layers, route="routed"),
                _linear("shared_expert_up_gate_fused", h, 2 * expert_i * model["shared_experts"], moe_layers, route="shared"),
                _linear("shared_expert_down", expert_i, h, moe_layers, route="shared"),
            ]
        else:
            kv_width = model["kv_heads"] * model["head_dim"]
            i = model["intermediate"]
            ops = [
                _linear("attention_q_proj", h, model["heads"] * model["head_dim"], layers),
                _linear("attention_k_proj", h, kv_width, layers),
                _linear("attention_v_proj", h, model["kv_heads"] * model["value_dim"], layers),
                _linear("attention_o_proj", model["heads"] * model["value_dim"], h, layers),
            ]
            if model["moe_layers"]:
                ops += [
                    _linear("moe_router", h, model["experts"], model["moe_layers"]),
                    _linear("routed_expert_gate_proj", h, i, model["moe_layers"], route="routed"),
                    _linear("routed_expert_up_proj", h, i, model["moe_layers"], route="routed"),
                    _linear("routed_expert_down_proj", i, h, model["moe_layers"], route="routed"),
                ]
            else:
                ops += [
                    _linear("mlp_gate_proj", h, i, layers),
                    _linear("mlp_up_proj", h, i, layers),
                    _linear("mlp_down_proj", i, h, layers),
                ]
        ops.append(_linear("lm_head", h, model["vocab"], 1))
        model["linear_gemms"] = ops
        model["model_specific_notes"] = []
        if model["id"] in {"llama2_7b", "gpt3_175b", "llama3_8b"}:
            model["model_specific_notes"].append(
                "请求的 S=32768 超过模型原生上下文长度；该形状是数学扩展，不表示模型可直接推理/训练。"
            )
        if model["id"] == "llama31_405b":
            model["model_specific_notes"].append(
                "KV heads 取官方 Meta 405B MP8/F P8 配置中的 8；MP16 权重切分配置可见 16。"
            )
        if model["id"] == "gpt3_175b":
            model["model_specific_notes"].append(
                "GPT-3 原论文使用交替 dense 与局部带状 sparse attention；本清单列出稠密上界形状，不估稀疏乘法数量。"
            )
        if model["id"] == "deepseek_v3":
            model["model_specific_notes"].append(
                "首 3 层为 dense MLP，后 58 层按 MoE 配置；按配置文件的 MLA latent 维度展开投影。"
            )
    return models


def _scenario_specs() -> list[dict[str, Any]]:
    """Enumerate every requested phase/size combination for the shape report."""
    scenarios: list[dict[str, Any]] = []
    for batch in DECODE_BATCHES:
        for context in DECODE_CONTEXT_LENGTHS:
            scenarios.append({"mode": "decode", "batch": batch,
                              "sequence_length": 1, "context_length": context,
                              "microbatch": batch})
    for seq in PREFILL_SEQUENCE_LENGTHS:
        scenarios.append({"mode": "prefill", "batch": 1,
                          "sequence_length": seq, "context_length": seq,
                          "microbatch": 1})
    for seq in SEQUENCE_LENGTHS:
        scenarios.append({"mode": "training", "batch": 1,
                          "sequence_length": seq, "context_length": seq,
                          "microbatch": 1})
    return scenarios


def _matrix_record(name: str, operation: str, m: int, k: int, n: int,
                   batch_gemms: int, layer_instances: int,
                   *, note: str = "", expert_instances: int = 0,
                   top_k: int = 0, dynamic_dimension: str = "",
                   dynamic_range: list[int] | None = None,
                   route_kind: str = "dense") -> dict[str, Any]:
    return {
        "name": name, "operation": operation, "batch_gemms": batch_gemms,
        "M": m, "K": k, "N": n,
        "A_shape": [m, k], "B_shape": [k, n], "C_shape": [m, n],
        "layer_instances_per_model_call": layer_instances,
        "expert_instances_per_layer": expert_instances,
        "routing_top_k": top_k,
        "route_kind": route_kind,
        "dynamic_dimension": dynamic_dimension or None,
        "dynamic_range": dynamic_range,
        "note": note,
    }


def _expanded_scenario(model: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    batch, seq = spec["batch"], spec["sequence_length"]
    context, tokens = spec["context_length"], batch * seq
    mode = spec["mode"]
    records: list[dict[str, Any]] = []
    for op in model["linear_gemms"]:
        route = op["route"]
        if route == "routed":
            expected_m = max(1, math.ceil(tokens * model["top_k"] / model["experts"]))
            active_experts = min(model["experts"], tokens * model["top_k"])
            dynamic_rows = [0, tokens]
            note = (f"按均匀路由估算 M=ceil({tokens}*{model['top_k']}/"
                    f"{model['experts']})={expected_m}; 单专家实际 M 动态范围为 0..{tokens}。")
        elif route == "shared":
            expected_m = tokens
            active_experts = model["shared_experts"]
            dynamic_rows = None
            note = "共享专家接收每个 token。"
        else:
            expected_m = tokens
            active_experts = 0
            dynamic_rows = None
            note = ""

        if mode != "training":
            rows = expected_m
            records.append(_matrix_record(
                op["name"], "forward", rows, op["k"], op["n"], 1,
                op["layers"] * op["instances_per_layer"], note=note,
                expert_instances=active_experts, top_k=model["top_k"] if route == "routed" else 0,
                dynamic_dimension="M" if dynamic_rows else "",
                dynamic_range=dynamic_rows, route_kind=route,
            ))
        else:
            # For Y=XW: dX=dY W^T; dW=X^T dY.
            records.append(_matrix_record(
                op["name"] + "_forward", "training_forward", expected_m,
                op["k"], op["n"], 1,
                op["layers"] * op["instances_per_layer"], note=note,
                expert_instances=active_experts, top_k=model["top_k"] if route == "routed" else 0,
                dynamic_dimension="M" if dynamic_rows else "",
                dynamic_range=dynamic_rows, route_kind=route,
            ))
            records.append(_matrix_record(
                op["name"] + "_grad_input", "training_input_gradient",
                expected_m, op["n"], op["k"], 1,
                op["layers"] * op["instances_per_layer"],
                note="dX = dY @ W^T; " + note,
                expert_instances=active_experts, top_k=model["top_k"] if route == "routed" else 0,
                dynamic_dimension="M" if dynamic_rows else "",
                dynamic_range=dynamic_rows, route_kind=route,
            ))
            records.append(_matrix_record(
                op["name"] + "_grad_weight", "training_weight_gradient",
                op["k"], expected_m, op["n"], 1,
                op["layers"] * op["instances_per_layer"],
                note="dW = X^T @ dY; " + note,
                expert_instances=active_experts, top_k=model["top_k"] if route == "routed" else 0,
                dynamic_dimension="K" if dynamic_rows else "",
                dynamic_range=dynamic_rows, route_kind=route,
            ))

    q_len = spec["sequence_length"]
    kv_len = spec["context_length"]
    attn_batch = batch * model["heads"]
    heads = model["heads"]
    qk_dim, v_dim = model["head_dim"], model["value_dim"]
    layer_count = model["layers"]
    records.extend([
        _matrix_record("attention_qk_scores", "attention_forward_scores",
                       q_len, qk_dim, kv_len, attn_batch,
                       layer_count, note="Q @ K^T; attention batch = batch * query_heads."),
        _matrix_record("attention_value_mix", "attention_forward_values",
                       q_len, kv_len, v_dim, attn_batch,
                       layer_count, note="softmax(QK^T) @ V."),
    ])
    if mode == "training":
        records.extend([
            _matrix_record("attention_grad_prob", "attention_backward_dP",
                           q_len, v_dim, kv_len, attn_batch, layer_count,
                           note="dO @ V^T."),
            _matrix_record("attention_grad_value", "attention_backward_dV",
                           kv_len, q_len, v_dim, attn_batch, layer_count,
                           note="P^T @ dO; GQA grouped-head accumulation is abstracted."),
            _matrix_record("attention_grad_query", "attention_backward_dQ",
                           q_len, kv_len, qk_dim, attn_batch, layer_count,
                           note="dS @ K."),
            _matrix_record("attention_grad_key", "attention_backward_dK",
                           kv_len, q_len, qk_dim, attn_batch, layer_count,
                           note="dS^T @ Q; GQA grouped-head accumulation is abstracted."),
        ])
    return {
        "model_id": model["id"], "model_name": model["name"],
        "mode": mode, "batch": batch, "sequence_length": q_len,
        "context_length": kv_len, "total_tokens_per_layer": tokens,
        "within_model_context_limit": kv_len <= model["max_context"],
        "context_limit_note": ("在模型配置上下文长度内。" if kv_len <= model["max_context"]
                               else f"超过配置上限 {model['max_context']}；仅列数学形状，不代表原生支持。"),
        "matrix_gemms": records,
    }


def _make_mesh(rows: int, cols: int) -> v3.Mesh:
    """Use the documented 131.072-TFLOPS / 1-TB/s hardware baseline."""
    return v3.Mesh(
        rows, cols,
        link_bw=LINK_BW_PER_DIRECTION,
        link_bw_x=LINK_BW_PER_DIRECTION,
        link_bw_y=LINK_BW_PER_DIRECTION,
        startup_s=STARTUP_NS * 1e-9,
        peak_flops=PEAK_FLOPS_PER_DIE,
        sram_bytes=LOCAL_TILE_SRAM_BYTES,
        inflight_limit=8,
        network_model="v2",
        per_hop_latency_s=D2D_HOP_NS * 1e-9,
        arbitration_latency_s=ROUTER_ARBITRATION_NS * 1e-9,
        link_buffer_bytes=LINK_BUFFER_BYTES,
        backpressure_latency_s=CREDIT_RETURN_NS * 1e-9,
    )


def _matrix_test_profile(matrix: dict[str, Any], dataflow: str | None) -> str:
    """Dispatch is included only for routed-expert forward GEMMs."""
    if matrix.get("route_kind") == "routed" and matrix["operation"] in {
        "forward", "training_forward"
    }:
        return "EP-Dispatch"
    return f"TP2D-{dataflow.upper()}"


def _matrix_test_signature(test_case: dict[str, Any], rows: int, cols: int) -> tuple[Any, ...]:
    matrix = test_case["matrix"]
    profile = test_case["profile"]
    dataflow = test_case["dataflow"]
    # Independent heads and expert GEMMs are folded into M to preserve total FLOPs.
    batch_instances = max(1, int(matrix["batch_gemms"]))
    expert_instances = (max(1, int(matrix["expert_instances_per_layer"]))
                        if matrix.get("route_kind") == "routed" else 1)
    effective_m = int(matrix["M"]) * batch_instances * expert_instances
    n, k = int(matrix["N"]), int(matrix["K"])
    payload_bytes = effective_m * k * ELEMENT_BYTES if profile == "EP-Dispatch" else 0
    return (profile, dataflow, rows, cols, effective_m, n, k, payload_bytes,
            test_case.get("split_dim"))


def _candidate_row(plan: v3.PlanEvaluation) -> dict[str, Any]:
    return {
        "并行策略σ": str(plan.sigma),
        "数据流": str(plan.dataflow) if plan.dataflow is not None else None,
        "映射Φ": plan.phi,
        "机制μx": plan.mechanisms[0],
        "机制μy": plan.mechanisms[1] if len(plan.mechanisms) > 1 else None,
        "通信算法": plan.collective_algorithm,
        "分块tile": plan.tile,
        "切片数S": plan.slices,
        "轴顺序": plan.axis_order,
        "评分估算_ns": plan.objective_s * 1e9,
        "端到端估算_ns": plan.total_time_s * 1e9,
        "可行": bool(plan.feasible),
    }


def _optimize_matrix_task(task: tuple[int, tuple[Any, ...]]) -> tuple[int, dict[str, Any]]:
    test_index, signature = task
    profile, dataflow, rows, cols, m, n, k, payload_bytes, split_dim = signature
    mesh = _make_mesh(rows, cols)
    if profile == "EP-Dispatch":
        workload = v3.Workload(
            f"matrix_ep_{m}_{n}_{k}", v3.Sigma.EP, m, n, k,
            element_bytes=ELEMENT_BYTES, ep_role="dispatch",
            payload_bytes=float(payload_bytes),
        )
    elif profile.startswith("TP1D-"):
        workload = v3.Workload(
            f"matrix_tp1d_{split_dim}_{m}_{n}_{k}", v3.Sigma.TP1D, m, n, k,
            element_bytes=ELEMENT_BYTES, split_dim=split_dim,
            collective_kind=v3.CollectiveKind.AUTO,
        )
    else:
        workload = v3.Workload(
            f"matrix_{dataflow}_{m}_{n}_{k}", v3.Sigma.TP2D, m, n, k,
            element_bytes=ELEMENT_BYTES,
            dataflow=getattr(v3.Dataflow, dataflow.upper()),
            collective_kind=v3.CollectiveKind.REDUCE_SCATTER,
        )
    try:
        best, candidates = v3.optimize_v3(mesh, workload)
        total_ns = best.total_time_s * 1e9
        feasible_candidates = [candidate for candidate in candidates if candidate.feasible]
        top_candidates = sorted(feasible_candidates, key=lambda p: p.objective_s)[:3]
        effective_flops = 2.0 * m * n * k
        result = {
            "status": "completed",
            "profile": profile,
            "mesh": {"rows": rows, "cols": cols, "dies": mesh.size},
            "effective_test_matrix": {"M": m, "N": n, "K": k,
                                      "batched_gemms_folded_into_M": True},
            "candidate_count": len(candidates),
            "feasible_candidate_count": len(feasible_candidates),
            "selected_plan": _candidate_row(best),
            "top_candidates": [_candidate_row(candidate) for candidate in top_candidates],
            "timing_ns": {
                "compute": best.compute_time_s * 1e9,
                "communication_accumulated": best.communication_time_s * 1e9,
                "startup_sync": best.startup_time_s * 1e9,
                "bandwidth": best.network_bandwidth_time_s * 1e9,
                "per_hop": best.per_hop_latency_time_s * 1e9,
                "arbitration": best.arbitration_time_s * 1e9,
                "backpressure": best.backpressure_time_s * 1e9,
                "end_to_end": total_ns,
            },
            "estimated_flops": effective_flops,
            "aggregate_effective_tflops": effective_flops / total_ns / 1000.0 if total_ns else 0.0,
            "feasible": bool(best.feasible),
            "average_hops": best.average_hops,
            "sync_count": best.sync_count,
            "working_set_bytes_per_die": best.working_set_bytes_per_die,
            "initial_memory_bytes_per_die": best.initial_memory_bytes_per_die,
            "notes": list(best.notes),
        }
    except Exception as exc:
        result = {
            "status": "failed", "profile": profile,
            "mesh": {"rows": rows, "cols": cols, "dies": mesh.size},
            "effective_test_matrix": {"M": m, "N": n, "K": k,
                                      "batched_gemms_flattened_into_M": True},
            "feasible": False, "error": f"{type(exc).__name__}: {exc}",
        }
    return test_index, result


def _pick_matrix(scenario: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [matrix for matrix in scenario["matrix_gemms"] if matrix["name"] == name]
    if len(matches) != 1:
        raise ValueError(
            f"{scenario['model_id']} {scenario['mode']} "
            f"S={scenario['sequence_length']} 找不到唯一矩阵 {name!r}"
        )
    return matches[0]


def _select_test_cases(scenarios: list[dict[str, Any]],
                       models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 40 baseline shapes plus 12 TP1D shapes on all 3 meshes."""
    by_key = {
        (s["model_id"], s["mode"], s["batch"], s["sequence_length"], s["context_length"]): s
        for s in scenarios
    }
    test_cases: list[dict[str, Any]] = []

    def add(model: dict[str, Any], mode: str, batch: int, seq: int,
            context: int, matrix_name: str, dataflow: str | None,
            *, sigma: str = "TP2D", split_dim: str | None = None) -> None:
        scenario = by_key[(model["id"], mode, batch, seq, context)]
        matrix = _pick_matrix(scenario, matrix_name)
        profile = (f"TP1D-{split_dim.upper()}" if sigma == "TP1D"
                   else _matrix_test_profile(matrix, dataflow))
        suffix = f"tp1d_split-{split_dim}" if sigma == "TP1D" else str(dataflow)
        test_id = (f"{model['id']}.{mode}.b{batch}.s{seq}.kv{context}."
                   f"{matrix_name}.{suffix}")
        test_cases.append({
            "test_case_id": test_id, "scenario": scenario,
            "matrix": matrix, "profile": profile, "dataflow": dataflow,
            "sigma": ("EP" if profile == "EP-Dispatch" else sigma),
            "split_dim": split_dim,
        })

    def op_names(model: dict[str, Any]) -> tuple[str, str, str, str]:
        model_id = model["id"]
        if model_id == "gpt3_175b":
            return ("attention_qkv_fused", "mlp_up_fused", "mlp_down", "mlp_up_fused")
        if model_id == "deepseek_v3":
            return ("attention_q_a_proj", "routed_expert_up_gate_fused",
                    "routed_expert_down", "routed_expert_up_gate_fused")
        if model_id == "mixtral_8x7b":
            return ("attention_q_proj", "routed_expert_up_proj",
                    "routed_expert_down_proj", "routed_expert_up_proj")
        return ("attention_q_proj", "mlp_up_proj", "mlp_down_proj", "mlp_up_proj")

    # Decode covers batches 1/16/64 at a common 2K context.
    for model in models:
        attn_op, up_op, down_op, expert_up_op = op_names(model)
        is_moe = model["experts"] > 0
        for batch in DECODE_BATCHES:
            if is_moe:
                op, flow = (expert_up_op, "is") if batch < 64 else (down_op, "ws")
            elif batch == 1:
                op, flow = attn_op, "os"
            elif batch == 16:
                op, flow = up_op, "is"
            else:
                op, flow = down_op, "ws"
            add(model, "decode", batch, 1, 2048, op, flow)

    # All models get one 2K prefill shape. Dense attention and MoE dispatch differ.
    for model in models:
        if model["experts"] > 0:
            expert_up = op_names(model)[3]
            add(model, "prefill", 1, 2048, 2048, expert_up, "is")
        else:
            add(model, "prefill", 1, 2048, 2048, "attention_qk_scores", "os")

    # Training includes both requested sequence lengths via dW GEMMs.
    for model in models:
        _attn, up_op, down_op, expert_up_op = op_names(model)
        if model["experts"] > 0:
            grad_up, grad_down = expert_up_op + "_grad_weight", down_op + "_grad_weight"
        else:
            grad_up, grad_down = up_op + "_grad_weight", down_op + "_grad_weight"
        add(model, "training", 1, 2048, 2048, grad_up, "is")
        add(model, "training", 1, 32768, 32768, grad_down, "ws")

    # Longer prefill cases use each model's high supported context: Llama 3 8B
    # at 8K and Llama 3.1, Mixtral, DeepSeek at 32K.
    for model in models:
        if model["max_context"] >= 8192:
            seq = min(32768, model["max_context"])
            add(model, "prefill", 1, seq, seq, "attention_qk_scores", "os")

    # Add 12 explicit TP1D cases, covering all models and M/N/K split axes.
    by_id = {model["id"]: model for model in models}
    tp1d_cases = [
        ("llama2_7b", "decode", 1, 1, 2048, "attention_q_proj", "k"),
        ("llama2_7b", "training", 1, 2048, 2048, "mlp_up_proj_grad_weight", "n"),
        ("gpt3_175b", "decode", 16, 1, 2048, "attention_qkv_fused", "m"),
        ("gpt3_175b", "prefill", 1, 2048, 2048, "attention_qk_scores", "n"),
        ("llama3_8b", "decode", 64, 1, 2048, "attention_o_proj", "k"),
        ("llama3_8b", "prefill", 1, 8192, 8192, "attention_qk_scores", "m"),
        ("llama31_405b", "decode", 1, 1, 2048, "attention_k_proj", "n"),
        ("llama31_405b", "training", 1, 32768, 32768, "mlp_down_proj_grad_weight", "k"),
        ("mixtral_8x7b", "decode", 16, 1, 2048, "attention_o_proj", "m"),
        ("mixtral_8x7b", "training", 1, 2048, 2048, "routed_expert_down_proj_grad_weight", "n"),
        ("deepseek_v3", "decode", 64, 1, 2048, "attention_q_a_proj", "k"),
        ("deepseek_v3", "training", 1, 2048, 2048, "attention_q_a_proj_grad_weight", "m"),
    ]
    for model_id, mode, batch, seq, context, matrix_name, split_dim in tp1d_cases:
        add(by_id[model_id], mode, batch, seq, context, matrix_name, None,
            sigma="TP1D", split_dim=split_dim)

    expected_cases = 52
    expected_rows = expected_cases * len(MESHES)
    if len(test_cases) != expected_cases:
        raise AssertionError(f"Expected {expected_cases} matrix cases, got {len(test_cases)}")
    if expected_rows > MAX_CSV_CASES:
        raise AssertionError(f"Refusing to generate {expected_rows} rows (> {MAX_CSV_CASES})")
    return test_cases


def _csv_row(index: int, test_case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    scenario, matrix = test_case["scenario"], test_case["matrix"]
    plan, timing, mesh = result.get("selected_plan", {}), result.get("timing_ns", {}), result["mesh"]
    effective_m = result.get("effective_test_matrix", {}).get("M", 0)
    flops = float(result.get("estimated_flops", 0.0))
    total_ns = timing.get("end_to_end")
    tflops = flops / total_ns / 1000.0 if total_ns and flops else None
    peak = PEAK_FLOPS_PER_DIE / 1e12 * mesh["dies"]
    note = scenario["context_limit_note"]
    if matrix.get("note"):
        note = f"{note} {matrix['note']}".strip()
    return {
        "序号": index,
        "测试ID": f"{test_case['test_case_id']}.{mesh['rows']}x{mesh['cols']}",
        "状态": "完成" if result["status"] == "completed" else "失败",
        "模型": scenario["model_name"], "模型ID": scenario["model_id"],
        "工作负载": {"decode": "解码", "prefill": "预填充", "training": "训练"}[scenario["mode"]],
        "批大小": scenario["batch"], "序列长度S": scenario["sequence_length"],
        "KV上下文长度": scenario["context_length"],
        "上下文长度有效": "是" if scenario["within_model_context_limit"] else "否",
        "矩阵算子": matrix["name"], "算子阶段": matrix["operation"],
        "原始矩阵M": matrix["M"], "矩阵K": matrix["K"], "矩阵N": matrix["N"],
        "A形状_MxK": f"{matrix['M']}x{matrix['K']}",
        "B形状_KxN": f"{matrix['K']}x{matrix['N']}",
        "C形状_MxN": f"{matrix['M']}x{matrix['N']}",
        "批量独立GEMM数": matrix["batch_gemms"],
        "每层激活专家数": matrix["expert_instances_per_layer"],
        "路由TopK": matrix["routing_top_k"], "V3等效测试M": effective_m,
        "网格行数": mesh["rows"], "网格列数": mesh["cols"], "芯片数": mesh["dies"],
        "并行策略σ": plan.get("并行策略σ", "-"),
        "TP1D切分维度": test_case.get("split_dim") or "-",
        "数据流": plan.get("数据流") or "-",
        "映射Φ": plan.get("映射Φ", "-"), "机制μx": plan.get("机制μx", "-"),
        "机制μy": plan.get("机制μy") or "-", "集合通信算法": plan.get("通信算法", "-"),
        "分块tile": plan.get("分块tile", "-"), "切片数S": plan.get("切片数S", "-"),
        "候选数": result.get("candidate_count", 0),
        "可行候选数": result.get("feasible_candidate_count", 0),
        "是否可行": "是" if result.get("feasible") else "否",
        "计算估算_ns": timing.get("compute", ""),
        "通信累计估算_ns": timing.get("communication_accumulated", ""),
        "启动同步估算_ns": timing.get("startup_sync", ""),
        "链路带宽估算_ns": timing.get("bandwidth", ""),
        "每跳延迟估算_ns": timing.get("per_hop", ""),
        "仲裁估算_ns": timing.get("arbitration", ""), "反压估算_ns": timing.get("backpressure", ""),
        "端到端估算_ns": total_ns if total_ns is not None else "",
        "目标函数估算_ns": timing.get("objective", ""),
        "有效吞吐_TFLOPS": tflops if tflops is not None else "",
        "峰值利用率_百分比": tflops / peak * 100.0 if tflops is not None else "",
        "平均路由跳数": result.get("average_hops", ""), "同步次数": result.get("sync_count", ""),
        "每芯片工作集估算_MiB": result.get("working_set_bytes_per_die", 0) / (1024 ** 2),
        "搜索前3候选_JSON": json.dumps(result.get("top_candidates", []), ensure_ascii=False, separators=(",", ":")),
        "结果性质": "V3解析模型估算，不是硬件实测", "备注": note,
    }


CSV_HEADERS = [
    "序号", "测试ID", "状态", "模型", "模型ID", "工作负载", "批大小", "序列长度S",
    "KV上下文长度", "上下文长度有效", "矩阵算子", "算子阶段", "原始矩阵M", "矩阵K", "矩阵N",
    "A形状_MxK", "B形状_KxN", "C形状_MxN", "批量独立GEMM数", "每层激活专家数", "路由TopK",
    "V3等效测试M", "网格行数", "网格列数", "芯片数", "并行策略σ", "TP1D切分维度", "数据流", "映射Φ", "机制μx",
    "机制μy", "集合通信算法", "分块tile", "切片数S", "候选数", "可行候选数", "是否可行",
    "计算估算_ns", "通信累计估算_ns", "启动同步估算_ns", "链路带宽估算_ns", "每跳延迟估算_ns",
    "仲裁估算_ns", "反压估算_ns", "端到端估算_ns", "目标函数估算_ns", "有效吞吐_TFLOPS",
    "峰值利用率_百分比", "平均路由跳数", "同步次数", "每芯片工作集估算_MiB", "搜索前3候选_JSON",
    "结果性质", "备注",
]


def _yaml_result_row(index: int, test_case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    scenario, matrix = test_case["scenario"], test_case["matrix"]
    return {
        "序号": index,
        "测试ID": f"{test_case['test_case_id']}.{result['mesh']['rows']}x{result['mesh']['cols']}",
        "工作负载": {"类型": scenario["mode"], "批大小": scenario["batch"],
                     "序列长度": scenario["sequence_length"], "KV上下文长度": scenario["context_length"],
                     "上下文长度有效": scenario["within_model_context_limit"]},
        "模型": {"ID": scenario["model_id"], "名称": scenario["model_name"]},
        "矩阵": {"算子": matrix["name"], "阶段": matrix["operation"],
                 "A_MxK": matrix["A_shape"], "B_KxN": matrix["B_shape"], "C_MxN": matrix["C_shape"],
                 "V3等效测试MKN": [result["effective_test_matrix"]["M"],
                                   result["effective_test_matrix"]["K"],
                                   result["effective_test_matrix"]["N"]],
                 "独立批量GEMM数": matrix["batch_gemms"],
                 "每层激活专家数": matrix["expert_instances_per_layer"],
                 "路由TopK": matrix["routing_top_k"], "备注": matrix.get("note", "")},
        "网格": result["mesh"],
        "V3搜索": {"测试映射": result["profile"], "并行策略σ": test_case["sigma"],
                   "TP1D切分维度": test_case.get("split_dim"),
                   "固定数据流": test_case["dataflow"],
                   "候选数": result.get("candidate_count", 0),
                   "可行候选数": result.get("feasible_candidate_count", 0),
                   "选中方案": result.get("selected_plan", {}),
                   "前三候选": result.get("top_candidates", [])},
        "V3估算_ns": result.get("timing_ns", {}),
        "有效FLOPs": result.get("estimated_flops", 0.0),
        "有效吞吐_TFLOPS": result.get("aggregate_effective_tflops", 0.0),
        "平均路由跳数": result.get("average_hops"), "同步次数": result.get("sync_count"),
        "每芯片工作集估算_字节": result.get("working_set_bytes_per_die"),
        "可行": result.get("feasible", False), "状态": result.get("status", "failed"),
        "备注": result.get("notes", result.get("error", [])),
    }


def _run_model_matrix_tests(test_cases: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    """Run each selected shape on every mesh, keeping the CSV below 500 rows."""
    tasks: list[tuple[int, tuple[Any, ...]]] = []
    task_locations: dict[int, tuple[int, int, int]] = {}
    task_index = 0
    for case_index, test_case in enumerate(test_cases):
        for rows, cols in MESHES:
            task_index += 1
            tasks.append((task_index, _matrix_test_signature(test_case, rows, cols)))
            task_locations[task_index] = (case_index, rows, cols)

    if len(tasks) > MAX_CSV_CASES:
        raise AssertionError(f"Refusing to generate {len(tasks)} rows (> {MAX_CSV_CASES})")

    workers = min(4, max(1, os.cpu_count() or 1))
    print(f"开始 V3 矩阵搜索：{len(test_cases)} 个矩阵案例 × {len(MESHES)} 种网格 = "
          f"{len(tasks)} 次独立优化；worker={workers}", flush=True)
    computed: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_optimize_matrix_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            number, result = future.result()
            computed[number] = result
            if done % 20 == 0 or done == len(futures):
                print(f"V3 搜索进度：{done}/{len(futures)}", flush=True)

    csv_rows: list[dict[str, Any]] = []
    report_results: list[dict[str, Any]] = []
    number = 0
    for case_index, test_case in enumerate(test_cases):
        for rows, cols in MESHES:
            number += 1
            task_number = number
            if task_locations[task_number] != (case_index, rows, cols):
                raise AssertionError("test/result ordering mismatch")
            result = computed[task_number]
            csv_rows.append(_csv_row(number, test_case, result))
            report_results.append(_yaml_result_row(number, test_case, result))

    if len(csv_rows) != len(tasks) or len(report_results) != len(tasks):
        raise AssertionError(f"Expected {len(tasks)} outputs, got {len(csv_rows)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_by_mesh = []
    for rows, cols in MESHES:
        selected = [r for r in csv_rows if r["网格行数"] == rows and r["网格列数"] == cols]
        times = [float(r["端到端估算_ns"]) for r in selected if r["端到端估算_ns"] != ""]
        summary_by_mesh.append({
            "网格": f"{rows}x{cols}", "测试数": len(selected),
            "可行数": sum(r["是否可行"] == "是" for r in selected),
            "端到端估算平均_ns": sum(times) / len(times) if times else None,
            "端到端估算最小_ns": min(times) if times else None,
            "端到端估算最大_ns": max(times) if times else None,
        })
    return {
        "case_count": len(test_cases), "result_count": len(csv_rows),
        "optimizer_call_count": len(tasks),
        "all_plans_feasible": all(r["是否可行"] == "是" for r in csv_rows),
        "summary_by_mesh": summary_by_mesh, "test_results": report_results,
        "result_count_by_sigma": {
            sigma: sum(case["sigma"] == sigma for case in test_cases) * len(MESHES)
            for sigma in sorted({case["sigma"] for case in test_cases})
        },
    }


def _metadata(models: list[dict[str, Any]], expanded_scenarios: list[dict[str, Any]],
              matrix_test_run: dict[str, Any]) -> dict[str, Any]:
    return {
        "yaml_version": 1,
        "report_title": "Wafer Mesh V3 矩阵尺寸与通信计算搜索报告",
        "report_status": "completed",
        "result_type": "V3解析估算，不是GPU或wafer hardware实测",
        "experiment": {
            "optimizer": "python/mesh_overlap_v3.py :: optimize_v3",
            "model_count": len(models),
            "complete_shape_scenario_count": len(expanded_scenarios),
            "searched_matrix_case_count": matrix_test_run["case_count"],
            "mesh_count": len(MESHES),
            "expected_result_count": matrix_test_run["result_count"],
            "actual_result_count": matrix_test_run["result_count"],
            "optimizer_invocations": matrix_test_run["optimizer_call_count"],
            "all_selected_plans_feasible": matrix_test_run["all_plans_feasible"],
            "result_count_by_sigma": matrix_test_run["result_count_by_sigma"],
        },
        "hardware_assumptions": {
            "per_die_peak_compute_flops_per_second": int(PEAK_FLOPS_PER_DIE),
            "precision": "BF16/FP16 shape assumption; 2 bytes per element for communication sizes",
            "mesh_rows_by_cols": [list(shape) for shape in MESHES],
            "d2d_link": {
                "aggregate_bandwidth_bytes_per_second_per_edge_per_direction": int(LINK_BW_PER_DIRECTION),
                "full_duplex": True,
                "port_count_per_edge": None,
                "bandwidth_per_port_bytes_per_second": None,
                "port_note": "The supplied topology image gives aggregate per-edge/per-direction bandwidth, not the port breakdown.",
                "hop_latency_ns": D2D_HOP_NS,
                "hop_latency_basis": "Approximate short-reach PHY/controller target; not measured on the target mesh.",
                "hop_latency_source": "https://www.uciexpress.org/post/introduction-to-ucie-webinar-q-a-recap",
            },
            "collective_startup_ns": STARTUP_NS,
            "collective_startup_basis": "Explicit V3 experiment assumption; not a target-hardware measurement.",
            "router_clock_ghz_assumption": 1.0,
            "arbitration_ns_per_extra_flow": ROUTER_ARBITRATION_NS,
            "link_buffer_bytes_per_directed_edge": LINK_BUFFER_BYTES,
            "credit_return_ns_per_overflow_window": CREDIT_RETURN_NS,
            "local_tile_sram_bytes_per_die": LOCAL_TILE_SRAM_BYTES,
            "local_sram_note": "V3 working-set feasibility budget, not the total physical SRAM capacity of a die.",
            "inflight_limit_per_die": 8,
            "local_hbm_or_dram_bandwidth": "Not modeled; estimates do not include a local-memory roofline.",
            "mesh_route": "Deterministic XY neighbor routing; rho is an open chain without end-to-end wraparound.",
        },
        "workload_definition": {
            "decode_batches": list(DECODE_BATCHES),
            "decode_context_lengths": list(DECODE_CONTEXT_LENGTHS),
            "prefill_sequence_lengths": list(PREFILL_SEQUENCE_LENGTHS),
            "training_microbatch": 1,
            "training_sequence_lengths": list(SEQUENCE_LENGTHS),
            "matrix_convention": "A[M,K] × B[K,N] = C[M,N]; attention heads and experts are represented as independent batched GEMMs.",
            "training_matrix_scope": "Every linear operation lists forward, input-gradient, and weight-gradient GEMMs; attention lists forward and backward matrix products.",
            "attention_matrix_scope": "QK^T and attention-value products are included; softmax, flash-attention recomputation, normalization, and activation kernels are excluded.",
            "moe_token_assignment": "Uniform expected routing rows use ceil(tokens × top_k / experts); per-expert dynamic row ranges are recorded in the shape manifest.",
            "context_limit_policy": "All requested mathematical shapes remain listed; unsupported model context lengths are flagged per scenario.",
            "selected_test_policy": (f"{matrix_test_run['case_count']} selected matrices × {len(MESHES)} mesh sizes = "
                                     f"{matrix_test_run['result_count']} V3 searches; CSV is capped at {MAX_CSV_CASES} rows. "
                                     "The YAML also includes the complete generated matrix-shape manifest."),
            "layer_count_policy": "Timing covers one logical layer operation/group; layer multiplicity is listed but not multiplied into each result.",
        },
        "search_policy": {
            "sigma_tested": ["TP1D", "TP2D", "EP"],
            "tp1d_split_dimensions_tested": ["m", "n", "k"],
            "tp2d_dataflows_tested": ["OS", "IS", "WS"],
            "tp2d_mechanism_pairs": ["rho/rho", "rho/pi", "rho/epsilon", "pi/rho", "pi/pi", "pi/epsilon", "epsilon/rho", "epsilon/pi", "epsilon/epsilon"],
            "rho": "Open-chain adjacent relay; no wraparound.",
            "pi": "Route-aware endpoint ordering.",
            "epsilon": "V3 partial-collective slicing over S.",
            "candidate_selection": "Sort feasible V3 candidates by objective_s; report selected and top three.",
        },
        "summary_by_mesh": matrix_test_run["summary_by_mesh"],
        "summary_by_sigma": matrix_test_run["result_count_by_sigma"],
        "models_and_architecture_sources": models,
        "all_matrix_shapes_by_scenario": expanded_scenarios,
        "test_results": matrix_test_run["test_results"],
        "provenance": {
            "model_roster": "Models named in the user-provided model-selection image.",
            "compute_peak": "131.072 TFLOPS per die, supplied by the user.",
            "d2d_bandwidth": "1 TB/s per edge per direction, supplied by the user in the topology image.",
            "architecture_dimensions": "Model configs/papers linked in each model entry; matrix sizes are derived from those dimensions and the workload definitions above.",
            "performance_data": "No empirical matrix timing inputs are used. Every timing and search result is generated by the V3 analytical model using the assumptions in this report.",
        },
    }

def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return json.dumps(str(value), ensure_ascii=False)


def _yaml_lines(value: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    if isinstance(value, dict):
        if not value:
            return [pad + "{}"]
        lines: list[str] = []
        for key, child in value.items():
            if isinstance(child, (dict, list)) and child:
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml_lines(child, indent + 2))
            elif isinstance(child, (dict, list)):
                lines.append(f"{pad}{key}: " + ("{}" if isinstance(child, dict) else "[]"))
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(child)}")
        return lines
    if isinstance(value, list):
        if not value:
            return [pad + "[]"]
        lines = []
        for child in value:
            if isinstance(child, dict):
                if not child:
                    lines.append(pad + "- {}")
                else:
                    first_key, first_value = next(iter(child.items()))
                    rest = dict(list(child.items())[1:])
                    if isinstance(first_value, (dict, list)) and first_value:
                        lines.append(f"{pad}- {first_key}:")
                        lines.extend(_yaml_lines(first_value, indent + 4))
                    else:
                        rendered = ("{}" if isinstance(first_value, dict) else "[]") if isinstance(first_value, (dict, list)) else _yaml_scalar(first_value)
                        lines.append(f"{pad}- {first_key}: {rendered}")
                    for key, nested in rest.items():
                        if isinstance(nested, (dict, list)) and nested:
                            lines.append(f"{' ' * (indent + 2)}{key}:")
                            lines.extend(_yaml_lines(nested, indent + 4))
                        elif isinstance(nested, (dict, list)):
                            lines.append(f"{' ' * (indent + 2)}{key}: " + ("{}" if isinstance(nested, dict) else "[]"))
                        else:
                            lines.append(f"{' ' * (indent + 2)}{key}: {_yaml_scalar(nested)}")
            elif isinstance(child, list):
                lines.append(pad + "- " + json.dumps(child, ensure_ascii=False))
            else:
                lines.append(pad + "- " + _yaml_scalar(child))
        return lines
    return [pad + _yaml_scalar(value)]


def main() -> None:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="报告输出目录")
    args = parser.parse_args()

    csv_path = args.output_dir / "model_matrix_v3_results_v2.csv"
    yaml_path = args.output_dir / "model_matrix_v3_report_v2.yaml"
    models = _model_table()
    expanded_scenarios = [
        _expanded_scenario(model, spec)
        for model in models for spec in _scenario_specs()
    ]
    test_cases = _select_test_cases(expanded_scenarios, models)
    matrix_test_run = _run_model_matrix_tests(test_cases, csv_path)
    metadata = _metadata(models, expanded_scenarios, matrix_test_run)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(_yaml_lines(metadata)) + "\n", encoding="utf-8")
    print(f"已写入：{csv_path}（{matrix_test_run['result_count']} 条V3估算结果）")
    print(f"已写入：{yaml_path}（{len(models)} 个模型，{len(expanded_scenarios)} 个工作负载场景，"
          f"包含全部矩阵形状和{matrix_test_run['result_count']}条搜索结果）")


if __name__ == "__main__":
    main()
