#!/usr/bin/env python3
"""Keep Exp3.1 GEMM workloads; use Exp1 search and aligned wafer timing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from case_matrix import build_logical_cases, emit_artifacts
from gpu_lut import load_gpu_lut
from shared import exp1, ROOT, HERE
from searched_model import gpu_candidates, inter_only, profile, wafer_case


PAIRS = (("native_full", "W00", "W11"),
         ("native_inter_only", "C00", "C10"), ("gpu_inter", "G00", "G10"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+"\n")


def make_states(case, native, controlled, gpu, provenance):
    common = dict(case_id=case.case_id, operator_family=case.operator_family,
                  stage=case.stage, model_or_moe_config=case.model,
                  D=case.D, Px=case.Px, Py=case.Py, S=case.S,
                  logical_shape=list(case.logical_shape), runtime_shape=list(case.runtime_shape),
                  valid_flops=case.valid_flops, padded_flops=case.padded_flops,
                  gemm_execution_count=case.gemm_execution_count,
                  production_expert_placement_closed=(case.operator_family == "gemm_rs"),
                  **provenance)
    tracks = (
        (PAIRS[0], dict(off_s=controlled["off_s"], on_s=native["optimized_s"],
                       compute_s=native["no_overlap_isolated_compute_s"],
                       communication_s=native["no_overlap_isolated_collective_s"],
                       algorithm=native["optimized_schedule"],
                       collectives=native["optimized_collectives"],
                       communication_streams=native["optimized_communication_streams"],
                       communication_bytes_per_die=native["optimized_communication_bytes_per_die"],
                       wafer_runtime_shape=[native[k] for k in ("M", "N", "K")],
                       intra_schedule=native["optimized_core_group_mode"]+":"+native["optimized_local_dataflow"],
                       evidence="exp1_shared_search_and_resource_replay")),
        (PAIRS[1], controlled), (PAIRS[2], gpu),
    )
    rows = []
    for (comparison, off, on), track in tracks:
        # Both wafer curves use the canonical C00 serial implementation.
        # W00 is its compatibility alias; W11 retains Exp1's optimized time.
        baseline_time = controlled["off_s"] if comparison == "native_full" else track["off_s"]
        for state in (off, on):
            inter = state == on
            state_track = controlled if comparison == "native_full" and not inter else track
            total = state_track["on_s"] if inter else state_track["off_s"]
            ideal_time = max(state_track["compute_s"], state_track["communication_s"])
            row = dict(common, **{k:v for k,v in state_track.items() if k not in
                                  ("off_s", "on_s", "compute_s", "communication_s", "search_stats")})
            row.update(state=state, comparison=comparison,
                       baseline_state=off, inter_enabled=inter,
                       intra_enabled=(None if comparison == "gpu_inter" else state == "W11"),
                       compute_source="gpu_lut" if comparison == "gpu_inter" else "wafer_model",
                       compute_time_ns=state_track["compute_s"]*1e9,
                       communication_time_ns=state_track["communication_s"]*1e9,
                       total_time_ns=total*1e9, critical_path_ns=total*1e9,
                       speedup=baseline_time/total,
                       ideal_speedup=baseline_time/ideal_time,
                       attainment=ideal_time/total)
            rows.append(row)
    validate_states(rows)
    return rows


def validate_states(rows):
    by_case = {}
    for row in rows:
        if not math.isfinite(row["total_time_ns"]) or row["total_time_ns"] <= 0:
            raise ValueError("invalid execution time")
        states = by_case.setdefault(row["case_id"], {})
        if row["state"] in states:
            raise ValueError("duplicate state")
        states[row["state"]] = row
    for states in by_case.values():
        if set(states) != {s for _, off, on in PAIRS for s in (off, on)}:
            raise ValueError("incomplete case")
        for field in set(states["W00"]) | set(states["C00"]):
            if field not in ("state", "comparison", "baseline_state"):
                if states["W00"].get(field) != states["C00"].get(field):
                    raise ValueError(f"shared wafer baseline differs in {field}")
        for _, off, on in PAIRS:
            if off != "W00":
                for field in ("algorithm", "compute_time_ns", "communication_time_ns",
                              "communication_streams"):
                    if states[off][field] != states[on][field]:
                        raise ValueError(f"paired states differ in {field}")
            expected = states[off]["total_time_ns"]/states[on]["total_time_ns"]
            if not math.isclose(states[on]["speedup"], expected, rel_tol=1e-12):
                raise ValueError("incorrect speedup")


def check_exp1_alignment(native_records):
    path = ROOT / "exps/new_exp1/operator_overlap/results/results.json"
    if not path.exists():
        return dict(status="reference_missing", matches=[])
    reference = json.loads(path.read_text())["results"]
    matches = []
    for native in native_records:
        if native["family"] != "exp1_1":
            continue
        for other in reference:
            if (other["family"], other["model"], other["mesh"], other["seq_len"],
                other["layer"], other["gemm_position"]) != (
                    native["family"], native["model"], native["mesh"], native["seq_len"],
                    native["layer"], native["gemm_position"]):
                continue
            fields = ("M", "N", "K", "optimized_s", "no_overlap_s", "grid_epsilon_s",
                      "speedup_vs_no_overlap", "speedup_vs_grid_epsilon")
            for key in fields:
                if not math.isclose(native[key], other[key], rel_tol=1e-12, abs_tol=1e-15):
                    raise AssertionError(f"Exp1 alignment failed: {native['case_id']}/{key}")
            if native["optimized_schedule"] != other["optimized_schedule"]:
                raise AssertionError("Exp1 selected schedule differs")
            matches.append(dict(case_id=native["case_id"], exp1_case_id=other["case_id"],
                                optimized_time_ns=native["optimized_s"]*1e9,
                                exp1_speedup_vs_no_overlap=native["speedup_vs_no_overlap"],
                                passed=True))
    return dict(status="passed" if matches else "no_identical_workloads",
                reference_sha256=digest(path), matched_cases=len(matches), matches=matches,
                note="Identical workloads retain Exp1 schedules and times. Exp3 wafer speedups use the shared canonical C00 baseline; Exp1 speedups remain audit-only.")


def run(*, gpu_yaml, output_dir, generated_dir, allow_placeholder=False,
        max_slices=256, max_buffers=2, limit=0):
    required = emit_artifacts(generated_dir)["required_gpu_shapes"]
    lut = load_gpu_lut(required, gpu_yaml, allow_placeholder=allow_placeholder)
    config = dict(max_slices=max_slices, max_buffers=max_buffers,
                  fixed_epsilon_slices=exp1.FIXED_EPSILON_SLICES,
                  memory_mode="hbm_service_excluded", die_flops_s=exp1.DIE_FLOPS,
                  wafer_search="all_exp1_partitions_with_resource_aware_shortlist_rerank",
                  gpu_search="measured_kernel_compatible_partitions_only",
                  gpu_coarse_role="diagnostic_only_as_in_original_exp3_1",
                  gpu_slicing="analytical_overlap_projection_at_fixed_measured_aggregate_compute_time",
                  native_full_baseline="shared_canonical_C00_serial_baseline_W00_equals_C00",
                  wafer_speedup_definition="native_full=C00/W11;native_inter_only=C00/C10",
                  native_inter_only="canonical_mn_4x4_same_sigma_and_local_implementation",
                  moe_ownership="balanced_fractional_rank_buckets_not_production_expert_mapping")
    provenance = dict(
        gpu_yaml_sha256=lut.measurement_sha256,
        required_shapes_sha256=lut.required_sha256,
        exp1_runner_sha256=digest(ROOT / "exps/new_exp1/operator_overlap/run_experiment.py"),
        scheduler_sha256=digest(ROOT / "Mesh-Overlap-Scheduler/python/paper_scheduler.py"),
        intra_die_model_sha256=digest(ROOT / "Mesh-Overlap-Scheduler/python/intra_die_model.py"),
        config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    cases = build_logical_cases()
    if limit:
        cases = cases[:limit]
    rows, audit_cases, native_records = [], [], []
    for index, case in enumerate(cases, 1):
        wcase = wafer_case(case)
        native = exp1.run_case(wcase, max_slices, max_buffers, profile(), exp1.FIXED_EPSILON_SLICES)
        controlled = inter_only(wcase, native, max_slices, max_buffers)
        gpu, candidates = gpu_candidates(case, lut, max_slices, max_buffers)
        rows.extend(make_states(case, native, controlled, gpu, provenance))
        native_records.append(native)
        audit_cases.append(dict(case_id=case.case_id, wafer=native,
                               inter_only=controlled, gpu_candidates=candidates,
                               gpu_selected_kernel=gpu["kernel"],
                               coarse_diagnostic=dict(lookup_key=list(case.coarse_key),
                                   lookup_latency_ns=lut.lookup(case.coarse_key),
                                   execution_count=case.gemm_execution_count,
                                   not_a_paired_baseline=True),
                               gpu_compute_shape_unchanged=True,
                               moe_real_experts=case.experts,
                               moe_rank_buckets=case.D if case.experts else None))
        print(f"searched {index}/{len(cases)}: {case.case_id}", flush=True)
    validate_states(rows)
    comparisons = []
    for i in range(0, len(rows), 6):
        states = {r["state"]:r for r in rows[i:i+6]}
        for comparison, off, on in PAIRS:
            r = states[on]
            comparisons.append({k:r[k] for k in (
                "case_id", "operator_family", "stage", "model_or_moe_config", "D", "S",
                "speedup", "ideal_speedup", "attainment", "evidence")} | dict(
                    comparison=comparison, baseline_state=off, optimized_state=on,
                    baseline_time_ns=states[off]["total_time_ns"], optimized_time_ns=r["total_time_ns"]))
    alignment = check_exp1_alignment(native_records)
    summary = dict(logical_cases=len(cases), state_rows=len(rows),
                   paired_comparisons=len(comparisons),
                   gpu_lut_unique_shapes=len(lut.latencies_ns),
                   gpu_lut_semantic_entries=120, placeholder_shapes=len(lut.placeholder_shapes),
                   exp1_alignment=alignment)
    result = dict(schema_version="new_exp3.exp3_1.v2", experiment="searched_collective_ablation",
                  status="placeholder_smoke_test" if lut.uses_placeholders else "measured_gpu_with_analytical_communication",
                  config=config, provenance=provenance, summary=summary, records=rows,
                  comparisons=comparisons)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "exp3_1_results.json", result)
    write_json(output_dir / "audit.json", dict(config=config, provenance=provenance,
               exp1_alignment=alignment, cases=audit_cases))
    write_json(output_dir / "summary.json", summary)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output_dir / "exp3_1_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v, sort_keys=True) if isinstance(v, (dict,list,tuple)) else v
                          for k,v in row.items()} for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-yaml", type=Path,
                        default=ROOT / "exps/exp3/exp3_1/gpu_gemm_shapes_filled.yaml")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--generated-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--allow-placeholder", action="store_true")
    parser.add_argument("--max-slices", type=int, default=256)
    parser.add_argument("--max-buffers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
