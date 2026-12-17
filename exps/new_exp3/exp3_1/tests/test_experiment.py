"""Regression checks for preserved workloads, Exp1 alignment and paired search."""
import json
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from shared import exp1, load, ROOT
from case_matrix import build_logical_cases
from gpu_lut import load_gpu_lut
from searched_model import balanced_routes, gpu_candidates, inter_only, profile, wafer_case

# The loader temporarily resolves Exp1's historical bare runner import.
runner = load("new_exp3_runner_test", HERE / "run_experiment.py")


class SearchedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_logical_cases()
        cls.case = next(c for c in cls.cases if c.D == 36 and c.S == 36864
                        and c.model == "LLaMA-2-7B" and c.stage == "o_proj")
        cls.wcase = wafer_case(cls.case)
        cls.native = exp1.run_case(cls.wcase, 256, 2, profile(), 128)
        cls.controlled = inter_only(cls.wcase, cls.native, 256, 2)
        cls.lut = load_gpu_lut(
            ROOT / "exps/exp3/exp3_1/generated/required_gpu_shapes.yaml",
            ROOT / "exps/exp3/exp3_1/gpu_gemm_shapes_filled.yaml")
        cls.gpu, cls.candidates = gpu_candidates(cls.case, cls.lut, 256, 2)

    def test_preserves_all_cases_and_gpu_kernel_requests(self):
        old = load("old_exp3_case_matrix_test", ROOT / "exps/exp3/exp3_1/case_matrix.py")
        self.assertEqual([c.to_dict() for c in self.cases],
                         [c.to_dict() for c in old.build_logical_cases()])
        self.assertEqual(len(self.cases), 48)
        self.assertEqual(len(self.lut.latencies_ns), 120)
        self.assertFalse(self.lut.uses_placeholders)

    def test_wafer_exactly_matches_existing_exp1_for_identical_workload(self):
        result = runner.check_exp1_alignment([self.native])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["matched_cases"], 1)
        self.assertEqual(self.native["scheduler_partitions_total"], 12)
        self.assertEqual(self.native["memory_mode"], "hbm_service_excluded")
        rows = runner.make_states(self.case, self.native, self.controlled, self.gpu, {})
        self.assertEqual(rows[1]["speedup"], self.controlled["off_s"]/self.native["optimized_s"])
        self.assertEqual(rows[0]["total_time_ns"], self.controlled["off_s"]*1e9)
        self.assertEqual(rows[1]["total_time_ns"], self.native["optimized_s"]*1e9)

    def test_wafer_curves_share_the_complete_canonical_serial_baseline(self):
        rows = runner.make_states(self.case, self.native, self.controlled, self.gpu, {})
        by_state = {r["state"]:r for r in rows}
        blue_base, green_base = by_state["W00"], by_state["C00"]
        omit = {"state", "comparison", "baseline_state"}
        self.assertEqual({k:v for k,v in blue_base.items() if k not in omit},
                         {k:v for k,v in green_base.items() if k not in omit})
        self.assertEqual(blue_base["intra_schedule"], "canonical_mn_4x4")
        self.assertFalse(blue_base["intra_enabled"])
        self.assertFalse(blue_base["inter_enabled"])
        self.assertEqual(by_state["C10"]["speedup"], self.controlled["off_s"]/self.controlled["on_s"])
        self.assertTrue(math.isclose(
            by_state["W11"]["speedup"]/by_state["C10"]["speedup"],
            by_state["C10"]["total_time_ns"]/by_state["W11"]["total_time_ns"],
            rel_tol=1e-12))
        blue_base["total_time_ns"] *= 1.1
        with self.assertRaisesRegex(ValueError, "shared wafer baseline"):
            runner.validate_states(rows)

    def test_gpu_search_keeps_exact_measured_cost_and_paired_streams(self):
        for item in self.candidates:
            self.assertEqual(item["lookup_latency_ns"], self.lut.lookup(tuple(item["lookup_key"])))
            self.assertTrue(math.isclose(item["compute_s"]*1e9,
                                       item["lookup_latency_ns"]*item["execution_count"],
                                       rel_tol=1e-12))
            self.assertGreater(item["search_stats"]["partitions_total"], 1)
            self.assertIn(item["collectives"], ("reduce_scatter", "all_reduce",
                                              "reduce_scatter+all_gather", "all_reduce+all_gather"))
        self.assertEqual(self.gpu["on_s"], min(r["on_s"] for r in self.candidates))
        rows = runner.make_states(self.case, self.native, self.controlled, self.gpu, {})
        runner.validate_states(rows)
        rows[5]["communication_streams"] = "changed"
        with self.assertRaisesRegex(ValueError, "paired states"):
            runner.validate_states(rows)

    def test_inter_only_preserves_canonical_mapping_and_selected_sigma(self):
        m, n, k = json.loads(self.native["optimized_local_shape"])
        self.assertEqual(self.controlled["local_bytes_per_die"], 6*(m*k+k*n))
        self.assertEqual(self.controlled["local_shape"], [m,n,k])
        self.assertEqual("+".join(self.controlled["sigma_comp"]), self.native["sigma_comp"])
        self.assertEqual(self.controlled["intra_schedule"], "canonical_mn_4x4")

    def test_moe_reverses_dispatch_routes_for_combine_and_counts_gate_twice(self):
        up = next(c for c in self.cases if c.D == 6 and c.S == 2304
                  and c.model == "Mixtral-8x7B" and c.stage == "up_gate")
        down = next(c for c in self.cases if c.D == up.D and c.S == up.S
                    and c.model == up.model and c.stage == "down")
        a, b = balanced_routes(up), balanced_routes(down)
        links_a = json.loads(a["physical_directed_link_loads"])
        links_b = json.loads(b["physical_directed_link_loads"])
        for edge, value in links_a.items():
            x, y = edge.split("->")
            self.assertEqual(value, links_b[f"{y}->{x}"])
        self.assertEqual(a["physical_route_floor_s"], b["physical_route_floor_s"])
        _, candidates = gpu_candidates(up, self.lut, 256, 2)
        counts = {r["kernel"]:r["execution_count"] for r in candidates}
        self.assertEqual(counts, {"balanced_source_expert_chunk":2*up.experts})


if __name__ == "__main__":
    unittest.main()
