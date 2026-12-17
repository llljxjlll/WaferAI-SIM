"""Dense workloads carry shapes; searched Sigma alone determines communication."""

import importlib.util
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1] / "run_experiment.py"
sys.path.insert(0, str(RUNNER.parent))
SPEC = importlib.util.spec_from_file_location("new_exp1_dense_shape_test", RUNNER)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
from paper_scheduler import Partition, Workload, Mesh, SearchOptions


class DenseShapesTest(unittest.TestCase):
    def test_shapes_do_not_read_legacy_trace_or_use_tp_padding(self):
        with patch.object(Path, "open", side_effect=AssertionError("legacy trace read")):
            cases = runner.dense_cases()
        self.assertEqual(len(cases), 176)
        self.assertEqual(len({case.case_id for case in cases}), 176)
        for case, source in zip(cases, runner.iter_cases()):
            self.assertEqual(case.logical_shape, source.logical_mnk)
            self.assertEqual(case.logical_flops, source.flops)
            self.assertIn(case.operator, ("GEMM_FIRST", "GEMM_SECOND"))
            self.assertEqual(case.operator, "GEMM_" + case.gemm_position.upper())
            self.assertEqual(case.baseline_local_bytes_per_die, 0)
            self.assertEqual(case.optimized_local_bytes_per_die, 0)
        pairs = {}
        for case in cases:
            pairs.setdefault((case.mesh_name, case.model, case.layer, case.seq_len), {})[
                case.gemm_position] = case
        for pair in pairs.values():
            first, second = pair["first"], pair["second"]
            self.assertEqual((first.m, first.n, first.k), (second.m, second.k, second.n))

    def test_same_shape_supports_ag_rs_ar_and_two_dimensional_collectives(self):
        work = Workload(4608, 4608, 4608, resident_bytes=0)
        mesh = Mesh(6, 6, peak_flops=runner.DIE_FLOPS,
                    sram_bytes=runner.MAX_SRAM_BYTES_PER_DIE, link_bw=runner.D2D_BPS)
        options = SearchOptions(max_slices=128, max_buffers=2, slice_counts=(128,))
        expected = [
            (Partition(("m",), ("k",)), "all_gather"),
            (Partition(("k",), ("m",)), "reduce_scatter"),
            (Partition(("k",), None), "all_reduce"),
            (Partition(("m", "n"), ("k",)), "all_gather+all_gather"),
            (Partition(("m", "k"), ("n",)), "all_gather+reduce_scatter"),
            (Partition(("m", "k"), None), "all_gather+all_reduce"),
        ]
        for partition, collectives in expected:
            with self.subTest(partition=partition.key):
                ev = runner.fixed_grid_epsilon(work, mesh, partition,
                                               runner.Profile(), options, 128)
                audit = runner.communication_audit(work, mesh, ev)
                self.assertEqual(audit["collectives"], collectives)
                self.assertAlmostEqual(audit["communication_bytes_per_die"],
                                       ev.communication_bytes_per_die)

    def test_position_does_not_change_search_or_cost_for_identical_shapes(self):
        case = next(c for c in runner.dense_cases()
                    if c.mesh_name == "6x6" and c.model == "LLaMA-3-8B"
                    and c.layer == "attention" and c.gemm_position == "first")
        first = runner.run_case(case, 128, 2, runner.Profile(), 128)
        second = runner.run_case(replace(case, operator="GEMM_SECOND",
                                        gemm_position="second", case_id="same_shape_second"),
                                 128, 2, runner.Profile(), 128)
        for field in ("optimized_schedule", "grid_epsilon_schedule", "optimized_s",
                      "grid_epsilon_s", "no_overlap_s", "optimized_communication_streams",
                      "grid_epsilon_communication_streams", "optimized_local_bytes_per_die"):
            self.assertEqual(first[field], second[field], field)
        shape = json.loads(first["grid_epsilon_local_shape"])
        m, n, k = shape
        expected_bytes = min(2*m*k*(16//pm-1) + 2*k*n*(pm-1)
                             for pm in (1, 2, 4, 8, 16))
        self.assertEqual(first["grid_epsilon_local_bytes_per_die"], expected_bytes)
        self.assertEqual(first["scheduler_partitions_total"], 12)


if __name__ == "__main__":
    unittest.main()
