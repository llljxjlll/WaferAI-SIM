"""Regression checks for physical MoE placement in the new exp1-2 adapter."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path


RUNNER = Path(__file__).resolve().parents[1] / "run_experiment.py"
sys.path.insert(0, str(RUNNER.parent))
SPEC = importlib.util.spec_from_file_location("new_exp1_runner_placement_test", RUNNER)
assert SPEC and SPEC.loader
RUNNER_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER_MODULE
SPEC.loader.exec_module(RUNNER_MODULE)


class MoePlacementTest(unittest.TestCase):
    def test_loaded_routes_and_link_loads_change_with_placement(self):
        cases = RUNNER_MODULE.moe_cases()
        self.assertEqual(len(cases), 16)
        pairs = {}
        for case in cases:
            key = (case.operator, case.model, case.seq_len)
            pairs.setdefault(key, {})[case.placement] = case
        self.assertEqual(len(pairs), 8)
        for pair in pairs.values():
            compact, noncompact = pair["compact"], pair["noncompact"]
            self.assertEqual((compact.physical_group_count,
                              noncompact.physical_group_count), (9, 9))
            self.assertEqual((compact.physical_max_hops,
                              noncompact.physical_max_hops), (2, 6))
            self.assertAlmostEqual(noncompact.physical_max_link_bytes,
                                   3 * compact.physical_max_link_bytes)
            self.assertGreater(noncompact.physical_route_floor_s,
                               compact.physical_route_floor_s)
            self.assertGreater(noncompact.physical_max_transit_bytes,
                               compact.physical_max_transit_bytes)
            for case in (compact, noncompact):
                loads = json.loads(case.physical_directed_link_loads)
                self.assertEqual(loads[case.physical_critical_link],
                                 case.physical_max_link_bytes)

    def test_combine_reverses_dispatch_routes(self):
        cases = RUNNER_MODULE.moe_cases()
        by_key = {(case.operator, case.model, case.seq_len, case.placement): case
                  for case in cases}
        for case in cases:
            if case.operator != "DISPATCH_GEMM":
                continue
            combine = by_key[("GEMM_COMBINE", case.model,
                              case.seq_len, case.placement)]
            forward = json.loads(case.physical_directed_link_loads)
            reverse = json.loads(combine.physical_directed_link_loads)
            for edge, amount in forward.items():
                source, destination = edge.removeprefix("d2d.die").split(".to.die")
                self.assertEqual(reverse[f"d2d.die{destination}.to.die{source}"],
                                 amount)
            self.assertEqual(case.physical_total_transit_bytes,
                             combine.physical_total_transit_bytes)

    def test_transit_uses_noc_without_endpoint_dma_or_sram(self):
        from intra_die import replay
        result = replay(
            mode="no_partition_placed", flops_per_die=0,
            local_bytes=0, comm_bytes_per_die=0,
            transit_flows=(("W", "E", 4e6),),
        )
        self.assertGreater(result.time_s, 0)
        self.assertGreater(result.max_noc_link_bytes, 0)
        self.assertEqual(result.max_dte_bytes, 0)
        self.assertEqual(result.max_sram_bytes, 0)

    def test_dispatch_combine_fallback_a2a_payloads_match(self):
        from paper_scheduler import Mesh, Workload, partitions, streams, structures
        cases = RUNNER_MODULE.moe_cases()
        for model in ("Mixtral-8x7B", "DeepSeek-V3"):
            dispatch = next(case for case in cases if case.model == model
                            and case.operator == "DISPATCH_GEMM"
                            and case.placement == "compact" and case.seq_len == 2304)
            combine = next(case for case in cases if case.model == model
                           and case.operator == "GEMM_COMBINE"
                           and case.placement == "compact" and case.seq_len == 2304)
            mesh = Mesh(2, 2)
            volumes = []
            for case in (dispatch, combine):
                workload = Workload(case.m, case.n, case.k, experts=case.experts,
                                    ep_role=case.ep_role)
                structure = structures(mesh, partitions(workload)[0])[0]
                volumes.append(streams(workload, mesh, structure)[0].volume)
            self.assertEqual(volumes[0], volumes[1])

    def test_physical_route_reaches_serial_reference_and_scheduler(self):
        cases = [case for case in RUNNER_MODULE.moe_cases()
                 if case.operator == "DISPATCH_GEMM"
                 and case.model == "DeepSeek-V3" and case.seq_len == 36864]
        compact = next(case for case in cases if case.placement == "compact")
        noncompact = next(case for case in cases if case.placement == "noncompact")
        compact_result = RUNNER_MODULE.run_case(
            compact, 256, 2, RUNNER_MODULE.Profile(), 128)
        noncompact_result = RUNNER_MODULE.run_case(
            noncompact, 256, 2, RUNNER_MODULE.Profile(), 128)
        self.assertGreater(noncompact_result["no_overlap_s"],
                           compact_result["no_overlap_s"])
        self.assertGreater(noncompact_result["scheduler_optimized_s"],
                           compact_result["scheduler_optimized_s"])


if __name__ == "__main__":
    unittest.main()
