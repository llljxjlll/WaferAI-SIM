"""Regression checks for the updated Mesh Overlap Schedule prototype."""

import unittest

from mesh_overlap import (
    Dataflow,
    Mesh,
    Mu,
    Sigma,
    Workload,
    generate_candidates,
    hamiltonian_ring,
    optimize,
)


class MeshOverlapTests(unittest.TestCase):
    def test_hamiltonian_cycle_visits_each_die_by_neighbor_hops(self):
        for rows, cols in ((2, 2), (2, 5), (4, 3), (3, 4), (6, 2)):
            cycle = hamiltonian_ring(rows, cols)
            self.assertIsNotNone(cycle)
            assert cycle is not None
            self.assertEqual(len(cycle), rows * cols)
            self.assertEqual(len(set(cycle)), rows * cols)
            for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
        self.assertIsNone(hamiltonian_ring(3, 3))
        self.assertIsNone(hamiltonian_ring(1, 8))

    def test_sigma_constraints_filter_phi_and_mechanisms(self):
        mesh = Mesh(3, 3)
        tp1 = Workload("tp1", Sigma.TP1D, 256, 512, 128)
        candidates = generate_candidates(mesh, tp1)
        # Odd-by-odd mesh has no Hamiltonian cycle; only Phi=2 route-aware plans.
        self.assertTrue(all(c.phi == 2 for c in candidates))
        self.assertTrue(any(c.mu_x == Mu.RHO for c in candidates))

        tp2 = Workload("tp2", Sigma.TP2D, 256, 512, 128, dataflow=Dataflow.IS)
        candidates = generate_candidates(mesh, tp2)
        self.assertTrue(all(c.phi == 2 for c in candidates))
        self.assertTrue(all(c.split_dim == "k+n" for c in candidates))

    def test_all_three_workload_families_produce_a_plan(self):
        mesh = Mesh(2, 2, link_bw=64e9)
        workloads = (
            Workload("tp1", Sigma.TP1D, 512, 1024, 2048),
            Workload("tp2", Sigma.TP2D, 512, 1024, 2048,
                     dataflow=Dataflow.OS),
            Workload("ep", Sigma.EP, 512, 1024, 2048,
                     payload_bytes=2e6, payload_p95_bytes=3e6),
        )
        for workload in workloads:
            best, candidates = optimize(mesh, workload)
            self.assertTrue(best.feasible)
            self.assertGreater(len(candidates), 0)
            self.assertGreater(best.compute_flops_per_die, 0)
            self.assertGreaterEqual(best.initial_memory_bytes_per_die, 0)
            self.assertGreaterEqual(best.working_set_bytes_per_die, 0)

    def test_meshslice_models_dataflow_and_slicing_syncs(self):
        mesh = Mesh(2, 3)
        for dataflow in (Dataflow.OS, Dataflow.IS, Dataflow.WS):
            workload = Workload("tp2", Sigma.TP2D, 512, 768, 1024,
                                dataflow=dataflow)
            best, _ = optimize(mesh, workload)
            self.assertEqual(best.phi, 2)
            self.assertIn("epsilon", best.mechanisms)
            self.assertTrue(any("MeshSlice" in note for note in best.notes))
        workload = Workload("tp2", Sigma.TP2D, 512, 768, 1024,
                            dataflow=Dataflow.OS)
        best, candidates = optimize(mesh, workload)
        sliced = [p for p in candidates if p.mechanisms == ("epsilon", "epsilon")]
        self.assertTrue(any(p.slices > 1 and p.sync_count > 2 for p in sliced))

    def test_k_split_places_gemm_before_reduce_scatter(self):
        mesh = Mesh(2, 2)
        workload = Workload("k_split", Sigma.TP1D, 512, 768, 1024,
                            split_dim="k")
        best, _ = optimize(mesh, workload)
        self.assertGreater(best.prologue_s, best.epilogue_s)
        actions = [event["action"] for event in best.schedule]
        if best.mechanisms[0] == "epsilon":
            self.assertIn("GEMM_partial_sum", actions)
            self.assertIn("ReduceScatter_partial_result", actions)

    def test_pi_schedule_contains_route_aware_endpoint_distances(self):
        mesh = Mesh(2, 3)
        workload = Workload("dispatch", Sigma.EP, 256, 512, 128,
                            payload_bytes=1e6)
        best, _ = optimize(mesh, workload)
        self.assertEqual(best.mechanisms, ("pi", "pi"))
        events = [e for e in best.schedule if e["stage"].endswith("a2a")]
        self.assertTrue(events)
        for event in events:
            route = event["route"]
            self.assertEqual(event["hops"], len(route) - 1)


if __name__ == "__main__":
    unittest.main()
