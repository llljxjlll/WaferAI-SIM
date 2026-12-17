"""Physics/semantics and differential tests for the current paper engine."""
import itertools
import math
import random
import unittest
from dataclasses import replace

import paper_scheduler as p


class SearchSpaceTests(unittest.TestCase):
    def setUp(self):
        self.w = p.Workload(192, 384, 768)
        self.mesh = p.Mesh(2, 3)

    def test_hamiltonian_cycle_all_edges_including_wraparound(self):
        for rows, cols in ((2, 2), (2, 5), (4, 3), (3, 4)):
            cycle = p.hamiltonian_ring(rows, cols)
            self.assertEqual(len(set(cycle)), rows * cols)
            for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
        for shape in ((3, 3), (1, 8), (1, 1)):
            self.assertIsNone(p.hamiltonian_ring(*shape))

    def test_table2_counts_and_no_1d_mixed_mechanisms(self):
        ps = p.partitions(self.w)
        self.assertEqual(len(ps), 12)
        self.assertEqual(len(set(ps)), 12)
        for partition in ps:
            ss = p.structures(self.mesh, partition)
            if partition.dimensionality == 1:
                self.assertEqual(len(ss), 6)
                self.assertTrue(all(len(s.mechanisms) == 1 for s in ss))
                self.assertEqual(len(p.structures(p.Mesh(3, 3), partition)), 3)
            else:
                self.assertEqual(len(ss), 18)  # nine per orientation
                self.assertTrue(all(s.phi == "grid" for s in ss))
                self.assertEqual({s.mechanisms for s in ss},
                                 set(itertools.product(p.Mechanism, repeat=2)))

    def test_m_n_tensor_mapping(self):
        for dim, comm, tensor, elements in (("m", "n", "W", self.w.k * self.w.n),
                                            ("n", "m", "I", self.w.m * self.w.k)):
            s = p.Structure(p.Partition((dim,), (comm,)), "grid", (p.Mechanism.RHO,))
            stream, = p.streams(self.w, self.mesh, s)
            self.assertEqual(stream.tensor, tensor)
            self.assertEqual(stream.tensor_bytes, elements * 2)

    def test_os_is_ws_tensor_shards_and_direction(self):
        mesh = p.Mesh(2, 3)
        for comp, comm, expected in (
            (("m", "n"), ("k",), (("W", "input", self.w.k * self.w.n / 3),
                                     ("I", "input", self.w.m * self.w.k / 2))),
            (("m", "k"), ("n",), (("W", "input", self.w.k * self.w.n / 3),
                                     ("O", "output", self.w.m * self.w.n / 2))),
            (("k", "n"), ("m",), (("O", "output", self.w.m * self.w.n / 3),
                                     ("I", "input", self.w.m * self.w.k / 2))),
        ):
            s = p.Structure(p.Partition(comp, comm), "grid", (p.Mechanism.RHO,) * 2)
            for stream, (tensor, direction, elements) in zip(p.streams(self.w, mesh, s), expected):
                self.assertEqual((stream.tensor, stream.direction), (tensor, direction))
                self.assertEqual(stream.tensor_bytes, elements * 2)

    def test_rs_and_ar_are_distinct_in_1d_and_2d(self):
        for comp, comm in ((("k",), ("m",)), (("m", "k"), ("n",)),
                           (("k", "n"), ("m",))):
            mus = (p.Mechanism.EPSILON,) * len(comp)
            rs = p.Structure(p.Partition(comp, comm), "grid", mus)
            ar = replace(rs, partition=p.Partition(comp, None))
            r = next(st for st in p.streams(self.w, self.mesh, rs) if st.direction == "output")
            a = next(st for st in p.streams(self.w, self.mesh, ar) if st.direction == "output")
            self.assertEqual(a.collective, "all_reduce")
            self.assertEqual(a.volume, 2 * r.volume)
            self.assertGreater(p.resident_memory(self.w, self.mesh, ar),
                               p.resident_memory(self.w, self.mesh, rs))

    def test_divisibility_and_minimum_tile_filtering(self):
        s = p.Structure(p.Partition(("m",), ("n",)), "grid", (p.Mechanism.RHO,))
        with self.assertRaises(ValueError):
            p.local_shape(p.Workload(7, 128, 256), p.Mesh(2, 2), s)
        result = p.optimize(p.Workload(12, 24, 48), p.Mesh(2, 2, min_tile=(4, 4, 4)),
                            options=p.SearchOptions(max_slices=4, max_buffers=2))
        self.assertGreater(result.stats.structures_infeasible, 0)

    def test_slice_domain_is_aligned_and_not_power_of_two_only(self):
        self.assertEqual(p.legal_slices(30, 2, p.SearchOptions(max_slices=None)),
                         (1, 2, 3, 5, 6, 10, 15))

    def test_initial_shard_alignment_and_pi_endpoint_order(self):
        w, mesh = p.Workload(64, 128, 256), p.Mesh(2, 2)
        s = p.Structure(p.Partition(("m",), ("n",)), "grid", (p.Mechanism.PI,))
        ctx = p._Context(w, mesh, s, p.Profile(), p.SearchOptions(max_slices=None))
        ns = next(values for d, values in ctx.domains[0] if d == 'n')
        self.assertEqual(max(ns), 32)  # N/P, not replicated N
        self.assertEqual(p.endpoint_order(mesh, s, (0, 0), 'input')[0], (0, 0))
        self.assertEqual(p.endpoint_order(mesh, s, (0, 0), 'output')[0], (1, 1))

    def test_expert_axis_and_personalized_bisection(self):
        w = p.Workload(192, 384, 768, experts=12)
        ps = p.partitions(w)
        self.assertEqual([x.sigma_comp for x in ps], [("e",), ("e", "n"), ("e", "k")])
        for partition in ps:
            s = p.structures(self.mesh, partition)[-1]
            streams = p.streams(w, self.mesh, s)
            self.assertTrue(streams[0].personalized)
            costs = p.stream_costs(w, self.mesh, s, p.Profile())
            limit = 4 / (max(self.mesh.rows, self.mesh.cols) if len(streams) == 1 else streams[0].ranks)
            self.assertLessEqual(costs[0].eta, limit + 1e-12)


class ModelTests(unittest.TestCase):
    def test_epsilon_s1_waits_for_whole_collective(self):
        w, mesh = p.Workload(256, 4096, 1024), p.Mesh(2, 2)
        for partition in (p.Partition(("m",), ("n",)),
                          p.Partition(("m", "n"), ("k",)),
                          p.Partition(("m", "k"), ("n",))):
            s = p.Structure(partition, "grid", (p.Mechanism.EPSILON,) * partition.dimensionality)
            ctx = p._Context(w, mesh, s, p.Profile(), p.SearchOptions())
            ds = tuple(st.stream.slice_dims[0] for st in ctx.costs)
            ev = ctx.evaluate(ds, (1,) * len(ds), (2,) * len(ds))
            chain = len(ctx.costs) == 2 and {st.stream.direction for st in ctx.costs} == {"input", "output"}
            comm = sum(ev.link_busy_s) if chain else max(ev.link_busy_s)
            self.assertAlmostEqual(ev.lower_latency_s, ev.compute_busy_s + comm)

    def test_all_evaluations_respect_physical_resources(self):
        w, mesh = p.Workload(64, 128, 256), p.Mesh(4, 4, link_bw=1e11)
        for partition in p.partitions(w):
            for s in p.structures(mesh, partition):
                try:
                    ctx = p._Context(w, mesh, s, p.Profile(), p.SearchOptions(max_slices=4))
                except ValueError:
                    continue
                ds = tuple(c.stream.slice_dims[0] for c in ctx.costs)
                for ns in itertools.product((1, 2, 4), repeat=len(ds)):
                    ev = ctx.evaluate(ds, ns, (2,) * len(ds))
                    self.assertGreaterEqual(ev.latency_s + 1e-18, ev.compute_busy_s)
                    self.assertGreaterEqual(ev.latency_s + 1e-18, max(ev.link_busy_s))
                    self.assertGreaterEqual(ev.latency_s + 1e-18, ev.physical_link_floor_s)
                    self.assertLessEqual(ev.lower_latency_s, ev.latency_s)
                    self.assertLessEqual(ev.latency_s, ev.upper_latency_s + 1e-18)

    def test_review_rho_counterexample_uses_closed_ring_and_obeys_load(self):
        w, mesh = p.Workload(2048, 2048, 2048), p.Mesh(4, 4, link_bw=1e11)
        s = p.Structure(p.Partition(("m",), ("n",)), "ring", (p.Mechanism.RHO,))
        ctx = p._Context(w, mesh, s, p.Profile(), p.SearchOptions())
        ev = ctx.evaluate(("n",), (1,), (2,))
        vx, vy = p._all_rank_load(4, 4, "ring", p.Mechanism.RHO, False)
        self.assertGreaterEqual(ev.latency_s, 2 * w.k * w.n * max(vx, vy) / mesh.link_bw)

    def test_buffer_capacity_depends_on_s_b_and_mechanism(self):
        w, mesh = p.Workload(64, 128, 256), p.Mesh(2, 2)
        part = p.Partition(("m",), ("n",))
        rho = p._Context(w, mesh, p.Structure(part, "grid", (p.Mechanism.RHO,)),
                         p.Profile(), p.SearchOptions())
        eps = p._Context(w, mesh, p.Structure(part, "grid", (p.Mechanism.EPSILON,)),
                         p.Profile(), p.SearchOptions())
        self.assertEqual(eps.buffer_bytes((2,), (2,)), 4 * rho.buffer_bytes((2,), (2,)))
        self.assertEqual(eps.buffer_bytes((2,), (4,)), 2 * eps.buffer_bytes((2,), (2,)))
        self.assertEqual(eps.buffer_bytes((4,), (2,)), eps.buffer_bytes((2,), (2,)) / 2)

    def test_user_cannot_invent_block_bytes_or_unaligned_s(self):
        w, mesh = p.Workload(64, 128, 256), p.Mesh(2, 2)
        s = p.Structure(p.Partition(("m",), ("n",)), "grid", (p.Mechanism.RHO,))
        with self.assertRaises(ValueError):
            p.evaluate(w, mesh, p.Schedule(s, (p.Granularity("n", 3, 1, 2),)))
        with self.assertRaises(ValueError):
            p.evaluate(w, mesh, p.Schedule(s, (p.Granularity("n", 2, 1, 2),)))


class PruningTests(unittest.TestCase):
    def check_search(self, w, mesh, options, profile=None, fixed=None):
        result = p.optimize(w, mesh, profile=profile, options=options, fixed_partitions=fixed)
        oracle = p.exhaustive_search(w, mesh, profile=profile, options=options, fixed_partitions=fixed)
        self.assertTrue(math.isclose(result.best.objective, oracle.best.objective,
                                     rel_tol=1e-11, abs_tol=1e-18),
                        (result.best.schedule, oracle.best.schedule))
        return result

    def test_randomized_search_matches_full_enumeration(self):
        rng = random.Random(4427)
        for _ in range(12):
            w = p.Workload(*(rng.choice((24, 48, 96, 192)) for _ in range(3)))
            mesh = p.Mesh(*rng.choice(((2, 2), (2, 3), (3, 3))),
                          link_bw=rng.choice((1e9, 1e11, 1e12)),
                          startup_s=rng.choice((0.0, 8e-9, 80e-9)))
            options = p.SearchOptions(max_slices=4, max_buffers=3)
            with self.subTest(w=w, mesh=mesh):
                self.check_search(w, mesh, options)

    def test_external_nonuniform_efficiencies_keep_bounds_safe(self):
        profile = p.Profile(pe_efficiency=0.6,
                            tile_efficiency={"12,48,96": 0.9, "24,12,96": 0.3})
        self.check_search(p.Workload(48, 96, 192), p.Mesh(2, 2),
                          p.SearchOptions(max_slices=4, max_buffers=3), profile)

    def test_sram_and_time_constrained_memory_objective(self):
        options = p.SearchOptions(p.Objective.MEMORY, max_slices=4, max_buffers=3,
                                  time_budget_s=100e-6)
        self.check_search(p.Workload(48, 96, 192), p.Mesh(2, 2, sram_bytes=100000), options)

    def test_throughput_objective(self):
        self.check_search(p.Workload(48, 96, 192), p.Mesh(2, 3, descriptor_s=3e-9),
                          p.SearchOptions(p.Objective.THROUGHPUT, max_slices=4, max_buffers=2))

    def test_expert_dispatch_and_combine(self):
        for role in ("dispatch", "combine"):
            self.check_search(p.Workload(48, 96, 192, experts=12, ep_role=role),
                              p.Mesh(2, 3), p.SearchOptions(max_slices=4, max_buffers=2))

    def test_both_pruning_levels_eliminate_candidates(self):
        result = self.check_search(p.Workload(48, 3072, 192),
                                   p.Mesh(2, 3, link_bw=1e10),
                                   p.SearchOptions(max_slices=4, max_buffers=2))
        self.assertGreater(result.stats.partitions_pruned, 0)
        self.assertGreater(result.stats.structures_pruned, 0)
        self.assertTrue(any(row['pruned'] for row in result.trace if row['level'] == 'partition'))
        self.assertTrue(any(row['pruned'] for row in result.trace if row['level'] == 'overlap'))

    def test_calibrated_margins_cannot_make_pruning_unsafe(self):
        profile = p.Profile(partition_margin=0, overlap_margins={"1d:compute": 0.2})
        self.check_search(p.Workload(48, 192, 96), p.Mesh(2, 2),
                          p.SearchOptions(max_slices=4, max_buffers=2), profile)

    def test_fixed_upstream_partition_is_preserved(self):
        fixed = [p.Partition(("m", "k"), ("n",))]
        result = self.check_search(p.Workload(48, 96, 192), p.Mesh(2, 3),
                                   p.SearchOptions(max_slices=4, max_buffers=2), fixed=fixed)
        self.assertEqual(result.best.schedule.structure.partition, fixed[0])

    def test_pareto_frontier_matches_full_enumeration(self):
        w, mesh = p.Workload(24, 48, 96), p.Mesh(2, 2)
        opts = p.SearchOptions(p.Objective.PARETO, max_slices=2, max_buffers=2)
        result = self.check_search(w, mesh, opts)
        oracle = p.exhaustive_search(w, mesh, options=opts)
        self.assertEqual([(v.latency_s, v.buffering_bytes) for v in result.pareto],
                         [(v.latency_s, v.buffering_bytes) for v in oracle.pareto])


if __name__ == '__main__':
    unittest.main()
