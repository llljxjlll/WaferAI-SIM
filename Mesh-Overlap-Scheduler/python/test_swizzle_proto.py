import unittest

from swizzle_proto import (
    FusionKind,
    FusionOp,
    IR0,
    Mesh,
    build_ir1_embedding,
    choose_plan,
    is_ring_feasible,
    ring_cycle,
)


class Chapter4PrototypeTests(unittest.TestCase):
    def test_ring_topology_rule(self):
        self.assertTrue(is_ring_feasible(Mesh(2, 2)))
        self.assertTrue(is_ring_feasible(Mesh(2, 3)))
        self.assertFalse(is_ring_feasible(Mesh(3, 3)))
        self.assertIsNone(ring_cycle(1, 8))

    def test_ring_cycle_is_physical_neighbor_cycle(self):
        for rows, cols in ((2, 4), (4, 3), (3, 4)):
            cycle = ring_cycle(rows, cols)
            self.assertIsNotNone(cycle)
            assert cycle is not None
            self.assertEqual(len(cycle), rows * cols)
            for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)

    def test_two_hop_embedding_reduces_bandwidth(self):
        mesh = Mesh(2, 2, link_bandwidth=100.0)
        # 0 和 1 物理上相距两跳，中间 (0,1) 之外的 rank 不承担这条逻辑边。
        embedding = build_ir1_embedding(mesh, {0: (0, 0), 1: (1, 1)}, [(0, 1)])
        self.assertEqual(len(embedding.pair_routes[(0, 1)]), 3)
        self.assertEqual(embedding.equivalent_bandwidth((0, 1)), 100.0)
        self.assertEqual(embedding.transit_dies, {(0, 1)})

    def test_moe_has_only_moe_pattern(self):
        mesh = Mesh(2, 2)
        coords = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
        emb = build_ir1_embedding(mesh, coords, [(0, 1), (1, 2), (2, 3), (3, 0)])
        op = FusionOp("moe", FusionKind.DISPATCH_GEMM, 256, 512, 128, participants=4)
        best, all_plans = choose_plan(IR0.from_fusion(op), emb)
        self.assertEqual(best.pattern, "moe_2stage_a2a")
        self.assertTrue(all(p.pattern == "moe_2stage_a2a" for p in all_plans))


if __name__ == "__main__":
    unittest.main()
