"""EP2 remote dExpert must use a source-bound pre-dispatch P2 plan."""

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_reverse_rank_plan import (
    build_moe_ep2_reverse_rank_plan,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_signed_backward_source import (
    build_moe_ep2_signed_backward_source,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep_expert_reverse_ir1_source import (
    build_moe_ep2_expert_reverse_ir1_candidate,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep_placement import (
    build_moe_full_train_ep_placement,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_forward_ir0 import (
    build_moe_full_train_forward_ir0,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_router_score_source import (
    build_moe_trainable_signed_router_requirements,
)
from llm.frontend.wafer_frontend.schema.flexible_moe import (
    MoeRectActionKind,
)
from llm.test.frontend.unit.test_moe_full_train_ep_placement import (
    MoeFullTrainEpPlacementTest as Fixture,
)


class MoeEp2SignedBackwardSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Fixture.setUpClass()
        cls.router = build_moe_trainable_signed_router_requirements(
            Fixture.sequence)
        cls.cases = []
        for step in (0, 1):
            phase = (Fixture.phase if step == 0 else
                     build_moe_full_train_forward_ir0(
                         Fixture.dense, Fixture.sequence, step=step))
            placement = (Fixture.placement if step == 0 else
                         build_moe_full_train_ep_placement(
                             phase, original_dense=Fixture.dense,
                             dense_manifest=Fixture.manifest,
                             sequence=Fixture.sequence,
                             context=Fixture.context))
            source = build_moe_ep2_expert_reverse_ir1_candidate(
                phase, original_dense=Fixture.dense,
                sequence=Fixture.sequence, placement=placement,
                context=Fixture.context, dense_manifest=Fixture.manifest,
            )
            plan = build_moe_ep2_reverse_rank_plan(source, Fixture.sequence)
            cls.cases.append((source, plan,
                              build_moe_ep2_signed_backward_source(
                                  plan, source, Fixture.sequence, cls.router)))

    def test_both_steps_bind_real_dcombined_to_early_remote_dexpert(self):
        self.assertEqual({item.step for _, _, item in self.cases}, {0, 1})
        for source, plan, bridge in self.cases:
            with self.subTest(step=bridge.step):
                self.assertEqual(bridge.layer, 1)
                self.assertEqual(bridge.signed_source.shared_dcombined_producer_ref,
                                 bridge.dcombined_producer_ref)
                self.assertEqual(bridge.signed_source.shared_full_model_manifest_ref,
                                 source.physical_ir1.id)
                actions = {item.id: item for item in bridge.signed_plan.actions}
                self.assertIs(actions[bridge.early_score_action_ref].kind,
                              MoeRectActionKind.SCORE_WEIGHT_BACKWARD_PRE_DISPATCH)
                self.assertIn(bridge.early_score_action_ref,
                              actions[bridge.send_action_ref].deps)
                self.assertTrue({bridge.send_action_ref,
                                 bridge.recv_action_ref}.issubset(
                                     actions[bridge.wait_action_ref].deps))
                bridge.validate_against(plan, source, Fixture.sequence,
                                        self.router)

    def test_source_identity_or_transport_tamper_fails_closed(self):
        source, plan, bridge = self.cases[0]
        for forged in (
            replace(bridge, dcombined_producer_ref="forged.shared.gradient"),
            replace(bridge, send_action_ref=bridge.recv_action_ref),
            replace(bridge, backward_flow_ref="forged.flow"),
        ):
            with self.subTest(forged=forged), self.assertRaisesRegex(
                    SchemaError, "differs from full-model/P2 source"):
                forged.validate_against(plan, source, Fixture.sequence,
                                        self.router)


if __name__ == "__main__":
    unittest.main()
