"""Typed EP2 signed dCombined -> dExpert1 lowering candidate tests."""

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_reverse_rank_plan import (
    build_moe_ep2_reverse_rank_plan,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_signed_backward_lowering import (
    build_moe_ep2_signed_backward_lowering_candidate,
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
from llm.frontend.wafer_frontend.schema.artifact_manifest import RecordOpcode
from llm.frontend.wafer_frontend.schema.ir2 import BufferOwnership
from llm.test.frontend.unit.test_moe_full_train_ep_placement import (
    MoeFullTrainEpPlacementTest as Fixture,
)


class MoeEp2SignedBackwardLoweringTest(unittest.TestCase):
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
            bridge = build_moe_ep2_signed_backward_source(
                plan, source, Fixture.sequence, cls.router)
            lowered = build_moe_ep2_signed_backward_lowering_candidate(
                bridge, plan, source, Fixture.sequence, cls.router)
            cls.cases.append((source, plan, bridge, lowered))

    def test_two_steps_lower_real_dcombined_and_dexpert1_transport(self):
        self.assertEqual({item.step for *_, item in self.cases}, {0, 1})
        for source, plan, bridge, lowered in self.cases:
            with self.subTest(step=lowered.step):
                values = {item.id: item for item in source.source_ir0.values}
                shared = lowered.shared_dcombined_buffer
                self.assertEqual(shared.value_id, bridge.dcombined_value_ref)
                self.assertEqual(values[shared.value_id].producer,
                                 bridge.dcombined_producer_ref)
                self.assertIs(shared.ownership, BufferOwnership.BORROWED)
                self.assertIs(lowered.dexpert1_send_buffer.ownership,
                              BufferOwnership.ALIASED)
                self.assertEqual(lowered.dexpert1_send_buffer.alias_of,
                                 lowered.dexpert_buffer.binding_id)
                self.assertEqual(lowered.dexpert1_send_buffer.size_bytes, 16)
                self.assertEqual(lowered.dexpert1_recv_buffer.size_bytes, 16)
                self.assertEqual(
                    {fragment.source_global_dag_id for fragment in (
                        lowered.early_fragment, lowered.send_fragment,
                        lowered.receive_fragment)},
                    {lowered.candidate_global_dag_id},
                )
                self.assertNotEqual(lowered.candidate_global_dag_id,
                                    lowered.source_signed_plan_id)
                self.assertEqual(
                    tuple(record.opcode for fragment in (
                        lowered.early_fragment, lowered.send_fragment,
                        lowered.receive_fragment)
                          for stream in fragment.core_streams
                          for record in stream.records),
                    (RecordOpcode.MOE_SCORE_WEIGHT_BACKWARD,
                     RecordOpcode.DTE_SEND, RecordOpcode.DTE_RECV,
                     RecordOpcode.DTE_WAIT),
                )
                deps = dict(lowered.action_dependencies)
                self.assertEqual(
                    set(deps[bridge.early_score_action_ref]),
                    {lowered.shared_import_action_ref,
                     lowered.forward_weighted_action_ref},
                )
                self.assertIn(bridge.early_score_action_ref,
                              deps[bridge.send_action_ref])
                self.assertTrue({bridge.send_action_ref,
                                 bridge.recv_action_ref}.issubset(
                                     deps[bridge.wait_action_ref]))
                self.assertFalse(lowered.full_training_complete)
                self.assertFalse(lowered.runtime_verified)
                lowered.validate_against(
                    bridge, plan, source, Fixture.sequence, self.router)

    def test_source_buffer_or_action_tamper_fails_closed(self):
        source, plan, bridge, lowered = self.cases[0]
        forged_shared = replace(
            lowered.shared_dcombined_buffer,
            value_id="forged.external.dcombined",
        )
        forged_cases = (
            replace(lowered, shared_dcombined_buffer=forged_shared),
            replace(lowered, action_dependencies=()),
            replace(lowered, runtime_verified=True),
        )
        for forged in forged_cases:
            with self.subTest(forged=forged), self.assertRaisesRegex(
                    SchemaError, "differs from exact source/BufferABI"):
                forged.validate_against(
                    bridge, plan, source, Fixture.sequence, self.router)


if __name__ == "__main__":
    unittest.main()
