"""Canonical admission gate for the EP2 signed backward R7 candidate."""

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import (
    SchemaError,
    UnsupportedFeatureError,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_canonical_admission import (
    MoeEp2CanonicalGap,
    build_moe_ep2_canonical_admission,
)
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
from llm.frontend.wafer_frontend.policies.naive_intra_die import (
    NaiveIntraDiePolicy,
)
from llm.frontend.wafer_frontend.policies.naive_project_to_ir2 import (
    NaiveProjectToIR2,
)
from llm.test.frontend.unit.test_moe_full_train_ep_placement import (
    MoeFullTrainEpPlacementTest as Fixture,
)


class MoeEp2CanonicalAdmissionTest(unittest.TestCase):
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
            admission = build_moe_ep2_canonical_admission(
                lowered, bridge, plan, source, Fixture.sequence, cls.router)
            cls.cases.append((source, plan, bridge, lowered, admission))

    def test_both_steps_produce_exact_recomputable_rejection_receipt(self):
        self.assertEqual({item[-1].step for item in self.cases}, {0, 1})
        for source, plan, bridge, lowered, admission in self.cases:
            with self.subTest(step=admission.step):
                self.assertEqual(admission.source_ir1_id,
                                 source.physical_ir1.id)
                self.assertEqual(admission.source_signed_plan_id,
                                 bridge.signed_plan.id)
                self.assertEqual(
                    admission.required_signed_action_refs,
                    admission.fragment_claimed_action_refs,
                )
                self.assertEqual(
                    set(admission.fragment_source_dag_refs),
                    {lowered.candidate_global_dag_id},
                )
                self.assertTrue(admission.source_projection_id)
                self.assertIsNone(admission.source_schedule_set_id)
                self.assertIsNone(admission.source_global_action_dag_id)
                self.assertEqual(len(admission.target_projection_sites), 4)
                self.assertEqual(admission.dexpert_flow_refs, ())
                self.assertEqual(admission.gaps,
                                 tuple(MoeEp2CanonicalGap))
                self.assertFalse(admission.admitted)
                self.assertFalse(admission.linked)
                self.assertFalse(admission.runtime_verified)
                admission.validate_against(
                    lowered, bridge, plan, source, Fixture.sequence,
                    self.router,
                )
                with self.assertRaisesRegex(
                    UnsupportedFeatureError,
                    "lacks an exact canonical IR2 projection/schedule/GlobalActionDAG",
                ):
                    admission.require_admitted()

    def test_tampered_receipt_and_r7_source_fail_closed(self):
        source, plan, bridge, lowered, admission = self.cases[0]
        forged_receipts = (
            replace(admission, gaps=()),
            replace(admission, admitted=True),
            replace(admission, source_ir1_id="forged_ir1"),
        )
        for forged in forged_receipts:
            with self.subTest(forged=forged), self.assertRaisesRegex(
                SchemaError, "differs from exact R7/schema gap",
            ):
                forged.validate_against(
                    lowered, bridge, plan, source, Fixture.sequence,
                    self.router,
                )

        fragments = (lowered.early_fragment, lowered.send_fragment,
                     lowered.receive_fragment)
        forged_lowered = replace(
            lowered,
            early_fragment=replace(
                fragments[0],
                source_global_dag_id="forged_candidate_dag",
            ),
        )
        with self.assertRaises(SchemaError):
            build_moe_ep2_canonical_admission(
                forged_lowered, bridge, plan, source, Fixture.sequence,
                self.router,
            )


    def test_current_projection_duplicates_owners_and_schedule_rejects_two_axis(self):
        source = self.cases[0][0]
        admission = self.cases[0][-1]
        projection = NaiveProjectToIR2().run(
            source.physical_ir1, (), (), state_transfers=(),
        )
        self.assertEqual(projection.id, admission.source_projection_id)
        self.assertEqual(
            {(rank, die) for _op, rank, die, _task
             in admission.target_projection_sites},
            {(0, 0), (1, 1)},
        )
        self.assertEqual(
            [rank for _op, rank, _die, _task
             in admission.target_projection_sites],
            [0, 0, 1, 1],
        )
        with self.assertRaisesRegex(
            SchemaError,
            "one-axis physical group or exact TP1/EP1 singleton",
        ):
            NaiveIntraDiePolicy().schedule(
                projection, source.physical_ir1,
            )


if __name__ == "__main__":
    unittest.main()
