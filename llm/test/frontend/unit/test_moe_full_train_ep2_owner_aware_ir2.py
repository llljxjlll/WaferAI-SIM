"""Exact full-owner IR2 projection for EP2 produced-value handoffs."""

from collections import Counter
from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_owner_aware_ir2 import (
    build_moe_ep2_owner_aware_ir2_candidate,
)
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
from llm.frontend.wafer_frontend.schema.ir2 import (
    INTRA_DIE_DAG_SCHEMA_VERSION,
    IR2_PROJECTION_RESULT_SCHEMA_VERSION,
    IntermediateTransferOrigin,
    OrdinaryNodeOrigin,
    SemanticTaskKind,
    canonical_intermediate_transfer_flow_id,
)
from llm.test.frontend.unit import test_moe_full_train_ep_placement as fixture_module


class MoeEp2OwnerAwareIr2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = fixture_module.MoeFullTrainEpPlacementTest
        fixture.setUpClass()
        cls.fixture = fixture
        cls.router = build_moe_trainable_signed_router_requirements(
            fixture.sequence
        )
        cls.cases = []
        for step in (0, 1):
            phase = (
                fixture.phase
                if step == 0
                else build_moe_full_train_forward_ir0(
                    fixture.dense, fixture.sequence, step=step
                )
            )
            placement = (
                fixture.placement
                if step == 0
                else build_moe_full_train_ep_placement(
                    phase,
                    original_dense=fixture.dense,
                    dense_manifest=fixture.manifest,
                    sequence=fixture.sequence,
                    context=fixture.context,
                )
            )
            source = build_moe_ep2_expert_reverse_ir1_candidate(
                phase,
                original_dense=fixture.dense,
                sequence=fixture.sequence,
                placement=placement,
                context=fixture.context,
                dense_manifest=fixture.manifest,
            )
            plan = build_moe_ep2_reverse_rank_plan(
                source, fixture.sequence
            )
            bridge = build_moe_ep2_signed_backward_source(
                plan, source, fixture.sequence, cls.router
            )
            candidate = build_moe_ep2_owner_aware_ir2_candidate(
                bridge, plan, source, fixture.sequence, cls.router
            )
            cls.cases.append((source, plan, bridge, candidate))

    def test_both_steps_project_all_41_nodes_to_one_exact_owner(self):
        self.assertEqual(len(self.cases), 2)
        for source, plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                expected = tuple(
                    (item.node_ref, item.rank, item.die_id)
                    for item in plan.node_ranks
                )
                self.assertEqual(len(expected[:38]), 38)
                self.assertEqual(len(expected[38:]), 3)
                self.assertEqual(candidate.owner_sites, expected)
                actual = tuple(
                    (task.origin_ref.op_id, task.origin_ref.rank, dag.die_id)
                    for dag in candidate.projection.dags
                    for task in dag.tasks
                    if isinstance(task.origin_ref, OrdinaryNodeOrigin)
                )
                self.assertEqual(len(actual), 41)
                self.assertEqual(set(actual), set(expected))
                self.assertEqual(len(set(actual)), 41)
                candidate.projection.validate_against(
                    source.physical_ir1, (), ()
                )
                candidate.validate_against(
                    bridge, plan, source,
                    self.fixture.sequence, self.router,
                )
                self.assertFalse(candidate.schedule_ready)
                self.assertFalse(candidate.linked)
                self.assertFalse(candidate.runtime_verified)

    def test_five_produced_payloads_have_typed_transport_and_all_consumer_gates(self):
        for source, plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                produced = tuple(
                    item for item in plan.remote_payloads
                    if item.producer_node_ref is not None
                )
                remote_state = tuple(
                    item for item in plan.remote_payloads
                    if item.source_state_ref is not None
                )
                self.assertEqual(len(produced), 5)
                self.assertEqual(len(remote_state), 2)
                self.assertEqual(
                    candidate.missing_typed_remote_state_admission,
                    tuple(item.value_ref for item in remote_state),
                )
                located = {}
                for dag in candidate.projection.dags:
                    for task in dag.tasks:
                        if isinstance(
                            task.origin_ref, IntermediateTransferOrigin
                        ):
                            located.setdefault(
                                task.origin_ref.transfer_ref, []
                            ).append((dag, task))
                self.assertEqual(set(located), set(candidate.transfer_refs))
                self.assertEqual(len(located), 5)
                origins = {
                    task.origin_ref.transfer_ref: task.origin_ref
                    for entries in located.values()
                    for _dag, task in entries
                }
                self.assertEqual(
                    {origin.value_ref for origin in origins.values()},
                    {item.value_ref for item in produced},
                )
                self.assertTrue(
                    {item.value_ref for item in remote_state}.isdisjoint(
                        origin.value_ref for origin in origins.values()
                    )
                )
                owner_by_node = {
                    item.node_ref: (item.rank, item.die_id)
                    for item in plan.node_ranks
                }
                for payload in produced:
                    origin = next(
                        item for item in origins.values()
                        if item.value_ref == payload.value_ref
                    )
                    entries = located[origin.transfer_ref]
                    self.assertCountEqual(
                        [(dag.die_id, task.kind) for dag, task in entries],
                        [
                            (payload.source_die, SemanticTaskKind.SEND),
                            (payload.destination_die, SemanticTaskKind.RECV),
                            (payload.destination_die, SemanticTaskKind.WAIT),
                        ],
                    )
                    wait = next(
                        task for _dag, task in entries
                        if task.kind is SemanticTaskKind.WAIT
                    )
                    for consumer_ref in payload.consumer_node_refs:
                        rank, die_id = owner_by_node[consumer_ref]
                        consumer = next(
                            task
                            for dag in candidate.projection.dags
                            for task in dag.tasks
                            if dag.die_id == die_id
                            and isinstance(
                                task.origin_ref, OrdinaryNodeOrigin
                            )
                            and (
                                task.origin_ref.op_id,
                                task.origin_ref.rank,
                            ) == (consumer_ref, rank)
                        )
                        self.assertIn(wait.id, consumer.deps)

    def test_reused_signed_flows_still_have_five_unique_ir2_flows(self):
        for _source, _plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                origins = {
                    task.origin_ref.transfer_ref: task.origin_ref
                    for dag in candidate.projection.dags
                    for task in dag.tasks
                    if isinstance(task.origin_ref, IntermediateTransferOrigin)
                }
                signed_counts = Counter(
                    origin.signed_flow_ref for origin in origins.values()
                )
                self.assertEqual(sorted(signed_counts.values()), [1, 2, 2])
                expected_ir2 = {
                    canonical_intermediate_transfer_flow_id(transfer_ref)
                    for transfer_ref in origins
                }
                actual_ir2 = {
                    task.flow_id
                    for dag in candidate.projection.dags
                    for task in dag.tasks
                    if isinstance(task.origin_ref, IntermediateTransferOrigin)
                    and task.kind in (
                        SemanticTaskKind.SEND, SemanticTaskKind.RECV
                    )
                }
                self.assertEqual(actual_ir2, expected_ir2)
                self.assertEqual(len(actual_ir2), 5)
                self.assertTrue(actual_ir2.isdisjoint(signed_counts))

    def test_deleted_duplicated_or_rank_swapped_owner_plan_fails_closed(self):
        source, plan, bridge, _candidate = self.cases[0]
        bad_plans = (
            replace(plan, node_ranks=plan.node_ranks[:-1]),
            replace(
                plan,
                node_ranks=(*plan.node_ranks[:-1], plan.node_ranks[0]),
            ),
            replace(
                plan,
                node_ranks=(
                    replace(plan.node_ranks[0], rank=1, die_id=1),
                    *plan.node_ranks[1:],
                ),
            ),
        )
        for index, bad_plan in enumerate(bad_plans):
            with self.subTest(case=index), self.assertRaises(SchemaError):
                build_moe_ep2_owner_aware_ir2_candidate(
                    bridge, bad_plan, source,
                    self.fixture.sequence, self.router,
                )

    def test_presigning_action_ids_may_change_but_physical_flow_must_not(self):
        for _source, plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                payload = next(
                    item for item in plan.remote_payloads
                    if item.value_ref == bridge.dexpert_value_ref
                )
                self.assertEqual(
                    payload.candidate_backward_flow_ref,
                    bridge.backward_flow_ref,
                )
                self.assertNotEqual(
                    payload.candidate_backward_send_action_ref,
                    bridge.send_action_ref,
                )
                self.assertNotEqual(
                    payload.candidate_backward_wait_action_ref,
                    bridge.wait_action_ref,
                )
                origin = next(
                    task.origin_ref
                    for dag in candidate.projection.dags
                    for task in dag.tasks
                    if isinstance(task.origin_ref, IntermediateTransferOrigin)
                    and task.origin_ref.value_ref == bridge.dexpert_value_ref
                )
                self.assertEqual(origin.signed_send_action_ref,
                                 bridge.send_action_ref)
                self.assertEqual(origin.signed_wait_action_ref,
                                 bridge.wait_action_ref)

    def test_schema_and_candidate_tampering_fail_closed(self):
        source, plan, bridge, candidate = self.cases[0]
        self.assertEqual(
            INTRA_DIE_DAG_SCHEMA_VERSION,
            "wafer_frontend.intra_die_dag/v1alpha16",
        )
        self.assertEqual(
            IR2_PROJECTION_RESULT_SCHEMA_VERSION,
            "wafer_frontend.ir2_projection_result/v1alpha15",
        )
        with self.assertRaisesRegex(
            SchemaError, "differs from exact source/signed transport"
        ):
            replace(
                candidate,
                transfer_refs=candidate.transfer_refs[:-1],
            ).validate_against(
                bridge, plan, source,
                self.fixture.sequence, self.router,
            )
        with self.assertRaisesRegex(
            SchemaError, "differs from exact source/signed transport"
        ):
            replace(
                candidate,
                missing_typed_remote_state_admission=(),
            ).validate_against(
                bridge, plan, source,
                self.fixture.sequence, self.router,
            )


if __name__ == "__main__":
    unittest.main()
