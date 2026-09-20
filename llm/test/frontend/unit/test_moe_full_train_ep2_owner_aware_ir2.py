"""Exact owner-aware IR2 projection for the EP2 dExpert1 handoff."""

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
from llm.frontend.wafer_frontend.schema.common import stable_artifact_id
from llm.frontend.wafer_frontend.schema.ir2 import (
    INTRA_DIE_DAG_SCHEMA_VERSION,
    IR2_PROJECTION_RESULT_SCHEMA_VERSION,
    IntermediateTransferOrigin,
    OrdinaryNodeOrigin,
    SemanticTaskKind,
)
from llm.test.frontend.unit.test_moe_full_train_ep_placement import (
    MoeFullTrainEpPlacementTest as Fixture,
)


class MoeEp2OwnerAwareIr2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Fixture.setUpClass()
        cls.router = build_moe_trainable_signed_router_requirements(
            Fixture.sequence
        )
        cls.cases = []
        for step in (0, 1):
            phase = (
                Fixture.phase
                if step == 0
                else build_moe_full_train_forward_ir0(
                    Fixture.dense, Fixture.sequence, step=step
                )
            )
            placement = (
                Fixture.placement
                if step == 0
                else build_moe_full_train_ep_placement(
                    phase,
                    original_dense=Fixture.dense,
                    dense_manifest=Fixture.manifest,
                    sequence=Fixture.sequence,
                    context=Fixture.context,
                )
            )
            source = build_moe_ep2_expert_reverse_ir1_candidate(
                phase,
                original_dense=Fixture.dense,
                sequence=Fixture.sequence,
                placement=placement,
                context=Fixture.context,
                dense_manifest=Fixture.manifest,
            )
            plan = build_moe_ep2_reverse_rank_plan(
                source, Fixture.sequence
            )
            bridge = build_moe_ep2_signed_backward_source(
                plan, source, Fixture.sequence, cls.router
            )
            candidate = build_moe_ep2_owner_aware_ir2_candidate(
                bridge, plan, source, Fixture.sequence, cls.router
            )
            cls.cases.append((source, plan, bridge, candidate))

    def test_both_steps_have_one_physical_owner_per_reverse_node(self):
        self.assertEqual(len(self.cases), 2)
        for step, (source, plan, bridge, candidate) in enumerate(self.cases):
            with self.subTest(step=step):
                self.assertEqual(
                    candidate.owner_sites,
                    (
                        (source.physical_ir1.nodes[38].id, 0, 0),
                        (source.physical_ir1.nodes[39].id, 0, 0),
                        (source.physical_ir1.nodes[40].id, 1, 1),
                    ),
                )
                actual = []
                target_ids = {item[0] for item in candidate.owner_sites}
                for dag in candidate.projection.dags:
                    for task in dag.tasks:
                        if (
                            isinstance(task.origin_ref, OrdinaryNodeOrigin)
                            and task.origin_ref.op_id in target_ids
                        ):
                            actual.append(
                                (
                                    task.origin_ref.op_id,
                                    task.origin_ref.rank,
                                    dag.die_id,
                                )
                            )
                self.assertEqual(tuple(actual), candidate.owner_sites)
                candidate.projection.validate_against(
                    source.physical_ir1, (), ()
                )
                candidate.validate_against(
                    bridge, plan, source, Fixture.sequence, self.router
                )
                self.assertFalse(candidate.schedule_ready)
                self.assertFalse(candidate.linked)
                self.assertFalse(candidate.runtime_verified)

    def test_signed_dexpert_flow_has_exact_send_recv_wait_and_consumer_gate(self):
        for source, _plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                located = [
                    (dag, task)
                    for dag in candidate.projection.dags
                    for task in dag.tasks
                    if isinstance(task.origin_ref, IntermediateTransferOrigin)
                ]
                self.assertEqual(
                    [(dag.die_id, task.kind) for dag, task in located],
                    [
                        (0, SemanticTaskKind.SEND),
                        (1, SemanticTaskKind.RECV),
                        (1, SemanticTaskKind.WAIT),
                    ],
                )
                origins = {task.origin_ref for _dag, task in located}
                self.assertEqual(len(origins), 1)
                origin = next(iter(origins))
                self.assertEqual(origin.signed_plan_ref, bridge.signed_plan.id)
                self.assertEqual(origin.signed_flow_ref, bridge.backward_flow_ref)
                self.assertEqual(
                    (
                        origin.signed_send_action_ref,
                        origin.signed_recv_action_ref,
                        origin.signed_wait_action_ref,
                    ),
                    (
                        bridge.send_action_ref,
                        bridge.recv_action_ref,
                        bridge.wait_action_ref,
                    ),
                )
                destination = candidate.projection.dags[1]
                wait = next(
                    task for task in destination.tasks
                    if task.kind is SemanticTaskKind.WAIT
                    and isinstance(task.origin_ref, IntermediateTransferOrigin)
                )
                consumer = next(
                    task for task in destination.tasks
                    if isinstance(task.origin_ref, OrdinaryNodeOrigin)
                    and task.origin_ref.op_id == origin.consumer_node_ref
                )
                self.assertEqual(consumer.deps[0], wait.id)
                self.assertEqual(
                    [
                        (dag.die_id, flow.id, flow.task_ids)
                        for dag in candidate.projection.dags
                        for flow in dag.flows
                        if flow.id == bridge.backward_flow_ref
                    ],
                    [
                        (0, bridge.backward_flow_ref, (located[0][1].id,)),
                        (1, bridge.backward_flow_ref, (located[1][1].id,)),
                    ],
                )
                self.assertEqual(
                    origin.value_ref,
                    source.physical_ir1.nodes[38].outputs[-1],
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
            replace(candidate, transfer_ref="forged_transfer").validate_against(
                bridge, plan, source, Fixture.sequence, self.router
            )

        forged_pass = replace(
            candidate.projection, producer_pass="naive_project_to_ir2"
        )
        with self.assertRaisesRegex(
            SchemaError, "local ordinary node ids"
        ):
            forged_pass.validate_against(source.physical_ir1, (), ())

        destination = candidate.projection.dags[1]
        origin = next(
            task.origin_ref for task in destination.tasks
            if isinstance(task.origin_ref, IntermediateTransferOrigin)
        )
        forged_tasks = tuple(
            replace(task, deps=tuple(
                dependency for dependency in task.deps
                if "intermediate_transfer" not in dependency
            ))
            if isinstance(task.origin_ref, OrdinaryNodeOrigin)
            and task.origin_ref.op_id == origin.consumer_node_ref
            else task
            for task in destination.tasks
        )
        forged_dag = replace(destination, tasks=forged_tasks)
        forged_dag = replace(
            forged_dag,
            id=stable_artifact_id(
                "intra_die_dag",
                forged_dag._semantic_key(),
                schema_version=INTRA_DIE_DAG_SCHEMA_VERSION,
            ),
        )
        forged_projection = replace(
            candidate.projection,
            dags=(candidate.projection.dags[0], forged_dag),
        )
        forged_projection = replace(
            forged_projection,
            id=stable_artifact_id(
                "ir2_projection_result",
                forged_projection._semantic_key(),
                schema_version=IR2_PROJECTION_RESULT_SCHEMA_VERSION,
            ),
        )
        with self.assertRaisesRegex(
            SchemaError, "consumer dependency closure omits"
        ):
            forged_projection.validate_against(
                source.physical_ir1, (), ()
            )


if __name__ == "__main__":
    unittest.main()
