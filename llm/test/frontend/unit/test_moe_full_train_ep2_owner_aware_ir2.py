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
from llm.frontend.wafer_frontend.policies.naive_intra_die import (
    NaiveIntraDiePolicy,
)
from llm.frontend.wafer_frontend.schema.ir2 import (
    INTRA_DIE_DAG_SCHEMA_VERSION,
    IR2_PROJECTION_RESULT_SCHEMA_VERSION,
    BufferUseRole,
    IntermediateTransferOrigin,
    OrdinaryNodeOrigin,
    SemanticTaskKind,
    StateIoOrigin,
    StateTransferOrigin,
    StateUseAccess,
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
                self.assertTrue(candidate.schedule_ready)
                self.assertFalse(candidate.lowering_ready)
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
                    candidate.remote_state_staging_refs,
                    tuple(contract.id for contract
                          in candidate.projection.remote_state_stagings),
                )
                self.assertEqual(len(candidate.remote_state_staging_refs), 2)
                self.assertEqual(
                    candidate.missing_typed_remote_state_admission, (),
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

    def test_remote_state_contracts_schedule_exact_source_and_destination_chains(self):
        for source, _plan, bridge, candidate in self.cases:
            with self.subTest(step=bridge.step):
                schedule_set = NaiveIntraDiePolicy().schedule(
                    candidate.projection, source.physical_ir1
                )
                dag_by_die = {dag.die_id: dag
                              for dag in candidate.projection.dags}
                schedule_by_die = {schedule.die_id: schedule
                                   for schedule in schedule_set.schedules}
                accesses = {access.id: access
                            for access in source.physical_ir1.state_accesses}
                manifest = source.physical_ir1.persistent_state_manifest
                self.assertIsNotNone(manifest)
                declarations = {item.id: item
                                for item in manifest.declarations}
                for contract in candidate.projection.remote_state_stagings:
                    access = accesses[contract.source_state_access_ref]
                    declaration = declarations[access.state_ref]
                    tensor_ref = declaration.identity.tensor_ref
                    self.assertIsNotNone(tensor_ref)
                    route = next(
                        route
                        for group in source.physical_ir1.groups
                        for route in group.embedding.routes
                        if route.id == contract.pair_route_ref
                    )
                    source_dag = dag_by_die[route.die_path[0]]
                    destination_dag = dag_by_die[route.die_path[-1]]
                    source_schedule = schedule_by_die[source_dag.die_id]
                    destination_schedule = schedule_by_die[destination_dag.die_id]
                    remote_tasks = tuple(
                        task for dag in (source_dag, destination_dag)
                        for task in dag.tasks
                        if isinstance(task.origin_ref, StateTransferOrigin)
                        and task.origin_ref.state_transfer_ref == contract.id
                    )
                    send = next(task for task in remote_tasks
                                if task.kind is SemanticTaskKind.SEND)
                    recv = next(task for task in remote_tasks
                                if task.kind is SemanticTaskKind.RECV)
                    wait = next(task for task in remote_tasks
                                if task.kind is SemanticTaskKind.WAIT)
                    dma = next(
                        task for task in source_dag.tasks
                        if isinstance(task.origin_ref, StateIoOrigin)
                        and task.origin_ref.state_access_ref == access.id
                    )
                    consumer = next(
                        task for task in destination_dag.tasks
                        if isinstance(task.origin_ref, OrdinaryNodeOrigin)
                        and task.origin_ref.op_id == access.node_ref
                        and task.origin_ref.rank == contract.destination_rank
                    )
                    self.assertEqual(dma.dma.access_task_refs, (send.id,))
                    self.assertEqual(send.deps, (dma.id,))
                    self.assertEqual(wait.deps, (recv.id,))
                    self.assertIn(wait.id, consumer.deps)
                    source_uses = {
                        use.role: use for use in source_schedule.task_buffer_uses
                        if use.task_id in (dma.id, send.id)
                    }
                    self.assertEqual(
                        source_uses[BufferUseRole.DMA_DESTINATION].binding_id,
                        source_uses[BufferUseRole.SEND_SOURCE].binding_id,
                    )
                    recv_use = next(
                        use for use in destination_schedule.task_buffer_uses
                        if use.task_id == recv.id
                        and use.role is BufferUseRole.RECV_DESTINATION
                    )
                    consumer_use = next(
                        use for use in destination_schedule.task_buffer_uses
                        if use.task_id == consumer.id
                        and use.role is BufferUseRole.COMP_INPUT
                        and consumer.compute.inputs[use.operand_index].value_id
                        == tensor_ref
                    )
                    self.assertEqual(recv_use.binding_id,
                                     consumer_use.binding_id)
                    remote_state_uses = tuple(
                        use for schedule in schedule_set.schedules
                        for use in schedule.task_state_uses
                        if use.task_id in {dma.id, send.id, recv.id, wait.id}
                    )
                    self.assertEqual(len(remote_state_uses), 1)
                    self.assertEqual(remote_state_uses[0].task_id, dma.id)
                    self.assertIs(remote_state_uses[0].access,
                                  StateUseAccess.READ)
                first_dag = next(
                    dag for dag in candidate.projection.dags
                    if dag.remote_state_staging_ids
                )
                first_schedule = schedule_by_die[first_dag.die_id]
                with self.assertRaisesRegex(
                    SchemaError, "requires exactly the DAG remote-state"
                ):
                    first_schedule.validate_against(
                        first_dag, source.physical_ir1,
                        remote_state_stagings=(),
                    )

    def test_schema_and_candidate_tampering_fail_closed(self):
        source, plan, bridge, candidate = self.cases[0]
        self.assertEqual(
            INTRA_DIE_DAG_SCHEMA_VERSION,
            "wafer_frontend.intra_die_dag/v1alpha17",
        )
        self.assertEqual(
            IR2_PROJECTION_RESULT_SCHEMA_VERSION,
            "wafer_frontend.ir2_projection_result/v1alpha16",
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
                remote_state_staging_refs=(
                    candidate.remote_state_staging_refs[:-1]
                ),
            ).validate_against(
                bridge, plan, source,
                self.fixture.sequence, self.router,
            )


if __name__ == "__main__":
    unittest.main()
