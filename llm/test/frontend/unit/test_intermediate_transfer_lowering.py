"""Native leaf lowering for canonical produced-value transfers."""

from __future__ import annotations

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.lowering.context import LoweringContext
from llm.frontend.wafer_frontend.lowering.intermediate_transfer import (
    NaiveIntermediateTransferLowering,
)
from llm.frontend.wafer_frontend.passes.global_action import (
    build_global_action_dag,
)
from llm.frontend.wafer_frontend.passes.lower_program import (
    _LoweringDependencies,
    _lower_fragments,
)
from llm.frontend.wafer_frontend.policies.naive_intra_die import (
    NaiveIntraDiePolicy,
)
from llm.frontend.wafer_frontend.schema.artifact_manifest import (
    CommandFragment,
    FragmentKind,
    RecordOpcode,
)
from llm.frontend.wafer_frontend.schema.global_action import GlobalActionDAG
from llm.frontend.wafer_frontend.schema.ir2 import (
    IntermediateTransferOrigin,
    SemanticTaskKind,
    canonical_intermediate_transfer_id,
)

import test_moe_full_train_ep2_owner_aware_ir2 as owner_aware_fixture


def _recreate_fragment(
    fragment: CommandFragment, **changes: object
) -> CommandFragment:
    fields = fragment._semantic_key()
    fields.update(changes)
    return CommandFragment.create(
        producer_pass=fragment.producer_pass,
        **fields,
    )


def _origin_with_destination_rank(
    origin: IntermediateTransferOrigin, destination_rank: int,
) -> IntermediateTransferOrigin:
    fields = {
        "value_ref": origin.value_ref,
        "producer_node_ref": origin.producer_node_ref,
        "consumer_node_ref": origin.consumer_node_ref,
        "pair_route_ref": origin.pair_route_ref,
        "source_rank": origin.source_rank,
        "destination_rank": destination_rank,
        "signed_plan_ref": origin.signed_plan_ref,
        "signed_flow_ref": origin.signed_flow_ref,
        "signed_send_action_ref": origin.signed_send_action_ref,
        "signed_recv_action_ref": origin.signed_recv_action_ref,
        "signed_wait_action_ref": origin.signed_wait_action_ref,
    }
    return replace(
        origin,
        destination_rank=destination_rank,
        transfer_ref=canonical_intermediate_transfer_id(**fields),
    )


class IntermediateTransferLoweringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        owner_aware_fixture.MoeEp2OwnerAwareIr2Test.setUpClass()
        source, _plan, _bridge, candidate = owner_aware_fixture.MoeEp2OwnerAwareIr2Test.cases[0]
        ir1 = source.physical_ir1
        projection = candidate.projection
        schedule_set = NaiveIntraDiePolicy().schedule(projection, ir1)
        global_dag = build_global_action_dag(
            ir1, projection, schedule_set
        )
        cls.candidate = candidate
        cls.context = LoweringContext(
            ir1,
            (),
            (),
            projection,
            schedule_set,
            global_dag,
        )
        cls.actions = tuple(
            action
            for action in global_dag.actions
            if isinstance(action.origin_ref, IntermediateTransferOrigin)
        )

    def _groups(self, transfer_ref: str):
        transfer = tuple(
            action for action in self.actions
            if action.origin_ref.transfer_ref == transfer_ref
        )
        executable_dies = tuple(dict.fromkeys(
            action.logical_core.die_id
            for action in transfer
            if action.logical_core is not None
        ))
        return transfer, tuple(
            tuple(
                action for action in transfer
                if action.logical_core is not None
                and action.logical_core.die_id == die_id
            )
            for die_id in executable_dies
        )

    def test_real_ep2_dexpert_endpoint_records_are_exact(self) -> None:
        transfer, groups = self._groups(self.candidate.transfer_ref)
        self.assertEqual(
            tuple(action.task_kind for action in transfer),
            (
                SemanticTaskKind.SEND,
                SemanticTaskKind.RECV,
                SemanticTaskKind.WAIT,
            ),
        )
        lowerer = NaiveIntermediateTransferLowering()
        fragments = tuple(
            lowerer.lower(group, self.context) for group in groups
        )
        self.assertEqual(
            tuple(
                tuple(record.opcode for record in fragment.core_streams[0].records)
                for fragment in fragments
            ),
            (
                (RecordOpcode.DTE_SEND,),
                (RecordOpcode.DTE_RECV, RecordOpcode.DTE_WAIT),
            ),
        )
        self.assertTrue(all(
            fragment.kind is FragmentKind.INTERMEDIATE_TRANSFER
            and len(fragment.core_streams) == 1
            and len(fragment.program_symbols) == 1
            and len(fragment.buffer_abi) == 1
            and not fragment.state_abi
            for fragment in fragments
        ))
        for fragment in fragments:
            fragment.validate_against(self.context.global_dag)

    def test_every_owner_transfer_groups_by_ref_and_endpoint_die(self) -> None:
        lowerer = NaiveIntermediateTransferLowering()
        claimed: list[str] = []
        records: list[str] = []
        for transfer_ref in self.candidate.transfer_refs:
            transfer, groups = self._groups(transfer_ref)
            self.assertEqual(len(groups), 2)
            for group in groups:
                fragment = lowerer.lower(group, self.context)
                claimed.extend(fragment.claimed_action_ids)
                records.extend(
                    record.source_global_action_id
                    for stream in fragment.core_streams
                    for record in stream.records
                )
            self.assertTrue(all(
                action.task_kind is not SemanticTaskKind.TRANSIT
                or action.id not in claimed
                for action in transfer
            ))
        executable = {
            action.id for action in self.actions
            if action.task_kind is not SemanticTaskKind.TRANSIT
        }
        self.assertEqual(set(claimed), executable)
        self.assertEqual(set(records), executable)
        self.assertEqual(len(claimed), len(set(claimed)))

    def test_lower_program_dispatches_every_transfer_endpoint_once(self):
        # The current EP2 compute leaves are still EP1-only.  Exercise the
        # production grouping wrapper against its real pre-lowering N5 input
        # through an intentionally transport-only context view; no linked or
        # runtime claim is made here.
        transport_dag = replace(
            self.context.global_dag, actions=self.actions
        )
        transport_context = replace(
            self.context, global_dag=transport_dag
        )
        calls = []
        delegate = NaiveIntermediateTransferLowering()
        full_context = self.context

        class RecordingLowerer:
            def lower(self, actions, _context):
                origin = actions[0].origin_ref
                assert isinstance(origin, IntermediateTransferOrigin)
                core = actions[0].logical_core
                assert core is not None
                calls.append((origin.transfer_ref, core.die_id))
                return delegate.lower(actions, full_context)

        unused = object()
        fragments = _lower_fragments(
            transport_context,
            _LoweringDependencies(
                coarse=unused,
                isa=unused,
                standalone=unused,
                state=unused,
                state_transfer=unused,
                intermediate_transfer=RecordingLowerer(),
                validate_intermediates=False,
            ),
        )
        intermediate = tuple(
            fragment for fragment in fragments
            if type(fragment) is CommandFragment
            and fragment.kind is FragmentKind.INTERMEDIATE_TRANSFER
        )
        self.assertEqual(
            len(intermediate), 2 * len(self.candidate.transfer_refs)
        )
        self.assertEqual(len(calls), len(set(calls)))
        claimed = tuple(
            action_id for fragment in intermediate
            for action_id in fragment.claimed_action_ids
        )
        executable = {
            action.id for action in self.actions
            if action.task_kind is not SemanticTaskKind.TRANSIT
        }
        self.assertEqual(set(claimed), executable)
        self.assertEqual(len(claimed), len(set(claimed)))

    def test_recv_wait_origin_and_destination_rank_tampering_fail_closed(self):
        _transfer, groups = self._groups(self.candidate.transfer_ref)
        destination = next(
            group for group in groups
            if tuple(action.task_kind for action in group)
            == (SemanticTaskKind.RECV, SemanticTaskKind.WAIT)
        )
        fragment = NaiveIntermediateTransferLowering().lower(
            destination, self.context
        )
        wait = destination[1]
        origin = wait.origin_ref
        assert isinstance(origin, IntermediateTransferOrigin)
        forged_origin = _origin_with_destination_rank(
            origin, origin.destination_rank + 1
        )
        forged_wait = replace(wait, origin_ref=forged_origin)
        forged_actions = tuple(
            forged_wait if action.id == wait.id else action
            for action in self.context.global_dag.actions
        )
        forged_dag = GlobalActionDAG.create(
            producer_pass=self.context.global_dag.producer_pass,
            source_ir1_id=self.context.global_dag.source_ir1_id,
            source_state_manifest_id=(
                self.context.global_dag.source_state_manifest_id
            ),
            source_projection_id=self.context.global_dag.source_projection_id,
            source_schedule_set_id=(
                self.context.global_dag.source_schedule_set_id
            ),
            scheduled_dags=self.context.global_dag.scheduled_dags,
            actions=forged_actions,
        )
        forged_fragment = _recreate_fragment(
            fragment, source_global_dag_id=forged_dag.id
        )
        with self.assertRaisesRegex(SchemaError, "same-origin/rank"):
            forged_fragment.validate_against(forged_dag)


if __name__ == "__main__":
    unittest.main()
