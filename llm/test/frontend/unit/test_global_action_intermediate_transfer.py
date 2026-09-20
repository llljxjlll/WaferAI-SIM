"""Strict N5 closure for owner-aware produced-value transfers."""

from __future__ import annotations

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.passes.global_action import (
    build_global_action_dag,
)
from llm.frontend.wafer_frontend.policies.naive_intra_die import (
    NaiveIntraDiePolicy,
)
from llm.frontend.wafer_frontend.schema.global_action import (
    GLOBAL_ACTION_DAG_SCHEMA_VERSION,
    GLOBAL_ACTION_SCHEMA_VERSION,
    GlobalActionDAG,
)
from llm.frontend.wafer_frontend.schema.ir2 import (
    IntermediateTransferOrigin,
    OrdinaryNodeOrigin,
    RegionLowering,
    SemanticTaskKind,
)
from llm.frontend.wafer_frontend.schema.serde import (
    canonical_json,
    loads_dataclass,
    to_primitive,
)

import test_moe_full_train_ep2_owner_aware_ir2 as owner_aware_fixture


def _recreate_dag(source: GlobalActionDAG, actions) -> GlobalActionDAG:
    return GlobalActionDAG.create(
        producer_pass=source.producer_pass,
        source_ir1_id=source.source_ir1_id,
        source_state_manifest_id=source.source_state_manifest_id,
        source_projection_id=source.source_projection_id,
        source_schedule_set_id=source.source_schedule_set_id,
        scheduled_dags=source.scheduled_dags,
        actions=tuple(actions),
    )


class GlobalActionIntermediateTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        owner_aware_fixture.MoeEp2OwnerAwareIr2Test.setUpClass()
        source, _plan, _bridge, candidate = (
            owner_aware_fixture.MoeEp2OwnerAwareIr2Test.cases[0]
        )
        cls.ir1 = source.physical_ir1
        cls.candidate = candidate
        cls.projection = candidate.projection
        cls.schedules = NaiveIntraDiePolicy().schedule(
            cls.projection, cls.ir1
        )
        cls.dag = build_global_action_dag(
            cls.ir1, cls.projection, cls.schedules
        )
        cls.intermediate = tuple(
            action for action in cls.dag.actions
            if isinstance(action.origin_ref, IntermediateTransferOrigin)
        )

    def test_versions_round_trip_and_exact_transfer_coverage(self) -> None:
        self.assertEqual(
            GLOBAL_ACTION_SCHEMA_VERSION,
            "wafer_frontend.global_action/v1alpha9",
        )
        self.assertEqual(
            GLOBAL_ACTION_DAG_SCHEMA_VERSION,
            "wafer_frontend.global_action_dag/v1alpha12",
        )
        self.dag.validate_against(
            self.ir1, self.projection, self.schedules
        )
        decoded = loads_dataclass(
            GlobalActionDAG,
            canonical_json(to_primitive(self.dag)),
        )
        self.assertEqual(decoded, self.dag)
        decoded.validate_against(
            self.ir1, self.projection, self.schedules
        )

        route_catalog = {
            route.id: route
            for group in self.ir1.groups
            for route in group.embedding.routes
        }
        route_catalog.update({
            route.id: route for route in self.ir1.cross_routes
        })
        for transfer_ref in self.candidate.transfer_refs:
            actions = tuple(
                action for action in self.intermediate
                if action.origin_ref.transfer_ref == transfer_ref
            )
            origins = {action.origin_ref for action in actions}
            self.assertEqual(len(origins), 1)
            origin = next(iter(origins))
            route = route_catalog[origin.pair_route_ref]
            self.assertEqual(
                {
                    kind: sum(
                        action.task_kind is kind for action in actions
                    )
                    for kind in (
                        SemanticTaskKind.SEND,
                        SemanticTaskKind.RECV,
                        SemanticTaskKind.WAIT,
                        SemanticTaskKind.TRANSIT,
                    )
                },
                {
                    SemanticTaskKind.SEND: 1,
                    SemanticTaskKind.RECV: 1,
                    SemanticTaskKind.WAIT: 1,
                    SemanticTaskKind.TRANSIT: len(route.die_path) - 2,
                },
            )
            recv = next(
                action for action in actions
                if action.task_kind is SemanticTaskKind.RECV
            )
            wait = next(
                action for action in actions
                if action.task_kind is SemanticTaskKind.WAIT
            )
            self.assertIn(recv.id, wait.deps)
            self.assertEqual(
                recv.runtime_binding.token_symbol,
                wait.runtime_binding.token_symbol,
            )
            self.assertTrue(all(
                action.lowering
                is RegionLowering.STRICT_INTERMEDIATE_TRANSFER
                for action in actions
            ))

    def test_origin_and_strict_lowering_must_exactly_accompany(self) -> None:
        send = next(
            action for action in self.intermediate
            if action.task_kind is SemanticTaskKind.SEND
        )
        with self.assertRaisesRegex(
            SchemaError, "intermediate-transfer origin"
        ):
            replace(
                send, lowering=RegionLowering.STRICT_STATE_TRANSFER
            ).validate("action")

        ordinary = next(
            action for action in self.dag.actions
            if isinstance(action.origin_ref, OrdinaryNodeOrigin)
        )
        with self.assertRaisesRegex(
            SchemaError, "intermediate-transfer origin"
        ):
            replace(
                ordinary,
                lowering=RegionLowering.STRICT_INTERMEDIATE_TRANSFER,
            ).validate("action")

    def test_wait_token_dependency_and_source_coverage_tampering_fail(self):
        transfer_ref = self.candidate.transfer_ref
        transfer = tuple(
            action for action in self.intermediate
            if action.origin_ref.transfer_ref == transfer_ref
        )
        recv = next(
            action for action in transfer
            if action.task_kind is SemanticTaskKind.RECV
        )
        wait = next(
            action for action in transfer
            if action.task_kind is SemanticTaskKind.WAIT
        )
        assert wait.runtime_binding is not None

        forged_wait = replace(
            wait,
            runtime_binding=replace(
                wait.runtime_binding, token_symbol="forged.token"
            ),
        )
        forged = _recreate_dag(
            self.dag,
            (
                forged_wait if action.id == wait.id else action
                for action in self.dag.actions
            ),
        )
        with self.assertRaisesRegex(SchemaError, "runtime binding is not exact"):
            forged.validate_against(
                self.ir1, self.projection, self.schedules
            )

        missing_recv_dep = replace(
            wait,
            deps=tuple(dep for dep in wait.deps if dep != recv.id),
        )
        forged = _recreate_dag(
            self.dag,
            (
                missing_recv_dep if action.id == wait.id else action
                for action in self.dag.actions
            ),
        )
        with self.assertRaisesRegex(SchemaError, "deps must exactly equal"):
            forged.validate_against(
                self.ir1, self.projection, self.schedules
            )

        forged = _recreate_dag(
            self.dag,
            (action for action in self.dag.actions if action.id != recv.id),
        )
        with self.assertRaisesRegex(
            SchemaError, "dangling dependency|exactly preserve"
        ):
            forged.validate_against(
                self.ir1, self.projection, self.schedules
            )


if __name__ == "__main__":
    unittest.main()
