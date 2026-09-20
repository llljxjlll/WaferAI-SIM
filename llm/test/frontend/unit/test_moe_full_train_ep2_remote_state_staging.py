"""Source-only contracts for EP2 remote router-state staging."""

from dataclasses import replace
from typing import get_args
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_remote_state_staging import (
    build_moe_ep2_remote_state_staging_candidate,
)
from llm.frontend.wafer_frontend.passes.moe_full_train_ep2_reverse_rank_plan import (
    build_moe_ep2_reverse_rank_plan,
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
from llm.frontend.wafer_frontend.schema import (
    REMOTE_STATE_STAGING_CONTRACT_SCHEMA_VERSION,
    RemoteStateStagingContract,
)
from llm.frontend.wafer_frontend.schema.state_transfer import StateTransferLike
from llm.test.frontend.unit.test_moe_full_train_ep_placement import (
    MoeFullTrainEpPlacementTest as Fixture,
)


class MoeEp2RemoteStateStagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Fixture.setUpClass()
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
            plan = build_moe_ep2_reverse_rank_plan(source, Fixture.sequence)
            candidate = build_moe_ep2_remote_state_staging_candidate(
                plan, source, Fixture.sequence
            )
            cls.cases.append((source, plan, candidate))

    def test_both_steps_have_exact_two_source_bound_contracts(self):
        self.assertEqual(
            REMOTE_STATE_STAGING_CONTRACT_SCHEMA_VERSION,
            "wafer_frontend.remote_state_staging_contract/v1alpha1",
        )
        for step, (source, plan, candidate) in enumerate(self.cases):
            with self.subTest(step=step):
                self.assertEqual(len(candidate.contracts), 2)
                self.assertEqual(candidate.source_ir1_id, source.physical_ir1.id)
                self.assertFalse(candidate.ir2_integrated)
                self.assertFalse(candidate.schedule_ready)
                self.assertFalse(candidate.lowering_ready)
                self.assertFalse(candidate.runtime_verified)
                candidate.validate_against(plan, source, Fixture.sequence)
                accesses = {
                    item.id: item for item in source.physical_ir1.state_accesses
                }
                declarations = {
                    item.id: item
                    for item in source.physical_ir1.persistent_state_manifest.declarations
                }
                bindings = {
                    item.state_ref: item
                    for item in source.physical_ir1.persistent_state_manifest.bindings
                }
                actual = []
                for contract in candidate.contracts:
                    contract.validate_against(source.physical_ir1)
                    access = accesses[contract.source_state_access_ref]
                    declaration = declarations[access.state_ref]
                    binding = bindings[access.state_ref]
                    actual.append((
                        declaration.identity.tensor_ref,
                        access.node_ref,
                        access.rank,
                        contract.destination_rank,
                        binding.die_id,
                        declaration.shape,
                        declaration.tensor_bytes,
                    ))
                self.assertEqual(actual, [
                    (
                        "T0.layer0.moe.router.weight.ep1",
                        "T0.layer0.moe.router",
                        1, 0, 1, (4, 2), 16,
                    ),
                    (
                        "T0.layer1.moe.router.weight.ep1",
                        "T0.layer1.moe.router",
                        1, 0, 1, (4, 2), 16,
                    ),
                ])

    def test_contract_is_deliberately_not_executable_state_transfer_like(self):
        self.assertNotIn(RemoteStateStagingContract, get_args(StateTransferLike))
        for _source, _plan, candidate in self.cases:
            self.assertFalse(candidate.ir2_integrated)
            self.assertFalse(candidate.schedule_ready)
            self.assertFalse(candidate.lowering_ready)

    def test_contract_route_rank_and_identity_tampering_fail_closed(self):
        source, plan, candidate = self.cases[0]
        ir1 = source.physical_ir1
        contract = candidate.contracts[0]
        reverse_route = next(
            route for route in ir1.groups[0].embedding.routes
            if (route.source_rank, route.destination_rank) == (0, 1)
        )
        forged = (
            RemoteStateStagingContract.create(
                producer_pass=contract.producer_pass,
                source_ir1_id=contract.source_ir1_id,
                source_state_access_ref=contract.source_state_access_ref,
                destination_rank=1,
                pair_route_ref=contract.pair_route_ref,
            ),
            RemoteStateStagingContract.create(
                producer_pass=contract.producer_pass,
                source_ir1_id=contract.source_ir1_id,
                source_state_access_ref=contract.source_state_access_ref,
                destination_rank=0,
                pair_route_ref=reverse_route.id,
            ),
            RemoteStateStagingContract.create(
                producer_pass=contract.producer_pass,
                source_ir1_id=contract.source_ir1_id,
                source_state_access_ref="unknown_access",
                destination_rank=0,
                pair_route_ref=contract.pair_route_ref,
            ),
        )
        for item in forged:
            with self.subTest(contract=item):
                with self.assertRaises(SchemaError):
                    item.validate_against(ir1)
        with self.assertRaisesRegex(SchemaError, "unstable artifact id"):
            replace(contract, id="forged").validate()
        with self.assertRaisesRegex(
            SchemaError, "differ from exact owner payloads"
        ):
            replace(candidate, ir2_integrated=True).validate_against(
                plan, source, Fixture.sequence
            )


if __name__ == "__main__":
    unittest.main()
