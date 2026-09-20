"""Source-bound EP2 remote router-parameter staging contracts.

This pass freezes the two owner-HBM-to-consumer decisions only. The contracts
remain deliberately non-executable until common IR-2 projection, scheduling,
GlobalAction and lowering support is added.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import SchemaError
from ..schema.ir0 import OpKind, StateAccessMode
from ..schema.moe_compile_sequence import MoeCompileSequence
from ..schema.state_transfer import RemoteStateStagingContract
from .moe_full_train_ep2_reverse_rank_plan import MoeEp2ReverseRankPlan
from .moe_full_train_ep_expert_reverse_ir1_source import (
    MoeEp2ExpertReverseIr1Candidate,
)


_PRODUCER_PASS = "moe_ep2_remote_state_staging_contracts"


@dataclass(frozen=True, slots=True)
class MoeEp2RemoteStateStagingCandidate:
    """Exactly two source contracts, without executable pipeline claims."""

    source_ir1_id: str
    contracts: tuple[RemoteStateStagingContract, ...]
    ir2_integrated: bool
    schedule_ready: bool
    lowering_ready: bool
    runtime_verified: bool

    def validate_against(
        self,
        plan: MoeEp2ReverseRankPlan,
        source: MoeEp2ExpertReverseIr1Candidate,
        sequence: MoeCompileSequence,
    ) -> None:
        if self != _derive(plan, source, sequence):
            raise SchemaError(
                "EP2 remote-state contracts differ from exact owner payloads",
                path="moe_ep2_remote_state_staging_candidate",
            )


def _derive(
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
) -> MoeEp2RemoteStateStagingCandidate:
    if type(plan) is not MoeEp2ReverseRankPlan:
        raise SchemaError("requires an EP2 reverse-rank plan", path="plan")
    if type(source) is not MoeEp2ExpertReverseIr1Candidate:
        raise SchemaError("requires an EP2 expert-reverse IR1", path="source")
    plan.validate_against(source, sequence)
    ir1 = source.physical_ir1
    if (
        plan.source_ir1_id != ir1.id
        or ir1.producer_pass != "moe_ep2_expert_reverse_ir1_candidate"
        or len(ir1.nodes) != 41
    ):
        raise SchemaError(
            "requires exact source-bound EP2 expert-reverse IR1",
            path="source.physical_ir1",
        )
    state_payloads = tuple(
        item for item in plan.remote_payloads
        if item.source_state_ref is not None
    )
    instance_id = source.source_ir0.instances[0].id
    expected_values = tuple(
        f"{instance_id}.layer{layer}.moe.router.weight.ep1"
        for layer in (0, 1)
    )
    if (
        tuple(item.value_ref for item in state_payloads) != expected_values
        or len(state_payloads) != 2
    ):
        raise SchemaError(
            "EP2 requires exactly two ordered remote router states",
            path="plan.remote_payloads",
        )
    declarations = {
        item.id: item for item in ir1.persistent_state_manifest.declarations
    }
    contracts = []
    for index, payload in enumerate(state_payloads):
        expected_consumer = f"{instance_id}.layer{index}.moe.router"
        empty_transport = (
            payload.existing_flow_ref,
            payload.existing_send_action_ref,
            payload.existing_recv_action_ref,
            payload.existing_wait_action_ref,
            payload.candidate_backward_flow_ref,
            payload.candidate_backward_send_action_ref,
            payload.candidate_backward_recv_action_ref,
            payload.candidate_backward_wait_action_ref,
        )
        if (
            payload.producer_node_ref is not None
            or payload.consumer_node_refs != (expected_consumer,)
            or (payload.source_rank, payload.destination_rank) != (1, 0)
            or (payload.source_die, payload.destination_die) != (1, 0)
            or payload.die_path != (1, 0)
            or any(item is not None for item in empty_transport)
        ):
            raise SchemaError(
                "remote router state differs from exact owner-to-consumer payload",
                path=f"plan.remote_payloads[{index}]",
            )
        declaration = declarations.get(payload.source_state_ref)
        accesses = tuple(
            access for access in ir1.state_accesses
            if access.state_ref == payload.source_state_ref
            and access.node_ref == expected_consumer
            and access.rank == payload.source_rank
            and access.mode is StateAccessMode.READ
        )
        node = next(
            (item for item in ir1.nodes if item.id == expected_consumer), None
        )
        if (
            declaration is None
            or len(accesses) != 1
            or declaration.identity.tensor_ref != payload.value_ref
            or declaration.tensor_bytes != payload.bytes
            or node is None
            or node.kind is not OpKind.MOE_ROUTER
        ):
            raise SchemaError(
                "remote router state lacks its exact access/value/byte source",
                path=f"plan.remote_payloads[{index}]",
            )
        contract = RemoteStateStagingContract.create(
            producer_pass=_PRODUCER_PASS,
            source_ir1_id=ir1.id,
            source_state_access_ref=accesses[0].id,
            destination_rank=payload.destination_rank,
            pair_route_ref=payload.route_ref,
        )
        contract.validate_against(
            ir1, f"remote_state_staging_contracts[{index}]"
        )
        contracts.append(contract)
    result = MoeEp2RemoteStateStagingCandidate(
        source_ir1_id=ir1.id,
        contracts=tuple(contracts),
        ir2_integrated=False,
        schedule_ready=False,
        lowering_ready=False,
        runtime_verified=False,
    )
    return result


def build_moe_ep2_remote_state_staging_candidate(
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
) -> MoeEp2RemoteStateStagingCandidate:
    result = _derive(plan, source, sequence)
    result.validate_against(plan, source, sequence)
    return result


__all__ = [
    "MoeEp2RemoteStateStagingCandidate",
    "build_moe_ep2_remote_state_staging_candidate",
]
