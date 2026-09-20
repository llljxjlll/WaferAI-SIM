"""Exact owner-aware IR2 candidate for all produced EP2 remote payloads.

The pass projects every ordinary IR-1 node to its one physical EP owner and
materializes typed SEND/RECV/WAIT transport for produced values and remote
router parameters.  The result is schedule-ready; GlobalAction linking, native
lowering, and runtime claims remain outside this pass.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from ..errors import SchemaError
from ..policies.naive_project_to_ir2 import NaiveProjectToIR2
from ..schema.common import DType
from ..schema.ir0 import OpKind
from ..schema.ir2 import (
    IR2ProjectionResult,
    IntraDieDAG,
    IntraDieRegion,
    IntraDieValue,
    IntermediateTransferOrigin,
    OrdinaryNodeOrigin,
    OriginKind,
    RegionLowering,
    SemanticFlow,
    SemanticTask,
    StateIoOrigin,
    StateStagingValue,
    StateTransferOrigin,
    SemanticTaskKind,
    SyncContract,
    TensorSlice,
    canonical_intermediate_transfer_completion_event,
    canonical_intermediate_transfer_flow_id,
    canonical_intermediate_transfer_id,
    canonical_intermediate_transfer_region_id,
    canonical_intermediate_transfer_task_id,
    canonical_state_staging_value_id,
    canonical_state_transfer_completion_event,
    canonical_state_transfer_flow_id,
    canonical_state_transfer_payload_id,
    canonical_state_transfer_region_id,
    canonical_state_transfer_task_id,
)
from ..schema.moe_compile_sequence import MoeCompileSequence
from ..schema.state_transfer import RemoteStateStagingContract
from .moe_full_train_ep2_reverse_rank_plan import (
    MoeEp2RemotePayload,
    MoeEp2ReverseRankPlan,
)
from .moe_full_train_ep2_remote_state_staging import (
    build_moe_ep2_remote_state_staging_candidate,
)
from .moe_full_train_ep2_signed_backward_source import (
    MoeEp2SignedBackwardSource,
)
from .moe_full_train_ep_expert_reverse_ir1_source import (
    MoeEp2ExpertReverseIr1Candidate,
)
from .moe_full_train_router_score_source import (
    MoeTrainableSignedRouterRequirements,
)

_BYTES = {DType.FP16: 2, DType.FP32: 4, DType.INT32: 4}
_PRODUCER_PASS = "moe_ep2_owner_aware_project_to_ir2"


@dataclass(frozen=True, slots=True)
class MoeEp2OwnerAwareIr2Candidate:
    """Source-recomputable owner projection with explicit readiness claims."""

    source_ir1_id: str
    source_signed_plan_id: str
    source_signed_flow_ref: str
    transfer_ref: str
    transfer_refs: tuple[str, ...]
    owner_sites: tuple[tuple[str, int, int], ...]
    remote_state_staging_refs: tuple[str, ...]
    missing_typed_remote_state_admission: tuple[str, ...]
    projection: IR2ProjectionResult
    schedule_ready: bool
    lowering_ready: bool
    linked: bool
    runtime_verified: bool

    def validate_against(
        self,
        bridge: MoeEp2SignedBackwardSource,
        plan: MoeEp2ReverseRankPlan,
        source: MoeEp2ExpertReverseIr1Candidate,
        sequence: MoeCompileSequence,
        router: MoeTrainableSignedRouterRequirements,
    ) -> None:
        if self != _derive(bridge, plan, source, sequence, router):
            raise SchemaError(
                "EP2 owner-aware IR2 differs from exact source/signed transport",
                path="moe_ep2_owner_aware_ir2_candidate",
            )


@dataclass(frozen=True, slots=True)
class _RemoteStateSpec:
    contract: RemoteStateStagingContract
    payload: MoeEp2RemotePayload
    dma: SemanticTask
    staging: StateStagingValue
    flow_id: str
    send: SemanticTask
    recv: SemanticTask
    wait: SemanticTask
    flows: tuple[tuple[int, SemanticFlow], ...]


@dataclass(frozen=True, slots=True)
class _TransferSpec:
    payload: MoeEp2RemotePayload
    origin: IntermediateTransferOrigin
    flow_id: str
    send: SemanticTask
    recv: SemanticTask
    wait: SemanticTask
    transit: tuple[tuple[int, SemanticTask], ...]
    flows: tuple[tuple[int, SemanticFlow], ...]


def _ordinary_task(dag: IntraDieDAG, node_ref: str, rank: int) -> SemanticTask:
    matches = tuple(
        task for task in dag.tasks
        if isinstance(task.origin_ref, OrdinaryNodeOrigin)
        and (task.origin_ref.op_id, task.origin_ref.rank) == (node_ref, rank)
    )
    if len(matches) != 1:
        raise SchemaError(
            "EP2 owner endpoint lacks one ordinary task",
            path=f"projection.die{dag.die_id}.{node_ref}",
        )
    return matches[0]


def _rebuild_values(
    base: IntraDieDAG,
    tasks: tuple[SemanticTask, ...],
    *,
    recv_by_value: dict[str, str],
) -> tuple[IntraDieValue, ...]:
    task_ids = {task.id for task in tasks}
    metadata = {value.id: value for value in base.values}
    state_ids = {value.id for value in base.state_staging_values}
    swizzle_ids = {value.id for value in base.swizzle_values}
    ordered_ids = tuple(dict.fromkeys(
        value_ref
        for task in tasks
        for value_ref in task.read_values + task.write_values
        if value_ref not in state_ids and value_ref not in swizzle_ids
    ))
    result = []
    for value_ref in ordered_ids:
        old = metadata.get(value_ref)
        if old is None:
            raise SchemaError(
                "owner projection introduced an unknown local value",
                path=f"projection.values.{value_ref}",
            )
        producers = tuple(
            task_ref for task_ref in old.producer_tasks if task_ref in task_ids
        )
        if value_ref in recv_by_value:
            producers = (recv_by_value[value_ref],)
        consumers = tuple(
            task.id for task in tasks if value_ref in task.read_values
        )
        result.append(replace(
            old, producer_tasks=producers, consumer_tasks=consumers,
        ))
    return tuple(result)


def _signed_refs(
    payload: MoeEp2RemotePayload,
    bridge: MoeEp2SignedBackwardSource,
) -> tuple[str, str, str, str]:
    existing = (
        payload.existing_flow_ref,
        payload.existing_send_action_ref,
        payload.existing_recv_action_ref,
        payload.existing_wait_action_ref,
    )
    if all(item is not None for item in existing):
        return tuple(existing)  # type: ignore[return-value]
    if any(item is not None for item in existing):
        raise SchemaError(
            "produced payload has partial signed transport provenance",
            path=f"plan.remote_payloads.{payload.value_ref}",
        )
    candidate = (
        payload.candidate_backward_flow_ref,
        payload.candidate_backward_send_action_ref,
        payload.candidate_backward_recv_action_ref,
        payload.candidate_backward_wait_action_ref,
    )
    if (
        payload.value_ref != bridge.dexpert_value_ref
        or candidate[0] != bridge.backward_flow_ref
        or candidate[1:] == (None, None, None)
    ):
        raise SchemaError(
            "produced payload lacks exact signed transport provenance",
            path=f"plan.remote_payloads.{payload.value_ref}",
        )
    # Re-signing preserves the physical flow identity but may change action ids.
    return (
        bridge.backward_flow_ref,
        bridge.send_action_ref,
        bridge.recv_action_ref,
        bridge.wait_action_ref,
    )


def _build_transfer(
    payload: MoeEp2RemotePayload,
    *,
    bridge: MoeEp2SignedBackwardSource,
    ir1_values: dict[str, object],
    dag_by_die: dict[int, IntraDieDAG],
) -> _TransferSpec:
    if payload.producer_node_ref is None or payload.source_state_ref is not None:
        raise SchemaError(
            "intermediate transfer requires a produced IR1 value",
            path=f"plan.remote_payloads.{payload.value_ref}",
        )
    if not payload.consumer_node_refs:
        raise SchemaError(
            "produced payload lacks a remote consumer",
            path=f"plan.remote_payloads.{payload.value_ref}",
        )
    signed_flow, signed_send, signed_recv, signed_wait = _signed_refs(
        payload, bridge
    )
    transfer_ref = canonical_intermediate_transfer_id(
        value_ref=payload.value_ref,
        producer_node_ref=payload.producer_node_ref,
        consumer_node_ref=payload.consumer_node_refs[0],
        pair_route_ref=payload.route_ref,
        source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        signed_plan_ref=bridge.signed_plan.id,
        signed_flow_ref=signed_flow,
        signed_send_action_ref=signed_send,
        signed_recv_action_ref=signed_recv,
        signed_wait_action_ref=signed_wait,
    )
    origin = IntermediateTransferOrigin(
        kind=OriginKind.INTERMEDIATE_TRANSFER,
        transfer_ref=transfer_ref,
        value_ref=payload.value_ref,
        producer_node_ref=payload.producer_node_ref,
        consumer_node_ref=payload.consumer_node_refs[0],
        pair_route_ref=payload.route_ref,
        source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        signed_plan_ref=bridge.signed_plan.id,
        signed_flow_ref=signed_flow,
        signed_send_action_ref=signed_send,
        signed_recv_action_ref=signed_recv,
        signed_wait_action_ref=signed_wait,
    )
    origin.validate("intermediate_transfer")
    source_dag = dag_by_die[payload.source_die]
    destination_dag = dag_by_die[payload.destination_die]
    source_compute = _ordinary_task(
        source_dag, payload.producer_node_ref, payload.source_rank
    )
    destination_computes = tuple(
        _ordinary_task(destination_dag, consumer, payload.destination_rank)
        for consumer in payload.consumer_node_refs
    )
    value = ir1_values[payload.value_ref]
    if prod(value.shape) * _BYTES[value.dtype] != payload.bytes:
        raise SchemaError(
            "produced payload bytes differ from IR1 value",
            path=f"plan.remote_payloads.{payload.value_ref}.bytes",
        )
    tensor_slice = TensorSlice(
        value.id, (0,) * len(value.shape), value.shape
    )
    flow_id = canonical_intermediate_transfer_flow_id(transfer_ref)
    send_id = canonical_intermediate_transfer_task_id(
        transfer_ref, SemanticTaskKind.SEND, payload.source_die
    )
    recv_id = canonical_intermediate_transfer_task_id(
        transfer_ref, SemanticTaskKind.RECV, payload.destination_die
    )
    wait_id = canonical_intermediate_transfer_task_id(
        transfer_ref, SemanticTaskKind.WAIT, payload.destination_die
    )
    send = SemanticTask(
        id=send_id, kind=SemanticTaskKind.SEND, origin_ref=origin,
        region_id=canonical_intermediate_transfer_region_id(
            transfer_ref, payload.source_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=flow_id, chunk_id=None,
        collective_step=None, source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        tensor_slice=tensor_slice, bytes=payload.bytes, dtype=value.dtype,
        shape=value.shape, read_values=(value.id,), write_values=(),
        compute=None, reduction=None,
        sync=SyncContract(
            canonical_intermediate_transfer_completion_event(
                transfer_ref, SemanticTaskKind.SEND, payload.source_die
            ), None, None,
        ), deps=(source_compute.id,),
    )
    recv_event = canonical_intermediate_transfer_completion_event(
        transfer_ref, SemanticTaskKind.RECV, payload.destination_die
    )
    recv = SemanticTask(
        id=recv_id, kind=SemanticTaskKind.RECV, origin_ref=origin,
        region_id=canonical_intermediate_transfer_region_id(
            transfer_ref, payload.destination_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=flow_id, chunk_id=None,
        collective_step=None, source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        tensor_slice=tensor_slice, bytes=payload.bytes, dtype=value.dtype,
        shape=value.shape, read_values=(), write_values=(value.id,),
        compute=None, reduction=None,
        sync=SyncContract(recv_event, None, None), deps=(),
    )
    wait = SemanticTask(
        id=wait_id, kind=SemanticTaskKind.WAIT, origin_ref=origin,
        region_id=canonical_intermediate_transfer_region_id(
            transfer_ref, payload.destination_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=None, chunk_id=None,
        collective_step=None, source_rank=None, destination_rank=None,
        tensor_slice=None, bytes=0, dtype=None, shape=(), read_values=(),
        write_values=(), compute=None, reduction=None,
        sync=SyncContract(
            canonical_intermediate_transfer_completion_event(
                transfer_ref, SemanticTaskKind.WAIT, payload.destination_die
            ), recv_event, None,
        ), deps=(recv.id,),
    )
    transit = tuple(
        (
            die_id,
            SemanticTask(
                id=canonical_intermediate_transfer_task_id(
                    transfer_ref, SemanticTaskKind.TRANSIT, die_id
                ),
                kind=SemanticTaskKind.TRANSIT, origin_ref=origin,
                region_id=canonical_intermediate_transfer_region_id(
                    transfer_ref, die_id
                ),
                op_kind=OpKind.P2P, member_id=None, flow_id=flow_id,
                chunk_id=None, collective_step=None,
                source_rank=payload.source_rank,
                destination_rank=payload.destination_rank,
                tensor_slice=tensor_slice, bytes=payload.bytes,
                dtype=value.dtype, shape=value.shape, read_values=(),
                write_values=(), compute=None, reduction=None,
                sync=SyncContract(
                    canonical_intermediate_transfer_completion_event(
                        transfer_ref, SemanticTaskKind.TRANSIT, die_id
                    ), None, None,
                ), deps=(),
            ),
        )
        for die_id in payload.die_path[1:-1]
    )
    task_by_die = {
        payload.source_die: send,
        payload.destination_die: recv,
        **dict(transit),
    }
    flows = tuple(
        (
            die_id,
            SemanticFlow(
                id=flow_id,
                logical_channel=f"intermediate_transfer.{transfer_ref}",
                pair_route_ref=payload.route_ref,
                source_rank=payload.source_rank,
                destination_rank=payload.destination_rank,
                source_die=payload.source_die,
                destination_die=payload.destination_die,
                die_path=payload.die_path, tensor_slice=tensor_slice,
                bytes=payload.bytes, dtype=value.dtype,
                task_ids=(task_by_die[die_id].id,),
            ),
        )
        for die_id in payload.die_path
    )
    # Resolve here so a malformed grouped payload fails before DAG mutation.
    if len({task.id for task in destination_computes}) != len(
        payload.consumer_node_refs
    ):
        raise SchemaError(
            "produced payload remote consumers are not unique",
            path=f"plan.remote_payloads.{payload.value_ref}",
        )
    return _TransferSpec(
        payload, origin, flow_id, send, recv, wait, transit, flows
    )


def _build_remote_state(
    contract: RemoteStateStagingContract,
    payload: MoeEp2RemotePayload,
    *,
    ir1,
    dag_by_die: dict[int, IntraDieDAG],
) -> _RemoteStateSpec:
    contract.validate_against(ir1)
    accesses = {item.id: item for item in ir1.state_accesses}
    declarations = {
        item.id: item for item in ir1.persistent_state_manifest.declarations
    }
    access = accesses[contract.source_state_access_ref]
    declaration = declarations[access.state_ref]
    if (
        payload.source_state_ref != access.state_ref
        or payload.value_ref != declaration.identity.tensor_ref
        or payload.consumer_node_refs != (access.node_ref,)
        or payload.source_rank != access.rank
        or payload.destination_rank != contract.destination_rank
        or payload.route_ref != contract.pair_route_ref
        or payload.bytes != declaration.tensor_bytes
        or payload.die_path != (payload.source_die, payload.destination_die)
    ):
        raise SchemaError(
            "remote state contract differs from its exact EP2 payload",
            path=f"remote_state_stagings.{contract.id}",
        )
    source_dag = dag_by_die[payload.source_die]
    dma_matches = tuple(
        task for task in source_dag.tasks
        if isinstance(task.origin_ref, StateIoOrigin)
        and task.origin_ref.state_access_ref == access.id
        and task.kind is SemanticTaskKind.DMA_IN
    )
    staging_id = canonical_state_staging_value_id(access.id)
    staging_matches = tuple(
        value for value in source_dag.state_staging_values
        if value.id == staging_id
    )
    if len(dma_matches) != 1 or len(staging_matches) != 1:
        raise SchemaError(
            "remote owner lacks one canonical HBM DMA/staging value",
            path=f"remote_state_stagings.{contract.id}",
        )
    old_dma = dma_matches[0]
    old_staging = staging_matches[0]
    value = next(item for item in ir1.values if item.id == payload.value_ref)
    shape = declaration.shape
    source_slice = TensorSlice(staging_id, (0,) * len(shape), shape)
    logical_slice = TensorSlice(
        canonical_state_transfer_payload_id(contract.id),
        (0,) * len(shape),
        shape,
    )
    destination_slice = TensorSlice(value.id, (0,) * len(shape), shape)
    flow_id = canonical_state_transfer_flow_id(contract.id)
    send_id = canonical_state_transfer_task_id(
        contract.id, SemanticTaskKind.SEND, payload.source_die
    )
    recv_id = canonical_state_transfer_task_id(
        contract.id, SemanticTaskKind.RECV, payload.destination_die
    )
    wait_id = canonical_state_transfer_task_id(
        contract.id, SemanticTaskKind.WAIT, payload.destination_die
    )
    dma = replace(
        old_dma,
        deps=(),
        dma=replace(old_dma.dma, access_task_refs=(send_id,)),
    )
    source_origin = StateTransferOrigin(
        OriginKind.STATE_TRANSFER, contract.id, payload.source_rank
    )
    destination_origin = StateTransferOrigin(
        OriginKind.STATE_TRANSFER, contract.id, payload.destination_rank
    )
    send = SemanticTask(
        id=send_id, kind=SemanticTaskKind.SEND, origin_ref=source_origin,
        region_id=canonical_state_transfer_region_id(
            contract.id, payload.source_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=flow_id, chunk_id=None,
        collective_step=None, source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        tensor_slice=source_slice, bytes=payload.bytes,
        dtype=declaration.dtype, shape=shape,
        read_values=(staging_id,), write_values=(), compute=None,
        reduction=None,
        sync=SyncContract(
            canonical_state_transfer_completion_event(
                contract.id, SemanticTaskKind.SEND, payload.source_die
            ), None, None,
        ),
        deps=(dma.id,),
    )
    recv_event = canonical_state_transfer_completion_event(
        contract.id, SemanticTaskKind.RECV, payload.destination_die
    )
    recv = SemanticTask(
        id=recv_id, kind=SemanticTaskKind.RECV, origin_ref=destination_origin,
        region_id=canonical_state_transfer_region_id(
            contract.id, payload.destination_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=flow_id, chunk_id=None,
        collective_step=None, source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        tensor_slice=destination_slice, bytes=payload.bytes,
        dtype=declaration.dtype, shape=shape,
        read_values=(), write_values=(value.id,), compute=None,
        reduction=None, sync=SyncContract(recv_event, None, None), deps=(),
    )
    wait = SemanticTask(
        id=wait_id, kind=SemanticTaskKind.WAIT, origin_ref=destination_origin,
        region_id=canonical_state_transfer_region_id(
            contract.id, payload.destination_die
        ),
        op_kind=OpKind.P2P, member_id=None, flow_id=None, chunk_id=None,
        collective_step=None, source_rank=None, destination_rank=None,
        tensor_slice=None, bytes=0, dtype=None, shape=(),
        read_values=(), write_values=(), compute=None, reduction=None,
        sync=SyncContract(
            canonical_state_transfer_completion_event(
                contract.id, SemanticTaskKind.WAIT, payload.destination_die
            ), recv_event, None,
        ),
        deps=(recv.id,),
    )
    staging = replace(
        old_staging,
        producer_tasks=(dma.id,),
        consumer_tasks=(send.id,),
    )
    flows = tuple(
        (
            die_id,
            SemanticFlow(
                id=flow_id,
                logical_channel=f"remote_state_staging.{contract.id}",
                pair_route_ref=contract.pair_route_ref,
                source_rank=payload.source_rank,
                destination_rank=payload.destination_rank,
                source_die=payload.source_die,
                destination_die=payload.destination_die,
                die_path=payload.die_path,
                tensor_slice=logical_slice,
                bytes=payload.bytes,
                dtype=declaration.dtype,
                task_ids=((send.id,) if die_id == payload.source_die
                          else (recv.id,)),
            ),
        )
        for die_id in payload.die_path
    )
    return _RemoteStateSpec(
        contract, payload, dma, staging, flow_id, send, recv, wait, flows
    )


def _derive(
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2OwnerAwareIr2Candidate:
    bridge.validate_against(plan, source, sequence, router)
    ir1 = source.physical_ir1
    if (
        ir1.producer_pass != "moe_ep2_expert_reverse_ir1_candidate"
        or len(ir1.nodes) != 41
        or tuple(node.kind for node in ir1.nodes[38:]) != (
            OpKind.MOE_COMBINE_BACKWARD,
            OpKind.MOE_EXPERT_BACKWARD,
            OpKind.MOE_EXPERT_BACKWARD,
        )
    ):
        raise SchemaError(
            "owner projection requires exact EP2 expert reverse IR1",
            path="source.physical_ir1",
        )
    if (
        len(plan.node_ranks) != len(ir1.nodes)
        or tuple(item.node_ref for item in plan.node_ranks)
        != tuple(node.id for node in ir1.nodes)
        or len({item.node_ref for item in plan.node_ranks}) != len(ir1.nodes)
    ):
        raise SchemaError(
            "owner projection requires one ordered owner for every IR1 node",
            path="plan.node_ranks",
        )
    owner = {
        item.node_ref: (item.rank, item.die_id) for item in plan.node_ranks
    }
    produced = tuple(
        payload for payload in plan.remote_payloads
        if payload.producer_node_ref is not None
        and payload.source_state_ref is None
    )
    remote_state = tuple(
        payload for payload in plan.remote_payloads
        if payload.producer_node_ref is None
        and payload.source_state_ref is not None
    )
    if (
        len(produced) != 5
        or len(remote_state) != 2
        or len(plan.remote_payloads) != 7
        or any(
            payload.producer_node_ref is None
            == (payload.source_state_ref is None)
            for payload in plan.remote_payloads
        )
    ):
        raise SchemaError(
            "EP2 owner projection requires five produced and two state payloads",
            path="plan.remote_payloads",
        )
    if any(".router.weight." not in payload.value_ref for payload in remote_state):
        raise SchemaError(
            "untyped remote state gap must be the two router weights",
            path="plan.remote_payloads",
        )

    base = NaiveProjectToIR2().run(ir1, (), (), state_transfers=())
    dag_by_die = {dag.die_id: dag for dag in base.dags}
    ir1_values = {value.id: value for value in ir1.values}
    remote_candidate = build_moe_ep2_remote_state_staging_candidate(
        plan, source, sequence
    )
    access_by_id = {item.id: item for item in ir1.state_accesses}
    remote_contracts = tuple(sorted(
        remote_candidate.contracts,
        key=lambda item: (
            item.source_state_access_ref,
            item.destination_rank,
            item.pair_route_ref,
            item.id,
        ),
    ))
    remote_specs = tuple(
        _build_remote_state(
            contract,
            next(
                payload for payload in remote_state
                if payload.source_state_ref
                == access_by_id[contract.source_state_access_ref].state_ref
            ),
            ir1=ir1,
            dag_by_die=dag_by_die,
        )
        for contract in remote_contracts
    )
    if len(remote_specs) != 2:
        raise SchemaError(
            "owner projection requires two typed remote-state stagings",
            path="remote_state_stagings",
        )
    transfers = tuple(
        _build_transfer(
            payload, bridge=bridge, ir1_values=ir1_values,
            dag_by_die=dag_by_die,
        )
        for payload in produced
    )
    if len({item.origin.transfer_ref for item in transfers}) != 5:
        raise SchemaError(
            "produced payload transfer identities are not unique",
            path="plan.remote_payloads",
        )
    if len({item.flow_id for item in transfers}) != 5:
        raise SchemaError(
            "produced payload IR2 flow identities are not unique",
            path="plan.remote_payloads",
        )

    pre_by_task: dict[str, list[SemanticTask]] = {}
    post_by_task: dict[str, list[SemanticTask]] = {}
    consumer_waits: dict[str, list[str]] = {}
    recv_by_die_value: dict[int, dict[str, str]] = {}
    transfer_tasks_by_die: dict[int, list[SemanticTask]] = {}
    transfer_flows_by_die: dict[int, list[SemanticFlow]] = {}
    dma_replacements = {item.dma.id: item.dma for item in remote_specs}
    remote_staging_by_id = {
        item.staging.id: item.staging for item in remote_specs
    }
    for item in remote_specs:
        payload = item.payload
        post_by_task.setdefault(item.dma.id, []).append(item.send)
        destination = _ordinary_task(
            dag_by_die[payload.destination_die],
            payload.consumer_node_refs[0],
            payload.destination_rank,
        )
        pre_by_task.setdefault(destination.id, []).extend(
            (item.recv, item.wait)
        )
        consumer_waits.setdefault(destination.id, []).append(item.wait.id)
        recv_by_die_value.setdefault(payload.destination_die, {})[
            payload.value_ref
        ] = item.recv.id
        for die_id, task in (
            (payload.source_die, item.send),
            (payload.destination_die, item.recv),
            (payload.destination_die, item.wait),
        ):
            transfer_tasks_by_die.setdefault(die_id, []).append(task)
        for die_id, flow in item.flows:
            transfer_flows_by_die.setdefault(die_id, []).append(flow)
    for transfer in transfers:
        payload = transfer.payload
        source_compute = _ordinary_task(
            dag_by_die[payload.source_die],
            payload.producer_node_ref,
            payload.source_rank,
        )
        post_by_task.setdefault(source_compute.id, []).append(transfer.send)
        destination_dag = dag_by_die[payload.destination_die]
        pre_by_task.setdefault(
            _ordinary_task(
                destination_dag,
                payload.consumer_node_refs[0],
                payload.destination_rank,
            ).id,
            [],
        ).extend((transfer.recv, transfer.wait))
        for consumer_ref in payload.consumer_node_refs:
            consumer = _ordinary_task(
                destination_dag, consumer_ref, payload.destination_rank
            )
            consumer_waits.setdefault(consumer.id, []).append(transfer.wait.id)
        recv_by_die_value.setdefault(payload.destination_die, {})[
            payload.value_ref
        ] = transfer.recv.id
        for die_id, task in (
            (payload.source_die, transfer.send),
            (payload.destination_die, transfer.recv),
            (payload.destination_die, transfer.wait),
            *transfer.transit,
        ):
            transfer_tasks_by_die.setdefault(die_id, []).append(task)
        for die_id, flow in transfer.flows:
            transfer_flows_by_die.setdefault(die_id, []).append(flow)

    remote_source_die_by_access = {
        item.contract.source_state_access_ref: item.payload.source_die
        for item in remote_specs
    }
    rebuilt = []
    for base_dag in base.dags:
        filtered: list[SemanticTask] = []
        for task in base_dag.tasks:
            task = dma_replacements.get(task.id, task)
            task_origin = task.origin_ref
            if isinstance(task_origin, OrdinaryNodeOrigin):
                expected_rank, expected_die = owner[task_origin.op_id]
                if (
                    task_origin.rank != expected_rank
                    or base_dag.die_id != expected_die
                ):
                    continue
            if isinstance(task_origin, StateIoOrigin):
                expected_die = remote_source_die_by_access.get(
                    task_origin.state_access_ref
                )
                if expected_die is None:
                    _expected_rank, expected_die = owner[task_origin.node_ref]
                if base_dag.die_id != expected_die:
                    continue
            filtered.extend(pre_by_task.get(task.id, ()))
            waits = consumer_waits.get(task.id, ())
            if waits:
                obsolete = {
                    f"task.{transfer.payload.producer_node_ref}.rank."
                    f"{transfer.payload.destination_rank}.comp"
                    for transfer in transfers
                    if task.origin_ref.op_id
                    in transfer.payload.consumer_node_refs
                }
                remaining = tuple(
                    dependency for dependency in task.deps
                    if dependency not in obsolete
                )
                state_deps = tuple(
                    dependency for dependency in remaining
                    if dependency.startswith("task.state.")
                )
                graph_deps = tuple(
                    dependency for dependency in remaining
                    if dependency not in state_deps
                )
                task = replace(
                    task,
                    deps=tuple(dict.fromkeys((
                        *state_deps, *waits, *graph_deps,
                    ))),
                )
            filtered.append(task)
            filtered.extend(post_by_task.get(task.id, ()))
        for transfer in transfers:
            for die_id, transit in transfer.transit:
                if die_id == base_dag.die_id:
                    filtered.append(transit)
        node_order = {node.id: index for index, node in enumerate(ir1.nodes)}
        state_access_order = {
            access.id: index for index, access in enumerate(ir1.state_accesses)
        }

        def task_key(task: SemanticTask) -> tuple[int, int, int, int, int, int]:
            origin = task.origin_ref
            if isinstance(origin, StateIoOrigin):
                return (
                    node_order[origin.node_ref], origin.rank,
                    0 if task.kind is SemanticTaskKind.DMA_IN else 3,
                    0, state_access_order[origin.state_access_ref], 0,
                )
            if isinstance(origin, StateTransferOrigin):
                access = access_by_id[
                    next(
                        item.contract.source_state_access_ref
                        for item in remote_specs
                        if item.contract.id == origin.state_transfer_ref
                    )
                ]
                node_position = node_order[access.node_ref]
                phase = {
                    SemanticTaskKind.RECV: -2,
                    SemanticTaskKind.WAIT: -1,
                    SemanticTaskKind.SEND: 2,
                }[task.kind]
                return (
                    node_position, origin.rank,
                    0 if task.kind is not SemanticTaskKind.SEND else 2,
                    phase, state_access_order[access.id], 0,
                )
            if isinstance(origin, IntermediateTransferOrigin):
                if task.kind is SemanticTaskKind.SEND:
                    return (node_order[origin.producer_node_ref],
                            origin.source_rank, 2, 0, 0, 0)
                if task.kind is SemanticTaskKind.RECV:
                    return (node_order[origin.consumer_node_ref],
                            origin.destination_rank, 0, -2, 0, 0)
                if task.kind is SemanticTaskKind.WAIT:
                    return (node_order[origin.consumer_node_ref],
                            origin.destination_rank, 0, -1, 0, 0)
                return (len(ir1.nodes), origin.source_rank, 2, 0, 0,
                        base_dag.die_id)
            if isinstance(origin, OrdinaryNodeOrigin):
                return (node_order[origin.op_id], origin.rank, 1, 0, 0, 0)
            raise SchemaError(
                "owner-aware EP2 encountered an unsupported local task origin",
                path=f"projection.die{base_dag.die_id}.tasks",
            )

        tasks = tuple(sorted(filtered, key=task_key))
        kept_task_ids = {task.id for task in tasks}

        ordinary_regions: dict[str, IntraDieRegion] = {}
        region_by_task: dict[str, str] = {}
        for region in base_dag.regions:
            kept = tuple(
                task_ref for task_ref in region.task_ids
                if task_ref in kept_task_ids
            )
            if not kept:
                continue
            rewritten = replace(region, task_ids=kept)
            ordinary_regions[rewritten.id] = rewritten
            for task_ref in kept:
                region_by_task[task_ref] = rewritten.id
        transfer_regions: dict[str, IntraDieRegion] = {}
        for transfer in transfers:
            local = tuple(
                task for task in tasks
                if isinstance(task.origin_ref, IntermediateTransferOrigin)
                and task.origin_ref.transfer_ref == transfer.origin.transfer_ref
            )
            if not local:
                continue
            task_ids = tuple(task.id for task in local)
            region = IntraDieRegion(
                id=canonical_intermediate_transfer_region_id(
                    transfer.origin.transfer_ref, base_dag.die_id
                ),
                fusion_plan_id=None,
                standalone_collective_plan_id=None,
                lowering=RegionLowering.STRICT_INTERMEDIATE_TRANSFER,
                task_ids=task_ids,
                intermediate_transfer_ref=transfer.origin.transfer_ref,
            )
            transfer_regions[region.id] = region
            for task_id in task_ids:
                region_by_task[task_id] = region.id
        for item in remote_specs:
            local = tuple(
                task for task in tasks
                if isinstance(task.origin_ref, StateTransferOrigin)
                and task.origin_ref.state_transfer_ref == item.contract.id
            )
            if not local:
                continue
            task_ids = tuple(task.id for task in local)
            region = IntraDieRegion(
                id=canonical_state_transfer_region_id(
                    item.contract.id, base_dag.die_id
                ),
                fusion_plan_id=None,
                standalone_collective_plan_id=None,
                lowering=RegionLowering.STRICT_STATE_TRANSFER,
                task_ids=task_ids,
                state_transfer_ref=item.contract.id,
            )
            transfer_regions[region.id] = region
            for task_id in task_ids:
                region_by_task[task_id] = region.id
        regions = []
        seen_regions = set()
        all_regions = {**ordinary_regions, **transfer_regions}
        for task in tasks:
            region_id = region_by_task[task.id]
            if region_id not in seen_regions:
                regions.append(all_regions[region_id])
                seen_regions.add(region_id)

        local_ordinary = {
            task.origin_ref.op_id
            for task in tasks
            if isinstance(task.origin_ref, OrdinaryNodeOrigin)
        }
        ordinary_ids = tuple(
            node_ref for node_ref in base_dag.ordinary_node_ids
            if node_ref in local_ordinary
        )
        flows = tuple(sorted(
            (*base_dag.flows, *transfer_flows_by_die.get(base_dag.die_id, ())),
            key=lambda flow: next(
                index for index, task in enumerate(tasks)
                if task.id == flow.task_ids[0]
            ),
        ))
        actual_state_access_ids = {
            task.origin_ref.state_access_ref
            for task in tasks
            if isinstance(task.origin_ref, StateIoOrigin)
        }
        local_state_access_ids = tuple(
            access_ref for access_ref in base_dag.state_access_ids
            if access_ref in actual_state_access_ids
        )
        local_state_staging_values = tuple(
            remote_staging_by_id.get(
                value.id,
                replace(
                    value,
                    producer_tasks=tuple(
                        task_ref for task_ref in value.producer_tasks
                        if task_ref in kept_task_ids
                    ),
                    consumer_tasks=tuple(
                        task_ref for task_ref in value.consumer_tasks
                        if task_ref in kept_task_ids
                    ),
                ),
            )
            for value in base_dag.state_staging_values
            if value.id in remote_staging_by_id or any(
                task_ref in kept_task_ids
                for task_ref in value.producer_tasks + value.consumer_tasks
            )
        )
        rebuilt.append(IntraDieDAG.create(
            producer_pass=_PRODUCER_PASS,
            source_ir1_id=base_dag.source_ir1_id,
            die_id=base_dag.die_id,
            fusion_plan_ids=base_dag.fusion_plan_ids,
            standalone_collective_plan_ids=(
                base_dag.standalone_collective_plan_ids
            ),
            ordinary_node_ids=ordinary_ids,
            tasks=tasks,
            values=_rebuild_values(
                base_dag, tasks,
                recv_by_value=recv_by_die_value.get(base_dag.die_id, {}),
            ),
            flows=flows,
            regions=tuple(regions),
            source_state_manifest_id=base_dag.source_state_manifest_id,
            state_access_ids=local_state_access_ids,
            state_staging_values=local_state_staging_values,
            state_transfer_ids=base_dag.state_transfer_ids,
            remote_state_staging_ids=tuple(
                item.contract.id for item in remote_specs
                if base_dag.die_id in item.payload.die_path
            ),
            **({"swizzle_values": base_dag.swizzle_values}
               if base_dag.swizzle_values else {}),
            dp_gradient_plan_id=base_dag.dp_gradient_plan_id,
            dp_sync_refs=base_dag.dp_sync_refs,
        ))
    projection = IR2ProjectionResult.create(
        producer_pass=_PRODUCER_PASS,
        source_ir1_id=ir1.id,
        fusion_plan_ids=base.fusion_plan_ids,
        standalone_collective_plan_ids=base.standalone_collective_plan_ids,
        dags=tuple(rebuilt),
        source_state_manifest_id=base.source_state_manifest_id,
        state_transfers=base.state_transfers,
        remote_state_stagings=remote_contracts,
        dp_gradient_plan_id=base.dp_gradient_plan_id,
        dp_sync_refs=base.dp_sync_refs,
    )
    projection.validate_against(ir1, (), ())
    owner_sites = tuple(
        (item.node_ref, item.rank, item.die_id) for item in plan.node_ranks
    )
    transfer_refs = tuple(item.origin.transfer_ref for item in transfers)
    dexpert = next(
        item for item in transfers
        if item.payload.value_ref == bridge.dexpert_value_ref
    )
    return MoeEp2OwnerAwareIr2Candidate(
        source_ir1_id=ir1.id,
        source_signed_plan_id=bridge.signed_plan.id,
        source_signed_flow_ref=bridge.backward_flow_ref,
        transfer_ref=dexpert.origin.transfer_ref,
        transfer_refs=transfer_refs,
        owner_sites=owner_sites,
        remote_state_staging_refs=tuple(
            item.contract.id for item in remote_specs
        ),
        missing_typed_remote_state_admission=(),
        projection=projection,
        schedule_ready=True,
        lowering_ready=False,
        linked=False,
        runtime_verified=False,
    )


def build_moe_ep2_owner_aware_ir2_candidate(
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2OwnerAwareIr2Candidate:
    result = _derive(bridge, plan, source, sequence, router)
    result.validate_against(bridge, plan, source, sequence, router)
    return result


__all__ = [
    "MoeEp2OwnerAwareIr2Candidate",
    "build_moe_ep2_owner_aware_ir2_candidate",
]
