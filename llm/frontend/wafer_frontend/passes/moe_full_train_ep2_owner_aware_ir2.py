"""Exact owner-aware IR2 candidate for the EP2 dExpert1 handoff.

This pass closes only the canonical projection gap.  It keeps scheduling,
GlobalAction linking, native lowering, and runtime claims outside its scope.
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
    SemanticTaskKind,
    SyncContract,
    TensorSlice,
    canonical_intermediate_transfer_completion_event,
    canonical_intermediate_transfer_id,
    canonical_intermediate_transfer_region_id,
    canonical_intermediate_transfer_task_id,
)
from ..schema.moe_compile_sequence import MoeCompileSequence
from .moe_full_train_ep2_reverse_rank_plan import MoeEp2ReverseRankPlan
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
    """Source-recomputable owner projection, without scheduler/runtime claims."""

    source_ir1_id: str
    source_signed_plan_id: str
    source_signed_flow_ref: str
    transfer_ref: str
    owner_sites: tuple[tuple[str, int, int], ...]
    projection: IR2ProjectionResult
    schedule_ready: bool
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
    base: IntraDieDAG, tasks: tuple[SemanticTask, ...],
    *, transfer_value_ref: str, recv_id: str | None,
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
        if value_ref == transfer_value_ref and recv_id is not None:
            producers = (recv_id,)
        consumers = tuple(
            task.id for task in tasks if value_ref in task.read_values
        )
        result.append(replace(
            old, producer_tasks=producers, consumer_tasks=consumers,
        ))
    return tuple(result)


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
    payloads = tuple(
        item for item in plan.remote_payloads
        if item.value_ref == bridge.dexpert_value_ref
    )
    if len(payloads) != 1:
        raise SchemaError(
            "signed dExpert1 has no unique physical payload",
            path="plan.remote_payloads",
        )
    payload = payloads[0]
    if (
        payload.producer_node_ref != bridge.dexpert_value_ref.rsplit(
            ".dexpert1", 1
        )[0]
        or payload.consumer_node_refs != (bridge.expert_consumer_ref,)
        or payload.candidate_backward_flow_ref != bridge.backward_flow_ref
        or payload.die_path != (payload.source_die, payload.destination_die)
    ):
        raise SchemaError(
            "signed dExpert1 payload differs from exact owner route",
            path="plan.remote_payloads",
        )
    transfer_ref = canonical_intermediate_transfer_id(
        value_ref=payload.value_ref,
        producer_node_ref=payload.producer_node_ref,
        consumer_node_ref=payload.consumer_node_refs[0],
        pair_route_ref=payload.route_ref,
        source_rank=payload.source_rank,
        destination_rank=payload.destination_rank,
        signed_plan_ref=bridge.signed_plan.id,
        signed_flow_ref=bridge.backward_flow_ref,
        signed_send_action_ref=bridge.send_action_ref,
        signed_recv_action_ref=bridge.recv_action_ref,
        signed_wait_action_ref=bridge.wait_action_ref,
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
        signed_flow_ref=bridge.backward_flow_ref,
        signed_send_action_ref=bridge.send_action_ref,
        signed_recv_action_ref=bridge.recv_action_ref,
        signed_wait_action_ref=bridge.wait_action_ref,
    )
    origin.validate("intermediate_transfer")

    base = NaiveProjectToIR2().run(ir1, (), (), state_transfers=())
    dag_by_die = {dag.die_id: dag for dag in base.dags}
    source_dag = dag_by_die[payload.source_die]
    destination_dag = dag_by_die[payload.destination_die]
    source_compute = _ordinary_task(
        source_dag, payload.producer_node_ref, payload.source_rank
    )
    destination_compute = _ordinary_task(
        destination_dag, payload.consumer_node_refs[0],
        payload.destination_rank,
    )
    value = next(item for item in ir1.values if item.id == payload.value_ref)
    if prod(value.shape) * _BYTES[value.dtype] != payload.bytes:
        raise SchemaError(
            "dExpert1 payload bytes differ from IR1 value",
            path="plan.remote_payloads.bytes",
        )
    tensor_slice = TensorSlice(
        value.id, (0,) * len(value.shape), value.shape
    )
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
        op_kind=OpKind.P2P, member_id=None,
        flow_id=bridge.backward_flow_ref, chunk_id=None,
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
        op_kind=OpKind.P2P, member_id=None,
        flow_id=bridge.backward_flow_ref, chunk_id=None,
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
    flow_by_die = {
        die_id: SemanticFlow(
            id=bridge.backward_flow_ref,
            logical_channel=f"intermediate_transfer.{transfer_ref}",
            pair_route_ref=payload.route_ref,
            source_rank=payload.source_rank,
            destination_rank=payload.destination_rank,
            source_die=payload.source_die,
            destination_die=payload.destination_die,
            die_path=payload.die_path, tensor_slice=tensor_slice,
            bytes=payload.bytes, dtype=value.dtype,
            task_ids=((send.id,) if die_id == payload.source_die else (recv.id,)),
        )
        for die_id in payload.die_path
    }

    owner = {
        ir1.nodes[38].id: payload.source_rank,
        ir1.nodes[39].id: payload.source_rank,
        ir1.nodes[40].id: payload.destination_rank,
    }
    rebuilt = []
    for base_dag in base.dags:
        filtered = []
        for task in base_dag.tasks:
            task_origin = task.origin_ref
            if (
                isinstance(task_origin, OrdinaryNodeOrigin)
                and task_origin.op_id in owner
                and task_origin.rank != owner[task_origin.op_id]
            ):
                continue
            if task.id == destination_compute.id:
                obsolete = f"task.{payload.producer_node_ref}.rank.{payload.destination_rank}.comp"
                task = replace(
                    task,
                    deps=(wait.id, *tuple(
                        dependency for dependency in task.deps
                        if dependency != obsolete
                    )),
                )
                filtered.extend((recv, wait))
            filtered.append(task)
            if task.id == source_compute.id:
                filtered.append(send)
        tasks = tuple(filtered)
        kept_task_ids = {task.id for task in tasks}
        regions = []
        for region in base_dag.regions:
            kept = tuple(
                task_ref for task_ref in region.task_ids
                if task_ref in kept_task_ids
            )
            if not kept:
                continue
            rewritten = replace(region, task_ids=kept)
            if base_dag.die_id == payload.destination_die and (
                destination_compute.id in kept
            ):
                regions.append(IntraDieRegion(
                    id=canonical_intermediate_transfer_region_id(
                        transfer_ref, payload.destination_die
                    ),
                    fusion_plan_id=None,
                    standalone_collective_plan_id=None,
                    lowering=RegionLowering.STRICT_INTERMEDIATE_TRANSFER,
                    task_ids=(recv.id, wait.id),
                    intermediate_transfer_ref=transfer_ref,
                ))
            regions.append(rewritten)
            if base_dag.die_id == payload.source_die and (
                source_compute.id in kept
            ):
                regions.append(IntraDieRegion(
                    id=canonical_intermediate_transfer_region_id(
                        transfer_ref, payload.source_die
                    ),
                    fusion_plan_id=None,
                    standalone_collective_plan_id=None,
                    lowering=RegionLowering.STRICT_INTERMEDIATE_TRANSFER,
                    task_ids=(send.id,),
                    intermediate_transfer_ref=transfer_ref,
                ))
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
            (*base_dag.flows, flow_by_die[base_dag.die_id]),
            key=lambda flow: next(
                index for index, task in enumerate(tasks)
                if task.id == flow.task_ids[0]
            ),
        ))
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
                base_dag, tasks, transfer_value_ref=value.id,
                recv_id=(
                    recv.id if base_dag.die_id == payload.destination_die
                    else None
                ),
            ),
            flows=flows,
            regions=tuple(regions),
            source_state_manifest_id=base_dag.source_state_manifest_id,
            state_access_ids=base_dag.state_access_ids,
            state_staging_values=base_dag.state_staging_values,
            state_transfer_ids=base_dag.state_transfer_ids,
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
        dp_gradient_plan_id=base.dp_gradient_plan_id,
        dp_sync_refs=base.dp_sync_refs,
    )
    projection.validate_against(ir1, (), ())
    owner_sites = (
        (ir1.nodes[38].id, payload.source_rank, payload.source_die),
        (ir1.nodes[39].id, payload.source_rank, payload.source_die),
        (ir1.nodes[40].id, payload.destination_rank, payload.destination_die),
    )
    return MoeEp2OwnerAwareIr2Candidate(
        source_ir1_id=ir1.id,
        source_signed_plan_id=bridge.signed_plan.id,
        source_signed_flow_ref=bridge.backward_flow_ref,
        transfer_ref=transfer_ref,
        owner_sites=owner_sites,
        projection=projection,
        schedule_ready=False,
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
