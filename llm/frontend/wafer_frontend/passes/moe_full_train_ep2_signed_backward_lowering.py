"""Typed EP2 lowering candidate for the source-bound remote dExpert1 edge.

This is the first physical bridge after the signed P2 source plan.  It binds
the real full-model dCombined value to a BufferABI, lowers the early router
score-weight backward action to public 0x28, and lowers its rank0->rank1
dExpert1 subview to SEND/RECV/WAIT records.  It deliberately stops before
expert-backward, optimizer, linking, or runtime execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from ..errors import SchemaError
from ..schema.artifact_manifest import (
    LINKED_PROGRAM_MANIFEST_SCHEMA_VERSION,
    AddressRelocation,
    BufferABI,
    CommandFragment,
    CoreFragmentStream,
    FragmentKind,
    ProgramSymbol,
    ProgramSymbolKind,
    RecordOpcode,
    RecordOperand,
    RelocatableRecord,
    RuntimeOperandField,
    RuntimeRelocation,
    RuntimeSymbol,
    RuntimeSymbolKind,
    SemanticOperandId,
)
from ..schema.common import DType, stable_artifact_id
from ..schema.flexible_moe import MoeRectActionKind, MoeRectFlowStage
from ..schema.global_action import LogicalCoreRef
from ..schema.ir0 import OpKind
from ..schema.ir2 import BufferOwnership, TensorSlice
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


_PASS = "moe_full_train_ep2_signed_backward_lowering_candidate"
_SCHEDULE = "moe_ep2.signed_backward.schedule"
_REGION = "moe_ep2.signed_backward.sram"
_DTYPE_BYTES = {DType.FP16: 2, DType.FP32: 4, DType.INT32: 4}


@dataclass(frozen=True, slots=True)
class MoeEp2SignedBackwardLoweringCandidate:
    source_ir1_id: str
    source_signed_plan_id: str
    source_signed_manifest_ref: str
    candidate_global_dag_id: str
    step: int
    layer: int
    dcombined_producer_ref: str
    shared_import_action_ref: str
    forward_weighted_action_ref: str
    source_return_value_refs: tuple[str, ...]
    source_dexpert_value_refs: tuple[str, ...]
    shared_dcombined_buffer: BufferABI
    route_buffer: BufferABI
    score_buffer: BufferABI
    return_buffer: BufferABI
    dscore_buffer: BufferABI
    dexpert_buffer: BufferABI
    dexpert1_send_buffer: BufferABI
    dexpert1_recv_buffer: BufferABI
    early_fragment: CommandFragment
    send_fragment: CommandFragment
    receive_fragment: CommandFragment
    action_dependencies: tuple[tuple[str, tuple[str, ...]], ...]
    full_training_complete: bool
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
                "EP2 signed backward lowering differs from exact source/BufferABI",
                path="moe_ep2_signed_backward_lowering_candidate",
            )


def _align(value: int, alignment: int = 64) -> int:
    return (value + alignment - 1) // alignment * alignment


def _abi(
    *,
    name: str,
    value_id: str,
    shape: tuple[int, ...],
    dtype: DType,
    core: LogicalCoreRef,
    offset: int,
    ownership: BufferOwnership,
    action_count: int,
    storage_id: str | None = None,
    alias_of: str | None = None,
    alignment_bytes: int = 64,
) -> BufferABI:
    size = prod(shape) * _DTYPE_BYTES[dtype]
    binding_id = f"{_PASS}.binding.{name}"
    semantic = {
        "schedule_id": _SCHEDULE,
        "binding_id": binding_id,
        "value_id": value_id,
        "logical_core": core,
        "region_ref": _REGION,
        "region_offset_bytes": offset,
        "size_bytes": size,
        "dtype": dtype,
        "ownership": ownership,
        "storage_id": storage_id or f"{_PASS}.storage.{name}",
        "alias_of": alias_of,
    }
    result = BufferABI(
        id=stable_artifact_id(
            "moe_ep2_signed_backward_buffer_abi",
            semantic,
            schema_version=LINKED_PROGRAM_MANIFEST_SCHEMA_VERSION,
        ),
        schedule_id=_SCHEDULE,
        binding_id=binding_id,
        value_id=value_id,
        logical_core=core,
        tensor_slice=TensorSlice(value_id, tuple(0 for _ in shape), shape),
        region_ref=_REGION,
        region_offset_bytes=offset,
        size_bytes=size,
        alignment_bytes=alignment_bytes,
        banks=(),
        storage_id=semantic["storage_id"],
        alias_of=alias_of,
        lifetime_start=0,
        lifetime_end_exclusive=max(1, action_count + 1),
        dtype=dtype,
        layout="moe_ep2_signed_backward_dense/v1",
        ownership=ownership,
    )
    result.validate(name)
    return result


def _program_symbol(abi: BufferABI) -> ProgramSymbol:
    return ProgramSymbol(
        stable_artifact_id(
            "moe_ep2_signed_backward_absolute",
            {"binding_id": abi.binding_id, "core": abi.logical_core},
            schema_version=LINKED_PROGRAM_MANIFEST_SCHEMA_VERSION,
        ),
        ProgramSymbolKind.ABSOLUTE_ADDRESS,
        abi.binding_id,
    )


def _runtime_symbol(kind: RuntimeSymbolKind, source_ref: str) -> RuntimeSymbol:
    return RuntimeSymbol(
        stable_artifact_id(
            "moe_ep2_signed_backward_runtime_symbol",
            {"kind": kind.value, "source_ref": source_ref},
            schema_version=LINKED_PROGRAM_MANIFEST_SCHEMA_VERSION,
        ),
        kind,
        source_ref,
    )


def _derive(
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2SignedBackwardLoweringCandidate:
    bridge.validate_against(plan, source, sequence, router)
    signed = bridge.signed_plan
    signed.validate_against_signed(
        next(unit.spec for unit in sequence.units
             if (unit.step, unit.layer) == (bridge.step, bridge.layer)),
        bridge.signed_source,
    )
    graph = source.source_ir0
    values = {item.id: item for item in graph.values}
    combine = next((item for item in graph.nodes
                    if item.id == values[bridge.dexpert_value_ref].producer), None)
    if (combine is None or combine.kind is not OpKind.MOE_COMBINE_BACKWARD
            or combine.inputs[-1] != bridge.dcombined_value_ref
            or tuple(combine.outputs[1:])[-1] != bridge.dexpert_value_ref
            or combine.workload.expert_count != 2):
        raise SchemaError("requires exact EP2 combine-backward source",
                          path="source.nodes")
    workload = combine.workload
    route_ref, score_ref = combine.inputs[:2]
    return_refs = tuple(combine.inputs[2:-1])
    dscore_ref = combine.outputs[0]
    dexpert_refs = tuple(combine.outputs[1:])
    if (len(return_refs) != 2 or len(dexpert_refs) != 2
            or bridge.dexpert_value_ref != dexpert_refs[1]
            or sum(prod(values[ref].shape) for ref in return_refs)
               != workload.token_count * workload.hidden_size
            or sum(prod(values[ref].shape) for ref in dexpert_refs)
               != workload.token_count * workload.hidden_size):
        raise SchemaError("EP2 expert tapes do not form exact packed router rows",
                          path="source.values")

    payload = next((item for item in plan.remote_payloads
                    if item.value_ref == bridge.dexpert_value_ref), None)
    flow = next((item for item in signed.flows
                 if item.id == bridge.backward_flow_ref), None)
    if (payload is None or flow is None
            or flow.stage is not MoeRectFlowStage.BACKWARD_GRADIENT
            or (flow.source_rank, flow.destination_rank) != (0, 1)
            or flow.logical_bytes != payload.bytes):
        raise SchemaError("signed dExpert1 flow differs from physical EP2 payload",
                          path="signed_plan.flows")
    actions = {item.id: item for item in signed.actions}
    early = actions[bridge.early_score_action_ref]
    shared_import = next((item for item in signed.actions
                          if item.kind is
                          MoeRectActionKind.SHARED_DCOMBINED_IMPORT), None)
    if shared_import is None or len(shared_import.deps) != 1:
        raise SchemaError("signed plan lacks exact shared import action",
                          path="signed_plan.actions")
    forward_weighted_ref = shared_import.deps[0]
    send = actions[bridge.send_action_ref]
    recv = actions[bridge.recv_action_ref]
    wait = actions[bridge.wait_action_ref]
    if (early.kind is not MoeRectActionKind.SCORE_WEIGHT_BACKWARD_PRE_DISPATCH
            or send.kind is not MoeRectActionKind.SEND
            or recv.kind is not MoeRectActionKind.RECV
            or wait.kind is not MoeRectActionKind.WAIT
            or set(early.deps) != {shared_import.id, forward_weighted_ref}
            or early.id not in send.deps
            or not {send.id, recv.id}.issubset(wait.deps)):
        raise SchemaError("signed action DAG lost early dExpert causality",
                          path="signed_plan.actions")
    candidate_dag_id = stable_artifact_id(
        "moe_ep2_signed_backward_global_action_candidate",
        {
            "source_ir1_id": source.physical_ir1.id,
            "source_signed_plan_id": signed.id,
            "dcombined_value_ref": bridge.dcombined_value_ref,
            "dcombined_producer_ref": bridge.dcombined_producer_ref,
            "dexpert_value_ref": bridge.dexpert_value_ref,
            "actions": tuple((item.id, item.deps)
                             for item in (early, send, recv, wait)),
        },
        schema_version=LINKED_PROGRAM_MANIFEST_SCHEMA_VERSION,
    )

    source_core = LogicalCoreRef(payload.source_die, 0)
    destination_core = LogicalCoreRef(payload.destination_die, 0)
    offset = 0
    route = _abi(name="route", value_id=route_ref,
                 shape=values[route_ref].shape, dtype=values[route_ref].dtype,
                 core=source_core, offset=offset,
                 ownership=BufferOwnership.BORROWED,
                 action_count=len(signed.actions))
    offset = _align(offset + route.size_bytes)
    score = _abi(name="score", value_id=score_ref,
                 shape=values[score_ref].shape, dtype=values[score_ref].dtype,
                 core=source_core, offset=offset,
                 ownership=BufferOwnership.BORROWED,
                 action_count=len(signed.actions))
    offset = _align(offset + score.size_bytes)
    returns = _abi(
        name="packed_returns",
        value_id=f"packed::{combine.id}.expert_returns",
        shape=(workload.token_count, workload.hidden_size),
        dtype=workload.expert_dtype, core=source_core, offset=offset,
        ownership=BufferOwnership.BORROWED,
        action_count=len(signed.actions),
    )
    offset = _align(offset + returns.size_bytes)
    dcombined_value = values[bridge.dcombined_value_ref]
    dcombined = _abi(
        name="shared_dcombined", value_id=dcombined_value.id,
        shape=dcombined_value.shape, dtype=dcombined_value.dtype,
        core=source_core, offset=offset, ownership=BufferOwnership.BORROWED,
        action_count=len(signed.actions),
    )
    offset = _align(offset + dcombined.size_bytes)
    dscore_value = values[dscore_ref]
    dscore = _abi(
        name="dscore", value_id=dscore_value.id, shape=dscore_value.shape,
        dtype=dscore_value.dtype, core=source_core, offset=offset,
        ownership=BufferOwnership.OWNED, action_count=len(signed.actions),
    )
    offset = _align(offset + dscore.size_bytes)
    dexpert = _abi(
        name="packed_dexpert", value_id=f"packed::{combine.id}.dexpert",
        shape=(workload.token_count, workload.hidden_size),
        dtype=workload.dexpert_dtype, core=source_core, offset=offset,
        ownership=BufferOwnership.OWNED, action_count=len(signed.actions),
    )
    dexpert1 = values[bridge.dexpert_value_ref]
    dexpert1_offset = dexpert.region_offset_bytes + (
        prod(values[dexpert_refs[0]].shape) * _DTYPE_BYTES[dexpert.dtype]
    )
    send_view = _abi(
        name="dexpert1_send", value_id=dexpert1.id, shape=dexpert1.shape,
        dtype=dexpert1.dtype, core=source_core, offset=dexpert1_offset,
        ownership=BufferOwnership.ALIASED, action_count=len(signed.actions),
        storage_id=dexpert.storage_id, alias_of=dexpert.binding_id,
        alignment_bytes=16,
    )
    recv_view = _abi(
        name="dexpert1_recv", value_id=dexpert1.id, shape=dexpert1.shape,
        dtype=dexpert1.dtype, core=destination_core, offset=0,
        ownership=BufferOwnership.OWNED, action_count=len(signed.actions),
    )
    if (dcombined.value_id != bridge.dcombined_value_ref
            or dcombined_value.producer != bridge.dcombined_producer_ref
            or send_view.size_bytes != payload.bytes
            or send_view.region_offset_bytes + send_view.size_bytes
               != dexpert.region_offset_bytes + dexpert.size_bytes):
        raise SchemaError("dCombined/dExpert BufferABI is not exact",
                          path="buffer_abi")

    early_buffers = (route, score, returns, dcombined, dscore, dexpert)
    early_symbols = tuple(_program_symbol(item) for item in early_buffers)
    early_fields = (
        SemanticOperandId.COMPUTE_ROUTE_TABLE_ADDRESS,
        SemanticOperandId.COMPUTE_INPUT_ADDRESS,
        SemanticOperandId.COMPUTE_DATA_ADDRESS,
        SemanticOperandId.COMPUTE_OUTPUT_ADDRESS,
        SemanticOperandId.COMPUTE_AUX_ADDRESS,
        SemanticOperandId.COMPUTE_ROUTER_DEXPERT_ADDRESS,
    )
    record = RelocatableRecord(early.id, RecordOpcode.MOE_SCORE_WEIGHT_BACKWARD, (
        *(RecordOperand.literal(name, value) for name, value in (
            ("route_datatype", 2), ("score_datatype", 1),
            ("expert_datatype", 1), ("upstream_datatype", 1),
            ("dscore_datatype", 1), ("dexpert_datatype", 1))),
        *(RecordOperand.address(name, field, symbol.id)
          for name, field, symbol in zip((
              "route_address", "score_address", "return_address",
              "dcombined_address", "dscore_address", "dexpert_address",
          ), early_fields, early_symbols, strict=True)),
        RecordOperand.literal("rank_rows", workload.token_count),
        RecordOperand.literal("hidden_size", workload.hidden_size),
        RecordOperand.literal("expert_count", workload.expert_count),
        RecordOperand.literal("route_bytes", workload.route_bytes),
    ))
    early_fragment = CommandFragment.create(
        producer_pass=_PASS, source_global_dag_id=candidate_dag_id,
        kind=FragmentKind.COARSE, claimed_action_ids=(early.id,),
        core_streams=(CoreFragmentStream(
            source_core, (record,), (),
            tuple(sorted((
                AddressRelocation(0, field, symbol.kind, symbol.id, 0)
                for field, symbol in zip(early_fields, early_symbols,
                                         strict=True)
            ), key=lambda item: (item.record_index, int(item.operand_id)))),
        ),), runtime_symbols=(),
        program_symbols=tuple(sorted(early_symbols, key=lambda item: item.id)),
        buffer_abi=tuple(sorted(early_buffers, key=lambda item: item.id)),
        state_abi=(),
    )
    early_fragment.validate("early_fragment")

    fsm = _runtime_symbol(RuntimeSymbolKind.DTE_FSM, flow.id)
    token = _runtime_symbol(RuntimeSymbolKind.DTE_TOKEN, recv.id)
    destination_peer = _runtime_symbol(
        RuntimeSymbolKind.RUNTIME_CORE, f"rank.{flow.destination_rank}")
    source_peer = _runtime_symbol(
        RuntimeSymbolKind.RUNTIME_CORE, f"rank.{flow.source_rank}")
    send_symbol = _program_symbol(send_view)
    recv_symbol = _program_symbol(recv_view)
    send_record = RelocatableRecord(send.id, RecordOpcode.DTE_SEND, (
        RecordOperand.literal("mode", 0),
        RecordOperand.literal("source_space", 0),
        RecordOperand.literal("completion", 1),
        RecordOperand.literal("datatype", 0),
        RecordOperand.literal("reduce_op", 0),
        RecordOperand.runtime("fsm_id", RuntimeOperandField.DTE_FSM, fsm.id),
        RecordOperand.literal("token", 0),
        RecordOperand.literal("length_bytes", flow.logical_bytes),
        RecordOperand.address("source_address", SemanticOperandId.SOURCE_ADDRESS,
                              send_symbol.id),
        RecordOperand.runtime("peer_core", RuntimeOperandField.PEER_CORE,
                              destination_peer.id),
        RecordOperand.literal("expected_sources", 0),
        RecordOperand.literal("tree_id", 0),
        RecordOperand.literal("group_id", 0),
        RecordOperand.literal("collective_id", 0),
        RecordOperand.literal("epoch", 0),
    ))
    send_fragment = CommandFragment.create(
        producer_pass=_PASS, source_global_dag_id=candidate_dag_id,
        kind=FragmentKind.MOE_TRANSFER, claimed_action_ids=(send.id,),
        core_streams=(CoreFragmentStream(
            source_core, (send_record,),
            (RuntimeRelocation(0, RuntimeOperandField.DTE_FSM, fsm.id),
             RuntimeRelocation(0, RuntimeOperandField.PEER_CORE,
                               destination_peer.id)),
            (AddressRelocation(0, SemanticOperandId.SOURCE_ADDRESS,
                               send_symbol.kind, send_symbol.id, 0),),
        ),),
        runtime_symbols=tuple(sorted((fsm, destination_peer),
                                     key=lambda item: item.id)),
        program_symbols=(send_symbol,), buffer_abi=(send_view,), state_abi=(),
    )
    send_fragment.validate("send_fragment")

    recv_record = RelocatableRecord(recv.id, RecordOpcode.DTE_RECV, (
        RecordOperand.literal("mode", 0),
        RecordOperand.literal("completion", 0),
        RecordOperand.literal("datatype", 0),
        RecordOperand.literal("reduce_op", 0),
        RecordOperand.runtime("fsm_id", RuntimeOperandField.DTE_FSM, fsm.id),
        RecordOperand.runtime("token", RuntimeOperandField.DTE_TOKEN, token.id),
        RecordOperand.literal("length_bytes", flow.logical_bytes),
        RecordOperand.address("destination_address",
                              SemanticOperandId.DESTINATION_ADDRESS,
                              recv_symbol.id),
        RecordOperand.runtime("peer_core", RuntimeOperandField.PEER_CORE,
                              source_peer.id),
        RecordOperand.literal("expected_sources", 0),
        RecordOperand.literal("tree_id", 0),
        RecordOperand.literal("group_id", 0),
        RecordOperand.literal("collective_id", 0),
        RecordOperand.literal("epoch", 0),
    ))
    wait_record = RelocatableRecord(wait.id, RecordOpcode.DTE_WAIT, (
        RecordOperand.runtime("token", RuntimeOperandField.DTE_TOKEN, token.id),
    ))
    receive_fragment = CommandFragment.create(
        producer_pass=_PASS, source_global_dag_id=candidate_dag_id,
        kind=FragmentKind.MOE_TRANSFER,
        claimed_action_ids=tuple(sorted((recv.id, wait.id))),
        core_streams=(CoreFragmentStream(
            destination_core, (recv_record, wait_record),
            (RuntimeRelocation(0, RuntimeOperandField.DTE_TOKEN, token.id),
             RuntimeRelocation(0, RuntimeOperandField.DTE_FSM, fsm.id),
             RuntimeRelocation(0, RuntimeOperandField.PEER_CORE, source_peer.id),
             RuntimeRelocation(1, RuntimeOperandField.DTE_TOKEN, token.id)),
            (AddressRelocation(0, SemanticOperandId.DESTINATION_ADDRESS,
                               recv_symbol.kind, recv_symbol.id, 0),),
        ),),
        runtime_symbols=tuple(sorted((fsm, token, source_peer),
                                     key=lambda item: item.id)),
        program_symbols=(recv_symbol,), buffer_abi=(recv_view,), state_abi=(),
    )
    receive_fragment.validate("receive_fragment")

    result = MoeEp2SignedBackwardLoweringCandidate(
        source.physical_ir1.id, signed.id,
        bridge.signed_source.shared_full_model_manifest_ref,
        candidate_dag_id, bridge.step, bridge.layer, bridge.dcombined_producer_ref,
        shared_import.id, forward_weighted_ref, return_refs, dexpert_refs, dcombined, route, score, returns, dscore,
        dexpert, send_view, recv_view, early_fragment, send_fragment,
        receive_fragment,
        tuple((item.id, item.deps) for item in (early, send, recv, wait)),
        False, False,
    )
    return result


def build_moe_ep2_signed_backward_lowering_candidate(
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2SignedBackwardLoweringCandidate:
    result = _derive(bridge, plan, source, sequence, router)
    result.validate_against(bridge, plan, source, sequence, router)
    return result


__all__ = [
    "MoeEp2SignedBackwardLoweringCandidate",
    "build_moe_ep2_signed_backward_lowering_candidate",
]
