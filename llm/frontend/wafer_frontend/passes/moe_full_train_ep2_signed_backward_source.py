"""Bind the EP2 pre-dispatch dExpert transport to a real shared producer.

This is the source-closed bridge immediately before native lowering.  It
re-signs one existing P2 layer plan so the remote BACKWARD_GRADIENT send is
dominated by the early score-weight backward action, and binds that action's
shared dCombined import to the actual full-model residual-backward producer.
It intentionally does not claim a linked program or runtime execution.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import SchemaError
from ..schema.flexible_moe import (
    FlexibleMoeExecutablePlan,
    MoeRectActionKind,
    MoeRectFlowStage,
    MoeRectSignedTop1TrainSource,
)
from ..schema.ir0 import OpKind
from ..schema.moe_compile_sequence import MoeCompileSequence
from .flexible_moe import compile_flexible_moe_signed_top1_train_source
from .moe_full_train_ep2_reverse_rank_plan import MoeEp2ReverseRankPlan
from .moe_full_train_ep_expert_reverse_ir1_source import (
    MoeEp2ExpertReverseIr1Candidate,
)
from .moe_full_train_router_score_source import (
    MoeTrainableSignedRouterRequirements,
)


@dataclass(frozen=True, slots=True)
class MoeEp2SignedBackwardSource:
    source_ir1_id: str
    source_sequence_id: str
    source_router_requirement_id: str
    step: int
    layer: int
    dcombined_value_ref: str
    dcombined_producer_ref: str
    dexpert_value_ref: str
    expert_consumer_ref: str
    signed_source: MoeRectSignedTop1TrainSource
    signed_plan: FlexibleMoeExecutablePlan
    backward_flow_ref: str
    early_score_action_ref: str
    send_action_ref: str
    recv_action_ref: str
    wait_action_ref: str

    def validate_against(
        self,
        plan: MoeEp2ReverseRankPlan,
        source: MoeEp2ExpertReverseIr1Candidate,
        sequence: MoeCompileSequence,
        router: MoeTrainableSignedRouterRequirements,
    ) -> None:
        if self != _derive(plan, source, sequence, router):
            raise SchemaError(
                "EP2 signed backward source differs from full-model/P2 source",
                path="moe_ep2_signed_backward_source",
            )


def _one_action(actions, kind, *, rank: int, flow_ref: str | None = None):
    matches = tuple(
        action for action in actions
        if action.kind is kind and action.rank == rank
        and (flow_ref is None or action.flow_ref == flow_ref)
    )
    if len(matches) != 1:
        raise SchemaError(
            "signed EP2 plan lacks one exact action",
            path=f"signed_plan.{kind.value}",
        )
    return matches[0]


def _derive(
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2SignedBackwardSource:
    plan.validate_against(source, sequence)
    router.validate_against(sequence)
    graph = source.source_ir0
    graph.validate("moe_ep2_signed_backward_source.source_ir0")
    if graph.instances[0].parallel.ep != 2:
        raise SchemaError("signed backward source requires EP2", path="source")

    missing = tuple(item for item in plan.remote_payloads
                    if item.lacks_source_bound_transport)
    gradients = tuple(item for item in missing
                      if item.producer_node_ref is not None
                      and ".combine.dexpert" in item.value_ref)
    if len(gradients) != 1:
        raise SchemaError(
            "EP2 source needs one unbound remote dExpert payload",
            path="plan.remote_payloads",
        )
    gradient = gradients[0]
    consumer = tuple(gradient.consumer_node_refs)
    if (gradient.source_rank, gradient.destination_rank) != (0, 1) or len(consumer) != 1:
        raise SchemaError("remote dExpert must target its unique expert owner",
                          path="plan.remote_payloads")

    combine = next((node for node in graph.nodes
                    if node.id == gradient.producer_node_ref), None)
    expert = next((node for node in graph.nodes if node.id == consumer[0]), None)
    if (combine is None or combine.kind is not OpKind.MOE_COMBINE_BACKWARD
            or expert is None or expert.kind is not OpKind.MOE_EXPERT_BACKWARD
            or expert.workload.expert != 1
            or gradient.value_ref not in combine.outputs
            or gradient.value_ref not in expert.inputs):
        raise SchemaError("remote dExpert is not the true combine-to-expert edge",
                          path="source.nodes")
    step, layer = combine.workload.step, combine.workload.layer
    if (step not in (0, 1) or layer != 1
            or expert.workload.step != step or expert.workload.layer != layer):
        raise SchemaError("bounded bridge requires layer1 of training step0/step1",
                          path="source.nodes")

    dcombined_ref = combine.inputs[-1]
    values = {value.id: value for value in graph.values}
    dcombined = values.get(dcombined_ref)
    producer = (None if dcombined is None else dcombined.producer)
    producer_node = next((node for node in graph.nodes if node.id == producer), None)
    if (dcombined is None or producer_node is None
            or producer_node.kind is not OpKind.RESIDUAL_BACKWARD
            or dcombined_ref not in producer_node.outputs
            or dcombined_ref not in combine.inputs):
        raise SchemaError("shared dCombined lacks its real residual-backward producer",
                          path="source.values")

    unit = next((unit for unit in sequence.units
                 if (unit.step, unit.layer) == (step, layer)), None)
    route_path = next((path for path in router.paths
                       if (path.step, path.layer, path.source_rank)
                       == (step, layer, 0)), None)
    if unit is None or route_path is None:
        raise SchemaError("signed source lacks exact P2 layer/router unit",
                          path="sequence")
    signed_source = MoeRectSignedTop1TrainSource.create(
        unit.spec,
        dynamic_case_ref=router.dynamic_score_case_ref,
        shared_dcombined_producer_ref=producer_node.id,
        shared_full_model_manifest_ref=source.physical_ir1.id,
    )
    signed_plan = compile_flexible_moe_signed_top1_train_source(
        unit.spec, signed_source,
    )
    flows = tuple(flow for flow in signed_plan.flows
                  if flow.stage is MoeRectFlowStage.BACKWARD_GRADIENT
                  and flow.source_rank == 0 and flow.destination_rank == 1
                  and flow.logical_bytes == gradient.bytes)
    if len(flows) != 1 or flows[0].id != gradient.candidate_backward_flow_ref:
        raise SchemaError("signed plan changed the physical dExpert flow",
                          path="signed_plan.flows")
    flow = flows[0]
    early = _one_action(signed_plan.actions,
                        MoeRectActionKind.SCORE_WEIGHT_BACKWARD_PRE_DISPATCH,
                        rank=0)
    shared = _one_action(signed_plan.actions,
                         MoeRectActionKind.SHARED_DCOMBINED_IMPORT, rank=0)
    send = _one_action(signed_plan.actions, MoeRectActionKind.SEND,
                       rank=0, flow_ref=flow.id)
    recv = _one_action(signed_plan.actions, MoeRectActionKind.RECV,
                       rank=1, flow_ref=flow.id)
    wait = _one_action(signed_plan.actions, MoeRectActionKind.WAIT,
                       rank=1, flow_ref=flow.id)
    if (set(early.deps) != {shared.id, route_path.weighted_combine_action_ref}
            or early.id not in send.deps
            or route_path.weighted_combine_action_ref in send.deps
            or not {send.id, recv.id}.issubset(wait.deps)):
        raise SchemaError("signed dExpert transport lacks pre-dispatch causal order",
                          path="signed_plan.actions")

    return MoeEp2SignedBackwardSource(
        source.physical_ir1.id,
        sequence.id,
        router.id,
        step,
        layer,
        dcombined_ref,
        producer_node.id,
        gradient.value_ref,
        expert.id,
        signed_source,
        signed_plan,
        flow.id,
        early.id,
        send.id,
        recv.id,
        wait.id,
    )


def build_moe_ep2_signed_backward_source(
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2SignedBackwardSource:
    result = _derive(plan, source, sequence, router)
    result.validate_against(plan, source, sequence, router)
    return result


__all__ = ["MoeEp2SignedBackwardSource",
           "build_moe_ep2_signed_backward_source"]
