"""Fail-closed canonical admission for the EP2 signed backward candidate.

R7 produces valid public records.  This pass recomputes the common IR2
projection and attempts canonical scheduling/GlobalAction construction, then
records every remaining source-derived gap.  It never fabricates a partial
canonical DAG or treats a validator-accepted but owner-duplicated projection
as executable evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..errors import SchemaError, UnsupportedFeatureError
from ..schema.global_action import (
    GLOBAL_ACTION_DAG_SCHEMA_VERSION,
    GLOBAL_ACTION_SCHEMA_VERSION,
)
from ..schema.ir2 import (
    INTRA_DIE_SCHEDULE_SET_SCHEMA_VERSION,
    IR2_PROJECTION_RESULT_SCHEMA_VERSION,
    OrdinaryNodeOrigin,
)
from ..schema.moe_compile_sequence import MoeCompileSequence
from ..policies.naive_intra_die import NaiveIntraDiePolicy
from ..policies.naive_project_to_ir2 import NaiveProjectToIR2
from .global_action import build_global_action_dag
from .moe_full_train_ep2_reverse_rank_plan import MoeEp2ReverseRankPlan
from .moe_full_train_ep2_signed_backward_lowering import (
    MoeEp2SignedBackwardLoweringCandidate,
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


class MoeEp2CanonicalGap(str, Enum):
    """Exact blockers between the R7 candidate and the canonical pipeline."""

    OWNER_PROJECTION = "backward_tasks_are_duplicated_across_ep_ranks"
    INTERMEDIATE_TRANSFER = "dexpert1_has_no_canonical_cross_die_flow"
    TWO_AXIS_SCHEDULE = "ordinary_scheduler_rejects_tp_ep_two_axis_group"
    SCHEDULE_SET = "missing_exact_intra_die_schedule_set"
    GLOBAL_ACTION_DAG = "missing_exact_global_action_dag"
    PRECANONICAL_FRAGMENT_IDS = "r7_fragments_claim_signed_not_global_action_ids"


@dataclass(frozen=True, slots=True)
class MoeEp2CanonicalAdmission:
    """Recomputable admission receipt for one R7 step/layer candidate."""

    source_ir1_id: str
    source_signed_plan_id: str
    source_lowering_candidate_dag_id: str
    source_projection_id: str
    source_schedule_set_id: str | None
    source_global_action_dag_id: str | None
    step: int
    layer: int
    ir2_projection_schema_version: str
    schedule_set_schema_version: str
    global_action_schema_version: str
    global_action_dag_schema_version: str
    required_signed_action_refs: tuple[str, ...]
    fragment_claimed_action_refs: tuple[str, ...]
    fragment_source_dag_refs: tuple[str, ...]
    target_projection_sites: tuple[tuple[str, int, int, str], ...]
    dexpert_flow_refs: tuple[str, ...]
    gaps: tuple[MoeEp2CanonicalGap, ...]
    admitted: bool
    linked: bool
    runtime_verified: bool

    def validate_against(
        self,
        lowered: MoeEp2SignedBackwardLoweringCandidate,
        bridge: MoeEp2SignedBackwardSource,
        plan: MoeEp2ReverseRankPlan,
        source: MoeEp2ExpertReverseIr1Candidate,
        sequence: MoeCompileSequence,
        router: MoeTrainableSignedRouterRequirements,
    ) -> None:
        if self != _derive(lowered, bridge, plan, source, sequence, router):
            raise SchemaError(
                "EP2 canonical admission differs from exact R7/schema gap",
                path="moe_ep2_canonical_admission",
            )

    def require_admitted(self) -> None:
        """Reject attempts to send a pre-canonical candidate to lower/link."""

        if not self.admitted:
            raise UnsupportedFeatureError(
                "EP2 signed backward candidate lacks an exact canonical "
                "IR2 projection/schedule/GlobalActionDAG carrier",
                path="moe_ep2_canonical_admission.admitted",
                hint=",".join(item.value for item in self.gaps),
            )


def _derive(
    lowered: MoeEp2SignedBackwardLoweringCandidate,
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2CanonicalAdmission:
    lowered.validate_against(bridge, plan, source, sequence, router)

    fragments = (
        lowered.early_fragment,
        lowered.send_fragment,
        lowered.receive_fragment,
    )
    claimed = tuple(
        action_ref
        for fragment in fragments
        for action_ref in fragment.claimed_action_ids
    )
    required = (
        bridge.early_score_action_ref,
        bridge.send_action_ref,
        bridge.recv_action_ref,
        bridge.wait_action_ref,
    )
    if claimed != required:
        raise SchemaError(
            "R7 fragments no longer claim exact early/SEND/RECV/WAIT order",
            path="lowered.fragments.claimed_action_ids",
        )
    dag_refs = tuple(fragment.source_global_dag_id for fragment in fragments)
    if dag_refs != (lowered.candidate_global_dag_id,) * len(fragments):
        raise SchemaError(
            "R7 fragments no longer share their pre-canonical DAG identity",
            path="lowered.fragments.source_global_dag_id",
        )
    if (
        lowered.source_ir1_id != source.physical_ir1.id
        or lowered.source_signed_plan_id != bridge.signed_plan.id
        or lowered.full_training_complete
        or lowered.runtime_verified
    ):
        raise SchemaError(
            "R7 source identity or completion boundary changed",
            path="lowered",
        )

    ir1 = source.physical_ir1
    projection = NaiveProjectToIR2().run(
        ir1, (), (), state_transfers=(),
    )
    # The target slice is combine-backward (the dExpert producer), not the
    # residual node that produces its dCombined input.
    dexpert_producer = next(
        value.producer for value in source.source_ir0.values
        if value.id == bridge.dexpert_value_ref
    )
    sites = tuple(
        (task.origin_ref.op_id, task.origin_ref.rank, dag.die_id, task.id)
        for dag in projection.dags
        for task in dag.tasks
        if isinstance(task.origin_ref, OrdinaryNodeOrigin)
        and task.origin_ref.op_id in (dexpert_producer, bridge.expert_consumer_ref)
    )
    owner_by_node = {
        item.node_ref: (item.rank, item.die_id) for item in plan.node_ranks
    }
    expected_sites = tuple(
        (node_ref, *owner_by_node[node_ref])
        for node_ref in (dexpert_producer, bridge.expert_consumer_ref)
    )
    actual_site_keys = tuple((op_id, rank, die_id)
                             for op_id, rank, die_id, _task in sites)
    dexpert_flows = tuple(
        flow.id
        for dag in projection.dags
        for flow in dag.flows
        if flow.tensor_slice.value_id == bridge.dexpert_value_ref
    )

    gaps: list[MoeEp2CanonicalGap] = []
    if actual_site_keys != expected_sites:
        gaps.append(MoeEp2CanonicalGap.OWNER_PROJECTION)
    if not dexpert_flows:
        gaps.append(MoeEp2CanonicalGap.INTERMEDIATE_TRANSFER)

    schedule = None
    global_dag = None
    try:
        schedule = NaiveIntraDiePolicy().schedule(projection, ir1)
    except SchemaError as error:
        if (
            error.path.endswith("logical_shape")
            and "one-axis physical group" in error.message
        ):
            gaps.append(MoeEp2CanonicalGap.TWO_AXIS_SCHEDULE)
        else:
            raise
    if schedule is None:
        gaps.append(MoeEp2CanonicalGap.SCHEDULE_SET)
        gaps.append(MoeEp2CanonicalGap.GLOBAL_ACTION_DAG)
    else:
        global_dag = build_global_action_dag(ir1, projection, schedule)

    # R7 fragments deliberately carry the signed P2 ids and candidate DAG id.
    # Even after a future schedule succeeds, they must be regenerated from the
    # exact GlobalAction ids before admission can pass.
    if (
        global_dag is None
        or dag_refs != (global_dag.id,) * len(fragments)
        or not set(claimed).issubset({action.id for action in global_dag.actions})
    ):
        gaps.append(MoeEp2CanonicalGap.PRECANONICAL_FRAGMENT_IDS)

    return MoeEp2CanonicalAdmission(
        source_ir1_id=ir1.id,
        source_signed_plan_id=bridge.signed_plan.id,
        source_lowering_candidate_dag_id=lowered.candidate_global_dag_id,
        source_projection_id=projection.id,
        source_schedule_set_id=None if schedule is None else schedule.id,
        source_global_action_dag_id=None if global_dag is None else global_dag.id,
        step=bridge.step,
        layer=bridge.layer,
        ir2_projection_schema_version=IR2_PROJECTION_RESULT_SCHEMA_VERSION,
        schedule_set_schema_version=INTRA_DIE_SCHEDULE_SET_SCHEMA_VERSION,
        global_action_schema_version=GLOBAL_ACTION_SCHEMA_VERSION,
        global_action_dag_schema_version=GLOBAL_ACTION_DAG_SCHEMA_VERSION,
        required_signed_action_refs=required,
        fragment_claimed_action_refs=claimed,
        fragment_source_dag_refs=dag_refs,
        target_projection_sites=sites,
        dexpert_flow_refs=dexpert_flows,
        gaps=tuple(gaps),
        admitted=not gaps,
        linked=False,
        runtime_verified=False,
    )


def build_moe_ep2_canonical_admission(
    lowered: MoeEp2SignedBackwardLoweringCandidate,
    bridge: MoeEp2SignedBackwardSource,
    plan: MoeEp2ReverseRankPlan,
    source: MoeEp2ExpertReverseIr1Candidate,
    sequence: MoeCompileSequence,
    router: MoeTrainableSignedRouterRequirements,
) -> MoeEp2CanonicalAdmission:
    result = _derive(lowered, bridge, plan, source, sequence, router)
    result.validate_against(lowered, bridge, plan, source, sequence, router)
    return result


__all__ = [
    "MoeEp2CanonicalAdmission",
    "MoeEp2CanonicalGap",
    "build_moe_ep2_canonical_admission",
]
