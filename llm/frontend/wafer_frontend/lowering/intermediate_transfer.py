"""Deterministic lowering for one produced-value transfer endpoint."""

from __future__ import annotations

from ..errors import SchemaError
from ..schema.artifact_manifest import (
    AddressRelocation,
    CommandFragment,
    CoreFragmentStream,
    FragmentKind,
    RecordOpcode,
    RecordOperand,
    RelocatableRecord,
    RuntimeOperandField,
    RuntimeRelocation,
)
from ..schema.global_action import GlobalAction
from ..schema.ir2 import (
    FlowRouteRole,
    IntermediateTransferOrigin,
    RegionLowering,
    SemanticTaskKind,
)
from .coarse import _buffer_abi
from .context import LoweringContext
from .isa_region import (
    _RUNTIME_FIELD_ORDER,
    _token_symbol,
    _transport_record,
    _unique_by_id,
)


_PRODUCER_PASS = "intermediate_transfer_lowering"


class NaiveIntermediateTransferLowering:
    """Lower one ``(IntermediateTransferOrigin, endpoint die)`` group."""

    def __init__(self, *, validate_output: bool = True) -> None:
        self._validate_output = validate_output
        self._validated_contexts: list[LoweringContext] = []

    def _validate_context_once(self, context: LoweringContext) -> None:
        if not any(previous is context for previous in self._validated_contexts):
            context.validate()
            self._validated_contexts.append(context)

    def lower(
        self,
        actions: tuple[GlobalAction, ...],
        context: LoweringContext,
    ) -> CommandFragment:
        if type(context) is not LoweringContext:
            raise SchemaError("must be a LoweringContext", path="context")
        if (
            type(actions) is not tuple
            or not actions
            or any(type(action) is not GlobalAction for action in actions)
        ):
            raise SchemaError(
                "must be a non-empty tuple of GlobalAction", path="actions"
            )
        self._validate_context_once(context)

        if any(
            not isinstance(action.origin_ref, IntermediateTransferOrigin)
            or action.lowering
            is not RegionLowering.STRICT_INTERMEDIATE_TRANSFER
            or action.logical_core is None
            or action.task_kind is SemanticTaskKind.TRANSIT
            for action in actions
        ):
            raise SchemaError(
                "intermediate transfer fragments accept only executable STRICT_INTERMEDIATE_TRANSFER endpoints; TRANSIT emits no fragment",
                path="actions",
            )
        context_actions = {
            action.id: action for action in context.global_dag.actions
        }
        if any(context_actions.get(action.id) != action for action in actions):
            raise SchemaError(
                "actions must exactly equal actions in the lowering context",
                path="actions",
            )
        origins = {action.origin_ref for action in actions}
        cores = {action.logical_core for action in actions}
        if len(origins) != 1 or len(cores) != 1:
            raise SchemaError(
                "actions must share one exact transfer origin and endpoint core",
                path="actions",
            )
        origin = next(iter(origins))
        core = next(iter(cores))
        assert isinstance(origin, IntermediateTransferOrigin)
        assert core is not None
        expected_actions = tuple(
            action
            for action in context.global_dag.actions
            if isinstance(action.origin_ref, IntermediateTransferOrigin)
            and action.origin_ref.transfer_ref == origin.transfer_ref
            and action.logical_core is not None
            and action.logical_core.die_id == core.die_id
        )
        if actions != expected_actions:
            raise SchemaError(
                "actions must exactly preserve the context transfer/die endpoint tuple",
                path="actions",
            )
        if actions != tuple(
            sorted(actions, key=lambda action: action.core_order_index)
        ):
            raise SchemaError(
                "endpoint actions must follow exact core order", path="actions"
            )

        kinds = tuple(action.task_kind for action in actions)
        source_endpoint = kinds == (SemanticTaskKind.SEND,)
        destination_endpoint = kinds == (
            SemanticTaskKind.RECV,
            SemanticTaskKind.WAIT,
        )
        if not (source_endpoint or destination_endpoint):
            raise SchemaError(
                "endpoint actions must be exact SEND or RECV/WAIT",
                path="actions",
            )
        transport = actions[0]
        wait = actions[1] if destination_endpoint else None
        route_role = (
            FlowRouteRole.SOURCE
            if source_endpoint
            else FlowRouteRole.DESTINATION
        )
        if (
            transport.flow is None
            or transport.flow_route is None
            or transport.flow_route.role is not route_role
            or transport.flow.pair_route_ref != origin.pair_route_ref
            or transport.source_rank != origin.source_rank
            or transport.destination_rank != origin.destination_rank
            or transport.flow.source_rank != origin.source_rank
            or transport.flow.destination_rank != origin.destination_rank
            or core.die_id
            != (
                transport.flow.source_die
                if source_endpoint
                else transport.flow.destination_die
            )
        ):
            raise SchemaError(
                "endpoint transport differs from its exact origin route/ranks",
                path="actions",
            )
        if wait is not None and (
            wait.origin_ref != transport.origin_ref
            or wait.source_rank is not None
            or wait.destination_rank is not None
            or wait.flow is not None
            or wait.flow_route is not None
            or wait.deps.count(transport.id) != 1
            or wait.runtime_binding is None
            or transport.runtime_binding is None
            or wait.runtime_binding.token_symbol
            != transport.runtime_binding.token_symbol
        ):
            raise SchemaError(
                "destination WAIT must exactly pair with its same-origin RECV and token",
                path="actions",
            )

        schedule_ids = {action.source.schedule_id for action in actions}
        region_ids = {action.region_id for action in actions}
        if len(schedule_ids) != 1 or len(region_ids) != 1:
            raise SchemaError(
                "one endpoint group must preserve one schedule and region",
                path="actions",
            )
        schedule_id = next(iter(schedule_ids))
        schedule = next(
            (
                candidate
                for candidate in context.schedule_set.schedules
                if candidate.id == schedule_id
            ),
            None,
        )
        if schedule is None or schedule.die_id != core.die_id:
            raise SchemaError(
                "endpoint references an unknown die schedule",
                path="actions.source.schedule_id",
            )
        bindings = {binding.id: binding for binding in schedule.buffer_bindings}

        token = _token_symbol(transport) if wait is not None else None
        (
            transport_record,
            runtime_symbols,
            program_symbol,
            runtime_relocations,
            address_relocation,
            used_binding,
        ) = _transport_record(
            transport,
            schedule_id,
            bindings,
            token=token,
        )
        records = [transport_record]
        emitted_runtime_relocations = list(runtime_relocations)
        if wait is not None:
            assert token is not None
            records.append(
                RelocatableRecord(
                    wait.id,
                    RecordOpcode.DTE_WAIT,
                    (
                        RecordOperand.runtime(
                            "token", RuntimeOperandField.DTE_TOKEN, token.id
                        ),
                    ),
                )
            )
            emitted_runtime_relocations.append(
                RuntimeRelocation(
                    1,
                    RuntimeOperandField.DTE_TOKEN,
                    token.id,
                )
            )

        stream = CoreFragmentStream(
            core,
            tuple(records),
            tuple(sorted(
                emitted_runtime_relocations,
                key=lambda item: (
                    item.record_index,
                    _RUNTIME_FIELD_ORDER[item.field],
                ),
            )),
            (
                AddressRelocation(
                    0,
                    address_relocation.operand_id,
                    address_relocation.symbol_kind,
                    address_relocation.symbol_ref,
                    address_relocation.addend,
                ),
            ),
        )
        fragment = CommandFragment.create(
            producer_pass=_PRODUCER_PASS,
            source_global_dag_id=context.global_dag.id,
            kind=FragmentKind.INTERMEDIATE_TRANSFER,
            claimed_action_ids=tuple(sorted(action.id for action in actions)),
            core_streams=(stream,),
            runtime_symbols=_unique_by_id(runtime_symbols),
            program_symbols=(program_symbol,),
            buffer_abi=(
                _buffer_abi(schedule_id, used_binding, core),
            ),
            state_abi=(),
        )
        if self._validate_output:
            fragment.validate_against(context.global_dag)
        return fragment


__all__ = ["NaiveIntermediateTransferLowering"]
