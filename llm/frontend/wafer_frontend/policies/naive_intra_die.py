"""Deterministic, fail-closed N5 intra-die scheduling policy."""

from __future__ import annotations

import heapq
import math

from ..errors import SchemaError
from ..schema.common import DType, stable_artifact_id
from ..schema.dense_dp_sync_routes import DenseDP2RoutePlan
from ..schema.dense_dp_sync_tasks import DenseDP2ProjectedTasks
from ..schema.ir1 import IR1, MemoryInitiator
from ..schema.ir0 import AdamwUpdateWorkload, OpKind
from ..schema.ir2 import (
    BufferAccess,
    BufferBinding,
    BufferOwnership,
    BufferUseRole,
    CoreOrder,
    FlowRouteBinding,
    FlowRouteRole,
    IR2ProjectionResult,
    IntraDieDAG,
    IntraDieValue,
    IntraDieSchedule,
    IntraDieScheduleSet,
    LogicalRuntimeBinding,
    OrdinaryNodeOrigin,
    PortLeg,
    SemanticTask,
    SemanticTaskKind,
    StateTransferOrigin,
    StateUseAccess,
    TaskBufferUse,
    TaskPlacement,
    TaskStateUse,
    TensorSlice,
    transfer_task_endpoint_rank,
    swizzle_temporary_tensor_domains,
    dense_row_major_view_byte_addend,
)
from ..schema.state_transfer import RemoteStateStagingContract
from ..schema.persistent_state import (
    PersistentStateAccess,
    PersistentStateLifetime,
    StateKind,
)
from .dense_dp2_receive_drain import order_dense_dp2_receives_before_state_fences


_USE_ROLE_ORDER = {
    role: index
    for index, role in enumerate(
        (
            BufferUseRole.COMP_INPUT,
            BufferUseRole.COMP_OUTPUT,
            BufferUseRole.SEND_SOURCE,
            BufferUseRole.RECV_DESTINATION,
            BufferUseRole.REDUCE_INPUT,
            BufferUseRole.REDUCE_OUTPUT,
            BufferUseRole.LOCAL_COPY_SOURCE,
            BufferUseRole.LOCAL_COPY_DESTINATION,
            BufferUseRole.DMA_SOURCE,
            BufferUseRole.DMA_DESTINATION,
        )
    )
}
NAIVE_INTRADIE_POLICY_SCHEMA_VERSION = (
    "wafer_frontend.naive_intra_die_policy/v9"
)
_DTYPE_BYTES = {DType.FP16: 2, DType.FP32: 4, DType.INT32: 4}


def _fail(message: str, path: str) -> None:
    raise SchemaError(message, path=path)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _canonical_kahn(dag: IntraDieDAG) -> tuple[SemanticTask, ...]:
    """Topological order with source tuple position as the primary tie-break."""

    task_index = {task.id: task for task in dag.tasks}
    source_index = {task.id: index for index, task in enumerate(dag.tasks)}
    indegree = {task.id: len(task.deps) for task in dag.tasks}
    successors: dict[str, list[str]] = {task.id: [] for task in dag.tasks}
    for task in dag.tasks:
        for dependency in task.deps:
            successors[dependency].append(task.id)
    ready = [
        (source_index[task.id], task.id)
        for task in dag.tasks
        if indegree[task.id] == 0
    ]
    heapq.heapify(ready)
    result: list[SemanticTask] = []
    while ready:
        _index, task_id = heapq.heappop(ready)
        result.append(task_index[task_id])
        for successor in successors[task_id]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(
                    ready,
                    (source_index[successor], successor),
                )
    if len(result) != len(dag.tasks):
        _fail("task dependency graph contains a cycle", "projection.dags")
    return tuple(result)


def _executable_components(
    topological: tuple[SemanticTask, ...],
) -> tuple[tuple[str, ...], ...]:
    executable = {
        task.id
        for task in topological
        if task.kind is not SemanticTaskKind.TRANSIT
    }
    neighbors: dict[str, set[str]] = {task_id: set() for task_id in executable}
    for task in topological:
        if task.id not in executable:
            continue
        for dependency in task.deps:
            if dependency in executable:
                dependency_task = next(
                    candidate for candidate in topological
                    if candidate.id == dependency
                )
                if (
                    task.kind is SemanticTaskKind.LOCAL_RECV
                    and dependency_task.kind is SemanticTaskKind.LOCAL_SEND
                    and task.flow_id == dependency_task.flow_id
                ):
                    # The one legal cross-core edge is scheduled as an
                    # explicit local NoC handoff, not a placement component.
                    continue
                neighbors[task.id].add(dependency)
                neighbors[dependency].add(task.id)
    position = {task.id: index for index, task in enumerate(topological)}
    unseen = set(executable)
    result: list[tuple[str, ...]] = []
    while unseen:
        root = min(unseen, key=lambda task_id: (position[task_id], task_id))
        stack = [root]
        members: set[str] = set()
        unseen.remove(root)
        while stack:
            current = stack.pop()
            members.add(current)
            for neighbor in neighbors[current]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        result.append(
            tuple(sorted(members, key=lambda item: (position[item], item)))
        )
    result.sort(key=lambda members: (position[members[0]], members[0]))
    return tuple(result)


def _banks(
    absolute_start: int,
    size_bytes: int,
    *,
    bank_count: int,
    interleave_bytes: int,
) -> tuple[int, ...]:
    first_stripe = absolute_start // interleave_bytes
    last_stripe = (absolute_start + size_bytes - 1) // interleave_bytes
    stripe_count = last_stripe - first_stripe + 1
    if stripe_count >= bank_count:
        return tuple(range(bank_count))
    return tuple(
        sorted(
            (first_stripe + index) % bank_count
            for index in range(stripe_count)
        )
    )


def _xy_path(
    source: tuple[int, int],
    destination: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    x, y = source
    destination_x, destination_y = destination
    result = [(x, y)]
    while x != destination_x:
        x += 1 if destination_x > x else -1
        result.append((x, y))
    while y != destination_y:
        y += 1 if destination_y > y else -1
        result.append((x, y))
    return tuple(result)


def _component_cores(
    component: tuple[str, ...],
    task_by_id: dict[str, SemanticTask],
    cores: tuple[object, ...],
    profile_index: dict[str, object],
):
    initiator_by_kind = {
        SemanticTaskKind.COMP: MemoryInitiator.COMPUTE,
        SemanticTaskKind.SEND: MemoryInitiator.DTE,
        SemanticTaskKind.RECV: MemoryInitiator.NOC_RX,
        SemanticTaskKind.REDUCE: MemoryInitiator.COMPUTE,
        SemanticTaskKind.LOCAL_COPY: MemoryInitiator.LSU,
        SemanticTaskKind.LOCAL_SEND: MemoryInitiator.DTE,
        SemanticTaskKind.LOCAL_RECV: MemoryInitiator.NOC_RX,
        SemanticTaskKind.DMA_IN: MemoryInitiator.LSU,
        SemanticTaskKind.DMA_OUT: MemoryInitiator.LSU,
    }
    initiators = {
        initiator_by_kind[task_by_id[task_id].kind]
        for task_id in component
        if task_by_id[task_id].kind in initiator_by_kind
    }
    return tuple(
        core
        for core in cores
        if any(
            initiators.issubset(region.access)
            for region in profile_index[core.sram_profile_ref].regions
        )
    )


def _ordinary_rank_local_view(
    task: SemanticTask,
    value: object,
    ir1: IR1,
) -> TensorSlice:
    """Derive one ordinary operand's exact rank-local logical domain."""

    if not isinstance(task.origin_ref, OrdinaryNodeOrigin):
        _fail(
            "non-tiled COMP requires an ordinary rank origin",
            f"projection.dags.tasks.{task.id}.origin_ref",
        )
    node = next(
        (candidate for candidate in ir1.nodes if candidate.id == task.origin_ref.op_id),
        None,
    )
    if node is None or task.member_id != node.id:
        _fail(
            "ordinary task does not identify its exact IR1 node",
            f"projection.dags.tasks.{task.id}.member_id",
        )
    group = next(
        (
            candidate
            for candidate in ir1.groups
            if candidate.id == node.execution_group_ref
        ),
        None,
    )
    if group is None:
        _fail(
            "ordinary node references an unknown execution group",
            f"ir1.nodes.{node.id}.execution_group_ref",
        )
    placement = next(
        (
            candidate
            for candidate in group.placements
            if candidate.rank == task.origin_ref.rank
        ),
        None,
    )
    if placement is None:
        _fail(
            "ordinary rank has no exact group placement",
            f"projection.dags.tasks.{task.id}.origin_ref.rank",
        )
    singleton_ep = (
        group.axis.value == "ep"
        and group.logical_shape == (1, 1)
        and placement.rank == 0
        and placement.logical_coord == (0, 0)
    )
    replicated_ep2 = (
        group.axis.value == "ep"
        and group.logical_shape == (1, 2)
        and tuple(
            (candidate.rank, candidate.logical_coord)
            for candidate in group.placements
        ) == ((0, (0, 0)), (1, (0, 1)))
        and value.sharding.mesh_ref == group.mesh_ref
        and all(axis is not group.axis for axis in value.sharding.dim_map)
        and group.axis not in value.sharding.partial
    )
    if not (singleton_ep or replicated_ep2) and (
        len(group.logical_shape) != 1
        or len(placement.logical_coord) != 1
    ):
        _fail(
            "naive ordinary sharding requires a one-axis physical group, exact TP1/EP1 singleton, or exact replicated EP2 full view",
            f"ir1.groups.{group.id}.logical_shape",
        )
    mapped_dimensions = tuple(
        axis
        for axis, mesh_axis in enumerate(value.sharding.dim_map)
        if mesh_axis is group.axis
    )
    if len(mapped_dimensions) > 1:
        _fail(
            "one physical group axis cannot shard multiple tensor dimensions",
            f"projection.dags.values.{value.id}.sharding.dim_map",
        )
    offset = [0] * len(value.shape)
    shape = list(value.shape)
    if mapped_dimensions:
        if value.sharding.mesh_ref != group.mesh_ref:
            _fail(
                "rank-local sharding mesh disagrees with the execution group",
                f"projection.dags.values.{value.id}.sharding.mesh_ref",
            )
        tensor_axis = mapped_dimensions[0]
        degree = group.logical_shape[-1]
        if value.shape[tensor_axis] % degree:
            _fail(
                "rank-local tensor extent must divide its physical group degree",
                f"projection.dags.values.{value.id}.shape[{tensor_axis}]",
            )
        extent = value.shape[tensor_axis] // degree
        coordinate = placement.logical_coord[-1]
        offset[tensor_axis] = coordinate * extent
        shape[tensor_axis] = extent
    return TensorSlice(value.id, tuple(offset), tuple(shape))


def _minimum_root(
    value_id: str,
    views: tuple[TensorSlice, ...],
    dtype: DType,
) -> TensorSlice:
    if not views or any(
        view.value_id != value_id or len(view.shape) != len(views[0].shape)
        for view in views
    ):
        _fail("buffer views do not share one value/rank", "schedule.buffer_views")
    rank = len(views[0].shape)
    minimum = tuple(min(view.offset[axis] for view in views) for axis in range(rank))
    maximum = tuple(
        max(view.offset[axis] + view.shape[axis] for view in views)
        for axis in range(rank)
    )
    root = TensorSlice(
        value_id,
        minimum,
        tuple(maximum[axis] - minimum[axis] for axis in range(rank)),
    )
    for index, view in enumerate(views):
        dense_row_major_view_byte_addend(
            root,
            view,
            dtype,
            path=f"schedule.buffer_views[{value_id!r}][{index}]",
        )
    return root


def _ordinary_schedule(
    dag: IntraDieDAG, ir1: IR1, *, wire_address_limit_bytes: int | None = None,
    dp_route_plan: DenseDP2RoutePlan | None = None,
    remote_state_stagings: tuple[RemoteStateStagingContract, ...] = (),
) -> IntraDieSchedule:
    # Each replica projection still contains empty DAG shells for the other
    # replica's physical dies.  Only an owning die can carry this DP route.
    if dag.dp_gradient_plan_id is None:
        dp_route_plan = None
    elif dp_route_plan is None or dag.dp_gradient_plan_id != dp_route_plan.id:
        _fail("DP task die requires its exact physical gradient plan",
              "dag.dp_gradient_plan_id")
    topological = _canonical_kahn(dag)
    split_k_refined = any(".split_k." in task.id for task in dag.tasks)
    supported = {
        SemanticTaskKind.COMP,
        SemanticTaskKind.SEND,
        SemanticTaskKind.RECV,
        SemanticTaskKind.REDUCE,
        SemanticTaskKind.LOCAL_COPY,
        SemanticTaskKind.LOCAL_SEND,
        SemanticTaskKind.LOCAL_RECV,
        SemanticTaskKind.LOCAL_WAIT,
        SemanticTaskKind.WAIT,
        SemanticTaskKind.BARRIER,
        SemanticTaskKind.TRANSIT,
        SemanticTaskKind.DMA_IN,
        SemanticTaskKind.DMA_OUT,
    }
    unsupported = tuple(
        task.kind
        for task in topological
        if task.kind not in supported
    )
    if unsupported:
        _fail(
            "naive scheduler does not support this task kind yet",
            "projection.dags.tasks",
        )
    die = next(item for item in ir1.fabric.dies if item.id == dag.die_id)
    cores = tuple(sorted(die.cores, key=lambda core: core.runtime_core_id))
    profile_index = {
        profile.id: profile for profile in ir1.fabric.sram_profiles
    }
    if not cores and any(
        task.kind is not SemanticTaskKind.TRANSIT for task in topological
    ):
        _fail("die has no executable core", "ir1.fabric.dies.cores")
    components = _executable_components(topological)
    placement_by_task: dict[str, int] = {}
    next_core_by_initiators: dict[frozenset[MemoryInitiator], int] = {}
    task_by_id = {task.id: task for task in topological}
    for component in components:
        compatible_cores = _component_cores(
            component,
            task_by_id,
            cores,
            profile_index,
        )
        if not compatible_cores:
            _fail(
                "component has no core with one SRAM region for all required initiators",
                "ir1.fabric.sram_profiles.regions",
            )
        signature = frozenset(
            initiator
            for task_id in component
            for initiator in (
                {
                    SemanticTaskKind.COMP: MemoryInitiator.COMPUTE,
                    SemanticTaskKind.SEND: MemoryInitiator.DTE,
                    SemanticTaskKind.RECV: MemoryInitiator.NOC_RX,
                    SemanticTaskKind.REDUCE: MemoryInitiator.COMPUTE,
                    SemanticTaskKind.LOCAL_COPY: MemoryInitiator.LSU,
                    SemanticTaskKind.LOCAL_SEND: MemoryInitiator.DTE,
                    SemanticTaskKind.LOCAL_RECV: MemoryInitiator.NOC_RX,
                    SemanticTaskKind.DMA_IN: MemoryInitiator.LSU,
                    SemanticTaskKind.DMA_OUT: MemoryInitiator.LSU,
                }.get(task_by_id[task_id].kind),
            )
            if initiator is not None
        )
        forbidden_peer_cores: set[int] = set()
        for task_id in component:
            local_task = task_by_id[task_id]
            peer_kind = {
                SemanticTaskKind.LOCAL_SEND: SemanticTaskKind.LOCAL_RECV,
                SemanticTaskKind.LOCAL_RECV: SemanticTaskKind.LOCAL_SEND,
            }.get(local_task.kind)
            if peer_kind is None:
                continue
            peer = next(
                (candidate for candidate in topological
                 if candidate.kind is peer_kind
                 and candidate.flow_id == local_task.flow_id),
                None,
            )
            if peer is not None and peer.id in placement_by_task:
                forbidden_peer_cores.add(placement_by_task[peer.id])
        selectable_cores = tuple(
            core for core in compatible_cores
            if core.runtime_core_id not in forbidden_peer_cores
        )
        if not selectable_cores:
            _fail(
                "local NoC handoff has no distinct compatible peer core",
                "ir1.fabric.sram_profiles.regions",
            )
        next_index = next_core_by_initiators.get(signature, 0)
        split_part_indices = tuple(
            int(task_id.rsplit(".split_k.part.", 1)[1])
            for task_id in component
            if task_by_id[task_id].kind is SemanticTaskKind.COMP
            and ".split_k.part." in task_id
            and task_id.rsplit(".split_k.part.", 1)[1].isdigit()
        )
        preferred_core_id = (
            cores[min(split_part_indices) % len(cores)].runtime_core_id
            if split_k_refined and split_part_indices else None
        )
        preferred = next((
            core for core in selectable_cores
            if core.runtime_core_id == preferred_core_id
        ), None)
        core_id = (
            preferred.runtime_core_id if preferred is not None
            else selectable_cores[next_index % len(selectable_cores)].runtime_core_id
        )
        next_core_by_initiators[signature] = next_index + 1
        for task_id in component:
            placement_by_task[task_id] = core_id
    placements = tuple(
        TaskPlacement(task.id, placement_by_task[task.id])
        for task in topological
        if task.kind is not SemanticTaskKind.TRANSIT
    )
    order_by_core = {
        core.runtime_core_id: tuple(
            task.id
            for task in topological
            if placement_by_task.get(task.id) == core.runtime_core_id
        )
        for core in cores
    }
    if dp_route_plan is not None:
        order_by_core = order_dense_dp2_receives_before_state_fences(
            dag, ir1, dp_route_plan, placement_by_task, order_by_core,
        )
    core_orders = tuple(
        CoreOrder(core.runtime_core_id, order_by_core[core.runtime_core_id])
        for core in cores
        if order_by_core[core.runtime_core_id]
    )
    position_by_task = {
        task_id: position
        for task_ids in order_by_core.values()
        for position, task_id in enumerate(task_ids)
    }
    ir1_values = {value.id: value for value in ir1.values}
    swizzle_schedule_values: list[IntraDieValue] = []
    for temporary in dag.swizzle_values:
        domains = swizzle_temporary_tensor_domains(temporary, dag.tasks)
        source_ids = {source_id for source_id, _dtype in domains}
        dtypes = {dtype for _source_id, dtype in domains}
        if len(source_ids) != 1 or len(dtypes) != 1:
            _fail(
                "Swizzle temporary requires one exact typed tensor-slice domain",
                f"projection.dags.swizzle_values.{temporary.id}",
            )
        source = ir1_values.get(next(iter(source_ids)))
        if source is None or next(iter(dtypes)) is not source.dtype:
            _fail(
                "Swizzle temporary slice must resolve to one exact IR-1 value",
                f"projection.dags.swizzle_values.{temporary.id}",
            )
        swizzle_schedule_values.append(
            IntraDieValue(
                id=temporary.id, origin_value_id=source.id, shape=source.shape,
                dtype=source.dtype, logical_layout=source.logical_layout,
                sharding=source.sharding, alias_set=None,
                producer_tasks=temporary.producer_tasks,
                consumer_tasks=temporary.consumer_tasks,
            )
        )
    value_index = {
        value.id: value
        for value in (*dag.values, *dag.state_staging_values, *swizzle_schedule_values)
    }
    state_value_ids = {value.id for value in dag.state_staging_values}
    terminal_value_ids = {value.id for value in ir1.values if not value.consumers}
    if wire_address_limit_bytes is not None:
        # Train ProgramIO probes true terminals after the whole invocation;
        # persisted optimizer outputs are observed through state ABI instead.
        terminal_value_ids.difference_update(
            output for node in ir1.nodes
            if node.kind is OpKind.OPTIMIZER_UPDATE
            for output in node.outputs
        )
    terminal_end_by_core = {
        core_id: len(task_ids) for core_id, task_ids in order_by_core.items()
    }
    staging_value_index = {
        value.id: value for value in dag.state_staging_values
    }
    alias_source_by_value: dict[str, str] = {}
    for value in dag.values:
        if value.alias_set is None:
            continue
        if len(value.producer_tasks) != 1:
            _fail(
                "aliased value requires one exact producer",
                f"projection.dags.values.{value.id}.producer_tasks",
            )
        producer = task_by_id[value.producer_tasks[0]]
        if (producer.kind is not SemanticTaskKind.COMP
                or producer.op_kind is not OpKind.OPTIMIZER_UPDATE
                or producer.compute is None):
            _fail("aliased output needs a real optimizer compute",
                  f"projection.dags.values.{value.id}.alias_set")
        compute = producer.compute
        adamw = type(compute.workload) is AdamwUpdateWorkload
        expected_inputs = (("weight", "weight_gradient", "master_weight",
                            "first_moment", "second_moment", "step_counter")
                           if adamw else ("weight", "weight_gradient"))
        expected_outputs = (("updated_weight", "updated_master_weight",
                             "updated_first_moment", "updated_second_moment",
                             "updated_step_counter")
                            if adamw else ("updated_weight",))
        if (tuple(operand.role for operand in compute.inputs) != expected_inputs
                or tuple(operand.role for operand in compute.outputs)
                   != expected_outputs):
            _fail("only exact OPTIMIZER_UPDATE output aliasing is supported",
                  f"projection.dags.values.{value.id}.alias_set")
        matching = tuple(index for index, operand in enumerate(compute.outputs)
                         if operand.value_id == value.id)
        if len(matching) != 1:
            _fail("optimizer aliased value lacks its exact output role",
                  f"projection.dags.values.{value.id}.alias_set")
        output_index = matching[0]
        input_index = (0, 2, 3, 4, 5)[output_index] if adamw else 0
        source_id = compute.inputs[input_index].value_id
        staging = staging_value_index.get(source_id)
        manifest = ir1.persistent_state_manifest
        if staging is None or manifest is None:
            _fail("optimizer alias root must be persistent-state staging",
                  f"projection.dags.values.{value.id}.alias_set")
        declarations = {item.id: item for item in manifest.declarations}
        declaration = declarations.get(staging.state_ref)
        access = next((item for item in ir1.state_accesses
                       if item.id == staging.state_access_ref), None)
        weight_staging = staging_value_index.get(compute.inputs[0].value_id)
        weight_declaration = (None if weight_staging is None else
                              declarations.get(weight_staging.state_ref))
        kinds = (StateKind.TRAINABLE_PARAMETER, StateKind.OPTIMIZER_MASTER,
                 StateKind.OPTIMIZER_MOMENT1, StateKind.OPTIMIZER_MOMENT2,
                 StateKind.OPTIMIZER_STEP)
        roles = ("weight", "master", "m", "v", "step")
        expected_kind = kinds[output_index]
        if output_index == 0:
            tensor_ref = None if declaration is None else declaration.identity.tensor_ref
            expected_alias = (
                None if tensor_ref is None else
                f"trainable:{tensor_ref}"
                + (f":tp{declaration.identity.shard_index}"
                   if sum(state.identity.tensor_ref == tensor_ref
                          for state in manifest.declarations) > 1 else "")
            )
        else:
            tensor_ref = (None if weight_declaration is None else
                          weight_declaration.identity.tensor_ref)
            expected_alias = (None if tensor_ref is None else
                              f"optimizer:{roles[output_index]}:{tensor_ref}")
        if (
            declaration is None
            or access is None
            or declaration.identity.kind is not expected_kind
            or declaration.lifetime is not PersistentStateLifetime.PERSISTENT
            or declaration.access is not PersistentStateAccess.READ_WRITE
            or declaration.identity.tensor_ref is None
            or weight_declaration is None
            or weight_declaration.identity.kind is not StateKind.TRAINABLE_PARAMETER
            or (output_index == 0
                and compute.effects.alias_set != value.alias_set)
            or value.alias_set != expected_alias
            or access.state_ref != declaration.id
            or access.node_ref != producer.member_id
            or value.shape != staging.shape
            or value.dtype is not staging.dtype
            or value.logical_layout != staging.logical_layout
        ):
            _fail("optimizer alias root must be the exact READ_WRITE source state",
                  f"projection.dags.values.{value.id}.alias_set")
        alias_source_by_value[value.id] = source_id
    state_domain_by_value = {
        value.id: TensorSlice(
            value.id,
            (0,) * len(value.shape),
            value.shape,
        )
        for value in dag.state_staging_values
    }
    state_view_by_value: dict[str, TensorSlice] = {}
    for task in topological:
        if task.kind not in (
            SemanticTaskKind.DMA_IN,
            SemanticTaskKind.DMA_OUT,
        ):
            continue
        assert task.dma is not None
        assert task.tensor_slice is not None
        state_domain = state_domain_by_value.get(task.dma.local_value_ref)
        if state_domain is None:
            _fail(
                "state DMA references an unknown staging value",
                f"projection.dags.tasks.{task.id}.tensor_slice",
            )
        old_view = state_view_by_value.setdefault(
            task.dma.local_value_ref,
            task.tensor_slice,
        )
        if old_view != task.tensor_slice:
            for view in (old_view, task.tensor_slice):
                dense_row_major_view_byte_addend(
                    state_domain,
                    view,
                    value_index[task.dma.local_value_ref].dtype,
                    path=f"projection.dags.tasks.{task.id}.tensor_slice",
                )
    if set(state_view_by_value) != state_value_ids:
        _fail(
            "state staging values must have exactly one canonical DMA view",
            "projection.dags.state_staging_values",
        )
    required: list[
        tuple[str, BufferUseRole, int, int | None, str, BufferAccess]
    ] = []
    tile_slices: dict[tuple[str, BufferUseRole, int], TensorSlice] = {}
    for task in topological:
        if task.kind is not SemanticTaskKind.COMP:
            continue
        assert task.compute is not None
        required.extend(
            (
                task.id,
                BufferUseRole.COMP_INPUT,
                operand_index,
                None,
                operand.value_id,
                BufferAccess.READ,
            )
            for operand_index, operand in enumerate(task.compute.inputs)
        )
        required.extend(
            (
                task.id,
                BufferUseRole.COMP_OUTPUT,
                operand_index,
                None,
                operand.value_id,
                BufferAccess.WRITE,
            )
            for operand_index, operand in enumerate(task.compute.outputs)
        )
        if task.compute.tile is not None:
            tile_slices.update(
                {
                    (task.id, BufferUseRole.COMP_INPUT, operand_index): TensorSlice(
                        binding.operand_id,
                        binding.logical_offset,
                        binding.logical_shape,
                    )
                    for operand_index, binding in enumerate(
                        task.compute.tile.input_slices
                    )
                }
            )
            tile_slices.update(
                {
                    (task.id, BufferUseRole.COMP_OUTPUT, operand_index): TensorSlice(
                        binding.operand_id,
                        binding.logical_offset,
                        binding.logical_shape,
                    )
                    for operand_index, binding in enumerate(
                        task.compute.tile.output_slices
                    )
                }
            )
    for task in topological:
        if task.kind is SemanticTaskKind.SEND:
            required.extend(
                (
                    task.id,
                    BufferUseRole.SEND_SOURCE,
                    operand_index,
                    None,
                    value_id,
                    BufferAccess.READ,
                )
                for operand_index, value_id in enumerate(task.read_values)
            )
        elif task.kind is SemanticTaskKind.RECV:
            required.extend(
                (
                    task.id,
                    BufferUseRole.RECV_DESTINATION,
                    operand_index,
                    None,
                    value_id,
                    BufferAccess.WRITE,
                )
                for operand_index, value_id in enumerate(task.write_values)
            )
        elif task.kind is SemanticTaskKind.LOCAL_SEND:
            assert task.tensor_slice is not None
            tile_slices[(task.id, BufferUseRole.SEND_SOURCE, 0)] = TensorSlice(
                task.tensor_slice.value_id, task.tensor_slice.offset,
                task.tensor_slice.shape,
            )
            required.append((
                task.id, BufferUseRole.SEND_SOURCE, 0, None,
                task.tensor_slice.value_id, BufferAccess.READ,
            ))
        elif task.kind is SemanticTaskKind.LOCAL_RECV:
            assert task.tensor_slice is not None
            tile_slices[(task.id, BufferUseRole.RECV_DESTINATION, 0)] = TensorSlice(
                task.tensor_slice.value_id, task.tensor_slice.offset,
                task.tensor_slice.shape,
            )
            required.append((
                task.id, BufferUseRole.RECV_DESTINATION, 0, None,
                task.tensor_slice.value_id, BufferAccess.WRITE,
            ))
        elif task.kind is SemanticTaskKind.REDUCE:
            assert task.reduction is not None
            required.extend(
                (
                    task.id,
                    BufferUseRole.REDUCE_INPUT,
                    operand_index,
                    rank,
                    task.read_values[operand_index],
                    BufferAccess.READ,
                )
                for operand_index, rank in enumerate(
                    task.reduction.input_ranks
                )
            )
            required.extend(
                (
                    task.id,
                    BufferUseRole.REDUCE_OUTPUT,
                    operand_index,
                    None,
                    value_id,
                    BufferAccess.WRITE,
                )
                for operand_index, value_id in enumerate(task.write_values)
            )
        elif task.kind is SemanticTaskKind.LOCAL_COPY:
            assert task.tensor_slice is not None
            tile_slices[(task.id, BufferUseRole.LOCAL_COPY_SOURCE, 0)] = TensorSlice(
                task.read_values[0], task.tensor_slice.offset, task.tensor_slice.shape
            )
            tile_slices[(task.id, BufferUseRole.LOCAL_COPY_DESTINATION, 0)] = TensorSlice(
                task.write_values[0], task.tensor_slice.offset, task.tensor_slice.shape
            )
            required.extend(
                (
                    task.id,
                    BufferUseRole.LOCAL_COPY_SOURCE,
                    operand_index,
                    None,
                    value_id,
                    BufferAccess.READ,
                )
                for operand_index, value_id in enumerate(task.read_values)
            )
            required.extend(
                (
                    task.id,
                    BufferUseRole.LOCAL_COPY_DESTINATION,
                    operand_index,
                    None,
                    value_id,
                    BufferAccess.WRITE,
                )
                for operand_index, value_id in enumerate(task.write_values)
            )
        elif task.kind is SemanticTaskKind.DMA_IN:
            assert task.dma is not None
            required.append(
                (
                    task.id,
                    BufferUseRole.DMA_DESTINATION,
                    0,
                    None,
                    task.dma.local_value_ref,
                    BufferAccess.WRITE,
                )
            )
        elif task.kind is SemanticTaskKind.DMA_OUT:
            assert task.dma is not None
            required.append(
                (
                    task.id,
                    BufferUseRole.DMA_SOURCE,
                    0,
                    None,
                    task.dma.local_value_ref,
                    BufferAccess.READ,
                )
            )

    uses_by_key: dict[
        tuple[int, str],
        list[tuple[str, BufferAccess, BufferUseRole, TensorSlice]],
    ] = {}
    requirement_keys: list[
        tuple[
            tuple[int, str],
            str,
            BufferUseRole,
            int,
            int | None,
            BufferAccess,
            TensorSlice,
        ]
    ] = []
    for task_id, role, operand_index, contribution_rank, value_id, access in required:
        value = value_index[value_id]
        task = task_by_id[task_id]
        tensor_slice = tile_slices.get((task_id, role, operand_index))
        if value_id in state_value_ids:
            exact_state_view = state_view_by_value[value_id]
            if task.kind in (
                SemanticTaskKind.DMA_IN,
                SemanticTaskKind.DMA_OUT,
            ):
                assert task.tensor_slice is not None
                tensor_slice = task.tensor_slice
            elif (
                task.kind
                in (SemanticTaskKind.SEND, SemanticTaskKind.RECV)
                and isinstance(task.origin_ref, StateTransferOrigin)
            ):
                assert task.tensor_slice is not None
                tensor_slice = task.tensor_slice
            elif tensor_slice is None:
                tensor_slice = exact_state_view
            elif tensor_slice != exact_state_view:
                direct_dma_view = any(
                    candidate.kind is SemanticTaskKind.DMA_IN
                    and candidate.dma is not None
                    and candidate.dma.local_value_ref == value_id
                    and candidate.tensor_slice == tensor_slice
                    for candidate in topological
                )
                local_copy_subview = (
                    task.kind in (
                        SemanticTaskKind.LOCAL_COPY,
                        SemanticTaskKind.LOCAL_SEND,
                        SemanticTaskKind.LOCAL_RECV,
                    )
                    and tensor_slice.value_id == exact_state_view.value_id
                    and len(tensor_slice.shape) == len(exact_state_view.shape)
                    and all(
                        tensor_slice.offset[axis] >= exact_state_view.offset[axis]
                        and tensor_slice.offset[axis] + tensor_slice.shape[axis]
                        <= exact_state_view.offset[axis] + exact_state_view.shape[axis]
                        for axis in range(len(tensor_slice.shape))
                    )
                )
                if direct_dma_view or local_copy_subview:
                    pass
                else:
                    _fail(
                    "fused parameter tile must equal its exact DMA view",
                    f"projection.dags.tasks.{task_id}.compute.tile",
                )
        elif tensor_slice is None:
            if (
                task.kind
                in (
                    SemanticTaskKind.SEND,
                    SemanticTaskKind.RECV,
                    SemanticTaskKind.REDUCE,
                    SemanticTaskKind.LOCAL_COPY,
                    SemanticTaskKind.DMA_IN,
                    SemanticTaskKind.DMA_OUT,
                )
                and task.tensor_slice is not None
            ):
                tensor_slice = TensorSlice(
                    value_id,
                    task.tensor_slice.offset,
                    task.tensor_slice.shape,
                )
            elif task.kind is SemanticTaskKind.COMP:
                tensor_slice = _ordinary_rank_local_view(task, value, ir1)
            else:
                tensor_slice = TensorSlice(
                    value_id,
                    (0,) * len(value.shape),
                    value.shape,
                )
        key = (placement_by_task[task_id], value_id)
        uses_by_key.setdefault(key, []).append(
            (task_id, access, role, tensor_slice)
        )
        requirement_keys.append(
            (
                key,
                task_id,
                role,
                operand_index,
                contribution_rank,
                access,
                tensor_slice,
            )
        )

    root_by_key = {
        key: _minimum_root(
            key[1],
            tuple(view for _task, _access, _role, view in accesses),
            value_index[key[1]].dtype,
        )
        for key, accesses in uses_by_key.items()
    }
    alias_root_key_by_key: dict[tuple[int, str], tuple[int, str]] = {}
    for key in uses_by_key:
        source_value_id = alias_source_by_value.get(key[1])
        if source_value_id is None:
            continue
        source_key = (key[0], source_value_id)
        source_root = root_by_key.get(source_key)
        alias_root = root_by_key[key]
        source_value = value_index.get(source_value_id)
        alias_value = value_index[key[1]]
        if (
            source_root is None
            or source_value is None
            or source_root.offset != alias_root.offset
            or source_root.shape != alias_root.shape
            or source_value.dtype is not alias_value.dtype
            or source_value.logical_layout != alias_value.logical_layout
        ):
            _fail(
                "optimizer alias output and state root require one exact view",
                f"schedule.buffer_views.{key[1]}",
            )
        alias_root_key_by_key[key] = source_key

    cursor_by_core_region: dict[tuple[int, str], int] = {}
    binding_by_key: dict[tuple[int, str], BufferBinding] = {}
    role_initiator = {
        BufferUseRole.COMP_INPUT: MemoryInitiator.COMPUTE,
        BufferUseRole.COMP_OUTPUT: MemoryInitiator.COMPUTE,
        BufferUseRole.SEND_SOURCE: MemoryInitiator.DTE,
        BufferUseRole.RECV_DESTINATION: MemoryInitiator.NOC_RX,
        BufferUseRole.REDUCE_INPUT: MemoryInitiator.COMPUTE,
        BufferUseRole.REDUCE_OUTPUT: MemoryInitiator.COMPUTE,
        BufferUseRole.LOCAL_COPY_SOURCE: MemoryInitiator.LSU,
        BufferUseRole.LOCAL_COPY_DESTINATION: MemoryInitiator.LSU,
        BufferUseRole.DMA_SOURCE: MemoryInitiator.LSU,
        BufferUseRole.DMA_DESTINATION: MemoryInitiator.LSU,
    }
    communication_roles = {
        BufferUseRole.SEND_SOURCE,
        BufferUseRole.RECV_DESTINATION,
        BufferUseRole.REDUCE_INPUT,
        BufferUseRole.REDUCE_OUTPUT,
    }
    forced_region_by_key: dict[tuple[int, str], object] = {}
    allocation_keys: list[tuple[int, str]] = []
    for task in topological:
        if task.kind is not SemanticTaskKind.REDUCE:
            continue
        group_requirements = tuple(
            item for item in requirement_keys
            if item[1] == task.id
            and item[2] in (BufferUseRole.REDUCE_INPUT, BufferUseRole.REDUCE_OUTPUT)
        )
        group_keys = tuple(item[0] for item in group_requirements)
        if len(group_keys) != len(set(group_keys)):
            _fail(
                "LOCAL_REDUCE operands must have distinct buffer keys",
                f"projection.dags.tasks.{task.id}",
            )
        core_id = placement_by_task[task.id]
        core = next(item for item in cores if item.runtime_core_id == core_id)
        profile = profile_index[core.sram_profile_ref]
        required_initiators = {
            role_initiator[role]
            for key in group_keys
            for _task_id, _access, role, _view in uses_by_key[key]
        }
        candidates = tuple(
            item for item in sorted(
                profile.regions,
                key=lambda candidate: (candidate.base_bytes, candidate.id),
            )
            if required_initiators.issubset(item.access)
        )
        comm_candidates = tuple(
            item for item in candidates if item.name == "comm"
        )
        if comm_candidates:
            candidates = comm_candidates
        existing_regions = {
            forced_region_by_key[key].id for key in group_keys
            if key in forced_region_by_key
        }
        if len(existing_regions) > 1:
            _fail(
                "streaming LOCAL_REDUCE accumulator regions disagree",
                f"projection.dags.tasks.{task.id}",
            )
        if existing_regions:
            candidates = tuple(
                item for item in candidates if item.id in existing_regions
            )
        if not candidates:
            _fail(
                "LOCAL_REDUCE has no common named SRAM region",
                f"projection.dags.tasks.{task.id}",
            )
        for key in group_keys:
            if key not in forced_region_by_key:
                allocation_keys.append(key)
            forced_region_by_key[key] = candidates[0]
    allocation_keys.extend(
        key
        for key in uses_by_key
        if key not in forced_region_by_key
        and key not in alias_root_key_by_key
    )

    for key in allocation_keys:
        core_id, value_id = key
        tensor_slice = root_by_key[key]
        value = value_index[value_id]
        core = next(item for item in cores if item.runtime_core_id == core_id)
        profile = profile_index[core.sram_profile_ref]
        required_initiators = {
            role_initiator[role]
            for _task_id, _access, role, _view in uses_by_key[key]
        }
        candidates = tuple(
            item
            for item in sorted(
                profile.regions,
                key=lambda candidate: (candidate.base_bytes, candidate.id),
            )
            if required_initiators.issubset(item.access)
        )
        if any(
            role in communication_roles
            for _task_id, _access, role, _view in uses_by_key[key]
        ):
            comm_candidates = tuple(
                item for item in candidates if item.name == "comm"
            )
            if comm_candidates:
                candidates = comm_candidates
        region = forced_region_by_key.get(key)
        if region is None and candidates:
            region = candidates[0]
        if region is None:
            _fail(
                "core SRAM profile has no region for all required initiators",
                "ir1.fabric.sram_profiles.regions",
            )
        element_bytes = _DTYPE_BYTES.get(value.dtype)
        if element_bytes is None:
            _fail(
                "unsupported buffer dtype",
                f"projection.dags.values.{value_id}.dtype",
            )
        size_bytes = math.prod(tensor_slice.shape) * element_bytes
        cursor_key = (core_id, region.id)
        is_reduce_staging = any(
            role in (BufferUseRole.REDUCE_INPUT, BufferUseRole.REDUCE_OUTPUT)
            for _task_id, _access, role, _view in uses_by_key[key]
        )
        # Every owned SRAM buffer has its own native fixed allocation. Even
        # sub-line rank-major reduction contributions must begin at a real
        # hardware-aligned address; the LOCAL_REDUCE source stride carries
        # any physical padding between their logical element spans.
        alignment_bytes = profile.allocation_alignment_bytes
        accesses = uses_by_key[key]
        lifetime_start = min(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        )
        lifetime_end = max(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        ) + 1
        owned = any(
            access is BufferAccess.WRITE
            for _task_id, access, _role, _view in accesses
        )
        # Reuse an exact physical span only when the logical lifetimes are
        # disjoint.  Reduce groups keep their rank-ordered tight-stride ABI.
        reusable = next((
            binding for binding in binding_by_key.values()
            if owned
            and split_k_refined
            and bool(value.consumer_tasks)
            and not is_reduce_staging
            and binding.core_id == core_id
            and binding.region_ref == region.id
            and binding.size_bytes == size_bytes
            and binding.alignment_bytes == alignment_bytes
            and binding.lifetime_end_exclusive <= lifetime_start
            and (
                wire_address_limit_bytes is None
                or (
                    binding.value_id not in terminal_value_ids
                )
            )
            and all(
                other.core_id != core_id
                or other.region_ref != region.id
                or binding.region_offset_bytes + size_bytes
                    <= other.region_offset_bytes
                or other.region_offset_bytes + other.size_bytes
                    <= binding.region_offset_bytes
                or other.lifetime_end_exclusive <= lifetime_start
                for other in binding_by_key.values()
            )
        ), None)
        sequential_offset = _align_up(
            cursor_by_core_region.get(cursor_key, 0), alignment_bytes
        )
        offset = (
            reusable.region_offset_bytes if reusable is not None
            else sequential_offset
        )
        if wire_address_limit_bytes is not None:
            # Compute record SRAM addresses have a uint16 absolute wire.  An
            # opt-in profile must fit *every* SRAM view inside that extent,
            # while the actual hardware capacity remains unchanged.  BORROWED
            # ProgramIO inputs are all initialized before the first task:
            # protect their bytes from t=0 through their last real reader.
            addressable = min(
                region.size_bytes,
                wire_address_limit_bytes - region.base_bytes,
            )
            if addressable < size_bytes:
                _fail(
                    f"wire-addressable SRAM capacity exceeded: required={size_bytes}, "
                    f"available={max(addressable, 0)}, value={value_id!r}",
                    f"schedule.die_{dag.die_id}.core_{core_id}.{region.id}",
                )
            # ProgramIO seeds terminal timing outputs before simulation.
            # Their physical bytes must not overlap any earlier lifetime:
            # a timing-only compute does not itself rewrite missing bytes.
            # Otherwise the late output can occupy a reclaimed hole and its
            # terminal validity depends on incidental previous traffic.
            terminal_output = owned and value_id in terminal_value_ids
            new_start = (
                0 if not owned or terminal_output else lifetime_start
            )
            if terminal_output:
                lifetime_end = terminal_end_by_core[core_id]
            blockers = tuple(
                binding for binding in binding_by_key.values()
                if binding.core_id == core_id
                and binding.region_ref == region.id
                and (
                    0 if binding.ownership is BufferOwnership.BORROWED
                    or binding.value_id in terminal_value_ids
                    else binding.lifetime_start
                ) < lifetime_end
                and new_start < (
                    terminal_end_by_core[binding.core_id]
                    if binding.ownership is BufferOwnership.OWNED
                    and binding.value_id in terminal_value_ids
                    else binding.lifetime_end_exclusive
                )
            )
            gap_offsets = {0}
            gap_offsets.update(
                _align_up(
                    binding.region_offset_bytes + binding.size_bytes,
                    alignment_bytes,
                )
                for binding in blockers
            )
            legal_offsets = tuple(
                candidate for candidate in sorted(gap_offsets)
                if candidate + size_bytes <= addressable
                and all(
                    candidate + size_bytes <= binding.region_offset_bytes
                    or binding.region_offset_bytes + binding.size_bytes <= candidate
                    for binding in blockers
                )
            )
            if not legal_offsets:
                _fail(
                    f"wire-addressable SRAM liveness capacity exceeded: "
                    f"required={size_bytes}, available={addressable}, "
                    f"value={value_id!r}, lifetime=({new_start},{lifetime_end})",
                    f"schedule.die_{dag.die_id}.core_{core_id}.{region.id}",
                )
            offset = legal_offsets[0]
            # The native fixed allocator also imposes the *hardware* minimum
            # alignment.  Packed reduction inputs may use a smaller logical
            # stride, but only a matching physical SRAM profile can execute
            # their fixed addresses.  Reject incompatible profiles at compile
            # time instead of letting a valid NPUP crash during Decode.
            absolute_address = region.base_bytes + offset
            if absolute_address % profile.allocation_alignment_bytes:
                _fail(
                    "fixed SRAM allocation address violates physical alignment: "
                    f"address={absolute_address}, "
                    f"required={profile.allocation_alignment_bytes}, "
                    f"value={value_id!r}",
                    f"schedule.die_{dag.die_id}.core_{core_id}.{region.id}",
                )
        # Preserve every previously fitting identity schedule byte-for-byte.
        # Only when append allocation would fail, place an owned nonterminal
        # value into a gap whose existing lifetimes are disjoint.  This makes
        # capacity a liveness property without weakening overlap validation.
        if (
            reusable is None
            and offset + size_bytes > region.size_bytes
            and (owned or value_id in state_value_ids)
            and (bool(value.consumer_tasks) or value_id in state_value_ids)
        ):
            blockers = tuple(
                binding for binding in binding_by_key.values()
                if binding.core_id == core_id
                and binding.region_ref == region.id
                and binding.lifetime_start < lifetime_end
                and lifetime_start < binding.lifetime_end_exclusive
            )
            gap_offsets = {0}
            gap_offsets.update(
                _align_up(
                    binding.region_offset_bytes + binding.size_bytes,
                    alignment_bytes,
                )
                for binding in blockers
            )
            legal_offsets = tuple(
                candidate
                for candidate in sorted(gap_offsets)
                if candidate + size_bytes <= region.size_bytes
                and all(
                    candidate + size_bytes <= binding.region_offset_bytes
                    or binding.region_offset_bytes + binding.size_bytes <= candidate
                    for binding in blockers
                )
            )
            if legal_offsets:
                offset = legal_offsets[0]
        if offset + size_bytes > region.size_bytes:
            _fail(
                (
                    "SRAM capacity exceeded for named region "
                    f"{region.name!r}: required={offset + size_bytes}, "
                    f"available={region.size_bytes}, value={value_id!r}, "
                    f"size={size_bytes}, lifetime=({lifetime_start},{lifetime_end})"
                ),
                f"schedule.die_{dag.die_id}.core_{core_id}.{region.id}",
            )
        if reusable is None and offset == sequential_offset:
            cursor_by_core_region[cursor_key] = offset + size_bytes
        accesses = uses_by_key[key]
        lifetime_start = min(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        )
        lifetime_end = max(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        ) + 1
        owned = any(
            access is BufferAccess.WRITE
            for _task_id, access, _role, _view in accesses
        )
        identity_key = {
            "dag_id": dag.id,
            "core_id": core_id,
            "value_id": value_id,
            "tensor_slice": tensor_slice,
        }
        binding_id = stable_artifact_id(
            "buffer_binding",
            identity_key,
            schema_version=NAIVE_INTRADIE_POLICY_SCHEMA_VERSION,
        )
        storage_id = stable_artifact_id(
            "buffer_storage",
            {
                **identity_key,
                "region_ref": region.id,
                "region_offset_bytes": offset,
                "size_bytes": size_bytes,
            },
            schema_version=NAIVE_INTRADIE_POLICY_SCHEMA_VERSION,
        )
        binding_by_key[key] = BufferBinding(
            id=binding_id,
            value_id=value_id,
            tensor_slice=tensor_slice,
            core_id=core_id,
            region_ref=region.id,
            region_offset_bytes=offset,
            size_bytes=size_bytes,
            alignment_bytes=alignment_bytes,
            banks=_banks(
                region.base_bytes + offset,
                size_bytes,
                bank_count=profile.bank_count,
                interleave_bytes=profile.bank_interleave_bytes,
            ),
            storage_id=storage_id,
            alias_of=None,
            ownership=(
                BufferOwnership.OWNED if owned else BufferOwnership.BORROWED
            ),
            lifetime_start=lifetime_start,
            lifetime_end_exclusive=lifetime_end,
            dtype=value.dtype,
            layout=value.logical_layout,
        )
    for key, source_key in alias_root_key_by_key.items():
        core_id, value_id = key
        tensor_slice = root_by_key[key]
        value = value_index[value_id]
        root = binding_by_key.get(source_key)
        if root is None:
            _fail(
                "optimizer alias root must be allocated before its output",
                f"schedule.buffer_views.{value_id}",
            )
        element_bytes = _DTYPE_BYTES[value.dtype]
        size_bytes = math.prod(tensor_slice.shape) * element_bytes
        if (
            size_bytes != root.size_bytes
            or tensor_slice.offset != root.tensor_slice.offset
            or tensor_slice.shape != root.tensor_slice.shape
        ):
            _fail(
                "optimizer alias binding must equal its state root span",
                f"schedule.buffer_views.{value_id}",
            )
        accesses = uses_by_key[key]
        lifetime_start = min(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        )
        lifetime_end = max(
            position_by_task[task_id]
            for task_id, _access, _role, _view in accesses
        ) + 1
        identity_key = {
            "dag_id": dag.id,
            "core_id": core_id,
            "value_id": value_id,
            "tensor_slice": tensor_slice,
        }
        binding_by_key[key] = BufferBinding(
            id=stable_artifact_id(
                "buffer_binding",
                identity_key,
                schema_version=NAIVE_INTRADIE_POLICY_SCHEMA_VERSION,
            ),
            value_id=value_id,
            tensor_slice=tensor_slice,
            core_id=root.core_id,
            region_ref=root.region_ref,
            region_offset_bytes=root.region_offset_bytes,
            size_bytes=root.size_bytes,
            alignment_bytes=root.alignment_bytes,
            banks=root.banks,
            storage_id=root.storage_id,
            alias_of=root.id,
            ownership=BufferOwnership.ALIASED,
            lifetime_start=lifetime_start,
            lifetime_end_exclusive=lifetime_end,
            dtype=value.dtype,
            layout=value.logical_layout,
        )
    buffer_bindings = tuple(binding_by_key.values())
    task_buffer_uses = tuple(
        sorted(
            (
                TaskBufferUse(
                    task_id,
                    binding_by_key[key].id,
                    access,
                    role,
                    operand_index,
                    contribution_rank,
                    tensor_slice,
                )
                for (
                    key,
                    task_id,
                    role,
                    operand_index,
                    contribution_rank,
                    access,
                    tensor_slice,
                ) in requirement_keys
            ),
            key=lambda use: (
                use.task_id,
                _USE_ROLE_ORDER[use.role],
                use.operand_index,
                (
                    use.contribution_rank
                    if use.contribution_rank is not None
                    else -1
                ),
                use.binding_id,
                use.access.value,
                use.tensor_slice.offset,
                use.tensor_slice.shape,
            ),
        )
    )
    state_tasks = tuple(
        task
        for task in topological
        if task.kind
        in (SemanticTaskKind.DMA_IN, SemanticTaskKind.DMA_OUT)
    )
    manifest = ir1.persistent_state_manifest
    if state_tasks and manifest is None:
        _fail(
            "state DMA requires a persistent-state manifest",
            "ir1.persistent_state_manifest",
        )
    hbm_by_state = (
        {
            binding.state_ref: binding
            for binding in manifest.bindings
        }
        if manifest is not None
        else {}
    )
    task_state_uses = tuple(
        sorted(
            (
                TaskStateUse(
                    task.id,
                    hbm_by_state[task.dma.state_ref].id,
                    (
                        StateUseAccess.READ
                        if task.kind is SemanticTaskKind.DMA_IN
                        else StateUseAccess.WRITE
                    ),
                )
                for task in state_tasks
                if task.dma is not None
            ),
            key=lambda use: (
                use.task_id,
                use.hbm_binding_ref,
                use.access.value,
            ),
        )
    )
    route_catalog = {
        route.id: route
        for group in ir1.groups
        for route in group.embedding.routes
    }
    for route in ir1.cross_routes:
        if route.id in route_catalog:
            _fail("route ids must be globally unique", "ir1.cross_routes")
        route_catalog[route.id] = route
    if dp_route_plan is not None:
        for group in dp_route_plan.dp_groups:
            for route in group.embedding.routes:
                if dag.die_id not in route.die_path:
                    continue
                if route.id in route_catalog:
                    _fail("DP route must be distinct from local TP/cross route",
                          "dp_route_plan.dp_groups")
                route_catalog[route.id] = route
    ports = {port.id: port for port in die.ports}
    cores_by_id = {core.runtime_core_id: core for core in cores}
    flow_routes: list[FlowRouteBinding] = []
    flow_by_id = {flow.id: flow for flow in dag.flows}
    for flow in dag.flows:
        route = route_catalog.get(flow.pair_route_ref)
        if route is None:
            _fail(
                "SemanticFlow references an unknown route",
                f"dag.flows.{flow.id}.pair_route_ref",
            )
        die_position = route.die_path.index(dag.die_id)
        local_task = next(
            task_by_id[task_id] for task_id in flow.task_ids
        )
        if die_position == 0:
            role = FlowRouteRole.SOURCE
            ingress = None
            first_hop = route.hops[0]
            egress = PortLeg(first_hop.link_ref, first_hop.source_port_ref)
            start = cores_by_id[placement_by_task[local_task.id]].noc_coord
            end = ports[egress.port_ref].noc_coord
        elif die_position == len(route.die_path) - 1:
            role = FlowRouteRole.DESTINATION
            last_hop = route.hops[-1]
            ingress = PortLeg(
                last_hop.link_ref,
                last_hop.destination_port_ref,
            )
            egress = None
            start = ports[ingress.port_ref].noc_coord
            end = cores_by_id[placement_by_task[local_task.id]].noc_coord
        else:
            role = FlowRouteRole.TRANSIT
            ingress_hop = route.hops[die_position - 1]
            egress_hop = route.hops[die_position]
            ingress = PortLeg(
                ingress_hop.link_ref,
                ingress_hop.destination_port_ref,
            )
            egress = PortLeg(
                egress_hop.link_ref,
                egress_hop.source_port_ref,
            )
            start = ports[ingress.port_ref].noc_coord
            end = ports[egress.port_ref].noc_coord
        flow_routes.append(
            FlowRouteBinding(
                flow.id,
                flow.pair_route_ref,
                role,
                ingress,
                egress,
                _xy_path(start, end),
            )
        )
    runtime_tasks = tuple(
        task
        for task in topological
        if task.kind
        in (
            SemanticTaskKind.SEND,
            SemanticTaskKind.RECV,
            SemanticTaskKind.WAIT,
            SemanticTaskKind.BARRIER,
        )
        or (task.kind is SemanticTaskKind.COMP
            and task.op_kind in (OpKind.MOE_ROUTE_FREEZE,
                                 OpKind.MOE_DISPATCH))
    )
    runtime_token_by_task = {
        task.id: stable_artifact_id(
            "runtime_token",
            {"dag_id": dag.id, "task_id": task.id},
            schema_version=NAIVE_INTRADIE_POLICY_SCHEMA_VERSION,
        )
        for task in runtime_tasks
        if task.kind is not SemanticTaskKind.WAIT
    }
    for task in runtime_tasks:
        if task.kind is not SemanticTaskKind.WAIT:
            continue
        assert task.sync is not None
        waited_recvs = tuple(
            task_by_id[dependency]
            for dependency in task.deps
            if task_by_id[dependency].kind is SemanticTaskKind.RECV
            and transfer_task_endpoint_rank(task_by_id[dependency])
            == transfer_task_endpoint_rank(task)
            and task_by_id[dependency].sync is not None
            and task_by_id[dependency].sync.completion_event
            == task.sync.wait_event
        )
        if len(waited_recvs) != 1:
            _fail(
                "WAIT must identify exactly one same-rank RECV dependency by wait event",
                f"projection.dags.tasks.{task.id}",
            )
        runtime_token_by_task[task.id] = runtime_token_by_task[
            waited_recvs[0].id
        ]

    runtime_bindings = tuple(
        LogicalRuntimeBinding(
            task.id,
            task.flow_id,
            (
                flow_by_id[task.flow_id].logical_channel
                if task.flow_id is not None
                else None
            ),
            (
                task.sync.wait_event
                if task.kind is SemanticTaskKind.WAIT and task.sync is not None
                else task.sync.barrier.id
                if task.kind is SemanticTaskKind.BARRIER
                and task.sync is not None
                and task.sync.barrier is not None
                else task.sync.completion_event if task.sync is not None else None
            ),
            runtime_token_by_task[task.id],
        )
        for task in runtime_tasks
    )
    from ..schema.moe_expert_scratch import derive_moe_expert_scratch_bindings
    expert_scratch = derive_moe_expert_scratch_bindings(
        dag, ir1, placements, buffer_bindings, task_buffer_uses, core_orders)
    result = IntraDieSchedule.create(
        producer_pass="intra_die_schedule",
        moe_expert_scratch_bindings=expert_scratch,
        dag_id=dag.id,
        die_id=dag.die_id,
        placements=placements,
        buffer_bindings=buffer_bindings,
        task_buffer_uses=task_buffer_uses,
        task_state_uses=task_state_uses,
        flow_routes=tuple(flow_routes),
        runtime_bindings=runtime_bindings,
        core_orders=core_orders,
    )
    result.validate_against(
        dag, ir1, dp_route_plan=dp_route_plan,
        remote_state_stagings=remote_state_stagings,
    )
    return result


class NaiveIntraDiePolicy:
    """Sequential allocator and component-round-robin scheduler."""

    def __init__(self, *, wire_address_limit_bytes: int | None = None) -> None:
        if wire_address_limit_bytes is not None and (
            type(wire_address_limit_bytes) is not int
            or wire_address_limit_bytes < 64
            or wire_address_limit_bytes > 65536
            or wire_address_limit_bytes % 64
        ):
            _fail("wire address limit must be aligned within the uint16 SRAM ABI",
                  "wire_address_limit_bytes")
        self.wire_address_limit_bytes = wire_address_limit_bytes

    def schedule(
        self,
        projection: IR2ProjectionResult,
        ir1: IR1,
        *,
        dp_route_plan: DenseDP2RoutePlan | None = None,
        dp_projected_tasks: DenseDP2ProjectedTasks | None = None,
        dp_replica_index: int | None = None,
    ) -> IntraDieScheduleSet:
        if type(projection) is not IR2ProjectionResult:
            _fail("must be an IR2ProjectionResult", "projection")
        if type(ir1) is not IR1:
            _fail("must be an IR1", "ir1")
        projection.validate("projection")
        ir1.validate("ir1")
        if projection.source_ir1_id != ir1.id:
            _fail("projection references a different IR-1", "projection.source_ir1_id")
        schedules = tuple(
            _ordinary_schedule(
                dag, ir1,
                wire_address_limit_bytes=self.wire_address_limit_bytes,
                dp_route_plan=dp_route_plan,
                remote_state_stagings=tuple(
                    contract for contract in projection.remote_state_stagings
                    if contract.id in dag.remote_state_staging_ids
                ),
            ) for dag in projection.dags
        )
        result = IntraDieScheduleSet.create(
            producer_pass="intra_die_schedule",
            source_projection_id=projection.id,
            source_ir1_id=ir1.id,
            schedules=schedules,
        )
        result.validate_against(
            projection, ir1,
            dp_route_plan=dp_route_plan,
            dp_projected_tasks=dp_projected_tasks,
            dp_replica_index=dp_replica_index,
        )
        return result


__all__ = [
    "NAIVE_INTRADIE_POLICY_SCHEMA_VERSION",
    "NaiveIntraDiePolicy",
]
