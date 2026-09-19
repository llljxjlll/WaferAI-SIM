from __future__ import annotations

from dataclasses import replace
import struct
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.schema.common import DType, ProfileKey
from llm.frontend.wafer_frontend.schema.embedding_row_staging import (
    EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION,
    EmbeddingRowStagingPlan,
    EmbeddingRowTransfer,
)
from llm.frontend.wafer_frontend.schema.ir0 import (
    EmbeddingTablePlacement,
    EmbeddingWorkload,
    StateAccess,
    StateAccessMode,
)
from llm.frontend.wafer_frontend.schema.persistent_state import (
    HbmBinding,
    PersistentStateAccess,
    PersistentStateDecl,
    PersistentStateIdentity,
    PersistentStateLifetime,
    StateKind,
)


def _plan(
    *,
    tokens: tuple[int, ...] = (127,),
    budget: int = 65536,
    max_rows: int | None = None,
) -> EmbeddingRowStagingPlan:
    identity = PersistentStateIdentity.create(
        kind=StateKind.PARAMETER,
        instance_ref="dense.tp16",
        mesh_ref="mesh.2x8",
        request_ref=None,
        layer_index=None,
        tensor_ref="dense.tp16.embedding.weight",
        shard_index=0,
        generation=0,
    )
    declaration = PersistentStateDecl.create(
        identity=identity,
        shape=(128, 256),
        dtype=DType.FP16,
        layout="VH_replicated",
        lifetime=PersistentStateLifetime.PERSISTENT,
        access=PersistentStateAccess.READ_ONLY,
    )
    access = StateAccess.create(
        node_ref="dense.tp16.embedding",
        state_ref=declaration.id,
        mode=StateAccessMode.READ,
        rank=0,
    )
    return EmbeddingRowStagingPlan.create(
        producer_pass="static_embedding_row_staging",
        source_state_ref=declaration.id,
        source_state_access_ref=access.id,
        source_tensor_ref=identity.tensor_ref or "",
        rank=0,
        vocab_size=128,
        hidden_size=256,
        logical_rows=len(tokens) * 16,
        rank_rows=len(tokens),
        tp_degree=16,
        global_token_ids=tokens,
        sram_budget_bytes=budget,
        max_rows_per_transfer=max_rows,
    )


def _state_abi(plan: EmbeddingRowStagingPlan):
    identity = PersistentStateIdentity.create(
        kind=StateKind.PARAMETER,
        instance_ref="dense.tp16",
        mesh_ref="mesh.2x8",
        request_ref=None,
        layer_index=None,
        tensor_ref=plan.source_tensor_ref,
        shard_index=0,
        generation=0,
    )
    declaration = PersistentStateDecl.create(
        identity=identity,
        shape=(plan.vocab_size, plan.hidden_size),
        dtype=DType.FP16,
        layout="VH_replicated",
        lifetime=PersistentStateLifetime.PERSISTENT,
        access=PersistentStateAccess.READ_ONLY,
    )
    assert declaration.id == plan.source_state_ref
    binding = HbmBinding.create(
        state_ref=declaration.id,
        die_id=0,
        address=0x200000,
        size_bytes=declaration.tensor_bytes,
    )
    access = StateAccess.create(
        node_ref="dense.tp16.embedding",
        state_ref=declaration.id,
        mode=StateAccessMode.READ,
        rank=plan.rank,
    )
    assert access.id == plan.source_state_access_ref
    return declaration, binding, access


class EmbeddingRowStagingPlanTest(unittest.TestCase):
    def test_tp16_keeps_full_vocab_and_stages_only_selected_row(self) -> None:
        plan = _plan()

        self.assertEqual(
            plan.schema_version,
            EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION,
        )
        self.assertEqual(plan.full_table_bytes, 65536)
        self.assertEqual(plan.staged_table_bytes, 512)
        self.assertEqual(plan.remapped_indices_bytes, 4)
        self.assertEqual(plan.logical_rows, 16)
        self.assertEqual(plan.rank_rows, 1)
        self.assertEqual(plan.logical_output_elements, 4096)
        self.assertEqual(plan.rank_output_elements, 256)
        self.assertEqual(plan.unique_global_rows, (127,))
        self.assertEqual(plan.local_token_ids, (0,))
        self.assertEqual(plan.remapped_index_payload(), struct.pack("<i", 0))
        self.assertEqual(
            plan.transfers,
            (
                EmbeddingRowTransfer(
                    source_row_start=127,
                    row_count=1,
                    destination_row_start=0,
                    state_offset_bytes=65024,
                    destination_offset_bytes=0,
                    length_bytes=512,
                ),
            ),
        )

    def test_deduplicates_remaps_and_coalesces_contiguous_source_rows(self) -> None:
        plan = _plan(tokens=(7, 5, 7, 6, 100))

        self.assertEqual(plan.unique_global_rows, (5, 6, 7, 100))
        self.assertEqual(plan.local_token_ids, (2, 0, 2, 1, 3))
        self.assertEqual(
            tuple((item.source_row_start, item.row_count,
                   item.destination_row_start) for item in plan.transfers),
            ((5, 3, 0), (100, 1, 3)),
        )
        self.assertEqual(
            plan.remapped_index_payload(),
            struct.pack("<iiiii", 2, 0, 2, 1, 3),
        )

    def test_transfer_limit_splits_a_contiguous_run_canonically(self) -> None:
        plan = _plan(tokens=(5, 6, 7, 8, 9), max_rows=2)
        self.assertEqual(
            tuple((item.source_row_start, item.row_count) for item in plan.transfers),
            ((5, 2), (7, 2), (9, 1)),
        )

    def test_exact_logical_workload_is_preserved(self) -> None:
        plan = _plan(tokens=(5, 6, 100))
        workload = EmbeddingWorkload(
            profile=ProfileKey(
                prefill_tokens=48,
                decode_tokens=0,
                num_seqs=1,
                context_sum=48,
                context_max=48,
                kv_pages=1,
                expert_load=None,
            ),
            logical_index_shape=(48,),
            rank_index_shape=(3,),
            logical_table_shape=(128, 256),
            rank_table_shape=(128, 256),
            logical_output_shape=(48, 256),
            rank_output_shape=(3, 256),
            table_placement=EmbeddingTablePlacement.REPLICATED,
            index_dtype=DType.INT32,
            table_dtype=DType.FP16,
            output_dtype=DType.FP16,
        )

        plan.validate_workload(workload)
        with self.assertRaisesRegex(SchemaError, "complete logical/rank"):
            plan.validate_workload(
                replace(
                    workload,
                    logical_table_shape=(127, 256),
                    rank_table_shape=(127, 256),
                )
            )

    def test_exact_state_abi_and_absolute_hbm_ranges(self) -> None:
        plan = _plan(tokens=(5, 6, 100))
        declaration, binding, access = _state_abi(plan)

        plan.validate_state_abi(declaration, binding, access)
        self.assertEqual(
            plan.absolute_hbm_ranges(binding),
            (
                (binding.address + 5 * 512, binding.address + 7 * 512),
                (binding.address + 100 * 512, binding.address + 101 * 512),
            ),
        )
        self.assertEqual(binding.size_bytes, 65536)

        forged = replace(plan, transfers=(
            replace(plan.transfers[0], state_offset_bytes=65536),
            plan.transfers[1],
        ))
        with self.assertRaises(SchemaError):
            forged.absolute_hbm_ranges(binding)

    def test_rejects_dynamic_or_out_of_range_trace_and_capacity_escape(self) -> None:
        with self.assertRaisesRegex(SchemaError, "must be greater than zero"):
            _plan(tokens=())
        with self.assertRaisesRegex(SchemaError, "signed INT32"):
            replace(_plan(), global_token_ids=(1 << 31,)).validate()
        with self.assertRaisesRegex(SchemaError, "logical vocabulary row"):
            _plan(tokens=(128,))
        with self.assertRaisesRegex(SchemaError, "SRAM staging budget"):
            _plan(tokens=(1, 2), budget=1027)
        with self.assertRaisesRegex(SchemaError, "16-bit wire-address"):
            _plan(tokens=(1,), budget=65537)

    def test_rejects_tampered_remap_windows_counts_and_identity(self) -> None:
        plan = _plan(tokens=(5, 6, 100))
        mutations = (
            replace(plan, local_token_ids=(0, 0, 0)),
            replace(plan, full_table_bytes=1024),
            replace(plan, logical_rows=3),
            replace(plan, token_trace_sha256="0" * 64),
            replace(plan, id="forged"),
            replace(
                plan,
                transfers=(
                    replace(plan.transfers[0], length_bytes=511),
                    plan.transfers[1],
                ),
            ),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                with self.assertRaises(SchemaError):
                    mutation.validate()

    def test_rejects_state_access_or_binding_that_weakens_whole_table_abi(self) -> None:
        plan = _plan()
        declaration, binding, access = _state_abi(plan)

        wrong_binding = HbmBinding.create(
            state_ref=declaration.id,
            die_id=0,
            address=binding.address,
            size_bytes=512,
        )
        with self.assertRaisesRegex(SchemaError, "whole-table StateABI"):
            plan.validate_state_abi(declaration, wrong_binding, access)

        sliced_access = StateAccess.create(
            node_ref=access.node_ref,
            state_ref=declaration.id,
            mode=StateAccessMode.READ,
            rank=0,
            read_offset=(127, 0),
            read_shape=(1, 256),
        )
        with self.assertRaisesRegex(SchemaError, "whole-state READ"):
            plan.validate_state_abi(declaration, binding, sliced_access)


if __name__ == "__main__":
    unittest.main()
