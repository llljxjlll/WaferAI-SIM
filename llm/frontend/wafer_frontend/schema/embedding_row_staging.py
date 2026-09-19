"""Exact static-token row staging contract for replicated embeddings.

The production embedding table remains one complete persistent HBM state.  A
plan selects only rows named by an immutable rank-local token trace, transfers
canonical contiguous source windows into one packed SRAM table, and remaps the
indices to that packed table.  This module deliberately does not weaken the
existing EMBEDDING_LOOKUP ABI: consumers must opt in to a row-staging-aware
record before a plan can be used by production lowering.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

from ..errors import SchemaError
from .common import (
    DType,
    UINT64_MAX,
    stable_artifact_id,
    validate_nonempty,
    validate_uint64,
)
from .ir0 import (
    EmbeddingTablePlacement,
    EmbeddingWorkload,
    StateAccess,
    StateAccessMode,
)
from .persistent_state import (
    HbmBinding,
    PersistentStateAccess,
    PersistentStateDecl,
    PersistentStateLifetime,
    StateKind,
)


EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION = (
    "wafer_frontend.embedding_row_staging_plan/v1alpha1"
)
EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES = 1 << 16

_INT32_MAX = (1 << 31) - 1


def _positive(value: int, path: str) -> None:
    validate_uint64(value, path)
    if value == 0:
        raise SchemaError("must be greater than zero", path=path)


def _checked_mul(left: int, right: int, path: str) -> int:
    validate_uint64(left, f"{path}.left")
    validate_uint64(right, f"{path}.right")
    if left and right > UINT64_MAX // left:
        raise SchemaError("unsigned 64-bit multiplication overflows", path=path)
    return left * right


def _trace_bytes(token_ids: tuple[int, ...]) -> bytes:
    return b"".join(struct.pack("<i", token_id) for token_id in token_ids)


@dataclass(frozen=True, slots=True)
class EmbeddingRowTransfer:
    """One dense HBM row interval copied into the packed SRAM table."""

    source_row_start: int
    row_count: int
    destination_row_start: int
    state_offset_bytes: int
    destination_offset_bytes: int
    length_bytes: int

    def validate(
        self,
        *,
        row_bytes: int,
        vocab_size: int,
        staged_rows: int,
        path: str = "embedding_row_transfer",
    ) -> None:
        _positive(row_bytes, f"{path}.row_bytes")
        _positive(vocab_size, f"{path}.vocab_size")
        _positive(staged_rows, f"{path}.staged_rows")
        validate_uint64(self.source_row_start, f"{path}.source_row_start")
        _positive(self.row_count, f"{path}.row_count")
        validate_uint64(
            self.destination_row_start,
            f"{path}.destination_row_start",
        )
        validate_uint64(self.state_offset_bytes, f"{path}.state_offset_bytes")
        validate_uint64(
            self.destination_offset_bytes,
            f"{path}.destination_offset_bytes",
        )
        _positive(self.length_bytes, f"{path}.length_bytes")
        if self.source_row_start + self.row_count > vocab_size:
            raise SchemaError(
                "source row interval exceeds the logical vocabulary",
                path=f"{path}.row_count",
            )
        if self.destination_row_start + self.row_count > staged_rows:
            raise SchemaError(
                "destination row interval exceeds the packed table",
                path=f"{path}.row_count",
            )
        expected_length = _checked_mul(
            self.row_count, row_bytes, f"{path}.length_bytes"
        )
        if (
            self.state_offset_bytes != self.source_row_start * row_bytes
            or self.destination_offset_bytes
            != self.destination_row_start * row_bytes
            or self.length_bytes != expected_length
        ):
            raise SchemaError(
                "byte ranges must exactly encode their row intervals",
                path=path,
            )


@dataclass(frozen=True, slots=True)
class EmbeddingRowStagingPlan:
    """Static-token gather plan that preserves the full embedding StateABI."""

    schema_version: str
    producer_pass: str
    id: str
    source_state_ref: str
    source_state_access_ref: str
    source_tensor_ref: str
    rank: int
    vocab_size: int
    hidden_size: int
    logical_rows: int
    rank_rows: int
    tp_degree: int
    table_dtype: DType
    index_dtype: DType
    output_dtype: DType
    global_token_ids: tuple[int, ...]
    token_trace_sha256: str
    unique_global_rows: tuple[int, ...]
    local_token_ids: tuple[int, ...]
    transfers: tuple[EmbeddingRowTransfer, ...]
    row_bytes: int
    full_table_bytes: int
    staged_table_bytes: int
    remapped_indices_bytes: int
    logical_output_elements: int
    rank_output_elements: int
    sram_budget_bytes: int
    max_rows_per_transfer: int | None

    @classmethod
    def create(
        cls,
        *,
        producer_pass: str,
        source_state_ref: str,
        source_state_access_ref: str,
        source_tensor_ref: str,
        rank: int,
        vocab_size: int,
        hidden_size: int,
        logical_rows: int,
        rank_rows: int,
        tp_degree: int,
        global_token_ids: tuple[int, ...],
        sram_budget_bytes: int,
        max_rows_per_transfer: int | None = None,
    ) -> "EmbeddingRowStagingPlan":
        """Build the unique canonical plan for one immutable rank token trace."""

        for name, value in (
            ("vocab_size", vocab_size),
            ("hidden_size", hidden_size),
            ("logical_rows", logical_rows),
            ("rank_rows", rank_rows),
            ("tp_degree", tp_degree),
            ("sram_budget_bytes", sram_budget_bytes),
        ):
            _positive(value, name)
        validate_uint64(rank, "rank")
        if rank >= tp_degree:
            raise SchemaError("must be less than tp_degree", path="rank")
        if type(global_token_ids) is not tuple or len(global_token_ids) != rank_rows:
            raise SchemaError(
                "must be an immutable trace with exactly rank_rows entries",
                path="global_token_ids",
            )
        if logical_rows != rank_rows * tp_degree:
            raise SchemaError(
                "logical_rows must equal rank_rows*tp_degree",
                path="logical_rows",
            )
        if sram_budget_bytes > EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES:
            raise SchemaError(
                "must not exceed the 16-bit wire-address SRAM extent",
                path="sram_budget_bytes",
            )
        if max_rows_per_transfer is not None:
            _positive(max_rows_per_transfer, "max_rows_per_transfer")

        for index, token_id in enumerate(global_token_ids):
            validate_uint64(token_id, f"global_token_ids[{index}]")
            if token_id > _INT32_MAX or token_id >= vocab_size:
                raise SchemaError(
                    "token id must fit signed INT32 and name a logical vocabulary row",
                    path=f"global_token_ids[{index}]",
                )

        unique_rows = tuple(sorted(set(global_token_ids)))
        local_by_global = {
            global_row: local_row
            for local_row, global_row in enumerate(unique_rows)
        }
        local_token_ids = tuple(
            local_by_global[token_id] for token_id in global_token_ids
        )
        row_bytes = _checked_mul(hidden_size, 2, "row_bytes")
        full_table_bytes = _checked_mul(vocab_size, row_bytes, "full_table_bytes")
        staged_table_bytes = _checked_mul(
            len(unique_rows), row_bytes, "staged_table_bytes"
        )
        remapped_indices_bytes = _checked_mul(
            rank_rows, 4, "remapped_indices_bytes"
        )
        if staged_table_bytes + remapped_indices_bytes > sram_budget_bytes:
            raise SchemaError(
                "packed rows and remapped indices exceed the SRAM staging budget",
                path="sram_budget_bytes",
            )

        transfers: list[EmbeddingRowTransfer] = []
        cursor = 0
        while cursor < len(unique_rows):
            run_end = cursor + 1
            while (
                run_end < len(unique_rows)
                and unique_rows[run_end] == unique_rows[run_end - 1] + 1
                and (
                    max_rows_per_transfer is None
                    or run_end - cursor < max_rows_per_transfer
                )
            ):
                run_end += 1
            count = run_end - cursor
            source_start = unique_rows[cursor]
            transfers.append(
                EmbeddingRowTransfer(
                    source_row_start=source_start,
                    row_count=count,
                    destination_row_start=cursor,
                    state_offset_bytes=source_start * row_bytes,
                    destination_offset_bytes=cursor * row_bytes,
                    length_bytes=count * row_bytes,
                )
            )
            cursor = run_end

        semantic_key = {
            "source_state_ref": source_state_ref,
            "source_state_access_ref": source_state_access_ref,
            "source_tensor_ref": source_tensor_ref,
            "rank": rank,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "logical_rows": logical_rows,
            "rank_rows": rank_rows,
            "tp_degree": tp_degree,
            "table_dtype": DType.FP16,
            "index_dtype": DType.INT32,
            "output_dtype": DType.FP16,
            "global_token_ids": global_token_ids,
            "token_trace_sha256": hashlib.sha256(
                _trace_bytes(global_token_ids)
            ).hexdigest(),
            "unique_global_rows": unique_rows,
            "local_token_ids": local_token_ids,
            "transfers": tuple(transfers),
            "row_bytes": row_bytes,
            "full_table_bytes": full_table_bytes,
            "staged_table_bytes": staged_table_bytes,
            "remapped_indices_bytes": remapped_indices_bytes,
            "logical_output_elements": _checked_mul(
                logical_rows, hidden_size, "logical_output_elements"
            ),
            "rank_output_elements": _checked_mul(
                rank_rows, hidden_size, "rank_output_elements"
            ),
            "sram_budget_bytes": sram_budget_bytes,
            "max_rows_per_transfer": max_rows_per_transfer,
        }
        result = cls(
            schema_version=EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION,
            producer_pass=producer_pass,
            id=stable_artifact_id(
                "embedding_row_staging_plan",
                semantic_key,
                schema_version=EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION,
            ),
            **semantic_key,
        )
        result.validate()
        return result

    def _semantic_key(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in (
                "source_state_ref",
                "source_state_access_ref",
                "source_tensor_ref",
                "rank",
                "vocab_size",
                "hidden_size",
                "logical_rows",
                "rank_rows",
                "tp_degree",
                "table_dtype",
                "index_dtype",
                "output_dtype",
                "global_token_ids",
                "token_trace_sha256",
                "unique_global_rows",
                "local_token_ids",
                "transfers",
                "row_bytes",
                "full_table_bytes",
                "staged_table_bytes",
                "remapped_indices_bytes",
                "logical_output_elements",
                "rank_output_elements",
                "sram_budget_bytes",
                "max_rows_per_transfer",
            )
        }

    def validate(self, path: str = "embedding_row_staging_plan") -> None:
        if self.schema_version != EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION:
            raise SchemaError(
                "unsupported schema version", path=f"{path}.schema_version"
            )
        for name in (
            "producer_pass",
            "source_state_ref",
            "source_state_access_ref",
            "source_tensor_ref",
        ):
            validate_nonempty(getattr(self, name), f"{path}.{name}")
        if self.table_dtype is not DType.FP16:
            raise SchemaError("table must remain FP16", path=f"{path}.table_dtype")
        if self.index_dtype is not DType.INT32:
            raise SchemaError("indices must remain INT32", path=f"{path}.index_dtype")
        if self.output_dtype is not DType.FP16:
            raise SchemaError("output must remain FP16", path=f"{path}.output_dtype")
        for name in (
            "vocab_size",
            "hidden_size",
            "logical_rows",
            "rank_rows",
            "tp_degree",
            "row_bytes",
            "full_table_bytes",
            "staged_table_bytes",
            "remapped_indices_bytes",
            "logical_output_elements",
            "rank_output_elements",
            "sram_budget_bytes",
        ):
            _positive(getattr(self, name), f"{path}.{name}")
        validate_uint64(self.rank, f"{path}.rank")
        if self.rank >= self.tp_degree:
            raise SchemaError("must be less than tp_degree", path=f"{path}.rank")
        if self.sram_budget_bytes > EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES:
            raise SchemaError(
                "must not exceed the 16-bit wire-address SRAM extent",
                path=f"{path}.sram_budget_bytes",
            )
        if self.max_rows_per_transfer is not None:
            _positive(
                self.max_rows_per_transfer,
                f"{path}.max_rows_per_transfer",
            )
        if self.logical_rows != self.rank_rows * self.tp_degree:
            raise SchemaError(
                "logical_rows must equal rank_rows*tp_degree",
                path=f"{path}.logical_rows",
            )
        if len(self.global_token_ids) != self.rank_rows:
            raise SchemaError(
                "trace length must equal rank_rows",
                path=f"{path}.global_token_ids",
            )
        for index, token_id in enumerate(self.global_token_ids):
            validate_uint64(token_id, f"{path}.global_token_ids[{index}]")
            if token_id > _INT32_MAX or token_id >= self.vocab_size:
                raise SchemaError(
                    "token id must fit signed INT32 and name a logical vocabulary row",
                    path=f"{path}.global_token_ids[{index}]",
                )
        expected_unique = tuple(sorted(set(self.global_token_ids)))
        if self.unique_global_rows != expected_unique:
            raise SchemaError(
                "must be the sorted unique global token rows",
                path=f"{path}.unique_global_rows",
            )
        expected_local_map = {
            global_row: local_row
            for local_row, global_row in enumerate(expected_unique)
        }
        expected_local = tuple(
            expected_local_map[token] for token in self.global_token_ids
        )
        if self.local_token_ids != expected_local:
            raise SchemaError(
                "must exactly remap each global token into the packed table",
                path=f"{path}.local_token_ids",
            )
        expected_trace_digest = hashlib.sha256(
            _trace_bytes(self.global_token_ids)
        ).hexdigest()
        if self.token_trace_sha256 != expected_trace_digest:
            raise SchemaError(
                "does not match the canonical little-endian signed INT32 trace",
                path=f"{path}.token_trace_sha256",
            )
        expected_row_bytes = self.hidden_size * 2
        if (
            self.row_bytes != expected_row_bytes
            or self.full_table_bytes != self.vocab_size * expected_row_bytes
            or self.staged_table_bytes
            != len(expected_unique) * expected_row_bytes
            or self.remapped_indices_bytes != self.rank_rows * 4
            or self.logical_output_elements
            != self.logical_rows * self.hidden_size
            or self.rank_output_elements != self.rank_rows * self.hidden_size
        ):
            raise SchemaError(
                "derived byte/work counts are inconsistent",
                path=path,
            )
        if self.staged_table_bytes + self.remapped_indices_bytes > self.sram_budget_bytes:
            raise SchemaError(
                "packed rows and remapped indices exceed the SRAM staging budget",
                path=f"{path}.sram_budget_bytes",
            )
        if not self.transfers:
            raise SchemaError(
                "must transfer at least one selected row",
                path=f"{path}.transfers",
            )
        covered_source: list[int] = []
        destination_cursor = 0
        previous_source_end: int | None = None
        for index, transfer in enumerate(self.transfers):
            transfer_path = f"{path}.transfers[{index}]"
            if type(transfer) is not EmbeddingRowTransfer:
                raise SchemaError(
                    "must be an EmbeddingRowTransfer", path=transfer_path
                )
            transfer.validate(
                row_bytes=self.row_bytes,
                vocab_size=self.vocab_size,
                staged_rows=len(expected_unique),
                path=transfer_path,
            )
            if (
                self.max_rows_per_transfer is not None
                and transfer.row_count > self.max_rows_per_transfer
            ):
                raise SchemaError(
                    "row window exceeds max_rows_per_transfer",
                    path=f"{transfer_path}.row_count",
                )
            if transfer.destination_row_start != destination_cursor:
                raise SchemaError(
                    "packed destination rows must be contiguous and ordered",
                    path=f"{transfer_path}.destination_row_start",
                )
            if (
                previous_source_end is not None
                and transfer.source_row_start <= previous_source_end
            ):
                raise SchemaError(
                    "source windows must be disjoint and canonically ordered",
                    path=f"{transfer_path}.source_row_start",
                )
            if (
                previous_source_end is not None
                and transfer.source_row_start == previous_source_end + 1
                and (
                    self.max_rows_per_transfer is None
                    or self.transfers[index - 1].row_count
                    < self.max_rows_per_transfer
                )
            ):
                raise SchemaError(
                    "adjacent source windows must be maximally coalesced",
                    path=f"{transfer_path}.source_row_start",
                )
            covered_source.extend(
                range(
                    transfer.source_row_start,
                    transfer.source_row_start + transfer.row_count,
                )
            )
            destination_cursor += transfer.row_count
            previous_source_end = transfer.source_row_start + transfer.row_count - 1
        if tuple(covered_source) != expected_unique:
            raise SchemaError(
                "source windows must cover exactly the selected logical rows",
                path=f"{path}.transfers",
            )
        expected_id = stable_artifact_id(
            "embedding_row_staging_plan",
            self._semantic_key(),
            schema_version=EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION,
        )
        if self.id != expected_id:
            raise SchemaError(
                f"unstable artifact id; expected {expected_id!r}",
                path=f"{path}.id",
            )

    def validate_workload(
        self,
        workload: EmbeddingWorkload,
        path: str = "embedding_row_staging_plan",
    ) -> None:
        # Close the plan against the unchanged logical embedding workload.
        self.validate(path)
        if type(workload) is not EmbeddingWorkload:
            raise SchemaError("must be an EmbeddingWorkload", path="workload")
        workload.validate("workload")
        if (
            workload.logical_index_shape != (self.logical_rows,)
            or workload.rank_index_shape != (self.rank_rows,)
            or workload.logical_table_shape
            != (self.vocab_size, self.hidden_size)
            or workload.rank_table_shape != workload.logical_table_shape
            or workload.logical_output_shape
            != (self.logical_rows, self.hidden_size)
            or workload.rank_output_shape
            != (self.rank_rows, self.hidden_size)
            or workload.table_placement
            is not EmbeddingTablePlacement.REPLICATED
            or workload.index_dtype is not self.index_dtype
            or workload.table_dtype is not self.table_dtype
            or workload.output_dtype is not self.output_dtype
            or self.logical_rows != self.rank_rows * self.tp_degree
        ):
            raise SchemaError(
                "plan must preserve the complete logical/rank embedding workload",
                path="workload",
            )

    def validate_state_abi(
        self,
        declaration: PersistentStateDecl,
        binding: HbmBinding,
        access: StateAccess,
        path: str = "embedding_row_staging_plan",
    ) -> None:
        """Close this row plan against the unchanged whole-table StateABI."""

        self.validate(path)
        if type(declaration) is not PersistentStateDecl:
            raise SchemaError("must be a PersistentStateDecl", path="declaration")
        if type(binding) is not HbmBinding:
            raise SchemaError("must be an HbmBinding", path="binding")
        if type(access) is not StateAccess:
            raise SchemaError("must be a StateAccess", path="access")
        declaration.validate("declaration")
        binding.validate("binding")
        access.validate("access")
        if (
            declaration.id != self.source_state_ref
            or declaration.identity.tensor_ref != self.source_tensor_ref
            or declaration.identity.kind
            not in (StateKind.PARAMETER, StateKind.TRAINABLE_PARAMETER)
            or declaration.shape != (self.vocab_size, self.hidden_size)
            or declaration.dtype is not DType.FP16
            or declaration.lifetime is not PersistentStateLifetime.PERSISTENT
            or declaration.access
            not in (
                PersistentStateAccess.READ_ONLY,
                PersistentStateAccess.READ_WRITE,
            )
            or declaration.tensor_bytes != self.full_table_bytes
        ):
            raise SchemaError(
                "declaration must remain the exact full replicated embedding table",
                path="declaration",
            )
        if (
            binding.state_ref != declaration.id
            or binding.size_bytes != declaration.tensor_bytes
        ):
            raise SchemaError(
                "HBM binding must cover the exact whole-table StateABI",
                path="binding",
            )
        if (
            access.id != self.source_state_access_ref
            or access.state_ref != declaration.id
            or access.mode is not StateAccessMode.READ
            or access.rank != self.rank
            or any(
                value is not None
                for value in (
                    access.read_offset,
                    access.read_shape,
                    access.write_offset,
                    access.write_shape,
                )
            )
        ):
            raise SchemaError(
                "source access must preserve one canonical whole-state READ identity",
                path="access",
            )
        binding_end = binding.address + binding.size_bytes
        for index, transfer in enumerate(self.transfers):
            begin = binding.address + transfer.state_offset_bytes
            end = begin + transfer.length_bytes
            if begin < binding.address or end > binding_end:
                raise SchemaError(
                    "derived row DMA escapes the whole-table HBM binding",
                    path=f"{path}.transfers[{index}]",
                )

    def remapped_index_payload(self) -> bytes:
        """Return the exact little-endian INT32 payload for the staged lookup."""

        self.validate()
        return _trace_bytes(self.local_token_ids)

    def absolute_hbm_ranges(self, binding: HbmBinding) -> tuple[tuple[int, int], ...]:
        """Derive half-open absolute HBM ranges without changing StateABI."""

        self.validate()
        binding.validate("binding")
        if binding.state_ref != self.source_state_ref or binding.size_bytes != self.full_table_bytes:
            raise SchemaError("binding does not cover this full table", path="binding")
        return tuple(
            (
                binding.address + transfer.state_offset_bytes,
                binding.address + transfer.state_offset_bytes + transfer.length_bytes,
            )
            for transfer in self.transfers
        )


__all__ = [
    "EMBEDDING_ROW_STAGING_PLAN_SCHEMA_VERSION",
    "EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES",
    "EmbeddingRowStagingPlan",
    "EmbeddingRowTransfer",
]
