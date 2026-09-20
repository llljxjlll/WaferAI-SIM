"""Public, source-bound ABI for packed-row embedding lookup records.

This schema bridges an :class:`EmbeddingRowStagingPlan` to the public 0x2D
record without connecting the plan to production lowering.  The full logical
vocabulary remains provenance; only ``packed_row_count`` determines the table
buffer extent consumed by the backend record.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import SchemaError
from .artifact_manifest import (
    RecordOpcode,
    RecordOperand,
    RelocatableRecord,
    SemanticOperandId,
)
from .common import stable_artifact_id, validate_nonempty, validate_uint64
from .embedding_row_staging import (
    EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES,
    EmbeddingRowStagingPlan,
)


EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION = (
    "wafer_frontend.embedding_lookup_row_staged_abi/v1alpha1"
)
EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION = 1
EMBEDDING_LOOKUP_ROW_STAGED_PACKED_LOCAL_INDEX_SPACE = 0
_UINT32_MAX = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class EmbeddingLookupRowStagedExtents:
    indices_bytes: int
    packed_table_bytes: int
    output_bytes: int

    def validate(self, path: str = "row_staged_extents") -> None:
        for name in ("indices_bytes", "packed_table_bytes", "output_bytes"):
            value = getattr(self, name)
            validate_uint64(value, f"{path}.{name}")
            if value == 0 or value > EMBEDDING_WIRE_ADDRESS_LIMIT_BYTES:
                raise SchemaError(
                    "must be positive and fit one 16-bit-addressed SRAM span",
                    path=f"{path}.{name}",
                )


@dataclass(frozen=True, slots=True)
class EmbeddingLookupRowStagedABI:
    schema_version: str
    producer_pass: str
    id: str
    source_plan_ref: str
    token_trace_sha256: str
    payload_version: int
    index_space: int
    logical_rows: int
    rank_rows: int
    tp_degree: int
    logical_vocab_size: int
    packed_row_count: int
    remapped_index_upper_bound: int
    hidden_size: int
    extents: EmbeddingLookupRowStagedExtents

    @classmethod
    def create(
        cls,
        plan: EmbeddingRowStagingPlan,
        *,
        producer_pass: str = "embedding_lookup_row_staged_abi",
    ) -> "EmbeddingLookupRowStagedABI":
        if type(plan) is not EmbeddingRowStagingPlan:
            raise SchemaError(
                "must be an EmbeddingRowStagingPlan", path="plan"
            )
        plan.validate("plan")
        validate_nonempty(producer_pass, "producer_pass")
        extents = EmbeddingLookupRowStagedExtents(
            indices_bytes=plan.remapped_indices_bytes,
            packed_table_bytes=plan.staged_table_bytes,
            output_bytes=plan.rank_output_elements * 2,
        )
        semantic_key = {
            "source_plan_ref": plan.id,
            "token_trace_sha256": plan.token_trace_sha256,
            "payload_version": EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION,
            "index_space": EMBEDDING_LOOKUP_ROW_STAGED_PACKED_LOCAL_INDEX_SPACE,
            "logical_rows": plan.logical_rows,
            "rank_rows": plan.rank_rows,
            "tp_degree": plan.tp_degree,
            "logical_vocab_size": plan.vocab_size,
            "packed_row_count": len(plan.unique_global_rows),
            "remapped_index_upper_bound": max(plan.local_token_ids),
            "hidden_size": plan.hidden_size,
            "extents": extents,
        }
        result = cls(
            schema_version=EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION,
            producer_pass=producer_pass,
            id=stable_artifact_id(
                "embedding_lookup_row_staged_abi",
                semantic_key,
                schema_version=EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION,
            ),
            **semantic_key,
        )
        result.validate()
        result.validate_plan(plan)
        return result

    def _semantic_key(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in (
                "source_plan_ref",
                "token_trace_sha256",
                "payload_version",
                "index_space",
                "logical_rows",
                "rank_rows",
                "tp_degree",
                "logical_vocab_size",
                "packed_row_count",
                "remapped_index_upper_bound",
                "hidden_size",
                "extents",
            )
        }

    def validate(self, path: str = "embedding_lookup_row_staged_abi") -> None:
        if self.schema_version != EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION:
            raise SchemaError(
                "unsupported schema version", path=f"{path}.schema_version"
            )
        validate_nonempty(self.producer_pass, f"{path}.producer_pass")
        validate_nonempty(self.source_plan_ref, f"{path}.source_plan_ref")
        if (
            len(self.token_trace_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in self.token_trace_sha256)
        ):
            raise SchemaError(
                "must be a lowercase SHA-256 digest",
                path=f"{path}.token_trace_sha256",
            )
        if self.payload_version != EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION:
            raise SchemaError(
                "unsupported payload version", path=f"{path}.payload_version"
            )
        if self.index_space != EMBEDDING_LOOKUP_ROW_STAGED_PACKED_LOCAL_INDEX_SPACE:
            raise SchemaError(
                "indices must use packed-local remapping",
                path=f"{path}.index_space",
            )
        for name in (
            "logical_rows", "rank_rows", "tp_degree", "logical_vocab_size",
            "packed_row_count", "hidden_size",
        ):
            value = getattr(self, name)
            validate_uint64(value, f"{path}.{name}")
            if value == 0 or value > _UINT32_MAX:
                raise SchemaError(
                    "must be a positive uint32", path=f"{path}.{name}"
                )
        if self.logical_rows != self.rank_rows * self.tp_degree:
            raise SchemaError(
                "logical_rows must equal rank_rows*tp_degree", path=path
            )
        if self.packed_row_count > self.rank_rows:
            raise SchemaError(
                "packed rows exceed remapped index count",
                path=f"{path}.packed_row_count",
            )
        if self.packed_row_count > self.logical_vocab_size:
            raise SchemaError(
                "packed rows exceed logical vocabulary",
                path=f"{path}.packed_row_count",
            )
        validate_uint64(
            self.remapped_index_upper_bound,
            f"{path}.remapped_index_upper_bound",
        )
        if self.remapped_index_upper_bound != self.packed_row_count - 1:
            raise SchemaError(
                "remapped index upper bound must equal packed_row_count-1",
                path=f"{path}.remapped_index_upper_bound",
            )
        if type(self.extents) is not EmbeddingLookupRowStagedExtents:
            raise SchemaError(
                "must be EmbeddingLookupRowStagedExtents",
                path=f"{path}.extents",
            )
        self.extents.validate(f"{path}.extents")
        expected = EmbeddingLookupRowStagedExtents(
            indices_bytes=self.rank_rows * 4,
            packed_table_bytes=self.packed_row_count * self.hidden_size * 2,
            output_bytes=self.rank_rows * self.hidden_size * 2,
        )
        if self.extents != expected:
            raise SchemaError(
                "buffer extents do not match rank rows, packed rows, and output work",
                path=f"{path}.extents",
            )
        expected_id = stable_artifact_id(
            "embedding_lookup_row_staged_abi",
            self._semantic_key(),
            schema_version=EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION,
        )
        if self.id != expected_id:
            raise SchemaError(
                f"unstable artifact id; expected {expected_id!r}",
                path=f"{path}.id",
            )

    def validate_plan(
        self,
        plan: EmbeddingRowStagingPlan,
        path: str = "embedding_lookup_row_staged_abi",
    ) -> None:
        self.validate(path)
        if type(plan) is not EmbeddingRowStagingPlan:
            raise SchemaError("must be an EmbeddingRowStagingPlan", path="plan")
        plan.validate("plan")
        actual = (
            self.source_plan_ref,
            self.token_trace_sha256,
            self.logical_rows,
            self.rank_rows,
            self.tp_degree,
            self.logical_vocab_size,
            self.packed_row_count,
            self.remapped_index_upper_bound,
            self.hidden_size,
            self.extents.indices_bytes,
            self.extents.packed_table_bytes,
            self.extents.output_bytes,
        )
        expected = (
            plan.id,
            plan.token_trace_sha256,
            plan.logical_rows,
            plan.rank_rows,
            plan.tp_degree,
            plan.vocab_size,
            len(plan.unique_global_rows),
            max(plan.local_token_ids),
            plan.hidden_size,
            plan.remapped_indices_bytes,
            plan.staged_table_bytes,
            plan.rank_output_elements * 2,
        )
        if actual != expected:
            raise SchemaError(
                "ABI does not exactly preserve its source staging plan",
                path=path,
            )

    def relocatable_record(
        self,
        *,
        source_global_action_id: str,
        indices_symbol_ref: str,
        table_symbol_ref: str,
        output_symbol_ref: str,
    ) -> RelocatableRecord:
        self.validate()
        for name, value in (
            ("source_global_action_id", source_global_action_id),
            ("indices_symbol_ref", indices_symbol_ref),
            ("table_symbol_ref", table_symbol_ref),
            ("output_symbol_ref", output_symbol_ref),
        ):
            validate_nonempty(value, name)
        record = RelocatableRecord(
            source_global_action_id,
            RecordOpcode.EMBEDDING_LOOKUP_ROW_STAGED,
            (
                RecordOperand.literal("abi_version", self.payload_version),
                RecordOperand.literal("index_space", self.index_space),
                RecordOperand.literal("index_datatype", 2),
                RecordOperand.literal("table_datatype", 1),
                RecordOperand.literal("output_datatype", 1),
                RecordOperand.literal("placement", 0),
                RecordOperand.address(
                    "indices_address",
                    SemanticOperandId.COMPUTE_INPUT_ADDRESS,
                    indices_symbol_ref,
                ),
                RecordOperand.address(
                    "table_address",
                    SemanticOperandId.COMPUTE_DATA_ADDRESS,
                    table_symbol_ref,
                ),
                RecordOperand.address(
                    "output_address",
                    SemanticOperandId.COMPUTE_OUTPUT_ADDRESS,
                    output_symbol_ref,
                ),
                RecordOperand.literal("logical_rows", self.logical_rows),
                RecordOperand.literal("rank_rows", self.rank_rows),
                RecordOperand.literal("tp_degree", self.tp_degree),
                RecordOperand.literal(
                    "logical_vocab_size", self.logical_vocab_size
                ),
                RecordOperand.literal("packed_row_count", self.packed_row_count),
                RecordOperand.literal(
                    "remapped_index_upper_bound",
                    self.remapped_index_upper_bound,
                ),
                RecordOperand.literal("hidden_size", self.hidden_size),
            ),
        )
        record.validate("record")
        return record


__all__ = [
    "EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION",
    "EMBEDDING_LOOKUP_ROW_STAGED_PACKED_LOCAL_INDEX_SPACE",
    "EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION",
    "EmbeddingLookupRowStagedABI",
    "EmbeddingLookupRowStagedExtents",
]
