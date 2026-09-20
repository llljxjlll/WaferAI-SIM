from __future__ import annotations

from dataclasses import replace
import unittest

from llm.frontend.wafer_frontend.errors import SchemaError
from llm.frontend.wafer_frontend.schema.artifact_manifest import (
    RecordOpcode,
    RecordOperand,
)
from llm.frontend.wafer_frontend.schema.embedding_lookup_row_staged import (
    EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION,
    EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION,
    EmbeddingLookupRowStagedABI,
    EmbeddingLookupRowStagedExtents,
)
from llm.test.frontend.unit.test_embedding_row_staging import _plan


class EmbeddingLookupRowStagedABITest(unittest.TestCase):
    def test_source_bound_record_separates_logical_vocab_and_packed_extent(self) -> None:
        plan = _plan(tokens=(127, 3, 127, 9))
        abi = EmbeddingLookupRowStagedABI.create(plan)

        self.assertEqual(
            abi.schema_version,
            EMBEDDING_LOOKUP_ROW_STAGED_ABI_SCHEMA_VERSION,
        )
        self.assertEqual(abi.payload_version, 1)
        self.assertEqual(abi.logical_vocab_size, 128)
        self.assertEqual(abi.packed_row_count, 3)
        self.assertEqual(
            abi.extents,
            EmbeddingLookupRowStagedExtents(
                indices_bytes=16,
                packed_table_bytes=3 * 256 * 2,
                output_bytes=4 * 256 * 2,
            ),
        )
        abi.validate_plan(plan)

        record = abi.relocatable_record(
            source_global_action_id="dense.embedding.row_staged",
            indices_symbol_ref="indices.remapped",
            table_symbol_ref="table.packed",
            output_symbol_ref="embedding.output",
        )
        self.assertIs(record.opcode, RecordOpcode.EMBEDDING_LOOKUP_ROW_STAGED)
        self.assertEqual(int(record.opcode), 0x2D)
        literals = {
            operand.name: operand.literal_value
            for operand in record.operands
            if operand.literal_value is not None
        }
        self.assertEqual(literals["abi_version"], 1)
        self.assertEqual(literals["index_space"], 0)
        self.assertEqual(literals["logical_vocab_size"], 128)
        self.assertEqual(literals["packed_row_count"], 3)
        self.assertEqual(literals["remapped_index_upper_bound"], 2)
        self.assertEqual(literals["rank_rows"], 4)

    def test_abi_and_record_tampering_fail_closed(self) -> None:
        plan = _plan(tokens=(1, 2, 1, 7))
        abi = EmbeddingLookupRowStagedABI.create(plan)
        record = abi.relocatable_record(
            source_global_action_id="lookup",
            indices_symbol_ref="indices",
            table_symbol_ref="table",
            output_symbol_ref="output",
        )

        with self.assertRaisesRegex(SchemaError, "unsupported payload version"):
            replace(
                abi,
                payload_version=EMBEDDING_LOOKUP_ROW_STAGED_PAYLOAD_VERSION + 1,
            ).validate()
        with self.assertRaisesRegex(SchemaError, "buffer extents"):
            replace(
                abi,
                extents=replace(
                    abi.extents,
                    packed_table_bytes=plan.rank_rows * plan.hidden_size * 2,
                ),
            ).validate()

        operands = list(record.operands)
        operands[0] = RecordOperand.literal("abi_version", 2)
        with self.assertRaisesRegex(SchemaError, "v1 requires"):
            replace(record, operands=tuple(operands)).validate("record")

        with self.assertRaisesRegex(SchemaError, "upper bound"):
            replace(abi, remapped_index_upper_bound=1).validate()

        operands = list(record.operands)
        packed_index = next(
            index for index, operand in enumerate(operands)
            if operand.name == "packed_row_count"
        )
        operands[packed_index] = RecordOperand.literal(
            "packed_row_count", plan.rank_rows + 1
        )
        with self.assertRaisesRegex(SchemaError, "packed rows exceed"):
            replace(record, operands=tuple(operands)).validate("record")

    def test_plan_identity_is_part_of_the_abi(self) -> None:
        first = _plan(tokens=(1, 2, 1, 7))
        second = _plan(tokens=(1, 2, 1, 8))
        abi = EmbeddingLookupRowStagedABI.create(first)
        with self.assertRaisesRegex(SchemaError, "source staging plan"):
            abi.validate_plan(second)


if __name__ == "__main__":
    unittest.main()
