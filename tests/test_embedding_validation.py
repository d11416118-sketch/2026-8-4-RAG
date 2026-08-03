"""Offline tests for embedding input and output validation."""

from __future__ import annotations

import unittest

from embedding_client import (
    EmbeddingValidationError,
    validate_embeddings,
    validate_input_texts,
)


class EmbeddingValidationTests(unittest.TestCase):
    def test_blank_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(EmbeddingValidationError, "空字串"):
            validate_input_texts(["   \n\t"])

    def test_wrong_embedding_dimension_is_detected(self) -> None:
        with self.assertRaisesRegex(EmbeddingValidationError, "維度不正確"):
            validate_embeddings([[0.0, 0.1, 0.2]], expected_count=1)

    def test_embedding_count_mismatch_is_detected(self) -> None:
        one_vector = [[0.0] * 2560]
        with self.assertRaisesRegex(EmbeddingValidationError, "向量數量不正確"):
            validate_embeddings(one_vector, expected_count=2)


if __name__ == "__main__":
    unittest.main()
