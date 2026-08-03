"""Offline tests for source-numbered context assembly."""

from __future__ import annotations

import unittest

from context_builder import build_context


def make_result(
    chunk_id: str,
    source: str,
    page: int,
    text: str,
    distance: float,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "source": source,
        "page": page,
        "char_count": len(text),
        "text": text,
        "distance": distance,
    }


class ContextBuilderTests(unittest.TestCase):
    def test_source_numbering_starts_at_one(self) -> None:
        context = build_context(
            [
                make_result("chunk-1", "manual.pdf", 1, "第一段", 0.1),
                make_result("chunk-2", "manual.pdf", 2, "第二段", 0.2),
            ]
        )

        self.assertIn("[來源1]", context)
        self.assertIn("[來源2]", context)
        self.assertNotIn("[來源0]", context)

    def test_preserves_source_name_and_page(self) -> None:
        context = build_context(
            [make_result("chunk-7", "product_manual.pdf", 5, "原始文字", 0.3)]
        )

        self.assertIn("文件：product_manual.pdf", context)
        self.assertIn("頁碼：5", context)
        self.assertIn("Chunk：chunk-7", context)

    def test_empty_results_return_empty_context(self) -> None:
        self.assertEqual(build_context([]), "")

    def test_exact_duplicate_chunk_is_not_added_twice(self) -> None:
        duplicate = make_result("chunk-1", "manual.pdf", 1, "完全相同", 0.1)
        context = build_context([duplicate, duplicate.copy()])

        self.assertEqual(context.count("[來源1]"), 1)
        self.assertNotIn("[來源2]", context)
        self.assertEqual(context.count("完全相同"), 1)

    def test_context_does_not_invent_sources(self) -> None:
        context = build_context(
            [make_result("chunk-real", "actual.pdf", 3, "只有這項資料", 0.4)]
        )

        self.assertIn("文件：actual.pdf", context)
        self.assertIn("頁碼：3", context)
        self.assertNotIn("product_manual.pdf", context)
        self.assertNotIn("[來源2]", context)

    def test_generic_csv_locator_does_not_require_page(self) -> None:
        result = make_result("chunk-csv", "products.csv", 1, "價格: 120", 0.2)
        result.pop("page")
        result.update(
            {
                "source_type": "csv",
                "locator_type": "row",
                "locator": "row-8",
                "row": 8,
                "title": "products",
            }
        )

        context = build_context([result])

        self.assertIn("位置：products.csv，第 8 列", context)
        self.assertNotIn("頁碼：", context)


if __name__ == "__main__":
    unittest.main()
