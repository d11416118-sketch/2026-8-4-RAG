"""Unit tests for the page-local text chunker."""

from __future__ import annotations

import unittest

from extract_and_chunk import clean_text, split_text_into_chunks


class ChunkerTests(unittest.TestCase):
    def test_chunks_are_not_empty(self) -> None:
        text = "產品概述\n\n這是一份中文產品說明。   它包含安裝與操作步驟。"
        chunks = split_text_into_chunks(text, chunk_size=18, chunk_overlap=4)

        self.assertGreater(len(chunks), 0)
        self.assertTrue(all(chunk.strip() for chunk in chunks))

    def test_chunks_do_not_exceed_requested_size(self) -> None:
        text = "。".join(f"這是第{i}項功能的詳細說明" for i in range(30)) + "。"
        chunks = split_text_into_chunks(text, chunk_size=45, chunk_overlap=8)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 45 for chunk in chunks))

    def test_near_full_overlap_still_terminates(self) -> None:
        text = "".join(f"第{i}句用來驗證重疊切塊會持續前進。" for i in range(50))
        chunks = split_text_into_chunks(text, chunk_size=40, chunk_overlap=39)

        self.assertTrue(chunks)
        self.assertLessEqual(len(chunks), len(clean_text(text)) + 1)
        self.assertTrue(all(0 < len(chunk) <= 40 for chunk in chunks))
        self.assertTrue(
            all(left != right for left, right in zip(chunks, chunks[1:]))
        )

    def test_short_text_remains_one_chunk(self) -> None:
        text = "快速入門\n\n接上電源後，按下啟動鍵。"
        chunks = split_text_into_chunks(text, chunk_size=700, chunk_overlap=120)

        self.assertEqual(chunks, [text])

    def test_chinese_punctuation_is_used_as_split_point(self) -> None:
        text = "第一段說明功能。第二段說明操作方式。第三段補充注意事項。"
        chunks = split_text_into_chunks(text, chunk_size=14, chunk_overlap=0)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0].endswith("。"))
        self.assertEqual("".join(chunks), text)

    def test_invalid_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_text_into_chunks("測試文字", chunk_size=10, chunk_overlap=10)


if __name__ == "__main__":
    unittest.main()
