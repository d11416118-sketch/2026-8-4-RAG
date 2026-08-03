"""Offline checks that Thinking traces are never returned as final answers."""

from __future__ import annotations

import unittest

from chat import validate_answer_citations
from ollama_chat_client import OllamaChatClient, OllamaChatClientError
from prompts import INSUFFICIENT_INFORMATION_RESPONSE


class ChatClientThinkingTests(unittest.TestCase):
    def test_legacy_closing_tag_keeps_only_final_answer(self) -> None:
        client = OllamaChatClient()

        answer = client._extract_final_content("內部推理文字</think>最終回答")

        self.assertEqual(answer, "最終回答")
        self.assertTrue(client.last_thinking_suppressed)
        self.assertGreater(client.last_thinking_character_count, 0)

    def test_full_think_block_keeps_only_final_answer(self) -> None:
        client = OllamaChatClient()

        answer = client._extract_final_content(
            "<think>內部推理文字</think>\n最終回答"
        )

        self.assertEqual(answer, "最終回答")
        self.assertNotIn("內部推理文字", answer)

    def test_unclosed_think_block_is_rejected(self) -> None:
        client = OllamaChatClient()

        with self.assertRaisesRegex(OllamaChatClientError, "無法安全分離"):
            client._extract_final_content("<think>無法辨認哪裡是最終回答")

    def test_exact_insufficient_information_response_is_allowed(self) -> None:
        validate_answer_citations(INSUFFICIENT_INFORMATION_RESPONSE, source_count=5)

    def test_insufficient_response_with_extra_text_is_rejected(self) -> None:
        with self.assertRaisesRegex(OllamaChatClientError, "只包含指定拒答句"):
            validate_answer_citations(
                INSUFFICIENT_INFORMATION_RESPONSE + "但也許可以刷卡。",
                source_count=5,
            )

    def test_nonexistent_source_citation_is_rejected(self) -> None:
        with self.assertRaisesRegex(OllamaChatClientError, "不存在的來源"):
            validate_answer_citations("有資料支持。[來源6]", source_count=5)


if __name__ == "__main__":
    unittest.main()
