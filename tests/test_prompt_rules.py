"""Offline checks for mandatory grounding rules in the system prompt."""

from __future__ import annotations

import unittest

from prompts import (
    INSUFFICIENT_INFORMATION_RESPONSE,
    SYSTEM_PROMPT,
    build_user_prompt,
)


class PromptRuleTests(unittest.TestCase):
    def test_uses_generic_online_customer_service_role(self) -> None:
        self.assertIn("你是「線上客服」", SYSTEM_PROMPT)

    def test_contains_insufficient_information_rule(self) -> None:
        self.assertIn(INSUFFICIENT_INFORMATION_RESPONSE, SYSTEM_PROMPT)
        self.assertIn("資料不足", SYSTEM_PROMPT)

    def test_forbids_inventing_price(self) -> None:
        self.assertIn("不得捏造售價", SYSTEM_PROMPT)

    def test_requires_source_citations(self) -> None:
        self.assertIn("每個重要結論後必須引用", SYSTEM_PROMPT)
        self.assertIn("[來源1]", SYSTEM_PROMPT)
        self.assertIn("不得輸出不存在的來源", SYSTEM_PROMPT)

    def test_user_prompt_requests_non_thinking_mode(self) -> None:
        prompt = build_user_prompt("測試問題", "[來源1]\n內容：測試")

        self.assertTrue(prompt.rstrip().endswith("/no_think"))


if __name__ == "__main__":
    unittest.main()
