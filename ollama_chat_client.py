"""Validated Ollama /api/chat client for grounded answer generation."""

from __future__ import annotations

import re
from typing import Any

import requests

from config import (
    CHAT_MODEL,
    CHAT_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_TIMEOUT,
    OLLAMA_CONNECT_TIMEOUT_SECONDS,
)
from prompts import SYSTEM_PROMPT, build_user_prompt


class OllamaChatClientError(RuntimeError):
    """Raised when Ollama cannot return a safe, usable chat response."""


class OllamaChatClient:
    """Call the configured local chat model with Thinking disabled."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = CHAT_MODEL,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.session = session or requests.Session()
        self.timeout = (OLLAMA_CONNECT_TIMEOUT_SECONDS, OLLAMA_CHAT_TIMEOUT)
        self.last_response: dict[str, Any] | None = None
        self.last_thinking_suppressed = False
        self.last_thinking_character_count = 0

    def check_connection(self) -> dict[str, Any]:
        """Verify Ollama is reachable and the configured chat model is installed."""
        url = f"{self.base_url}/api/tags"
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.Timeout as exc:
            raise OllamaChatClientError(
                f"連線 Ollama 逾時：{url}。請確認服務已啟動。"
            ) from exc
        except requests.RequestException as exc:
            raise OllamaChatClientError(
                f"無法連線 Ollama：{url}。原始錯誤：{exc}"
            ) from exc

        self._raise_for_http_error(response, "檢查 Ollama 狀態")
        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaChatClientError(
                "Ollama /api/tags 回傳的內容不是有效 JSON。"
            ) from exc
        if not isinstance(payload, dict):
            raise OllamaChatClientError("Ollama /api/tags 回傳格式不正確。")

        model_names = {
            model.get("name")
            for model in payload.get("models", [])
            if isinstance(model, dict)
        }
        if self.model not in model_names:
            raise OllamaChatClientError(
                f"Ollama 尚未安裝生成模型：{self.model}。"
            )
        return payload

    def generate_answer(self, question: str, context: str) -> str:
        """Generate one grounded answer through Ollama's non-streaming chat API."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("問題不可為空白。")
        if not isinstance(context, str) or not context:
            raise ValueError("檢索 Context 不可為空白。")

        self.last_thinking_suppressed = False
        self.last_thinking_character_count = 0

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_user_prompt(question.strip(), context),
                },
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": CHAT_TEMPERATURE},
        }

        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
        except requests.Timeout as exc:
            raise OllamaChatClientError(
                f"呼叫 Ollama Chat API 逾時：{url}。"
            ) from exc
        except requests.RequestException as exc:
            raise OllamaChatClientError(
                f"無法呼叫 Ollama Chat API：{url}。原始錯誤：{exc}"
            ) from exc

        self._raise_for_http_error(response, "產生客服回答")
        try:
            response_data = response.json()
        except ValueError as exc:
            raise OllamaChatClientError(
                "Ollama Chat API 回傳的內容不是有效 JSON。"
            ) from exc
        if not isinstance(response_data, dict):
            raise OllamaChatClientError("Ollama Chat API 回傳格式不正確。")

        self.last_response = response_data
        message = response_data.get("message")
        if not isinstance(message, dict):
            raise OllamaChatClientError("Ollama Chat API 回傳缺少 message。")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaChatClientError(
                "Ollama Chat API 回傳的 message.content 為空。"
            )

        thinking = message.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            self.last_thinking_suppressed = True
            self.last_thinking_character_count += len(thinking.strip())
        return self._extract_final_content(content)

    def _extract_final_content(self, content: str) -> str:
        """Suppress legacy Thinking traces and return only separable final text."""
        full_block_pattern = re.compile(
            r"<think>(.*?)</think>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        full_blocks = list(full_block_pattern.finditer(content))
        if full_blocks:
            self.last_thinking_suppressed = True
            self.last_thinking_character_count += sum(
                len(match.group(1).strip()) for match in full_blocks
            )
        cleaned = full_block_pattern.sub("", content)

        if re.search(r"<think>", cleaned, flags=re.IGNORECASE):
            raise OllamaChatClientError(
                "模型回傳未關閉的 Thinking 區塊，無法安全分離最終回答。"
            )

        closing_matches = list(
            re.finditer(r"</think>", cleaned, flags=re.IGNORECASE)
        )
        if closing_matches:
            last_closing = closing_matches[-1]
            hidden_prefix = cleaned[: last_closing.start()]
            self.last_thinking_suppressed = True
            self.last_thinking_character_count += len(hidden_prefix.strip())
            cleaned = cleaned[last_closing.end() :]

        if re.search(r"</?think>", cleaned, flags=re.IGNORECASE):
            raise OllamaChatClientError(
                "模型回答含有異常 Thinking 標籤，無法安全分離。"
            )
        if not cleaned.strip():
            raise OllamaChatClientError("移除 Thinking 內容後，模型最終回答為空。")
        return cleaned.strip()

    @staticmethod
    def _raise_for_http_error(response: requests.Response, action: str) -> None:
        if 200 <= response.status_code < 300:
            return
        response_text = response.text.strip().replace("\n", " ")
        if len(response_text) > 500:
            response_text = response_text[:500] + "..."
        detail = response_text or "沒有錯誤內容"
        raise OllamaChatClientError(
            f"{action}失敗，HTTP 狀態碼 {response.status_code}：{detail}"
        )


def generate_answer(question: str, context: str) -> str:
    """Convenience function matching the stage-three public interface."""
    client = OllamaChatClient()
    client.check_connection()
    return client.generate_answer(question, context)
