"""Validated client for Ollama's embedding-only API."""

from __future__ import annotations

import math
from typing import Any

import requests

from config import (
    EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIMENSION,
    OLLAMA_BASE_URL,
    OLLAMA_CONNECT_TIMEOUT_SECONDS,
    OLLAMA_READ_TIMEOUT_SECONDS,
)


class EmbeddingClientError(RuntimeError):
    """Raised when Ollama cannot return a valid embedding response."""


class EmbeddingValidationError(ValueError):
    """Raised when embedding input or output has an invalid shape."""


def validate_input_texts(texts: list[str]) -> None:
    """Reject empty requests, non-string values, and blank strings."""
    if not isinstance(texts, list):
        raise EmbeddingValidationError("Embedding 輸入必須是文字串列。")
    if not texts:
        raise EmbeddingValidationError("Embedding 輸入不可是空串列。")

    for index, text in enumerate(texts, start=1):
        if not isinstance(text, str):
            raise EmbeddingValidationError(
                f"第 {index} 筆 Embedding 輸入不是字串。"
            )
        if not text.strip():
            raise EmbeddingValidationError(
                f"第 {index} 筆 Embedding 輸入是空字串或只有空白。"
            )


def validate_embeddings(
    embeddings: Any,
    expected_count: int,
    expected_dimension: int = EXPECTED_EMBEDDING_DIMENSION,
) -> list[list[float]]:
    """Validate embedding count, dimension, and numeric values."""
    if not isinstance(embeddings, list):
        raise EmbeddingValidationError("Ollama 回傳的 embeddings 不是串列。")
    if len(embeddings) != expected_count:
        raise EmbeddingValidationError(
            "Ollama 回傳的向量數量不正確："
            f"預期 {expected_count} 筆，實際 {len(embeddings)} 筆。"
        )

    validated: list[list[float]] = []
    for vector_index, vector in enumerate(embeddings, start=1):
        if not isinstance(vector, list):
            raise EmbeddingValidationError(
                f"第 {vector_index} 筆 embedding 不是向量串列。"
            )
        if len(vector) != expected_dimension:
            raise EmbeddingValidationError(
                f"第 {vector_index} 筆 embedding 維度不正確："
                f"預期 {expected_dimension}，實際 {len(vector)}。"
            )

        numeric_vector: list[float] = []
        for value_index, value in enumerate(vector, start=1):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingValidationError(
                    f"第 {vector_index} 筆 embedding 的第 {value_index} 個值不是數字。"
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise EmbeddingValidationError(
                    f"第 {vector_index} 筆 embedding 含有無效數值。"
                )
            numeric_vector.append(numeric_value)
        validated.append(numeric_vector)

    return validated


class EmbeddingClient:
    """Call only Ollama's tags and embedding endpoints with strict validation."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = EMBEDDING_MODEL,
        expected_dimension: int = EXPECTED_EMBEDDING_DIMENSION,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.expected_dimension = expected_dimension
        self.session = session or requests.Session()
        self.timeout = (
            OLLAMA_CONNECT_TIMEOUT_SECONDS,
            OLLAMA_READ_TIMEOUT_SECONDS,
        )

    def check_connection(self) -> dict[str, Any]:
        """Verify that the local Ollama service answers its tags endpoint."""
        url = f"{self.base_url}/api/tags"
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.Timeout as exc:
            raise EmbeddingClientError(
                f"連線 Ollama 逾時：{url}。請確認服務已啟動。"
            ) from exc
        except requests.RequestException as exc:
            raise EmbeddingClientError(
                f"無法連線 Ollama：{url}。請確認 Ollama 已啟動。原始錯誤：{exc}"
            ) from exc

        self._raise_for_http_error(response, "檢查 Ollama 狀態")
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingClientError("Ollama /api/tags 回傳的內容不是有效 JSON。") from exc
        if not isinstance(payload, dict):
            raise EmbeddingClientError("Ollama /api/tags 回傳格式不正確。")
        return payload

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed one validated batch of texts with Ollama."""
        validate_input_texts(texts)
        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": texts}

        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
        except requests.Timeout as exc:
            raise EmbeddingClientError(
                f"呼叫 Ollama Embedding API 逾時：{url}。"
            ) from exc
        except requests.RequestException as exc:
            raise EmbeddingClientError(
                f"無法呼叫 Ollama Embedding API：{url}。原始錯誤：{exc}"
            ) from exc

        self._raise_for_http_error(response, "產生 Embedding")
        try:
            response_data = response.json()
        except ValueError as exc:
            raise EmbeddingClientError("Ollama Embedding API 回傳的內容不是有效 JSON。") from exc

        if not isinstance(response_data, dict):
            raise EmbeddingClientError("Ollama Embedding API 回傳格式不正確。")
        if "embeddings" not in response_data:
            raise EmbeddingClientError(
                "Ollama Embedding API 回傳缺少 embeddings 欄位。"
            )

        return validate_embeddings(
            response_data["embeddings"],
            expected_count=len(texts),
            expected_dimension=self.expected_dimension,
        )

    def embed_query(self, question: str) -> list[float]:
        """Embed one user question with the same configured model."""
        return self.embed_texts([question])[0]

    @staticmethod
    def _raise_for_http_error(response: requests.Response, action: str) -> None:
        if 200 <= response.status_code < 300:
            return
        response_text = response.text.strip().replace("\n", " ")
        if len(response_text) > 500:
            response_text = response_text[:500] + "..."
        detail = response_text or "沒有錯誤內容"
        raise EmbeddingClientError(
            f"{action}失敗，HTTP 狀態碼 {response.status_code}：{detail}"
        )
