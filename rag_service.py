"""Shared application service for retrieval and grounded answer generation."""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any

from config import (
    API_DEFAULT_TOP_K,
    API_MAX_TOP_K,
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    SOURCE_PREVIEW_LENGTH,
)
from context_builder import build_context, deduplicate_results
from ollama_chat_client import OllamaChatClient, OllamaChatClientError
from prompts import INSUFFICIENT_INFORMATION_RESPONSE
from retriever import Retriever


SOURCE_CITATION_PATTERN = re.compile(r"\[來源(\d+)\]")


def validate_answer_citations(answer: str, source_count: int) -> None:
    """Reject missing or nonexistent citations before returning an answer."""
    stripped_answer = answer.strip()
    if INSUFFICIENT_INFORMATION_RESPONSE in stripped_answer:
        if stripped_answer != INSUFFICIENT_INFORMATION_RESPONSE:
            raise OllamaChatClientError(
                "資料不足回答必須只包含指定拒答句，不可附加推測或來源。"
            )
        return

    citation_numbers = [int(number) for number in SOURCE_CITATION_PATTERN.findall(answer)]
    invalid = [number for number in citation_numbers if not 1 <= number <= source_count]
    if invalid:
        raise OllamaChatClientError(
            f"模型引用了不存在的來源編號：{sorted(set(invalid))}。"
        )
    if not citation_numbers:
        raise OllamaChatClientError("模型回答缺少必要的來源引用。")


class RAGService:
    """Own one reusable retriever and chat client for CLI and API callers."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        chat_client: OllamaChatClient | None = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.collection = self.retriever.collection
        self.embedding_client = self.retriever.embedding_client
        self.chat_client = chat_client or OllamaChatClient()

    @staticmethod
    def _validate_question(question: str) -> str:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("問題不可為空白。")
        return question.strip()

    @staticmethod
    def _validate_top_k(top_k: int) -> int:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k 必須是整數。")
        if not 1 <= top_k <= API_MAX_TOP_K:
            raise ValueError(f"top_k 必須介於 1 與 {API_MAX_TOP_K} 之間。")
        return top_k

    def check_connections(self) -> None:
        """Fail fast for CLI callers when Ollama or a model is unavailable."""
        embedding_tags = self.retriever.check_connection()
        model_names = {
            model.get("name")
            for model in embedding_tags.get("models", [])
            if isinstance(model, dict)
        }
        if EMBEDDING_MODEL not in model_names:
            raise RuntimeError(f"Ollama 尚未安裝 Embedding 模型：{EMBEDDING_MODEL}。")
        self.chat_client.check_connection()

    def health(self) -> dict[str, Any]:
        """Return health details without raising merely because Ollama is down."""
        ollama_ok = False
        try:
            self.check_connections()
            ollama_ok = True
        except Exception:
            ollama_ok = False

        indexed_chunks = self.collection.count()
        return {
            "ok": bool(ollama_ok and indexed_chunks > 0),
            "ollama": ollama_ok,
            "collection": COLLECTION_NAME,
            "indexed_chunks": indexed_chunks,
            "embedding_model": EMBEDDING_MODEL,
            "chat_model": CHAT_MODEL,
        }

    def retrieve(
        self,
        question: str,
        top_k: int = API_DEFAULT_TOP_K,
    ) -> dict[str, Any]:
        """Run pure retrieval and return full source text without generation."""
        clean_question = self._validate_question(question)
        valid_top_k = self._validate_top_k(top_k)

        started = perf_counter()
        records = self.retriever.retrieve(clean_question, valid_top_k)
        retrieval_seconds = perf_counter() - started
        return {
            "question": clean_question,
            "results": records,
            "retrieval_seconds": round(retrieval_seconds, 6),
        }

    def ask(
        self,
        question: str,
        top_k: int = API_DEFAULT_TOP_K,
        include_context: bool = False,
    ) -> dict[str, Any]:
        """Retrieve evidence, generate a grounded answer, and serialize the result."""
        clean_question = self._validate_question(question)
        valid_top_k = self._validate_top_k(top_k)
        total_started = perf_counter()

        retrieval_started = perf_counter()
        retrieved = self.retriever.retrieve(clean_question, valid_top_k)
        retrieval_seconds = perf_counter() - retrieval_started

        unique_sources = deduplicate_results(retrieved)
        context = build_context(unique_sources)
        if not context:
            raise RuntimeError("沒有可提供給生成模型的召回資料。")

        generation_started = perf_counter()
        answer = self.chat_client.generate_answer(clean_question, context)
        generation_seconds = perf_counter() - generation_started
        validate_answer_citations(answer, len(unique_sources))

        sources = [
            self._serialize_source(rank, result)
            for rank, result in enumerate(unique_sources, start=1)
        ]
        status = (
            "insufficient_context"
            if answer.strip() == INSUFFICIENT_INFORMATION_RESPONSE
            else "answered"
        )
        total_seconds = perf_counter() - total_started
        return {
            "question": clean_question,
            "answer": answer,
            "status": status,
            "sources": sources,
            "timings": {
                "retrieval_seconds": round(retrieval_seconds, 6),
                "generation_seconds": round(generation_seconds, 6),
                "total_seconds": round(total_seconds, 6),
            },
            "context": context if include_context else None,
        }

    @staticmethod
    def _serialize_source(rank: int, result: dict[str, Any]) -> dict[str, Any]:
        source: dict[str, Any] = {
            "rank": rank,
            "source": result["source"],
            "source_type": result["source_type"],
            "locator_type": result["locator_type"],
            "locator": result["locator"],
            "title": result.get("title", ""),
            "chunk_id": result["chunk_id"],
            "distance": float(result["distance"]),
            "preview": result["text"][:SOURCE_PREVIEW_LENGTH],
        }
        for optional_key in (
            "page",
            "row",
            "item_index",
            "url",
            "json_path",
            "image_index",
            "ocr_used",
            "ocr_language",
        ):
            if optional_key in result:
                source[optional_key] = result[optional_key]
        return source
