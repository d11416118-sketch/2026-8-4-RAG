"""Command-line RAG chat using the same service as the FastAPI application."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from config import CHAT_TOP_K, SHOW_RETRIEVED_CONTEXT
from embedding_client import EmbeddingClientError
from ollama_chat_client import OllamaChatClientError
from rag_service import RAGService, validate_answer_citations
from retriever import IndexNotReadyError
from source_display import format_source_location


def configure_utf8_console() -> None:
    """Keep Traditional Chinese chat output readable on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def display_chat_result(result: dict[str, Any]) -> None:
    timings = result["timings"]
    print("=" * 72)
    print(f"問題：{result['question']}")
    print(f"檢索耗時：{timings['retrieval_seconds']:.3f} 秒")
    print(f"生成耗時：{timings['generation_seconds']:.3f} 秒")
    print("\n回答：")
    print(result["answer"])
    print("\n來源：")
    for index, source in enumerate(result["sources"], start=1):
        print(f"[來源{source['rank']}] {format_source_location(source)}，{source['chunk_id']}")
        print(f"距離：{float(source['distance']):.4f}")
        if index != len(result["sources"]):
            print()

    if result["context"] is not None:
        print("\n" + "-" * 72)
        print("檢索 Context（提供給模型的完整來源文字）：")
        print(result["context"])
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本機產品知識 RAG 客服：召回來源後由 qwen3:4b 產生回答。"
    )
    parser.add_argument("question", nargs="?", help="要詢問的產品問題")
    return parser.parse_args()


def run_question(service: RAGService, question: str) -> None:
    result = service.ask(
        question,
        top_k=CHAT_TOP_K,
        include_context=SHOW_RETRIEVED_CONTEXT,
    )
    display_chat_result(result)


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    try:
        service = RAGService()
        service.check_connections()

        if args.question is not None:
            run_question(service, args.question)
            return 0

        print("本機產品知識 RAG 客服")
        print("輸入 exit 或 quit 離開")
        while True:
            try:
                question = input("請輸入問題：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已離開本機客服。")
                return 0
            if question.lower() in {"exit", "quit"}:
                print("已離開本機客服。")
                return 0
            if not question:
                print("問題不可為空白。")
                continue
            try:
                run_question(service, question)
            except (
                ValueError,
                EmbeddingClientError,
                OllamaChatClientError,
                RuntimeError,
            ) as exc:
                print(f"問答失敗：{exc}", file=sys.stderr)
    except (
        IndexNotReadyError,
        ValueError,
        EmbeddingClientError,
        OllamaChatClientError,
        RuntimeError,
    ) as exc:
        print(f"啟動客服失敗：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"客服發生未預期錯誤：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
