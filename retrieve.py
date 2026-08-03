"""Retrieve relevant Chroma chunks without generating an answer."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from chromadb.api.models.Collection import Collection

from config import DEFAULT_TOP_K
from embedding_client import EmbeddingClient, EmbeddingClientError
from retriever import (
    IndexNotReadyError,
    load_collection,
    results_to_records,
    retrieve_chunks,
)
from source_display import format_source_location


def configure_utf8_console() -> None:
    """Keep Traditional Chinese retrieval output readable on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("top-k 必須是正整數。") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("top-k 必須是正整數。")
    return number


def display_results(question: str, records: list[dict[str, Any]]) -> None:
    """Display full retrieved chunks and raw cosine distances."""
    print(f"\n問題：{question}")
    print(
        "說明：cosine distance 是距離，不是相似度百分比；"
        "通常數值越低代表內容越接近。"
    )

    if not records:
        print("沒有召回結果。")
        return

    for record in records:
        print("=" * 72)
        print(f"排名：{record['rank']}")
        print(f"距離：{float(record['distance']):.4f}")
        print(f"chunk_id：{record['chunk_id']}")
        print(f"來源：{format_source_location(record)}")
        print(f"來源類型：{record['source_type']}")
        print(f"字元數：{record['char_count']}")
        print("內容：")
        print(record["text"])
    print("=" * 72)


def run_one_query(
    question: str,
    top_k: int,
    collection: Collection,
    embedding_client: EmbeddingClient,
) -> None:
    results = retrieve_chunks(question, top_k, collection, embedding_client)
    display_results(question, results_to_records(results))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 Chroma 進行純向量召回，不生成答案。"
    )
    parser.add_argument("question", nargs="?", help="要查詢的問題")
    parser.add_argument(
        "--top-k",
        type=positive_integer,
        default=DEFAULT_TOP_K,
        help=f"召回結果數量（預設：{DEFAULT_TOP_K}）",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    try:
        collection = load_collection()
        embedding_client = EmbeddingClient()
        embedding_client.check_connection()

        if args.question is not None:
            run_one_query(args.question, args.top_k, collection, embedding_client)
            return 0

        print("互動式純召回模式。輸入 exit 或 quit 可離開。")
        while True:
            try:
                question = input("請輸入問題：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已離開互動模式。")
                return 0
            if question.lower() in {"exit", "quit"}:
                print("已離開互動模式。")
                return 0
            if not question:
                print("問題不可為空白。")
                continue
            try:
                run_one_query(question, args.top_k, collection, embedding_client)
            except (ValueError, EmbeddingClientError, RuntimeError) as exc:
                print(f"召回失敗：{exc}", file=sys.stderr)
    except (IndexNotReadyError, ValueError, EmbeddingClientError, RuntimeError) as exc:
        print(f"召回失敗：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"召回時發生未預期錯誤：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
