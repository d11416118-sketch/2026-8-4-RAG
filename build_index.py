"""Build a persistent Chroma cosine index from output/chunks.jsonl."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import NotFoundError

from config import (
    CHROMA_PATH,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    EXPECTED_EMBEDDING_DIMENSION,
    INDEX_REPORT_PATH,
    OLLAMA_BASE_URL,
    PROJECT_ROOT,
)
from embedding_client import EmbeddingClient, EmbeddingClientError
from document_models import sanitize_chroma_metadata, stable_id


REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "unit_id",
    "source",
    "source_type",
    "locator_type",
    "locator",
    "title",
    "char_count",
    "text",
}


def configure_utf8_console() -> None:
    """Keep Traditional Chinese messages readable on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_chunk_record(record: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy page-only chunks to the unified locator schema."""
    normalized = dict(record)
    page = normalized.get("page")
    source = normalized.get("source")
    text = normalized.get("text")
    if isinstance(source, str) and isinstance(text, str):
        locator = str(normalized.get("locator") or page or "unknown")
        normalized.setdefault("source_type", "pdf" if page is not None else "unknown")
        normalized.setdefault("locator_type", "page" if page is not None else "section")
        normalized.setdefault("locator", locator)
        normalized.setdefault("title", "")
        normalized.setdefault("unit_id", stable_id("unit", source, locator, text))
    return normalized


def build_chroma_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Create scalar-only Chroma metadata from one normalized chunk."""
    return sanitize_chroma_metadata(
        {key: value for key, value in chunk.items() if key != "text"}
    )


def load_valid_chunks(path: Path) -> list[dict[str, Any]]:
    """Read and validate chunk records without changing the source JSONL."""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 Chunk 檔案：{path}。請先執行第一階段 PDF 解析。"
        )

    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                print(f"警告：第 {line_number} 行完全空白，已忽略。")
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"chunks.jsonl 第 {line_number} 行不是有效 JSON：{exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"chunks.jsonl 第 {line_number} 行不是 JSON 物件。")

            record = normalize_chunk_record(record)
            missing_fields = REQUIRED_CHUNK_FIELDS - record.keys()
            if missing_fields:
                missing = "、".join(sorted(missing_fields))
                raise ValueError(
                    f"chunks.jsonl 第 {line_number} 行缺少必要欄位：{missing}"
                )

            chunk_id = record["chunk_id"]
            source = record["source"]
            source_type = record["source_type"]
            locator_type = record["locator_type"]
            locator = record["locator"]
            title = record["title"]
            unit_id = record["unit_id"]
            page = record.get("page")
            char_count = record["char_count"]
            text = record["text"]

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"第 {line_number} 行的 chunk_id 無效。")
            if chunk_id in seen_ids:
                raise ValueError(f"發現重複的 chunk_id：{chunk_id}")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"第 {line_number} 行的 source 無效。")
            if not isinstance(source_type, str) or not source_type.strip():
                raise ValueError(f"第 {line_number} 行的 source_type 無效。")
            if not isinstance(locator_type, str) or not locator_type.strip():
                raise ValueError(f"第 {line_number} 行的 locator_type 無效。")
            if not isinstance(locator, str) or not locator.strip():
                raise ValueError(f"第 {line_number} 行的 locator 無效。")
            if not isinstance(title, str):
                raise ValueError(f"第 {line_number} 行的 title 必須是字串。")
            if not isinstance(unit_id, str) or not unit_id.strip():
                raise ValueError(f"第 {line_number} 行的 unit_id 無效。")
            if page is not None and (
                isinstance(page, bool) or not isinstance(page, int) or page <= 0
            ):
                raise ValueError(f"第 {line_number} 行的 page 必須是正整數。")
            if (
                isinstance(char_count, bool)
                or not isinstance(char_count, int)
                or char_count < 0
            ):
                raise ValueError(f"第 {line_number} 行的 char_count 必須是非負整數。")
            if not isinstance(text, str):
                raise ValueError(f"第 {line_number} 行的 text 必須是字串。")
            if not text.strip():
                print(f"警告：Chunk {chunk_id} 完全空白，已忽略。")
                continue

            seen_ids.add(chunk_id)
            chunks.append(record)

    if not chunks:
        raise ValueError("chunks.jsonl 沒有可建立索引的有效 Chunk。")
    return chunks


def create_index_report(indexed_count: int, chroma_path: Path) -> str:
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    return "\n".join(
        [
            f"Embedding 模型：{EMBEDDING_MODEL}",
            f"向量維度：{EXPECTED_EMBEDDING_DIMENSION}",
            f"索引 Chunk 數量：{indexed_count}",
            f"Collection 名稱：{COLLECTION_NAME}",
            f"Chroma 儲存位置：{chroma_path.resolve()}",
            f"建立時間：{created_at}",
        ]
    ) + "\n"


def build_index() -> int:
    chunks_path = resolve_project_path(CHUNKS_PATH)
    chroma_path = resolve_project_path(CHROMA_PATH)
    report_path = resolve_project_path(INDEX_REPORT_PATH)

    chunks = load_valid_chunks(chunks_path)
    print(f"已讀取有效 Chunk：{len(chunks)} 筆")

    embedding_client = EmbeddingClient()
    embedding_client.check_connection()
    print(f"Ollama 連線成功：{OLLAMA_BASE_URL}")
    print(f"Embedding 模型：{EMBEDDING_MODEL}")

    embeddings: list[list[float]] = []
    total = len(chunks)
    for start in range(0, total, EMBEDDING_BATCH_SIZE):
        end = min(start + EMBEDDING_BATCH_SIZE, total)
        print(f"正在產生 Embedding：{start + 1}-{end} / {total}")
        batch_texts = [chunk["text"] for chunk in chunks[start:end]]
        embeddings.extend(embedding_client.embed_texts(batch_texts))

    if len(embeddings) != total:
        raise RuntimeError(
            f"Embedding 總數不一致：預期 {total}，實際 {len(embeddings)}。"
        )

    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))

    try:
        client.get_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    else:
        print(f"正在重建 Collection：{COLLECTION_NAME}")
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[build_chroma_metadata(chunk) for chunk in chunks],
    )

    indexed_count = collection.count()
    if indexed_count != total:
        raise RuntimeError(
            f"Chroma 寫入數量不一致：預期 {total}，實際 {indexed_count}。"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        create_index_report(indexed_count, chroma_path),
        encoding="utf-8",
        newline="\n",
    )

    print("\n索引建立完成：")
    print(f"- Collection：{COLLECTION_NAME}")
    print(f"- 已寫入 Chunk：{indexed_count}")
    print(f"- Chroma：{chroma_path.resolve()}")
    print(f"- 報告：{report_path.resolve()}")
    return indexed_count


def main() -> int:
    configure_utf8_console()
    try:
        build_index()
    except (FileNotFoundError, ValueError, EmbeddingClientError, RuntimeError) as exc:
        print(f"建立索引失敗：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"建立索引時發生未預期錯誤：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
