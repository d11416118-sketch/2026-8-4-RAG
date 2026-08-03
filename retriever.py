"""Shared Chroma retrieval logic for the retrieval and chat CLIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError

from config import CHROMA_PATH, COLLECTION_NAME, PROJECT_ROOT
from embedding_client import EmbeddingClient


class IndexNotReadyError(RuntimeError):
    """Raised when the configured Chroma collection is unavailable or empty."""


def load_collection() -> Collection:
    """Open the one configured persistent Chroma collection."""
    chroma_path = Path(CHROMA_PATH)
    if not chroma_path.is_absolute():
        chroma_path = PROJECT_ROOT / chroma_path
    if not chroma_path.exists():
        raise IndexNotReadyError("索引不存在。請先執行：python build_index.py")

    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except NotFoundError as exc:
        raise IndexNotReadyError(
            "找不到指定的 Collection。請先執行：python build_index.py"
        ) from exc
    if collection.count() == 0:
        raise IndexNotReadyError("Collection 是空的。請先執行：python build_index.py")
    return collection


def retrieve_chunks(
    question: str,
    top_k: int,
    collection: Collection,
    embedding_client: EmbeddingClient,
) -> dict[str, Any]:
    """Embed a question and run the project's single cosine-distance query."""
    question = question.strip()
    if not question:
        raise ValueError("問題不可為空白。")
    if top_k <= 0:
        raise ValueError("top-k 必須是正整數。")

    query_embedding = embedding_client.embed_query(question)
    result_count = min(top_k, collection.count())
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )


def results_to_records(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one Chroma query response into ordered source records."""
    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    if not (
        len(ids) == len(documents) == len(metadatas) == len(distances)
    ):
        raise RuntimeError("Chroma 召回結果欄位數量不一致。")

    records: list[dict[str, Any]] = []
    for index, result_id in enumerate(ids):
        metadata = metadatas[index]
        document = documents[index]
        if not isinstance(metadata, dict):
            raise RuntimeError(f"Chroma 第 {index + 1} 筆 metadata 格式不正確。")
        if not isinstance(document, str) or not document:
            raise RuntimeError(f"Chroma 第 {index + 1} 筆 document 為空或格式不正確。")

        chunk_id = metadata.get("chunk_id", result_id)
        page = metadata.get("page")
        source_type = metadata.get("source_type") or ("pdf" if page is not None else "unknown")
        locator_type = metadata.get("locator_type") or ("page" if page is not None else "section")
        locator = metadata.get("locator") or (str(page) if page is not None else "unknown")
        required_metadata = {
            "chunk_id": chunk_id,
            "source": metadata.get("source"),
            "source_type": source_type,
            "locator_type": locator_type,
            "locator": locator,
            "char_count": metadata.get("char_count"),
        }
        missing = [key for key, value in required_metadata.items() if value is None]
        if missing:
            raise RuntimeError(
                f"Chroma 第 {index + 1} 筆結果缺少 metadata：{'、'.join(missing)}"
            )

        record: dict[str, Any] = {
            "rank": index + 1,
            "chunk_id": str(chunk_id),
            "unit_id": str(metadata.get("unit_id") or ""),
            "source": str(required_metadata["source"]),
            "source_type": str(source_type),
            "locator_type": str(locator_type),
            "locator": str(locator),
            "title": str(metadata.get("title") or ""),
            "char_count": required_metadata["char_count"],
            "text": document,
            "distance": float(distances[index]),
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
            if optional_key in metadata:
                record[optional_key] = metadata[optional_key]
        records.append(record)
    return records


class Retriever:
    """Reusable retrieval service shared by retrieve.py and chat.py."""

    def __init__(
        self,
        collection: Collection | None = None,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.collection = collection or load_collection()
        self.embedding_client = embedding_client or EmbeddingClient()

    def check_connection(self) -> dict[str, Any]:
        return self.embedding_client.check_connection()

    def retrieve_raw(self, question: str, top_k: int) -> dict[str, Any]:
        return retrieve_chunks(
            question,
            top_k,
            self.collection,
            self.embedding_client,
        )

    def retrieve(self, question: str, top_k: int) -> list[dict[str, Any]]:
        return results_to_records(self.retrieve_raw(question, top_k))
