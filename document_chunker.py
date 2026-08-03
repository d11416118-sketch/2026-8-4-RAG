"""Create stable, source-aware chunks from unified DocumentUnit objects."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from document_models import DocumentUnit, sanitize_chroma_metadata, stable_id
from extract_and_chunk import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_text_into_chunks,
)


def chunk_document_units(
    units: Iterable[DocumentUnit],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Chunk each unit independently and preserve only scalar metadata fields."""
    records: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    for unit in units:
        chunks = split_text_into_chunks(
            unit.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        scalar_metadata = sanitize_chroma_metadata(unit.metadata)
        for text in chunks:
            if not text.strip():
                continue
            chunk_id = stable_id("chunk", unit.source, unit.locator, text)
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            record: dict[str, Any] = {
                "chunk_id": chunk_id,
                "unit_id": unit.unit_id,
                "source": unit.source,
                "source_type": unit.source_type,
                "locator_type": unit.locator_type,
                "locator": unit.locator,
                "title": unit.title,
                "char_count": len(text),
                "text": text,
            }
            record.update(scalar_metadata)
            records.append(record)
    return records
