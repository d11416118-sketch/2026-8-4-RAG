from __future__ import annotations

import pytest

from build_index import build_chroma_metadata
from document_chunker import chunk_document_units
from document_models import make_document_unit, sanitize_chroma_metadata


def test_document_unit_requires_text() -> None:
    with pytest.raises(ValueError, match="text"):
        make_document_unit(
            source="manual.txt",
            source_type="txt",
            locator_type="paragraph",
            locator="paragraph-1",
            text="   ",
        )


def test_multi_source_chunk_ids_are_stable_and_unique() -> None:
    first = make_document_unit(
        source="a.txt",
        source_type="txt",
        locator_type="paragraph",
        locator="paragraph-1",
        text="同一段產品說明。",
        metadata={"page": None},
    )
    second = make_document_unit(
        source="b.txt",
        source_type="txt",
        locator_type="paragraph",
        locator="paragraph-1",
        text="同一段產品說明。",
    )
    chunks = chunk_document_units([first, second])
    repeated = chunk_document_units([first, second])

    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] != chunks[1]["chunk_id"]
    assert [chunk["chunk_id"] for chunk in chunks] == [
        chunk["chunk_id"] for chunk in repeated
    ]
    assert all(chunk["text"].strip() for chunk in chunks)


def test_chroma_metadata_drops_none_and_complex_values() -> None:
    metadata = sanitize_chroma_metadata(
        {"source": "x", "page": None, "nested": {"x": 1}, "tags": ["a"], "row": 2}
    )
    assert metadata == {"source": "x", "row": 2}

    chunk_metadata = build_chroma_metadata(
        {
            "chunk_id": "chunk-1",
            "source": "x.csv",
            "source_type": "csv",
            "locator_type": "row",
            "locator": "row-2",
            "title": "",
            "char_count": 8,
            "text": "名稱: 測試",
            "page": None,
            "metadata": {"bad": True},
        }
    )
    assert "page" not in chunk_metadata
    assert "metadata" not in chunk_metadata
    assert all(isinstance(value, (str, int, float, bool)) for value in chunk_metadata.values())
