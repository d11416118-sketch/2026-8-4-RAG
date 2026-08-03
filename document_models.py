"""Unified document and metadata models for every ingestion source."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


SCALAR_METADATA_TYPES = (str, int, float, bool)


def stable_id(prefix: str, source: str, locator: str, text: str) -> str:
    """Build a deterministic identifier that stays stable across re-ingestion."""
    digest = hashlib.sha256(
        "\x1f".join((source, locator, text)).encode("utf-8")
    ).hexdigest()[:24]
    return f"{prefix}-{digest}"


def sanitize_chroma_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    """Drop None and non-scalar values before writing Chroma metadata."""
    return {
        str(key): value
        for key, value in metadata.items()
        if value is not None
        and not isinstance(value, (dict, list, tuple, set))
        and isinstance(value, SCALAR_METADATA_TYPES)
    }


@dataclass(slots=True)
class DocumentUnit:
    """One source-local text unit before chunking and embedding."""

    unit_id: str
    source: str
    source_type: str
    locator_type: str
    locator: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required_strings = {
            "unit_id": self.unit_id,
            "source": self.source,
            "source_type": self.source_type,
            "locator_type": self.locator_type,
            "locator": self.locator,
            "text": self.text,
        }
        for field_name, value in required_strings.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"DocumentUnit.{field_name} 必須是非空字串。")
        if not isinstance(self.title, str):
            raise ValueError("DocumentUnit.title 必須是字串。")
        if not isinstance(self.metadata, dict):
            raise ValueError("DocumentUnit.metadata 必須是 dict。")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DocumentUnit":
        return cls(
            unit_id=str(data["unit_id"]),
            source=str(data["source"]),
            source_type=str(data["source_type"]),
            locator_type=str(data["locator_type"]),
            locator=str(data["locator"]),
            title=str(data.get("title") or ""),
            text=str(data["text"]),
            metadata=dict(data.get("metadata") or {}),
        )


def make_document_unit(
    *,
    source: str,
    source_type: str,
    locator_type: str,
    locator: str,
    text: str,
    title: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> DocumentUnit:
    clean_source = source.strip()
    clean_locator = str(locator).strip()
    clean_text = text.strip()
    return DocumentUnit(
        unit_id=stable_id("unit", clean_source, clean_locator, clean_text),
        source=clean_source,
        source_type=source_type.strip(),
        locator_type=locator_type.strip(),
        locator=clean_locator,
        title=title.strip(),
        text=clean_text,
        metadata=dict(metadata or {}),
    )
