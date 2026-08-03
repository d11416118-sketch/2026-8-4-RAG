"""Assemble retrieved chunks into a source-numbered model context."""

from __future__ import annotations

from typing import Any

from source_display import format_source_location


REQUIRED_RESULT_FIELDS = {"source", "chunk_id", "distance", "text"}


def normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(result)
    page = normalized.get("page")
    normalized.setdefault("source_type", "pdf" if page is not None else "unknown")
    normalized.setdefault("locator_type", "page" if page is not None else "section")
    normalized.setdefault("locator", str(page) if page is not None else "unknown")
    normalized.setdefault("title", "")
    return normalized


def deduplicate_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove exact duplicate chunks while preserving retrieval order."""
    if not isinstance(results, list):
        raise ValueError("召回結果必須是串列。")

    unique_results: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    seen_texts: set[str] = set()

    for index, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            raise ValueError(f"第 {index} 筆召回結果不是物件。")
        result = normalize_result(result)
        missing = REQUIRED_RESULT_FIELDS - result.keys()
        if missing:
            raise ValueError(
                f"第 {index} 筆召回結果缺少欄位：{'、'.join(sorted(missing))}"
            )

        chunk_id = result["chunk_id"]
        source = result["source"]
        source_type = result["source_type"]
        locator_type = result["locator_type"]
        locator = result["locator"]
        text = result["text"]
        distance = result["distance"]

        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"第 {index} 筆召回結果的 chunk_id 無效。")
        if not isinstance(source, str) or not source:
            raise ValueError(f"第 {index} 筆召回結果的 source 無效。")
        if not isinstance(source_type, str) or not source_type:
            raise ValueError(f"第 {index} 筆召回結果的 source_type 無效。")
        if not isinstance(locator_type, str) or not locator_type:
            raise ValueError(f"第 {index} 筆召回結果的 locator_type 無效。")
        if not isinstance(locator, str) or not locator:
            raise ValueError(f"第 {index} 筆召回結果的 locator 無效。")
        if not isinstance(text, str) or not text:
            raise ValueError(f"第 {index} 筆召回結果的 text 無效。")
        if isinstance(distance, bool) or not isinstance(distance, (int, float)):
            raise ValueError(f"第 {index} 筆召回結果的 distance 無效。")

        if chunk_id in seen_chunk_ids or text in seen_texts:
            continue

        seen_chunk_ids.add(chunk_id)
        seen_texts.add(text)
        unique_results.append(result)

    return unique_results


def build_context(results: list[dict[str, Any]]) -> str:
    """Build verbatim, source-numbered context without summarizing documents."""
    unique_results = deduplicate_results(results)
    sections: list[str] = []

    for source_number, result in enumerate(unique_results, start=1):
        lines = [
            f"[來源{source_number}]",
            f"文件：{result['source']}",
            f"來源類型：{result['source_type']}",
            f"位置：{format_source_location(result)}",
        ]
        if result.get("page") is not None:
            lines.append(f"頁碼：{result['page']}")
        if result.get("title"):
            lines.append(f"標題：{result['title']}")
        lines.extend(
            [
                f"Chunk：{result['chunk_id']}",
                f"距離：{float(result['distance']):.4f}",
                "內容：",
                result["text"],
            ]
        )
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
