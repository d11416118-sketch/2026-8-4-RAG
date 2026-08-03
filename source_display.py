"""Human-readable source locations shared by Context and CLI output."""

from __future__ import annotations

from typing import Any, Mapping


def format_source_location(source: Mapping[str, Any]) -> str:
    name = str(source.get("source") or "")
    source_type = str(source.get("source_type") or "")
    locator_type = str(source.get("locator_type") or "")
    locator = str(source.get("locator") or "")
    title = str(source.get("title") or "")

    if source_type == "pdf" or locator_type == "page":
        page = source.get("page") or locator
        return f"{name}，第 {page} 頁"
    if source_type == "csv" or locator_type == "row":
        row = source.get("row") or locator.removeprefix("row-")
        return f"{name}，第 {row} 列"
    if source_type == "json":
        return f"{name}，{source.get('json_path') or locator}"
    if source_type in {"docx", "markdown"} and title:
        return f"{name}，章節「{title}」"
    if source_type == "web":
        url = str(source.get("url") or name)
        return f"{title}，{url}" if title else url
    if source_type == "image" or locator_type == "image":
        return f"{name}，圖片 {source.get('image_index') or locator}"
    if title:
        return f"{name}，章節「{title}」"
    if locator:
        return f"{name}，{locator_type or '位置'} {locator}"
    return name
