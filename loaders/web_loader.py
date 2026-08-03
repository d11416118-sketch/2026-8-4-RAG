"""Static HTML loader for one explicitly provided public URL."""

from __future__ import annotations

from typing import Any

import requests
from bs4 import BeautifulSoup

from config import (
    WEB_CONNECT_TIMEOUT_SECONDS,
    WEB_MAX_DOWNLOAD_BYTES,
    WEB_READ_TIMEOUT_SECONDS,
)
from document_models import DocumentUnit, make_document_unit
from loaders.base import warn


USER_AGENT = "LocalProductRAG/1.0 (+static HTML ingestion)"
REMOVED_TAGS = ("script", "style", "noscript", "svg", "form", "nav", "footer", "header")
CONTENT_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table")
MIN_STATIC_HTML_TEXT_CHARS = 20


def _table_to_text(table) -> str:
    rows = [
        [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
        for row in table.find_all("tr")
    ]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""
    has_header = bool(table.find("th")) or (len(rows) > 1 and len(set(rows[0])) == len(rows[0]))
    width = max(len(row) for row in rows)
    headers = rows[0] if has_header else [f"欄位{i}" for i in range(1, width + 1)]
    data_rows = rows[1:] if has_header else rows
    rendered: list[str] = []
    for row in data_rows:
        pairs = [
            f"{headers[index] if index < len(headers) and headers[index] else f'欄位{index + 1}'}: {value}"
            for index, value in enumerate(row)
            if value
        ]
        if pairs:
            rendered.append("\n".join(pairs))
    return "\n\n".join(rendered)


class WebLoader:
    def __init__(self, url: str, *, session: requests.Session | None = None) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("網頁 URL 不可為空白。")
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("網頁 URL 只支援 http:// 或 https://。")
        self.url = url.strip()
        self.session = session or requests.Session()

    def _download(self) -> tuple[bytes, str]:
        response = self.session.get(
            self.url,
            headers={"User-Agent": USER_AGENT},
            timeout=(WEB_CONNECT_TIMEOUT_SECONDS, WEB_READ_TIMEOUT_SECONDS),
            stream=True,
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        media_type = content_type.split(";", 1)[0].strip()
        if media_type not in {"text/html", "application/xhtml+xml"}:
            raise ValueError(f"URL 回傳的 content-type 不是 HTML：{content_type or '未提供'}")

        content_length = response.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > WEB_MAX_DOWNLOAD_BYTES:
                    raise ValueError("網頁內容超過 5 MB 上限。")
            except ValueError as exc:
                if "超過" in str(exc):
                    raise

        chunks: list[bytes] = []
        size = 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            size += len(chunk)
            if size > WEB_MAX_DOWNLOAD_BYTES:
                raise ValueError("網頁內容超過 5 MB 上限。")
            chunks.append(chunk)
        encoding = response.encoding or getattr(response, "apparent_encoding", None) or "utf-8"
        return b"".join(chunks), encoding

    def load(self) -> list[DocumentUnit]:
        content, encoding = self._download()
        html = content.decode(encoding, errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup.find_all(REMOVED_TAGS):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body
        if root is None:
            raise ValueError("網頁沒有 main、article 或 body，無法擷取靜態內容。")

        sections: list[tuple[str, str]] = []
        current_title = page_title
        current_blocks: list[str] = []

        def flush() -> None:
            text = "\n\n".join(block for block in current_blocks if block).strip()
            if text:
                sections.append((current_title, text))

        for element in root.find_all(CONTENT_TAGS):
            if element.find_parent("table") is not None and element.name != "table":
                continue
            if element.find_parent("li") is not None and element.name == "p":
                continue
            if element.name.startswith("h"):
                heading = element.get_text(" ", strip=True)
                if not heading:
                    continue
                flush()
                current_title = heading
                current_blocks = [heading]
            elif element.name == "table":
                rendered = _table_to_text(element)
                if rendered:
                    current_blocks.append(rendered)
            else:
                text = element.get_text(" ", strip=True)
                if text:
                    current_blocks.append(text)
        flush()

        total_text_chars = sum(len(text) for _, text in sections)
        if total_text_chars < MIN_STATIC_HTML_TEXT_CHARS:
            warn(
                f"網頁 {self.url} 沒有足夠的靜態 HTML 文字；"
                "頁面可能依賴 JavaScript，目前不支援動態瀏覽器渲染。"
            )
            return []

        units: list[DocumentUnit] = []
        for index, (section_title, text) in enumerate(sections, start=1):
            units.append(
                make_document_unit(
                    source=self.url,
                    source_type="web",
                    locator_type="url",
                    locator=self.url,
                    title=section_title or page_title,
                    text=text,
                    metadata={
                        "url": self.url,
                        "section": index,
                        "encoding": encoding,
                        "page_title": page_title,
                    },
                )
            )
        return units
