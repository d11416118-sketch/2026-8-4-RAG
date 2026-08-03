"""TXT and Markdown loaders with conservative structure preservation."""

from __future__ import annotations

import re

from document_models import DocumentUnit, make_document_unit
from loaders.base import BaseLoader, read_text_with_fallback


MIN_MERGED_PARAGRAPH_CHARS = 120


def _split_paragraphs(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return [part.strip() for part in re.split(r"\n\s*\n+", normalized) if part.strip()]


def _merge_short_paragraphs(paragraphs: list[str]) -> list[str]:
    merged: list[str] = []
    pending: list[str] = []
    pending_length = 0
    for paragraph in paragraphs:
        pending.append(paragraph)
        pending_length += len(paragraph)
        if pending_length >= MIN_MERGED_PARAGRAPH_CHARS:
            merged.append("\n\n".join(pending))
            pending = []
            pending_length = 0
    if pending:
        tail = "\n\n".join(pending)
        if merged and len(tail) < MIN_MERGED_PARAGRAPH_CHARS // 2:
            merged[-1] += "\n\n" + tail
        else:
            merged.append(tail)
    return merged


class TextLoader(BaseLoader):
    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        text, encoding = read_text_with_fallback(self.path)
        paragraphs = _merge_short_paragraphs(_split_paragraphs(text))
        return [
            make_document_unit(
                source=self.path.name,
                source_type="txt",
                locator_type="paragraph",
                locator=f"paragraph-{index}",
                title="",
                text=paragraph,
                metadata={"paragraph": index, "encoding": encoding},
            )
            for index, paragraph in enumerate(paragraphs, start=1)
        ]


class MarkdownLoader(BaseLoader):
    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        text, encoding = read_text_with_fallback(self.path)
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")

        sections: list[tuple[str, int, str]] = []
        current_title = ""
        current_level = 0
        current_lines: list[str] = []
        in_fence = False

        def flush() -> None:
            section_text = "\n".join(current_lines).strip()
            if section_text:
                sections.append((current_title, current_level, section_text))

        for line in normalized.splitlines():
            if line.lstrip().startswith("```") or line.lstrip().startswith("~~~"):
                in_fence = not in_fence
            heading = None if in_fence else self.HEADING_PATTERN.match(line)
            if heading:
                flush()
                current_title = heading.group(2).strip().rstrip("#").strip()
                current_level = len(heading.group(1))
                current_lines = [line]
            else:
                current_lines.append(line)
        flush()

        units: list[DocumentUnit] = []
        for index, (title, level, section_text) in enumerate(sections, start=1):
            units.append(
                make_document_unit(
                    source=self.path.name,
                    source_type="markdown",
                    locator_type="section",
                    locator=f"section-{index}",
                    title=title,
                    text=section_text,
                    metadata={
                        "section": index,
                        "heading_level": level,
                        "encoding": encoding,
                    },
                )
            )
        return units
