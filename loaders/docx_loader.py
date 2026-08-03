"""DOCX loader preserving paragraph/table order and section headings."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from docx import Document
from docx.document import Document as DocumentObject
from docx.table import Table
from docx.text.paragraph import Paragraph

from document_models import DocumentUnit, make_document_unit
from loaders.base import BaseLoader, warn


HEADING_PATTERN = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)


def _iter_inner_content(document: DocumentObject) -> Iterator[Paragraph | Table]:
    iterator = getattr(document, "iter_inner_content", None)
    if callable(iterator):
        yield from iterator()
        return

    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _looks_like_header(values: list[str], row_count: int) -> bool:
    nonempty = [value for value in values if value]
    return (
        row_count > 1
        and len(nonempty) >= 2
        and len(set(nonempty)) == len(nonempty)
        and all(len(value) <= 80 for value in nonempty)
    )


def _safe_table_headers(values: list[str], width: int) -> list[str]:
    headers: list[str] = []
    counts: dict[str, int] = {}
    for index in range(width):
        raw = values[index].strip() if index < len(values) else ""
        base = raw or f"欄位{index + 1}"
        counts[base] = counts.get(base, 0) + 1
        headers.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return headers


class DocxLoader(BaseLoader):
    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        document = Document(str(self.path))
        document_title = (document.core_properties.title or "").strip()
        current_title = document_title
        paragraph_index = 0
        table_index = 0
        units: list[DocumentUnit] = []

        for block in _iter_inner_content(document):
            if isinstance(block, Paragraph):
                text = block.text.strip()
                style_name = block.style.name if block.style is not None else ""
                heading_match = HEADING_PATTERN.match(style_name or "")
                if heading_match and text:
                    current_title = text
                    continue
                if not text:
                    continue
                paragraph_index += 1
                units.append(
                    make_document_unit(
                        source=self.path.name,
                        source_type="docx",
                        locator_type="paragraph",
                        locator=f"paragraph-{paragraph_index}",
                        title=current_title,
                        text=text,
                        metadata={"paragraph": paragraph_index},
                    )
                )
                continue

            table_index += 1
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in block.rows
            ]
            if not rows:
                continue
            if any(
                len({id(cell._tc) for cell in row.cells}) != len(row.cells)
                for row in block.rows
            ):
                warn(
                    f"{self.path.name} 表格 {table_index} 含合併儲存格；"
                    "已保留可讀文字，但欄位結構可能無法完美還原。"
                )

            width = max((len(row) for row in rows), default=0)
            has_header = _looks_like_header(rows[0], len(rows))
            headers = _safe_table_headers(rows[0] if has_header else [], width)
            data_rows = rows[1:] if has_header else rows
            first_data_row = 2 if has_header else 1

            for offset, values in enumerate(data_rows):
                row_number = first_data_row + offset
                pairs = [
                    f"{headers[index]}: {value}"
                    for index, value in enumerate(values)
                    if value
                ]
                if not pairs:
                    continue
                units.append(
                    make_document_unit(
                        source=self.path.name,
                        source_type="docx",
                        locator_type="table",
                        locator=f"table-{table_index}-row-{row_number}",
                        title=current_title,
                        text="\n".join(pairs),
                        metadata={
                            "table": table_index,
                            "row": row_number,
                            "header_detected": has_header,
                        },
                    )
                )
        return units
