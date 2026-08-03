"""CSV loader that creates one searchable unit per nonblank data row."""

from __future__ import annotations

import csv
import io

from document_models import DocumentUnit, make_document_unit
from loaders.base import BaseLoader, read_text_with_fallback, warn


def _safe_headers(headers: list[str]) -> list[str]:
    result: list[str] = []
    counts: dict[str, int] = {}
    changed = False
    for index, raw_header in enumerate(headers, start=1):
        base = raw_header.strip() or f"欄位{index}"
        counts[base] = counts.get(base, 0) + 1
        safe = base if counts[base] == 1 else f"{base}_{counts[base]}"
        changed = changed or safe != raw_header.strip()
        result.append(safe)
    if changed:
        warn("CSV 欄位名稱有空白或重複，已產生安全的替代名稱。")
    return result


class CsvLoader(BaseLoader):
    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        text, encoding = read_text_with_fallback(self.path)
        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
            warn(f"無法判斷 CSV 分隔符，已對 {self.path.name} 使用逗號。")

        reader = csv.reader(io.StringIO(text), dialect)
        try:
            raw_headers = next(reader)
        except StopIteration:
            return []
        headers = _safe_headers(raw_headers)
        units: list[DocumentUnit] = []

        for values in reader:
            line_number = reader.line_num
            if not any(value.strip() for value in values):
                warn(f"{self.path.name} 第 {line_number} 行是空白資料列，已忽略。")
                continue
            if len(values) > len(headers):
                headers.extend(
                    f"欄位{index}"
                    for index in range(len(headers) + 1, len(values) + 1)
                )
                warn(
                    f"{self.path.name} 第 {line_number} 行欄位多於標題列，已補替代名稱。"
                )

            pairs = [
                f"{headers[index]}: {value.strip()}"
                for index, value in enumerate(values)
                if value.strip()
            ]
            if not pairs:
                continue
            units.append(
                make_document_unit(
                    source=self.path.name,
                    source_type="csv",
                    locator_type="row",
                    locator=f"row-{line_number}",
                    title=self.path.stem,
                    text="\n".join(pairs),
                    metadata={"row": line_number, "encoding": encoding},
                )
            )
        return units
