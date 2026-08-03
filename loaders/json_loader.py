"""JSON loader with readable flattened paths and bounded units."""

from __future__ import annotations

import json
from typing import Any

from document_models import DocumentUnit, make_document_unit
from loaders.base import BaseLoader, read_text_with_fallback


MAX_JSON_UNIT_CHARS = 8000


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def flatten_json(value: Any, path: str) -> list[str]:
    lines: list[str] = []
    if isinstance(value, dict):
        if not value:
            lines.append(f"{path}: {{}}")
        for key, child in value.items():
            child_path = f"{path}.{key}" if path != "$" else f"$.{key}"
            lines.extend(flatten_json(child, child_path))
    elif isinstance(value, list):
        if not value:
            lines.append(f"{path}: []")
        for index, child in enumerate(value):
            lines.extend(flatten_json(child, f"{path}[{index}]"))
    else:
        lines.append(f"{path}: {_format_scalar(value)}")
    return lines


def _partition_lines(lines: list[str]) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    current_length = 0
    for line in lines:
        added = len(line) + (1 if current else 0)
        if current and current_length + added > MAX_JSON_UNIT_CHARS:
            parts.append("\n".join(current))
            current = []
            current_length = 0
        current.append(line)
        current_length += len(line) + (1 if len(current) > 1 else 0)
    if current:
        parts.append("\n".join(current))
    return parts


class JsonLoader(BaseLoader):
    def _units_for_value(
        self,
        value: Any,
        path: str,
        encoding: str,
        item_index: int | None,
    ) -> list[DocumentUnit]:
        parts = _partition_lines(flatten_json(value, path))
        units: list[DocumentUnit] = []
        for part_index, text in enumerate(parts, start=1):
            locator = path if len(parts) == 1 else f"{path}#part-{part_index}"
            metadata: dict[str, Any] = {
                "json_path": path,
                "encoding": encoding,
            }
            if item_index is not None:
                metadata["item_index"] = item_index
            units.append(
                make_document_unit(
                    source=self.path.name,
                    source_type="json",
                    locator_type="item",
                    locator=locator,
                    title=self.path.stem,
                    text=text,
                    metadata=metadata,
                )
            )
        return units

    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        text, encoding = read_text_with_fallback(self.path)
        try:
            root = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"JSON 格式錯誤：{self.path} 第 {exc.lineno} 行第 {exc.colno} 欄。"
            ) from exc

        if isinstance(root, list):
            units: list[DocumentUnit] = []
            for index, value in enumerate(root):
                units.extend(self._units_for_value(value, f"$[{index}]", encoding, index))
            return units

        if isinstance(root, dict):
            list_keys = [key for key, value in root.items() if isinstance(value, list)]
            if not list_keys:
                return self._units_for_value(root, "$", encoding, 0)

            units = []
            non_list_values = {
                key: value for key, value in root.items() if key not in list_keys
            }
            if non_list_values:
                units.extend(self._units_for_value(non_list_values, "$", encoding, 0))
            for key in list_keys:
                for index, value in enumerate(root[key]):
                    units.extend(
                        self._units_for_value(
                            value,
                            f"$.{key}[{index}]",
                            encoding,
                            index,
                        )
                    )
            return units

        return self._units_for_value(root, "$", encoding, 0)
