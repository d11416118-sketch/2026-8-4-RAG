"""Shared loader interfaces, encoding helpers, and warnings."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from pathlib import Path

from document_models import DocumentUnit


TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp950", "big5")


class IngestionWarning(UserWarning):
    """A recoverable source issue that should appear in ingestion reports."""


def warn(message: str) -> None:
    warnings.warn(message, IngestionWarning, stacklevel=2)


def read_text_with_fallback(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    errors: list[str] = []
    for encoding in TEXT_ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError(
        f"無法判斷文字編碼：{path}。已嘗試：{'、'.join(TEXT_ENCODINGS)}。"
    )


class BaseLoader(ABC):
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def validate_file(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"找不到來源檔案：{self.path}")
        if not self.path.is_file():
            raise ValueError(f"來源路徑不是檔案：{self.path}")

    @abstractmethod
    def load(self) -> list[DocumentUnit]:
        raise NotImplementedError
