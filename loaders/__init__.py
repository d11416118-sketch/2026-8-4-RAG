"""Loader registry for supported local files and explicit web URLs."""

from __future__ import annotations

from pathlib import Path

from document_models import DocumentUnit
from loaders.csv_loader import CsvLoader
from loaders.docx_loader import DocxLoader
from loaders.image_loader import ImageLoader
from loaders.json_loader import JsonLoader
from loaders.pdf_loader import PdfLoader
from loaders.text_loader import MarkdownLoader, TextLoader


SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".bmp": "image",
    ".tif": "image",
    ".tiff": "image",
    ".webp": "image",
    ".txt": "txt",
    ".md": "markdown",
    ".markdown": "markdown",
    ".docx": "docx",
    ".csv": "csv",
    ".json": "json",
}


def create_loader(
    path: Path,
    *,
    force_ocr: bool = False,
    ocr_pages: set[int] | frozenset[int] | None = None,
):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PdfLoader(path, force_ocr=force_ocr, ocr_pages=ocr_pages)
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        return ImageLoader(path)
    if suffix == ".txt":
        return TextLoader(path)
    if suffix in {".md", ".markdown"}:
        return MarkdownLoader(path)
    if suffix == ".docx":
        return DocxLoader(path)
    if suffix == ".csv":
        return CsvLoader(path)
    if suffix == ".json":
        return JsonLoader(path)
    raise ValueError(f"不支援的檔案格式：{path}")


def load_file(
    path: Path,
    *,
    force_ocr: bool = False,
    ocr_pages: set[int] | frozenset[int] | None = None,
) -> list[DocumentUnit]:
    return create_loader(path, force_ocr=force_ocr, ocr_pages=ocr_pages).load()


__all__ = ["DocumentUnit", "SUPPORTED_EXTENSIONS", "create_loader", "load_file"]
