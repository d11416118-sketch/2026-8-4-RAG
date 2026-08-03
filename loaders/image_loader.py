"""OCR loader for supported image formats, including multi-page TIFF."""

from __future__ import annotations

from config import OCR_LANGUAGES
from document_models import DocumentUnit, make_document_unit
from extract_and_chunk import clean_text
from loaders.base import BaseLoader, warn
from loaders.ocr import OCRStatus, check_ocr_environment, ocr_document_page


class ImageLoader(BaseLoader):
    def __init__(self, path, *, ocr_status: OCRStatus | None = None) -> None:
        super().__init__(path)
        self._ocr_status = ocr_status

    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        status = self._ocr_status or check_ocr_environment()
        if not status.available:
            warn(f"圖片 {self.path.name} 無法執行 OCR：{status.error}")
            return []

        import pymupdf

        units: list[DocumentUnit] = []
        with pymupdf.open(str(self.path)) as document:
            for image_index, page in enumerate(document, start=1):
                try:
                    text = clean_text(ocr_document_page(page, status, full=True))
                except Exception as exc:
                    warn(
                        f"圖片 {self.path.name} 第 {image_index} 頁 OCR 失敗："
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                if not text:
                    warn(f"圖片 {self.path.name} 第 {image_index} 頁沒有 OCR 文字，已略過。")
                    continue
                units.append(
                    make_document_unit(
                        source=self.path.name,
                        source_type="image",
                        locator_type="image",
                        locator=str(image_index),
                        title=self.path.stem,
                        text=text,
                        metadata={
                            "image_index": image_index,
                            "ocr_used": True,
                            "ocr_language": OCR_LANGUAGES,
                        },
                    )
                )
        return units
