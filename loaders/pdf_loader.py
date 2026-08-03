"""Page-local PDF loader with quality-aware PyMuPDF/Tesseract OCR fallback."""

from __future__ import annotations

import re
from typing import Any, Iterable

from pypdf import PdfReader

from config import OCR_ENABLED, OCR_LANGUAGES
from document_models import DocumentUnit, make_document_unit
from extract_and_chunk import clean_text
from loaders.base import BaseLoader, warn
from loaders.ocr import OCRStatus, check_ocr_environment, ocr_document_page
from loaders.text_quality import evaluate_text_quality, format_ocr_reasons


MODEL_TOKEN_PATTERN = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b")


def derive_document_title(first_page_text: str, existing_title: str = "") -> str:
    """Use explicit model tokens on page one when PDF metadata has no title."""
    if existing_title.strip():
        return existing_title.strip()
    model_tokens = list(dict.fromkeys(MODEL_TOKEN_PATTERN.findall(first_page_text)))
    if not model_tokens:
        return ""
    return " / ".join(model_tokens) + " 產品手冊"


class PdfLoader(BaseLoader):
    def __init__(
        self,
        path,
        *,
        ocr_status: OCRStatus | None = None,
        force_ocr: bool = False,
        ocr_pages: Iterable[int] | None = None,
    ) -> None:
        super().__init__(path)
        self._ocr_status = ocr_status
        self.force_ocr = bool(force_ocr)
        self.ocr_pages = frozenset(ocr_pages or ())
        if any(isinstance(page, bool) or not isinstance(page, int) or page <= 0 for page in self.ocr_pages):
            raise ValueError("OCR 頁碼必須是正整數。")
        self.page_diagnostics: list[dict[str, Any]] = []

    def _ocr_reason_codes(
        self,
        page_number: int,
        quality: dict[str, Any],
    ) -> list[str]:
        if self.force_ocr:
            return ["force_ocr"]
        if page_number in self.ocr_pages:
            return ["selected_page"]
        return list(quality["ocr_reasons"])

    @staticmethod
    def _quality_metadata(quality: dict[str, Any]) -> dict[str, Any]:
        return {
            "text_quality_score": quality["quality_score"],
            "text_printable_ratio": quality["printable_char_ratio"],
            "text_control_ratio": quality["control_char_ratio"],
            "text_chinese_ratio": quality["chinese_char_ratio"],
            "text_latin_alnum_ratio": quality["latin_alnum_ratio"],
            "text_suspicious_ratio": quality["suspicious_char_ratio"],
            "text_natural_language_ratio": quality["natural_language_ratio"],
            "text_replacement_char_count": quality["replacement_char_count"],
            "text_single_char_noise": quality["has_meaningless_single_char_noise"],
        }

    def load(self) -> list[DocumentUnit]:
        self.validate_file()
        self.page_diagnostics = []
        reader = PdfReader(str(self.path))
        metadata = reader.metadata
        document_title = ""
        if metadata is not None:
            document_title = str(getattr(metadata, "title", "") or "").strip()

        pymupdf_document = None
        units: list[DocumentUnit] = []
        try:
            for page_number, page in enumerate(reader.pages, start=1):
                extraction_error = ""
                try:
                    extracted_text = page.extract_text() or ""
                except Exception as exc:
                    extracted_text = ""
                    extraction_error = f"{type(exc).__name__}: {exc}"
                    warn(
                        f"{self.path.name} 第 {page_number} 頁一般文字抽取失敗："
                        f"{extraction_error}"
                    )

                original_text = clean_text(extracted_text)
                original_text_length = len(extracted_text)
                cleaned_original_text_length = len(original_text)
                quality = evaluate_text_quality(original_text)
                reason_codes = self._ocr_reason_codes(page_number, quality)
                reason_text = format_ocr_reasons(reason_codes or ["not_needed"])

                manually_selected = self.force_ocr or page_number in self.ocr_pages
                quality_triggered = bool(quality["needs_ocr"])
                should_attempt_ocr = manually_selected or (OCR_ENABLED and quality_triggered)

                final_text = original_text
                ocr_attempted = False
                ocr_used = False
                ocr_error = ""
                ocr_text_length = 0
                ocr_quality_score = 0.0
                ocr_status_label = "not_needed"

                if quality_triggered and not OCR_ENABLED and not manually_selected:
                    ocr_status_label = "disabled"
                    ocr_error = "OCR 已在 config.py 停用。"
                    warn(
                        f"{self.path.name} 第 {page_number} 頁文字品質過低，"
                        f"原因：{reason_text}；但 OCR 已停用，已保留一般抽取結果。"
                    )

                if should_attempt_ocr:
                    ocr_attempted = True
                    ocr_status_label = "failed"
                    status = self._ocr_status or check_ocr_environment()
                    self._ocr_status = status
                    if not status.available:
                        ocr_error = status.error
                    else:
                        try:
                            if pymupdf_document is None:
                                import pymupdf

                                pymupdf_document = pymupdf.open(str(self.path))
                            ocr_text = ocr_document_page(
                                pymupdf_document[page_number - 1], status, full=True
                            )
                            cleaned_ocr_text = clean_text(ocr_text)
                            ocr_text_length = len(cleaned_ocr_text)
                            if cleaned_ocr_text:
                                # Replace the broken text layer completely. Never append
                                # OCR text to the original extraction.
                                final_text = cleaned_ocr_text
                                ocr_used = True
                                ocr_status_label = "success"
                                ocr_quality_score = evaluate_text_quality(cleaned_ocr_text)[
                                    "quality_score"
                                ]
                            else:
                                ocr_error = "OCR 完成但沒有辨識出文字。"
                        except Exception as exc:
                            ocr_error = f"{type(exc).__name__}: {exc}"

                    if ocr_error:
                        warn(
                            f"{self.path.name} 第 {page_number} 頁 OCR 失敗：{ocr_error} "
                            f"原因：{reason_text}；OCR 前 {original_text_length} 字元，"
                            f"清理後 {cleaned_original_text_length} 字元，"
                            f"OCR 後 {ocr_text_length} 字元，已保留一般抽取結果。"
                        )

                metadata_reason_codes = reason_codes or ["not_needed"]
                unit_metadata: dict[str, Any] = {
                    "page": page_number,
                    "ocr_attempted": ocr_attempted,
                    "ocr_used": ocr_used,
                    "ocr_status": ocr_status_label,
                    "ocr_reason": ",".join(metadata_reason_codes),
                    "ocr_reason_text": format_ocr_reasons(metadata_reason_codes),
                    "ocr_language": OCR_LANGUAGES if ocr_used else "",
                    "original_text_length": original_text_length,
                    "cleaned_original_text_length": cleaned_original_text_length,
                    "ocr_text_length": ocr_text_length,
                    "ocr_text_quality_score": ocr_quality_score,
                    "text_extraction_method": "ocr" if ocr_used else "pypdf",
                    **self._quality_metadata(quality),
                }
                if extraction_error:
                    unit_metadata["extraction_error"] = extraction_error
                if ocr_error:
                    unit_metadata["ocr_error"] = ocr_error

                diagnostic = {
                    "source": self.path.name,
                    "page": page_number,
                    "method": unit_metadata["text_extraction_method"],
                    "ocr_attempted": ocr_attempted,
                    "ocr_used": ocr_used,
                    "ocr_status": ocr_status_label,
                    "ocr_reason": unit_metadata["ocr_reason"],
                    "ocr_reason_text": unit_metadata["ocr_reason_text"],
                    "original_text_length": original_text_length,
                    "cleaned_original_text_length": cleaned_original_text_length,
                    "ocr_text_length": ocr_text_length,
                    "text_quality_score": quality["quality_score"],
                    "control_char_ratio": quality["control_char_ratio"],
                    "suspicious_char_ratio": quality["suspicious_char_ratio"],
                    "printable_char_ratio": quality["printable_char_ratio"],
                    "natural_language_ratio": quality["natural_language_ratio"],
                    "ocr_error": ocr_error,
                }
                self.page_diagnostics.append(diagnostic)

                if not final_text:
                    warn(f"{self.path.name} 第 {page_number} 頁沒有可匯入文字，已略過。")
                    continue

                if page_number == 1 and not document_title:
                    document_title = derive_document_title(final_text)

                units.append(
                    make_document_unit(
                        source=self.path.name,
                        source_type="pdf",
                        locator_type="page",
                        locator=str(page_number),
                        title=document_title,
                        text=final_text,
                        metadata=unit_metadata,
                    )
                )
        finally:
            if pymupdf_document is not None:
                pymupdf_document.close()
        return units
