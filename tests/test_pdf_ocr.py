from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pypdf import PdfReader, PdfWriter

from extract_and_chunk import clean_text
from ingest import parse_ocr_pages
from loaders.ocr import OCRStatus
from loaders.image_loader import ImageLoader
from loaders.pdf_loader import PdfLoader, derive_document_title
from loaders.text_quality import evaluate_text_quality


def available_ocr_status() -> OCRStatus:
    return OCRStatus(
        available=True,
        command="tesseract",
        version="test",
        languages=("chi_tra", "eng"),
        missing_languages=(),
        tessdata_path=None,
        error="",
    )


def make_blank_pdf(path: Path) -> type:
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    with path.open("wb") as file:
        writer.write(file)
    return type(PdfReader(str(path)).pages[0])


def test_normal_traditional_chinese_does_not_require_ocr() -> None:
    text = (
        "本產品手冊說明安裝方式、紙張尺寸、日常維護與安全注意事項。"
        "使用前請完整閱讀操作步驟，並依照設備型號選擇正確設定。"
    ) * 3
    quality = evaluate_text_quality(text)

    assert quality["chinese_char_ratio"] > 0
    assert quality["needs_ocr"] is False


def test_normal_english_does_not_require_ocr() -> None:
    text = (
        "This product manual explains installation, supported paper sizes, "
        "routine maintenance, troubleshooting, and important safety notices. "
    ) * 3
    quality = evaluate_text_quality(text)

    assert quality["latin_alnum_ratio"] > 0
    assert quality["chinese_char_ratio"] == 0
    assert quality["needs_ocr"] is False


def test_pdf_title_can_use_explicit_first_page_model_scope() -> None:
    title = derive_document_title(
        "中文使用手冊 MFC-7340 / MFC-7440N / MFC-7840W",
    )

    assert title == "MFC-7340 / MFC-7440N / MFC-7840W 產品手冊"


def test_many_control_characters_require_ocr() -> None:
    quality = evaluate_text_quality(("正常文字與設備設定 " * 20) + ("\x00\x01\x13\x1b" * 40))

    assert quality["control_char_ratio"] > 0.02
    assert "high_control_ratio" in quality["ocr_reasons"]
    assert quality["needs_ocr"] is True


def test_repeated_latin1_mojibake_requires_ocr() -> None:
    quality = evaluate_text_quality(("Ñ Ò Õ ß Ã Â Ê ¤ § " * 40) + "Paper Size A4 Letter")

    assert quality["suspicious_char_ratio"] > 0.08
    assert "high_suspicious_ratio" in quality["ocr_reasons"]
    assert quality["needs_ocr"] is True


def test_long_but_broken_text_still_requires_ocr() -> None:
    broken = ("\x1b\x13\x1c\x0e39 ÑÒÕß ¤§ " * 100) + (
        "Paper Size A4 Letter Legal Executive A5 A6 B5 B6 Folio " * 10
    )
    quality = evaluate_text_quality(broken)

    assert quality["total_chars"] > 50
    assert quality["quality_score"] < 0.75
    assert quality["needs_ocr"] is True


def test_current_text_pdf_still_loads() -> None:
    path = Path("data/product_manual.pdf")
    if not path.exists():
        pytest.skip("專案沒有目前的 product_manual.pdf")
    units = PdfLoader(path).load()
    assert units
    assert all(unit.source_type == "pdf" for unit in units)
    assert all(unit.locator_type == "page" for unit in units)
    assert any(len(unit.text) >= 50 for unit in units)


def test_pdf_uses_mock_ocr_only_for_low_text_page(tmp_path) -> None:
    path = tmp_path / "scan.pdf"
    make_blank_pdf(path)

    with patch("loaders.pdf_loader.ocr_document_page", return_value="OCR 辨識文字內容") as ocr:
        units = PdfLoader(path, ocr_status=available_ocr_status()).load()

    assert len(units) == 1
    assert units[0].text == "OCR 辨識文字內容"
    assert units[0].metadata["ocr_used"] is True
    assert "low_text" in units[0].metadata["ocr_reason"].split(",")
    assert units[0].metadata["original_text_length"] == 0
    assert units[0].metadata["ocr_text_length"] == len("OCR 辨識文字內容")
    ocr.assert_called_once()


def test_successful_ocr_replaces_original_garbled_text(tmp_path) -> None:
    path = tmp_path / "garbled.pdf"
    page_class = make_blank_pdf(path)
    garbled = "\x1b\x13\x1c ÑÒÕß ¤§ " * 80
    recognized = "Paper Size：A4、Letter、Legal、Executive、A5、A6、B5、B6、Folio"

    with (
        patch.object(page_class, "extract_text", return_value=garbled),
        patch("loaders.pdf_loader.ocr_document_page", return_value=recognized),
    ):
        units = PdfLoader(path, ocr_status=available_ocr_status()).load()

    assert len(units) == 1
    assert units[0].text == recognized
    assert "Ñ" not in units[0].text
    assert "\x1b" not in units[0].text
    assert units[0].metadata["ocr_used"] is True
    assert "high_control_ratio" in units[0].metadata["ocr_reason"]
    assert units[0].metadata["text_extraction_method"] == "ocr"


def test_failed_ocr_warns_and_keeps_original_text(tmp_path) -> None:
    path = tmp_path / "garbled.pdf"
    page_class = make_blank_pdf(path)
    garbled = "\x1b\x13\x1c ÑÒÕß ¤§ " * 80
    missing = OCRStatus(False, None, "", (), ("chi_tra", "eng"), None, "找不到 Tesseract")

    with (
        patch.object(page_class, "extract_text", return_value=garbled),
        pytest.warns(UserWarning, match="OCR 失敗"),
    ):
        units = PdfLoader(path, ocr_status=missing).load()

    assert len(units) == 1
    assert units[0].text == clean_text(garbled)
    assert units[0].metadata["ocr_used"] is False
    assert units[0].metadata["ocr_status"] == "failed"
    assert units[0].metadata["ocr_error"] == "找不到 Tesseract"


def test_force_ocr_overrides_good_text_quality(tmp_path) -> None:
    path = tmp_path / "normal.pdf"
    page_class = make_blank_pdf(path)
    normal = "This is a normal English product manual page with enough readable text. " * 3

    with (
        patch.object(page_class, "extract_text", return_value=normal),
        patch("loaders.pdf_loader.ocr_document_page", return_value="Forced OCR result") as ocr,
    ):
        units = PdfLoader(
            path,
            ocr_status=available_ocr_status(),
            force_ocr=True,
        ).load()

    assert units[0].text == "Forced OCR result"
    assert units[0].metadata["ocr_reason"] == "force_ocr"
    ocr.assert_called_once()


def test_parse_selected_ocr_pages() -> None:
    assert parse_ocr_pages("1,2,20,84") == frozenset({1, 2, 20, 84})
    with pytest.raises(Exception):
        parse_ocr_pages("1,0")


def test_missing_tesseract_keeps_short_extracted_text(tmp_path) -> None:
    path = tmp_path / "short.pdf"
    make_blank_pdf(path)
    missing = OCRStatus(False, None, "", (), ("chi_tra", "eng"), None, "找不到 Tesseract")

    with pytest.warns(UserWarning, match="OCR 失敗"):
        units = PdfLoader(path, ocr_status=missing).load()
    assert units == []


def test_image_loader_mock_ocr_preserves_multi_page_order(tmp_path) -> None:
    path = tmp_path / "labels.tiff"
    path.write_bytes(b"mock-image")

    class FakeDocument:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __iter__(self):
            return iter([object(), object()])

    with (
        patch("pymupdf.open", return_value=FakeDocument()),
        patch(
            "loaders.image_loader.ocr_document_page",
            side_effect=["第一張標籤", "第二張標籤"],
        ),
    ):
        units = ImageLoader(path, ocr_status=available_ocr_status()).load()

    assert [unit.locator for unit in units] == ["1", "2"]
    assert [unit.metadata["image_index"] for unit in units] == [1, 2]
    assert all(unit.metadata["ocr_used"] is True for unit in units)
