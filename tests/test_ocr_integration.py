from __future__ import annotations

from pathlib import Path

import pytest

from loaders.ocr import check_ocr_environment, ocr_document_page


@pytest.mark.integration
def test_optional_local_tesseract_integration() -> None:
    status = check_ocr_environment()
    if not status.available:
        pytest.skip(status.error)
    path = Path("data/product_manual.pdf")
    if not path.exists():
        pytest.skip("找不到 data/product_manual.pdf")

    import pymupdf

    with pymupdf.open(str(path)) as document:
        text = ocr_document_page(document[0], status, full=True)
    assert text.strip()
