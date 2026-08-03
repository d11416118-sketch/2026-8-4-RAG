"""Tesseract environment validation and PyMuPDF OCR helpers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import OCR_DPI, OCR_LANGUAGES, PROJECT_ROOT, TESSERACT_COMMAND, TESSDATA_PREFIX


@dataclass(slots=True)
class OCRStatus:
    available: bool
    command: str | None
    version: str
    languages: tuple[str, ...]
    missing_languages: tuple[str, ...]
    tessdata_path: str | None
    error: str


def _resolve_command() -> str | None:
    if TESSERACT_COMMAND.strip():
        candidate = Path(TESSERACT_COMMAND.strip())
        return str(candidate) if candidate.exists() else None
    from_path = shutil.which("tesseract")
    if from_path:
        return from_path
    common_windows_paths = (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    )
    return next((str(path) for path in common_windows_paths if path.exists()), None)


def _configured_tessdata_path() -> str | None:
    configured = TESSDATA_PREFIX.strip() or os.environ.get("TESSDATA_PREFIX", "").strip()
    if not configured:
        return None
    path = Path(configured)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())


def _infer_tessdata(list_output: str) -> str | None:
    configured_path = _configured_tessdata_path()
    if configured_path:
        return configured_path
    match = re.search(r'available languages in\s+["\']?([^"\'\r\n:]+)', list_output)
    if match:
        candidate = match.group(1).strip()
        if Path(candidate).exists():
            return candidate
    return None


def check_ocr_environment() -> OCRStatus:
    command = _resolve_command()
    required = tuple(part for part in OCR_LANGUAGES.split("+") if part)
    if not command:
        return OCRStatus(
            available=False,
            command=None,
            version="",
            languages=(),
            missing_languages=required,
            tessdata_path=None,
            error="找不到可執行的 Tesseract。",
        )

    configured_tessdata = _configured_tessdata_path()
    language_command = [command, "--list-langs"]
    if configured_tessdata:
        language_command = [
            command,
            "--tessdata-dir",
            configured_tessdata,
            "--list-langs",
        ]

    try:
        version_result = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
        )
        language_result = subprocess.run(
            language_command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return OCRStatus(
            available=False,
            command=command,
            version="",
            languages=(),
            missing_languages=required,
            tessdata_path=None,
            error=f"Tesseract 環境檢查失敗：{exc}",
        )

    version = (version_result.stdout or version_result.stderr).splitlines()[0].strip()
    lines = [line.strip() for line in language_result.stdout.splitlines() if line.strip()]
    languages = tuple(line for line in lines if not line.lower().startswith("list of"))
    missing = tuple(language for language in required if language not in languages)
    tessdata_path = _infer_tessdata(language_result.stdout)
    if missing:
        return OCRStatus(
            available=False,
            command=command,
            version=version,
            languages=languages,
            missing_languages=missing,
            tessdata_path=tessdata_path,
            error=f"缺少 Tesseract OCR 語言資料：{'、'.join(missing)}。",
        )
    return OCRStatus(
        available=True,
        command=command,
        version=version,
        languages=languages,
        missing_languages=(),
        tessdata_path=tessdata_path,
        error="",
    )


def ocr_document_page(page, status: OCRStatus, *, full: bool = True) -> str:
    """OCR one PyMuPDF page and return extracted text without temp files."""
    if not status.available:
        raise RuntimeError(status.error or "OCR 環境不可用。")
    textpage = page.get_textpage_ocr(
        language=OCR_LANGUAGES,
        dpi=OCR_DPI,
        full=full,
        tessdata=status.tessdata_path,
    )
    return page.get_text("text", textpage=textpage, sort=True).strip()
