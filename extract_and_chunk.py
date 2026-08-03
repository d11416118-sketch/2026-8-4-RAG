"""Extract text from a PDF page by page and split it into page-local chunks."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from document_models import stable_id


DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# A cut point is searched near the end of the desired chunk. Separators are
# deliberately ordered from the strongest paragraph boundary to hard-to-read
# fallbacks.
SPLIT_SEPARATORS = ("\n\n", "\n", "。", "？", "！", "；", "，", " ")


class AlmostNoTextError(RuntimeError):
    """Raised after diagnostic outputs are written for a likely scanned PDF."""


def configure_utf8_console() -> None:
    """Keep Chinese progress and error messages readable on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def clean_text(text: str) -> str:
    """Apply conservative whitespace cleanup without rewriting document text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _find_split_end(text: str, start: int, hard_end: int, minimum_end: int) -> int:
    """Find a preferred split point within the current chunk window."""
    for separator in SPLIT_SEPARATORS:
        index = text.rfind(separator, minimum_end, hard_end)
        if index != -1:
            return index + len(separator)
    return hard_end


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split cleaned text into bounded, overlapping chunks.

    Each iteration advances at least one character. The preferred split search
    starts after both half a chunk and the overlap region, which prevents a
    very large overlap from trapping the loop at an early separator.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必須大於 0。")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不可小於 0。")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必須小於 chunk_size。")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)
    iteration_count = 0

    while start < text_length:
        iteration_count += 1
        if iteration_count > text_length + 1:
            raise RuntimeError("切塊未能正常前進，已中止以避免無限迴圈。")

        hard_end = min(start + chunk_size, text_length)
        if hard_end == text_length:
            end = hard_end
        else:
            minimum_length = max(chunk_size // 2, chunk_overlap + 1)
            minimum_end = min(start + minimum_length, hard_end)
            end = _find_split_end(cleaned, start, hard_end, minimum_end)
            if end <= start:
                end = hard_end

        chunk = cleaned[start:end].strip()
        if chunk:
            # Pathological repeated input plus a near-full overlap can yield
            # the exact same adjacent text. Keep one copy but still advance.
            if not chunks or chunk != chunks[-1]:
                chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        while next_start < end and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def extract_pdf_pages(pdf_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Extract every page while preserving its original one-based page number."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "找不到 pypdf。請先執行：python -m pip install -r requirements.txt"
        ) from exc

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    records: list[dict[str, Any]] = []

    print(f"PDF：{pdf_path}")
    print(f"總頁數：{total_pages}")

    for page_number, page in enumerate(reader.pages, start=1):
        extraction_error: str | None = None
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:  # pypdf may encounter a malformed page stream.
            raw_text = ""
            extraction_error = f"{type(exc).__name__}: {exc}"

        cleaned = clean_text(raw_text)
        is_blank = not bool(cleaned)
        records.append(
            {
                "source": pdf_path.name,
                "source_path": str(pdf_path),
                "page": page_number,
                "char_count": len(raw_text),
                "cleaned_char_count": len(cleaned),
                "is_blank": is_blank,
                "extraction_error": extraction_error,
                "text": raw_text,
            }
        )

        if extraction_error:
            status = f"抽取失敗：{extraction_error}"
        elif is_blank:
            status = "無可抽取文字"
        else:
            status = f"抽取 {len(cleaned)} 字元"
        print(f"[{page_number}/{total_pages}] 第 {page_number} 頁：{status}")

    return records, total_pages


def _looks_like_scanned_pdf(total_pages: int, total_char_count: int) -> bool:
    """Flag documents whose extractable text is too sparse to form useful data."""
    if total_char_count == 0:
        return True
    if total_pages <= 1:
        return total_char_count < 20
    return total_char_count < max(50, total_pages * 20)


def build_chunk_records(
    page_records: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Build chunks independently for every page so page metadata stays exact."""
    records: list[dict[str, Any]] = []

    for page_record in page_records:
        source = page_record["source"]
        locator = str(page_record["page"])
        unit_text = clean_text(page_record["text"])
        unit_id = stable_id("unit", source, locator, unit_text)
        page_chunks = split_text_into_chunks(
            page_record["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in page_chunks:
            records.append(
                {
                    "chunk_id": stable_id("chunk", source, locator, text),
                    "unit_id": unit_id,
                    "source": source,
                    "source_type": "pdf",
                    "locator_type": "page",
                    "locator": locator,
                    "title": "",
                    "page": page_record["page"],
                    "char_count": len(text),
                    "text": text,
                }
            )
        print(
            f"第 {page_record['page']} 頁完成切塊：{len(page_chunks)} 個 Chunk"
        )

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write one UTF-8 JSON object per line without ASCII escaping Chinese."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_report(
    pdf_path: Path,
    page_records: list[dict[str, Any]],
    chunk_records: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
    scan_warning: bool,
) -> str:
    """Create the human-readable processing report."""
    total_pages = len(page_records)
    valid_pages = sum(
        1
        for record in page_records
        if not record["is_blank"] and record["extraction_error"] is None
    )
    blank_pages = sum(
        1
        for record in page_records
        if record["is_blank"] and record["extraction_error"] is None
    )
    failed_pages = sum(1 for record in page_records if record["extraction_error"])
    total_chars = sum(record["cleaned_char_count"] for record in page_records)
    chunk_lengths = [record["char_count"] for record in chunk_records]

    shortest = min(chunk_lengths, default=0)
    longest = max(chunk_lengths, default=0)
    average = mean(chunk_lengths) if chunk_lengths else 0.0

    lines = [
        f"來源檔案：{pdf_path.name}",
        f"來源路徑：{pdf_path}",
        f"總頁數：{total_pages}",
        f"有效頁數：{valid_pages}",
        f"空白頁數：{blank_pages}",
        f"抽取失敗頁數：{failed_pages}",
        f"總字數（清理後）：{total_chars}",
        f"Chunk 數量：{len(chunk_records)}",
        f"最短 Chunk：{shortest}",
        f"最長 Chunk：{longest}",
        f"平均長度：{average:.2f}",
        f"chunk_size：{chunk_size}",
        f"chunk_overlap：{chunk_overlap}",
    ]
    if scan_warning:
        lines.extend(
            [
                "",
                "警告：整份 PDF 幾乎沒有可抽取文字。",
                "這可能是掃描或圖片型 PDF，需要先使用 OCR 轉成可搜尋文字。",
                "本次未建立可供後續使用的 Chunk，請勿把空資料視為成功結果。",
            ]
        )
    return "\n".join(lines) + "\n"


def process_pdf(
    pdf_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Run extraction, page-local chunking, and UTF-8 output generation."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"找不到 PDF：{pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"指定路徑不是檔案：{pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"指定檔案不是 PDF：{pdf_path}")

    # Validate before any output files are touched.
    split_text_into_chunks("驗證", chunk_size, chunk_overlap)

    page_records, total_pages = extract_pdf_pages(pdf_path)
    total_chars = sum(record["cleaned_char_count"] for record in page_records)
    scan_warning = _looks_like_scanned_pdf(total_pages, total_chars)

    if scan_warning:
        chunk_records: list[dict[str, Any]] = []
    else:
        chunk_records = build_chunk_records(
            page_records,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pages_path = output_dir / "extracted_pages.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    report_path = output_dir / "report.txt"

    write_jsonl(pages_path, page_records)
    write_jsonl(chunks_path, chunk_records)
    report_path.write_text(
        create_report(
            pdf_path,
            page_records,
            chunk_records,
            chunk_size,
            chunk_overlap,
            scan_warning,
        ),
        encoding="utf-8",
        newline="\n",
    )

    print("\n輸出完成：")
    print(f"- 頁面紀錄：{pages_path.resolve()}")
    print(f"- Chunk：{chunks_path.resolve()}")
    print(f"- 報告：{report_path.resolve()}")
    print(f"- 有效頁數：{sum(not record['is_blank'] for record in page_records)}")
    print(f"- 總字數：{total_chars}")
    print(f"- Chunk 數量：{len(chunk_records)}")

    if scan_warning:
        raise AlmostNoTextError(
            "整份 PDF 幾乎沒有可抽取文字，可能是掃描 PDF；需要先做 OCR。"
        )

    return {
        "page_count": len(page_records),
        "chunk_count": len(chunk_records),
        "total_char_count": total_chars,
        "pages_path": pages_path,
        "chunks_path": chunks_path,
        "report_path": report_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="逐頁抽取 PDF 文字並自動切塊。")
    parser.add_argument("pdf_path", type=Path, help="要處理的 PDF 路徑")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk 最大字元數（預設：{DEFAULT_CHUNK_SIZE}）",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"相鄰 Chunk 重疊字元數（預設：{DEFAULT_CHUNK_OVERLAP}）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="輸出目錄（預設：專案的 output/）",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    try:
        process_pdf(
            args.pdf_path,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except AlmostNoTextError as exc:
        print(f"\n錯誤：{exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"PDF 處理失敗：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
