"""Unified multi-format ingestion CLI producing one shared chunk schema."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from document_chunker import chunk_document_units
from document_models import DocumentUnit
from extract_and_chunk import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    configure_utf8_console,
)
from loaders import SUPPORTED_EXTENSIONS, create_loader
from loaders.base import IngestionWarning
from loaders.pdf_loader import PdfLoader
from loaders.web_loader import WebLoader


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是有效 JSON：{exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path} 第 {line_number} 行不是 JSON 物件。")
            records.append(value)
    return records


def collect_files(sources: list[Path], recursive: bool) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    messages: list[str] = []
    seen: set[Path] = set()
    for source in sources:
        if not source.exists():
            messages.append(f"找不到來源：{source}")
            continue
        candidates: list[Path]
        if source.is_dir():
            if not recursive:
                messages.append(f"來源是資料夾，請加上 --recursive：{source}")
                continue
            candidates = sorted(path for path in source.rglob("*") if path.is_file())
        else:
            candidates = [source]

        for candidate in candidates:
            resolved = candidate.resolve()
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                messages.append(f"不支援的檔案格式，已略過：{candidate}")
                continue
            if resolved not in seen:
                seen.add(resolved)
                files.append(candidate)
    return files, messages


def _capture_load(action) -> tuple[list[DocumentUnit], list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IngestionWarning)
        units = action()
    return units, [str(item.message) for item in caught]


def _load_existing_units(path: Path) -> list[DocumentUnit]:
    units: list[DocumentUnit] = []
    for record in load_jsonl(path):
        units.append(DocumentUnit.from_dict(record))
    return units


def _deduplicate_units(units: list[DocumentUnit]) -> list[DocumentUnit]:
    unique: list[DocumentUnit] = []
    seen_ids: set[str] = set()
    for unit in units:
        if unit.unit_id in seen_ids:
            continue
        seen_ids.add(unit.unit_id)
        unique.append(unit)
    return unique


def create_reports(
    *,
    files: list[Path],
    urls: list[str],
    append: bool,
    units: list[DocumentUnit],
    chunks: list[dict[str, Any]],
    messages: list[str],
    pdf_page_processing: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[dict[str, Any], str]:
    unit_counts = Counter(unit.source_type for unit in units)
    chunk_counts = Counter(str(chunk["source_type"]) for chunk in chunks)
    source_summaries: list[dict[str, Any]] = []
    for source in sorted({unit.source for unit in units}):
        source_units = [unit for unit in units if unit.source == source]
        source_chunks = [chunk for chunk in chunks if chunk["source"] == source]
        source_summaries.append(
            {
                "source": source,
                "source_type": source_units[0].source_type,
                "document_units": len(source_units),
                "chunks": len(source_chunks),
            }
        )

    page_location = lambda item: {"source": item["source"], "page": item["page"]}
    text_extraction_pages = [
        page_location(item)
        for item in pdf_page_processing
        if item["method"] == "pypdf"
    ]
    low_text_ocr_pages = [
        page_location(item)
        for item in pdf_page_processing
        if item["ocr_attempted"] and "low_text" in item["ocr_reason"].split(",")
    ]
    garbled_reason_codes = {
        "high_control_ratio",
        "high_suspicious_ratio",
        "low_printable_ratio",
        "low_natural_language_ratio",
        "replacement_characters",
        "meaningless_single_char_noise",
        "low_quality_score",
    }
    garbled_ocr_pages = [
        page_location(item)
        for item in pdf_page_processing
        if item["ocr_attempted"]
        and garbled_reason_codes.intersection(item["ocr_reason"].split(","))
    ]
    ocr_success_pages = [
        page_location(item)
        for item in pdf_page_processing
        if item["ocr_status"] == "success"
    ]
    ocr_failure_pages = [
        {
            **page_location(item),
            "error": item["ocr_error"],
            "reason": item["ocr_reason"],
        }
        for item in pdf_page_processing
        if item["ocr_status"] == "failed"
    ]

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "append": append,
        "input_files": [str(path) for path in files],
        "input_urls": urls,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "document_unit_count": len(units),
        "chunk_count": len(chunks),
        "units_by_source_type": dict(sorted(unit_counts.items())),
        "chunks_by_source_type": dict(sorted(chunk_counts.items())),
        "sources": source_summaries,
        "warnings": messages,
        "ocr_failures": [message for message in messages if "OCR" in message],
        "pdf_page_processing": pdf_page_processing,
        "pages_using_text_extraction": text_extraction_pages,
        "pages_ocr_low_text": low_text_ocr_pages,
        "pages_ocr_garbled_text": garbled_ocr_pages,
        "ocr_success_pages": ocr_success_pages,
        "ocr_failure_pages": ocr_failure_pages,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }
    lines = [
        f"建立時間：{report['created_at']}",
        f"模式：{'append' if append else 'rebuild'}",
        f"DocumentUnit 數量：{len(units)}",
        f"Chunk 數量：{len(chunks)}",
        f"chunk_size：{chunk_size}",
        f"chunk_overlap：{chunk_overlap}",
        "",
        "來源統計：",
    ]
    if source_summaries:
        for item in source_summaries:
            lines.append(
                f"- {item['source']} ({item['source_type']}): "
                f"{item['document_units']} units, {item['chunks']} chunks"
            )
    else:
        lines.append("- 無成功來源")
    lines.extend(["", "PDF 頁面處理："])
    if pdf_page_processing:
        for item in pdf_page_processing:
            if item["ocr_status"] == "success":
                status_text = "OCR 成功"
            elif item["ocr_status"] == "failed":
                status_text = "OCR 失敗，保留一般抽取文字"
            elif item["ocr_status"] == "disabled":
                status_text = "OCR 已停用，保留一般抽取文字"
            else:
                status_text = "一般文字抽取"
            lines.append(
                f"- {item['source']} 第 {item['page']} 頁 | {status_text} | "
                f"原因：{item['ocr_reason_text']} | "
                f"OCR 前(原始/清理後)/後：{item['original_text_length']}/"
                f"{item['cleaned_original_text_length']}/{item['ocr_text_length']} | "
                f"quality={item['text_quality_score']:.4f} | "
                f"control={item['control_char_ratio']:.4f} | "
                f"suspicious={item['suspicious_char_ratio']:.4f}"
            )
    else:
        lines.append("- 無 PDF 頁面")
    lines.extend(["", "警告："])
    lines.extend(f"- {message}" for message in messages)
    if not messages:
        lines.append("- 無")
    return report, "\n".join(lines) + "\n"


def ingest_sources(
    sources: list[Path],
    urls: list[str],
    *,
    recursive: bool = False,
    append: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_ocr: bool = False,
    ocr_pages: set[int] | frozenset[int] | None = None,
) -> dict[str, Any]:
    files, messages = collect_files(sources, recursive)
    output_dir.mkdir(parents=True, exist_ok=True)
    units_path = output_dir / "extracted_units.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    json_report_path = output_dir / "ingestion_report.json"
    text_report_path = output_dir / "ingestion_report.txt"

    existing_units = _load_existing_units(units_path) if append else []
    existing_sources = {unit.source for unit in existing_units}
    new_units: list[DocumentUnit] = []
    pdf_page_processing: list[dict[str, Any]] = []

    for path in files:
        source_name = path.name
        if append and source_name in existing_sources:
            messages.append(f"--append 已存在相同來源，已略過：{source_name}")
            continue
        try:
            loader = create_loader(
                path,
                force_ocr=force_ocr,
                ocr_pages=ocr_pages,
            )
            units, loader_messages = _capture_load(loader.load)
            messages.extend(loader_messages)
            new_units.extend(units)
            if isinstance(loader, PdfLoader):
                pdf_page_processing.extend(loader.page_diagnostics)
            print(f"已載入：{path} -> {len(units)} 個 DocumentUnit")
        except Exception as exc:
            message = f"載入失敗：{path}：{type(exc).__name__}: {exc}"
            messages.append(message)
            print(f"警告：{message}", file=sys.stderr)

    for url in urls:
        if append and url in existing_sources:
            messages.append(f"--append 已存在相同來源，已略過：{url}")
            continue
        try:
            units, loader_messages = _capture_load(lambda url=url: WebLoader(url).load())
            messages.extend(loader_messages)
            new_units.extend(units)
            print(f"已載入：{url} -> {len(units)} 個 DocumentUnit")
        except Exception as exc:
            message = f"載入失敗：{url}：{type(exc).__name__}: {exc}"
            messages.append(message)
            print(f"警告：{message}", file=sys.stderr)

    all_units = _deduplicate_units(existing_units + new_units)
    chunks = chunk_document_units(
        all_units,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if append:
        existing_chunks = load_jsonl(chunks_path)
        by_id = {str(chunk.get("chunk_id")): chunk for chunk in existing_chunks}
        for chunk in chunks:
            by_id.setdefault(str(chunk["chunk_id"]), chunk)
        chunks = list(by_id.values())

    write_jsonl(units_path, [unit.to_dict() for unit in all_units])
    write_jsonl(chunks_path, chunks)
    report, text_report = create_reports(
        files=files,
        urls=urls,
        append=append,
        units=all_units,
        chunks=chunks,
        messages=messages,
        pdf_page_processing=pdf_page_processing,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    json_report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    text_report_path.write_text(text_report, encoding="utf-8", newline="\n")

    print("\n匯入輸出：")
    print(f"- DocumentUnit：{units_path.resolve()}")
    print(f"- Chunk：{chunks_path.resolve()}")
    print(f"- JSON 報告：{json_report_path.resolve()}")
    print(f"- 文字報告：{text_report_path.resolve()}")
    print(f"- DocumentUnit 數量：{len(all_units)}")
    print(f"- Chunk 數量：{len(chunks)}")
    if messages:
        print(f"- 警告數量：{len(messages)}")
    return report


def parse_ocr_pages(value: str) -> frozenset[int]:
    """Parse a one-based comma-separated PDF page list for argparse."""
    pages: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            raise argparse.ArgumentTypeError("--ocr-pages 不可包含空白頁碼。")
        try:
            page = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"--ocr-pages 含無效頁碼：{part}"
            ) from exc
        if page <= 0:
            raise argparse.ArgumentTypeError("--ocr-pages 頁碼必須大於 0。")
        pages.add(page)
    return frozenset(pages)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="統一匯入本機文件或明確指定的靜態網頁。")
    parser.add_argument("sources", nargs="*", type=Path, help="檔案或資料夾來源")
    parser.add_argument("--url", action="append", default=[], help="明確指定的單一網頁 URL，可重複使用")
    parser.add_argument("--recursive", action="store_true", help="遞迴掃描來源資料夾")
    parser.add_argument("--append", action="store_true", help="保留既有來源並加入不重複的新來源")
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="所有 PDF 頁面都強制使用 OCR；不影響其他格式",
    )
    parser.add_argument(
        "--ocr-pages",
        type=parse_ocr_pages,
        default=frozenset(),
        metavar="PAGES",
        help="指定 PDF 頁碼，例如：1,2,20,84",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    if not args.sources and not args.url:
        print("錯誤：請提供至少一個檔案、資料夾或 --url。", file=sys.stderr)
        return 1
    try:
        report = ingest_sources(
            args.sources,
            args.url,
            recursive=args.recursive,
            append=args.append,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            force_ocr=args.force_ocr,
            ocr_pages=args.ocr_pages,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"匯入失敗：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"匯入發生未預期錯誤：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if report["chunk_count"] == 0:
        print("錯誤：沒有產生可建立索引的 Chunk。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
