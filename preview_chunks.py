"""Preview complete chunk records from output/chunks.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from source_display import format_source_location


DEFAULT_INPUT = Path(__file__).resolve().parent / "output" / "chunks.jsonl"


def configure_utf8_console() -> None:
    """Keep Chinese chunk previews readable on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def load_chunks(path: Path, limit: int) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("--limit 不可小於 0。")
    if not path.exists():
        raise FileNotFoundError(f"找不到 Chunk 檔案：{path}")

    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if len(chunks) >= limit:
                break
            if not line.strip():
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"第 {line_number} 行不是有效 JSON：{exc.msg}"
                ) from exc
    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="預覽 output/chunks.jsonl。")
    parser.add_argument("--limit", type=int, default=10, help="顯示筆數（預設：10）")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Chunk JSONL 路徑",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    try:
        chunks = load_chunks(args.input, args.limit)
    except (FileNotFoundError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    if not chunks:
        print(f"沒有可顯示的 Chunk：{args.input.resolve()}")
        return 0

    print(f"來源：{args.input.resolve()}")
    print(f"顯示前 {len(chunks)} 個 Chunk\n")
    for chunk in chunks:
        print("=" * 72)
        print(f"chunk_id：{chunk.get('chunk_id', '')}")
        print(f"來源：{format_source_location(chunk)}")
        print(f"來源類型：{chunk.get('source_type', '')}")
        print(f"位置類型：{chunk.get('locator_type', '')}")
        print(f"位置：{chunk.get('locator', '')}")
        print(f"標題：{chunk.get('title', '')}")
        print(f"字元數：{chunk.get('char_count', '')}")
        print("文字：")
        print(chunk.get("text", ""))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
