"""Display local runtime, model, OCR, Chroma, and format readiness."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import chromadb
import requests
from chromadb.errors import NotFoundError

from config import (
    CHAT_MODEL,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_CONNECT_TIMEOUT_SECONDS,
    PROJECT_ROOT,
)
from extract_and_chunk import configure_utf8_console
from loaders import SUPPORTED_EXTENSIONS
from loaders.ocr import check_ocr_environment


def check_ollama() -> tuple[bool, set[str], str]:
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags",
            timeout=(OLLAMA_CONNECT_TIMEOUT_SECONDS, 15),
        )
        response.raise_for_status()
        payload = response.json()
        names = {
            str(model.get("name"))
            for model in payload.get("models", [])
            if isinstance(model, dict) and model.get("name")
        }
        return True, names, ""
    except Exception as exc:
        return False, set(), f"{type(exc).__name__}: {exc}"


def check_chroma() -> dict[str, Any]:
    path = Path(CHROMA_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return {"available": False, "count": 0, "message": "Chroma 路徑不存在。"}
    try:
        client = chromadb.PersistentClient(path=str(path))
        collection = client.get_collection(COLLECTION_NAME)
        return {"available": True, "count": collection.count(), "message": ""}
    except NotFoundError:
        return {
            "available": False,
            "count": 0,
            "message": f"找不到 collection：{COLLECTION_NAME}",
        }
    except Exception as exc:
        return {
            "available": False,
            "count": 0,
            "message": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    configure_utf8_console()
    ollama_ok, model_names, ollama_error = check_ollama()
    ocr = check_ocr_environment()
    chroma = check_chroma()

    print("本機產品知識 RAG 環境檢查")
    print("=" * 60)
    print(f"Python 版本：{platform.python_version()}")
    print(f"Ollama：{'可用' if ollama_ok else '不可用'}")
    if ollama_error:
        print(f"Ollama 錯誤：{ollama_error}")
    print(
        f"Embedding 模型 {EMBEDDING_MODEL}："
        f"{'存在' if EMBEDDING_MODEL in model_names else '不存在'}"
    )
    print(
        f"Chat 模型 {CHAT_MODEL}："
        f"{'存在' if CHAT_MODEL in model_names else '不存在'}"
    )
    print(f"Tesseract：{'可用' if ocr.available else '不可用'}")
    print(f"Tesseract 版本：{ocr.version or '未取得'}")
    print(f"Tesseract 命令：{ocr.command or '未找到'}")
    print(f"tessdata：{ocr.tessdata_path or '未找到'}")
    for language in ("chi_tra", "eng"):
        print(f"OCR 語言 {language}：{'存在' if language in ocr.languages else '不存在'}")
    if ocr.error:
        print(f"OCR 提示：{ocr.error}")
    print(
        f"Chroma collection {COLLECTION_NAME}："
        f"{'可用' if chroma['available'] else '不可用'}"
    )
    print(f"Chroma Chunk 數量：{chroma['count']}")
    if chroma["message"]:
        print(f"Chroma 提示：{chroma['message']}")
    print("支援格式：")
    print("- 本機檔案：" + "、".join(sorted(SUPPORTED_EXTENSIONS)))
    print("- 網頁：http://、https:// 靜態 HTML（僅限 ingest.py --url）")
    print("=" * 60)
    print("注意：缺少 Tesseract 或 chi_tra 不影響一般文字 PDF、TXT、Markdown、DOCX、CSV、JSON 與靜態 HTML。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
