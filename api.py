"""FastAPI entrypoint for the local product-knowledge RAG service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Literal

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator

from config import (
    API_DEFAULT_TOP_K,
    API_MAX_TOP_K,
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)
from embedding_client import EmbeddingClientError
from ollama_chat_client import OllamaChatClientError
from rag_service import RAGService
from retriever import IndexNotReadyError


logger = logging.getLogger("product_rag_api")


class RAGRequest(BaseModel):
    question: str
    top_k: int = Field(default=API_DEFAULT_TOP_K, ge=1, le=API_MAX_TOP_K)

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("問題不可為空白。")
            return stripped
        return value


class ChatRequest(RAGRequest):
    include_context: bool = False


class SourceResponse(BaseModel):
    rank: int
    source: str
    source_type: str
    locator_type: str
    locator: str
    title: str
    chunk_id: str
    distance: float
    preview: str
    page: int | None = None
    row: int | None = None
    item_index: int | None = None
    url: str | None = None
    json_path: str | None = None
    image_index: int | None = None
    ocr_used: bool | None = None
    ocr_language: str | None = None


class TimingsResponse(BaseModel):
    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    status: Literal["answered", "insufficient_context"]
    sources: list[SourceResponse]
    timings: TimingsResponse
    context: str | None


class RetrieveResultResponse(BaseModel):
    rank: int
    source: str
    source_type: str
    locator_type: str
    locator: str
    title: str
    chunk_id: str
    char_count: int
    distance: float
    text: str
    page: int | None = None
    row: int | None = None
    item_index: int | None = None
    url: str | None = None
    json_path: str | None = None
    image_index: int | None = None
    ocr_used: bool | None = None
    ocr_language: str | None = None


class RetrieveResponse(BaseModel):
    question: str
    results: list[RetrieveResultResponse]
    retrieval_seconds: float


class HealthResponse(BaseModel):
    ok: bool
    ollama: bool
    collection: str
    indexed_chunks: int
    embedding_model: str
    chat_model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_service = None
    app.state.startup_error = None
    try:
        app.state.rag_service = RAGService()
        logger.info("RAGService 初始化完成。")
    except Exception as exc:
        app.state.startup_error = str(exc)
        logger.exception("RAGService 初始化失敗；API 將維持啟動以提供健康檢查。")
    yield
    app.state.rag_service = None


app = FastAPI(
    title="Local Product RAG API",
    description="本機產品知識庫的純召回與有來源問答 API。",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_utf8_charset(request: Request, call_next):
    """Help Windows PowerShell 5 decode JSON responses as UTF-8."""
    response = await call_next(request)
    content_type = response.headers.get("content-type", "")
    if content_type.lower().startswith("application/json") and "charset=" not in content_type:
        response.headers["content-type"] = f"{content_type}; charset=utf-8"
    return response


def get_service(request: Request) -> RAGService:
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        detail = "RAG 服務尚未就緒，請確認 Chroma 索引存在後再試。"
        raise HTTPException(status_code=503, detail=detail)
    return service


def _contains_timeout(exc: BaseException) -> bool:
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, requests.Timeout) or "逾時" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def _raise_api_error(exc: Exception, action: str) -> None:
    logger.exception("%s失敗：%s", action, exc)
    if _contains_timeout(exc):
        raise HTTPException(status_code=504, detail="Ollama 請求逾時，請稍後再試。") from exc
    if isinstance(exc, (EmbeddingClientError, OllamaChatClientError, IndexNotReadyError)):
        raise HTTPException(
            status_code=503,
            detail="本機 RAG 依賴服務目前無法使用，請確認 Ollama 與 Chroma 索引。",
        ) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail="伺服器發生未預期錯誤。") from exc


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    blank_question = any(
        error.get("loc", ())[-1:] == ("question",)
        and "問題不可為空白" in str(error.get("ctx", {}).get("error", ""))
        for error in exc.errors()
    )
    if blank_question:
        return await _blank_question_response()
    return await request_validation_exception_handler(request, exc)


async def _blank_question_response():
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=400, content={"detail": "問題不可為空白。"})


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "Local Product RAG API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> dict[str, Any]:
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        return {
            "ok": False,
            "ollama": False,
            "collection": COLLECTION_NAME,
            "indexed_chunks": 0,
            "embedding_model": EMBEDDING_MODEL,
            "chat_model": CHAT_MODEL,
        }
    try:
        return service.health()
    except Exception as exc:
        logger.exception("健康檢查失敗：%s", exc)
        return {
            "ok": False,
            "ollama": False,
            "collection": COLLECTION_NAME,
            "indexed_chunks": 0,
            "embedding_model": EMBEDDING_MODEL,
            "chat_model": CHAT_MODEL,
        }


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
    service = get_service(request)
    try:
        return service.ask(
            payload.question,
            top_k=payload.top_k,
            include_context=payload.include_context,
        )
    except Exception as exc:
        _raise_api_error(exc, "RAG 問答")


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RAGRequest, request: Request) -> dict[str, Any]:
    service = get_service(request)
    try:
        return service.retrieve(payload.question, top_k=payload.top_k)
    except Exception as exc:
        _raise_api_error(exc, "純召回")
