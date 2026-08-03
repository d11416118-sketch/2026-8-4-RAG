"""Offline API contract tests using a mocked RAGService."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import api
from prompts import INSUFFICIENT_INFORMATION_RESPONSE


class FakeRAGService:
    def health(self):
        return {
            "ok": True,
            "ollama": True,
            "collection": "product_knowledge",
            "indexed_chunks": 9,
            "embedding_model": "batiai/qwen3-embedding:4b",
            "chat_model": "qwen3:4b",
        }

    def ask(self, question, top_k=3, include_context=False):
        insufficient = "售價" in question
        return {
            "question": question,
            "answer": (
                INSUFFICIENT_INFORMATION_RESPONSE
                if insufficient
                else "肉餅含有雲朵原料。[來源1]"
            ),
            "status": "insufficient_context" if insufficient else "answered",
            "sources": [
                {
                    "rank": 1,
                    "source": "product_manual.pdf",
                    "source_type": "pdf",
                    "locator_type": "page",
                    "locator": "2",
                    "title": "",
                    "page": 2,
                    "chunk_id": "chunk-000003",
                    "distance": 0.4,
                    "preview": "測試來源文字",
                }
            ],
            "timings": {
                "retrieval_seconds": 0.01,
                "generation_seconds": 0.02,
                "total_seconds": 0.03,
            },
            "context": "[來源1]\n測試來源文字" if include_context else None,
        }

    def retrieve(self, question, top_k=3):
        return {
            "question": question,
            "results": [
                {
                    "rank": 1,
                    "source": "product_manual.pdf",
                    "source_type": "pdf",
                    "locator_type": "page",
                    "locator": "2",
                    "title": "",
                    "page": 2,
                    "chunk_id": "chunk-000003",
                    "char_count": 120,
                    "distance": 0.4,
                    "text": "測試來源文字",
                }
            ],
            "retrieval_seconds": 0.01,
        }


class APITestCase(unittest.TestCase):
    def setUp(self):
        self.service = FakeRAGService()
        self.service_factory = patch("api.RAGService", return_value=self.service)
        self.service_factory.start()
        self.client_context = TestClient(api.app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.service_factory.stop()

    def test_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["docs"], "/docs")
        self.assertIn("charset=utf-8", response.headers["content-type"])

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(response.json()["indexed_chunks"], 9)

    def test_health_keeps_api_available_when_ollama_is_down(self):
        self.service.health = lambda: {
            "ok": False,
            "ollama": False,
            "collection": "product_knowledge",
            "indexed_chunks": 9,
            "embedding_model": "batiai/qwen3-embedding:4b",
            "chat_model": "qwen3:4b",
        }
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ok"])
        self.assertFalse(response.json()["ollama"])
        self.assertEqual(response.json()["indexed_chunks"], 9)

    def test_chat(self):
        response = self.client.post("/chat", json={"question": " 肉餅是什麼？ "})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["question"], "肉餅是什麼？")
        self.assertEqual(payload["status"], "answered")

    def test_blank_question_returns_400(self):
        response = self.client.post("/chat", json={"question": "   "})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "問題不可為空白。"})

    def test_top_k_below_one_returns_422(self):
        response = self.client.post("/chat", json={"question": "問題", "top_k": 0})
        self.assertEqual(response.status_code, 422)

    def test_top_k_above_eight_returns_422(self):
        response = self.client.post("/chat", json={"question": "問題", "top_k": 9})
        self.assertEqual(response.status_code, 422)

    def test_retrieve(self):
        response = self.client.post(
            "/retrieve", json={"question": "肉餅", "top_k": 1}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["results"][0]["chunk_id"], "chunk-000003")
        self.assertIn("text", payload["results"][0])
        self.assertEqual(payload["results"][0]["locator_type"], "page")

    def test_chat_returns_generic_source_locator(self):
        response = self.client.post("/chat", json={"question": "肉餅是什麼？"})
        source = response.json()["sources"][0]
        self.assertEqual(source["source_type"], "pdf")
        self.assertEqual(source["locator_type"], "page")
        self.assertEqual(source["locator"], "2")

    def test_insufficient_context_status(self):
        response = self.client.post("/chat", json={"question": "產品售價是多少？"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "insufficient_context")

    def test_context_is_null_by_default(self):
        response = self.client.post("/chat", json={"question": "肉餅是什麼？"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["context"])

    def test_context_can_be_included(self):
        response = self.client.post(
            "/chat",
            json={"question": "肉餅是什麼？", "include_context": True},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("[來源1]", response.json()["context"])


if __name__ == "__main__":
    unittest.main()
