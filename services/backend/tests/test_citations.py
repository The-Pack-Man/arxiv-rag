"""Regression test for citation labels using the actual RAG orchestration.

Stub heavyweight runtime dependencies so this test needs only Python.
"""
import asyncio
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


def load_rag():
    modules = {
        name: types.ModuleType(name)
        for name in ("httpx", "loguru", "qdrant_client", "sentence_transformers", "settings")
    }
    modules["loguru"].logger = None
    modules["qdrant_client"].QdrantClient = type("QdrantClient", (), {})
    modules["sentence_transformers"].SentenceTransformer = type("SentenceTransformer", (), {})
    modules["sentence_transformers"].CrossEncoder = type("CrossEncoder", (), {})
    modules["settings"].Settings = type("Settings", (), {})
    path = Path(__file__).resolve().parents[1] / "rag.py"
    namespace = {}
    with patch.dict(sys.modules, modules):
        exec(compile(path.read_text(), str(path), "exec"), namespace)
    return namespace


class CitationTest(unittest.TestCase):
    def test_repeated_paper_chunks_preserve_prompt_source_numbers(self):
        rag = load_rag()
        candidates = [
            {"score": 1.0, "payload": {
                "arxiv_id": "A", "title": "Paper A", "chunk_text": "First chunk"}},
            {"score": 0.9, "payload": {
                "arxiv_id": "A", "title": "Paper A", "chunk_text": "Second chunk"}},
            {"score": 0.8, "payload": {
                "arxiv_id": "B", "title": "Paper B", "chunk_text": "Third chunk"}},
        ]
        rag["retrieve"] = lambda *args, **kwargs: candidates

        async def fake_llm(prompt, settings):
            self.assertIn("[Source 1] Paper A", prompt)
            self.assertIn("[Source 2] Paper A", prompt)
            self.assertIn("[Source 3] Paper B", prompt)
            return "See [Source 3].", "test"

        rag["call_llm"] = fake_llm
        settings = types.SimpleNamespace(top_k_retrieve=20, top_k_rerank=5)
        result = asyncio.run(rag["run_rag_pipeline"](
            "Question", None, settings, use_reranker=False))
        self.assertEqual(result["answer"], "See [Source 3].")
        self.assertEqual([s["arxiv_id"] for s in result["sources"]], ["A", "A", "B"])
        self.assertEqual([s["excerpt"] for s in result["sources"]], result["contexts"])


if __name__ == "__main__":
    unittest.main()
