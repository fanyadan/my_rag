import json
from types import SimpleNamespace
import unittest

import rag_mcp_server


LONG_TEXT = "This is a news article about a repeated event. " * 5


class FakeEmbeddingModel:
    def embed(self, texts):
        for _ in texts:
            yield [1.0, 0.0, 0.0]


class FakeQdrant:
    def __init__(self, points):
        self.points = points
        self.calls = []

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(points=self.points)


class DedupHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.original_get_embedding_model = rag_mcp_server.get_embedding_model
        self.original_handle_ingest = rag_mcp_server._handle_ingest
        self.original_qdrant = rag_mcp_server.qdrant
        self.ingest_arguments = None

        async def fake_get_embedding_model():
            return FakeEmbeddingModel()

        async def fake_handle_ingest(arguments):
            self.ingest_arguments = arguments
            return rag_mcp_server._json_text(
                {
                    "status": "ok",
                    "document_count": len(arguments["documents"]),
                    "chunk_count": len(arguments["documents"]),
                    "documents": arguments["documents"],
                }
            )

        rag_mcp_server.get_embedding_model = fake_get_embedding_model
        rag_mcp_server._handle_ingest = fake_handle_ingest

    async def asyncTearDown(self) -> None:
        rag_mcp_server.get_embedding_model = self.original_get_embedding_model
        rag_mcp_server._handle_ingest = self.original_handle_ingest
        rag_mcp_server.qdrant = self.original_qdrant

    async def test_skips_existing_vector_duplicate_with_different_path(self) -> None:
        rag_mcp_server.qdrant = FakeQdrant(
            [
                SimpleNamespace(
                    id="matched-chunk",
                    score=0.91,
                    payload={"metadata": {"document_path": "old-url", "domain": "news"}},
                )
            ]
        )

        result = await rag_mcp_server._handle_ingest_with_dedup(
            {
                "domain": "news",
                "documents": [
                    {"document_path": "new-url", "text": LONG_TEXT},
                    {"document_path": "tiny-url", "text": "short but valid"},
                ],
            }
        )
        payload = json.loads(result[0].text)

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["dedup_skipped"], 1)
        self.assertEqual(payload["skipped_details"][0]["reason"], "vector_similarity")
        self.assertEqual(len(self.ingest_arguments["documents"]), 1)
        self.assertEqual(self.ingest_arguments["documents"][0]["document_path"], "tiny-url")

        query_filter = rag_mcp_server.qdrant.calls[0]["query_filter"]
        self.assertEqual(
            {condition.key for condition in query_filter.should},
            {"metadata.domain", "domain"},
        )

    async def test_allows_same_path_when_replace_existing_is_true(self) -> None:
        rag_mcp_server.qdrant = FakeQdrant(
            [
                SimpleNamespace(
                    id="same-path-chunk",
                    score=0.95,
                    payload={"metadata": {"document_path": "same-url", "domain": "news"}},
                )
            ]
        )

        result = await rag_mcp_server._handle_ingest_with_dedup(
            {
                "domain": "news",
                "replace_existing": True,
                "documents": [{"document_path": "same-url", "text": LONG_TEXT}],
            }
        )
        payload = json.loads(result[0].text)

        self.assertEqual(payload["dedup_skipped"], 0)
        self.assertEqual(len(self.ingest_arguments["documents"]), 1)
        self.assertEqual(self.ingest_arguments["documents"][0]["document_path"], "same-url")

    async def test_skips_duplicate_inside_same_request(self) -> None:
        rag_mcp_server.qdrant = FakeQdrant([])

        result = await rag_mcp_server._handle_ingest_with_dedup(
            {
                "domain": "news",
                "documents": [
                    {"document_path": "url-1", "text": LONG_TEXT},
                    {"document_path": "url-2", "text": LONG_TEXT},
                ],
            }
        )
        payload = json.loads(result[0].text)

        self.assertEqual(payload["dedup_skipped"], 1)
        self.assertEqual(payload["skipped_details"][0]["reason"], "batch_vector_similarity")
        self.assertEqual(len(self.ingest_arguments["documents"]), 1)
        self.assertEqual(self.ingest_arguments["documents"][0]["document_path"], "url-1")
        self.assertEqual(len(rag_mcp_server.qdrant.calls), 1)

    async def test_dedup_tool_is_advertised(self) -> None:
        tools = await rag_mcp_server.list_tools()

        self.assertIn(
            "ingest_knowledge_base_with_dedup",
            {tool.name for tool in tools},
        )


if __name__ == "__main__":
    unittest.main()
