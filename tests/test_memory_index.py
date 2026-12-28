import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from app.core.config import Settings
from app.services.memory_index import MemoryIndex


def index(provider="onnx", **overrides):
    values = dict(
        knowledge_vector_enabled=True, memory_embedding_provider=provider,
        memory_embedding_model="", openai_api_key="",
    )
    return MemoryIndex(Settings(_env_file=None, **{**values, **overrides}))


class MemoryIndexTests(unittest.TestCase):
    @patch("app.services.local_memory_embeddings.embed_texts")
    def test_chroma_ranks_only_current_session_candidates_and_refreshes_changed_summaries(self, encode):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
        collection = client.create_collection(
            name=f"memory_test_{uuid4().hex}", embedding_function=None, metadata={"hnsw:space": "cosine"},
        )
        self.addCleanup(client.delete_collection, collection.name)
        store = index()
        store._collection = Mock(return_value=collection)

        def vectors(settings, texts):
            axes = {"家庭": [1.0, 0.0], "睡眠": [0.0, 1.0], "学业": [0.6, 0.8]}
            return [next(v for tag, v in axes.items() if tag in text) for text in texts]

        encode.side_effect = vectors
        args = dict(user_id=1, session_id=1, query="家庭 13800138000", k=2)
        # Same segment ID in different scopes must not compete for a slot.
        for user, session in [(2, 1), (1, 2)]:
            result = store.search(user_id=user, session_id=session, candidates={10: "家庭"}, query="家庭", k=1)
            self.assertEqual(result, [10])
        texts = {10: "睡眠", 11: "学业", 12: "家庭 user@example.com"}
        self.assertEqual(store.search(**args, candidates=texts), [12, 11])
        encoded = encode.call_args.args[1]
        self.assertTrue(encoded[0].startswith("为这个句子生成表示"))
        self.assertNotIn("13800138000", encoded[0])
        self.assertEqual(encoded[1:], ["睡眠", "学业", "家庭 [已脱敏]"])
        self.assertEqual(collection.count(), 5)
        self.assertFalse(any(collection.get(include=["documents"])["documents"]))
        self.assertNotIn("家庭", str(collection.get(include=["metadatas"])))

        # Row 12 is still indexed but no longer authorized by the DB selection.
        self.assertEqual(store.search(**args, candidates={10: "睡眠", 11: "学业"}), [11, 10])
        self.assertEqual(len(encode.call_args.args[1]), 1)
        self.assertEqual(store.search(**args, candidates={10: "家庭", 11: "学业"}), [10, 11])
        self.assertEqual(encode.call_args.args[1][1:], ["家庭"])
        self.assertEqual(collection.count(), 5)

    def test_disabled_invalid_or_empty_requests_never_open_an_index(self):
        with patch.object(MemoryIndex, "_collection") as opened:
            args = dict(user_id=1, session_id=1, candidates={7: "旧段"}, query="本轮", k=1)
            for store in (index(knowledge_vector_enabled=False), index("unknown"), index("openai")):
                self.assertEqual(store.search(**args), [])
            for changes in [{"candidates": {}}, {"candidates": {7: " "}}, {"query": " "}, {"k": 0}]:
                self.assertEqual(index().search(**{**args, **changes}), [])
            opened.assert_not_called()

    def test_embedding_failures_leave_no_partial_writes_or_sensitive_logs(self):
        store = index("ollama")
        collection = Mock()
        collection.get.return_value = {"ids": [], "metadatas": []}
        store._collection = Mock(return_value=collection)
        with patch("app.services.memory_index.get_sync_http_client") as http:
            post = http.return_value.post
            bad_results = [TimeoutError("private")]
            for vectors in ([[1.0]], [[1.0], [0.0]], [[1.0], [float("nan")]], [[1.0], [1.0, 2.0]]):
                response = Mock()
                response.json.return_value = {"embeddings": vectors}
                bad_results.append(response)
            post.side_effect = bad_results
            with self.assertLogs("app.services.memory_index", level="WARNING") as logs:
                for _ in bad_results:
                    self.assertEqual(store.search(user_id=1, session_id=1, candidates={1: "旧段"}, query="本轮", k=5), [])
            self.assertNotIn("private", str(logs.output))
            collection.upsert.assert_not_called()
            collection.query.assert_not_called()

    def test_embedding_providers_use_their_own_model_and_preserve_order(self):
        with patch("app.services.memory_index.get_sync_http_client") as http:
            post = http.return_value.post
            vectors = [[1.0, 0.0], [0.0, 1.0]]
            post.return_value.json.return_value = {"embeddings": vectors}
            self.assertEqual(index("ollama")._embed(["查询", "摘要"]), vectors)
            self.assertTrue(post.call_args.args[0].endswith("/api/embed"))
            self.assertEqual(post.call_args.kwargs["json"]["model"], "bge-m3")
            post.return_value.json.return_value = {
                "data": [{"index": 1, "embedding": vectors[1]}, {"index": 0, "embedding": vectors[0]}]
            }
            store = index("openai", openai_api_key="test", memory_embedding_model="custom-embedding")
            self.assertEqual(store._embed(["查询", "摘要"]), vectors)
            self.assertTrue(post.call_args.args[0].endswith("/embeddings"))
            self.assertEqual(post.call_args.kwargs["json"]["model"], "custom-embedding")
