"""Cross-check the CORTEX and Cat Chat APIs offline, with no persistent databases."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

LAB = Path(__file__).resolve().parents[1]
CHAT = LAB / "AGENTS/cat_chat/catalytic_chat"
SEMANTIC = LAB.parents[1] / "NAVIGATION/CORTEX/semantic"


def load(path):
    # Load leaf modules only. The application packages have unrelated setup.
    spec = spec_from_file_location("_audit_" + path.stem, path)
    mod = module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: mod}):
        spec.loader.exec_module(mod)
    return mod


class Encoder:
    """Deterministic stand-in for the optional model, including float64 output."""
    def __init__(self, name):
        self.name = name
        self.calls = []

    def encode(self, texts, **options):
        self.calls.append((texts, options))
        single = isinstance(texts, str)
        data = [texts] if single else texts
        out = np.zeros((len(data), 384))
        for i, text in enumerate(data):
            out[i, ord(text[0]) % 384] = len(text)
        return out[0] if single else out


class EmbeddingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(LAB.parents[1]))
        try:
            from NAVIGATION.CORTEX.semantic import embeddings
        finally:
            sys.path.remove(str(LAB.parents[1]))
        cls.sources = (embeddings, load(CHAT / "embedding_engine.py"))
        cls.store = load(CHAT / "vector_persistence.py")

    def setUp(self):
        model = patch.dict(sys.modules, {"sentence_transformers": type("Backend", (), {"SentenceTransformer": Encoder})})
        model.start()
        self.addCleanup(model.stop)
        self.engines = [mod.get_embedding_engine() for mod in self.sources]

    def test_factories_and_lazy_models(self):
        for mod, engine, cls in zip(self.sources, self.engines, ("EmbeddingEngine", "ChatEmbeddingEngine")):
            self.assertIsInstance(engine, getattr(mod, cls))
            self.assertEqual(engine.model_id, "all-MiniLM-L6-v2")
            self.assertEqual(engine.DIMENSIONS, 384)
            self.assertIsNone(engine._model)
            self.assertEqual(mod.get_embedding_engine("test").model.name, "test")
            self.assertIs(engine.model, engine.model)

    def test_single_implementation_independent_instances(self):
        cortex, chat = self.sources
        self.assertEqual(Path(cortex.__file__).resolve(), SEMANTIC / "embeddings.py")
        self.assertTrue(issubclass(chat.ChatEmbeddingEngine, cortex.EmbeddingEngine))
        for name in ("__init__", "model", "embed", "embed_batch", "cosine_similarity",
                     "batch_similarity", "serialize", "deserialize", "deserialize_batch"):
            self.assertIs(getattr(chat.ChatEmbeddingEngine, name), getattr(cortex.EmbeddingEngine, name))
        self.assertIsNot(self.engines[0].model, self.engines[1].model)

    def test_empty_inputs_do_not_load_model(self):
        for e in self.engines:
            np.testing.assert_array_equal(e.embed(" \t"), np.zeros(384, dtype=np.float32))
            for result in (e.embed_batch([]), e.deserialize_batch([])):
                self.assertEqual(result.shape, (0, 384))
                self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(e.embed_batch(["", " "]), np.zeros((2, 384)))
            self.assertIsNone(e._model)

    def test_mixed_batch_preserves_order_and_forwards_options(self):
        texts = ["alpha", "", "beta", " ", "alpha"]
        for e in self.engines:
            batch = e.embed_batch(texts, batch_size=2)
            self.assertEqual(e.model.calls, [(["alpha", "beta", "alpha"], dict(
                batch_size=2, convert_to_numpy=True, show_progress_bar=False))])
            self.assertEqual(batch.dtype, np.float32)
            np.testing.assert_array_equal(batch, np.array([e.embed(s) for s in texts]))
            self.assertEqual(batch[0, ord("a")], 5)
            self.assertEqual(batch[2, ord("b")], 4)

    def test_cosine_and_zero_vectors(self):
        unit = np.eye(2, 384, dtype=np.float32)
        a, b = unit
        rows = np.stack([a, b, -a, 0*a])
        for e in self.engines:
            np.testing.assert_allclose([e.cosine_similarity(a, v) for v in rows], [1, 0, -1, 0])
            np.testing.assert_allclose(e.batch_similarity(a, rows), [1, 0, -1, 0])
            np.testing.assert_array_equal(e.batch_similarity(0*a, rows), np.zeros(4))

    def test_cross_read_and_storage_boundary(self):
        data = np.linspace(-1, 1, 384)
        for writer, reader in (self.engines, self.engines[::-1]):
            blob = writer.serialize(data)
            self.assertEqual(len(blob), 1536)
            self.assertEqual(blob, data.astype(np.float32).tobytes())
            self.assertTrue(self.store.validate_embedding(blob))
            self.assertFalse(self.store.validate_embedding(writer.serialize(writer.embed(""))))
            np.testing.assert_array_equal(reader.deserialize(blob), data.astype(np.float32))
            np.testing.assert_array_equal(reader.deserialize_batch([blob, blob]),
                                          np.stack([data, data]).astype(np.float32))

    def test_malformed_payloads(self):
        for e in self.engines:
            for bad in (np.zeros(383), np.zeros((384, 1)), np.zeros(385)):
                with self.assertRaises(ValueError):
                    e.serialize(bad)
            for bad in (b"", bytes(1535), bytes(1537)):
                with self.assertRaises(ValueError):
                    e.deserialize(bad)
                with self.assertRaises(ValueError):
                    e.deserialize_batch([bytes(1536), bad])


if __name__ == "__main__":
    unittest.main()
