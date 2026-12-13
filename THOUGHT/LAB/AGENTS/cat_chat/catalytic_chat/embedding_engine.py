"""Cat Chat's public API for the shared, lazily loaded AGS vector engine."""

from pathlib import Path
import sys
from typing import Optional

# Direct scripts and legacy imports may have only catalytic_chat on sys.path.
_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_ROOT))
try:
    from NAVIGATION.CORTEX.semantic.embeddings import EmbeddingEngine
finally:
    sys.path.remove(str(_ROOT))


class ChatEmbeddingEngine(EmbeddingEngine):
    """Keep chat instance state and the public class name local to Cat Chat."""


def get_embedding_engine(model_id: Optional[str] = None) -> ChatEmbeddingEngine:
    """Factory function to get embedding engine instance.

    Args:
        model_id: Optional model override

    Returns:
        Configured ChatEmbeddingEngine instance
    """
    return ChatEmbeddingEngine(model_id=model_id)


if __name__ == "__main__":
    import numpy as np

    print("Testing ChatEmbeddingEngine...")

    engine = ChatEmbeddingEngine()

    text = "This is a test message for embedding."
    embedding = engine.embed(text)
    print(f"Single embedding shape: {embedding.shape}")
    print(f"Embedding dtype: {embedding.dtype}")
    assert embedding.shape == (384,)
    assert embedding.dtype == np.float32

    texts = [
        "First message",
        "Second message",
        "Third message with more content"
    ]
    embeddings = engine.embed_batch(texts)
    print(f"Batch embeddings shape: {embeddings.shape}")
    assert embeddings.shape == (3, 384)

    sim = engine.cosine_similarity(embeddings[0], embeddings[1])
    print(f"Similarity between first two: {sim:.4f}")
    assert 0 <= sim <= 1

    blob = engine.serialize(embedding)
    print(f"Serialized size: {len(blob)} bytes")
    assert len(blob) == 384 * 4

    restored = engine.deserialize(blob)
    print(f"Restored shape: {restored.shape}")
    assert np.allclose(embedding, restored)

    similarities = engine.batch_similarity(embeddings[0], embeddings)
    print(f"Batch similarities: {similarities}")
    assert len(similarities) == 3
    assert similarities[0] > 0.99

    print("\nAll tests passed!")
