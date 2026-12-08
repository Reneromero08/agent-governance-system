"""
GeometricMemory tests: equal-weight superposition and the pure-NumPy fallback.

Covers:
- blend_memories() gives EVERY selected state the same amplitude (regression
  test for the unequal-superposition bug documented in QUANTUM_AUDIT.md).
- GeometricMemory accepts an injected reasoner, so tests do not need
  sentence-transformers.
- DeterministicTextEncoder / DeterministicFallbackReasoner: deterministic,
  semantic, unit-norm geometry in pure NumPy.

Run with: python -m pytest tests/test_geometric_memory.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# tests/ -> feral_resident/ -> AGENTS/ -> LAB/ -> THOUGHT/ -> repo root
FERAL_PATH = Path(__file__).resolve().parent.parent
REPO_ROOT = FERAL_PATH.parents[3]
CAPABILITY_PATH = REPO_ROOT / "CAPABILITY" / "PRIMITIVES"

sys.path.insert(0, str(CAPABILITY_PATH))
sys.path.insert(0, str(FERAL_PATH))

from geometric_reasoner import GeometricState  # noqa: E402
from memory.geometric_memory import (  # noqa: E402
    DeterministicFallbackReasoner,
    DeterministicTextEncoder,
    GeometricMemory,
)


# =============================================================================
# HELPERS
# =============================================================================

class BasisReasoner:
    """Minimal reasoner: maps "e0"/"e1"/... to orthonormal basis vectors."""

    is_fallback = False

    def __init__(self, dim: int = 3):
        from geometric_reasoner import GeometricOperations
        self.dim = dim
        self.ops = GeometricOperations()
        self.stats = {'initializations': 0, 'readouts': 0, 'geometric_operations': 0}

    def initialize(self, text: str) -> GeometricState:
        idx = int(str(text).lstrip("e"))
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[idx] = 1.0
        self.stats['initializations'] += 1
        return GeometricState(vector=vector, operation_history=[])

    def interpolate(self, state1, state2, t):
        self.stats['geometric_operations'] += 1
        return self.ops.interpolate(state1, state2, t)

    def project(self, state, context):
        self.stats['geometric_operations'] += 1
        return self.ops.project(state, context)

    def readout(self, state, corpus, k: int = 5):
        self.stats['readouts'] += 1
        scored = [(text, state.E_with(self.initialize(text))) for text in corpus]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def get_stats(self):
        total_boundary = self.stats['initializations'] + self.stats['readouts']
        total_geometric = self.stats['geometric_operations']
        return {
            **self.stats,
            'total_boundary_ops': total_boundary,
            'total_geometric_ops': total_geometric,
            'geometric_ratio': total_geometric / max(1, total_boundary + total_geometric),
        }


def make_memory(indices):
    """Build a memory over orthogonal basis states e0..eN via injection."""
    memory = GeometricMemory(reasoner=BasisReasoner(dim=max(indices) + 1))
    for idx in range(max(indices) + 1):
        memory.remember(f"e{idx}")
    return memory


# =============================================================================
# blend_memories: EQUAL-WEIGHT SUPERPOSITION
# =============================================================================

def test_blend_memories_equal_weight_superposition():
    """
    blend_memories([0, 1, 2]) must be an equal superposition.

    For orthonormal inputs: (e0 + e1 + e2)/sqrt(3), so every inner product is
    1/sqrt(3) and the norm is 1.0 on the unit sphere. Chained pairwise
    superpose() would instead give (1/2)^(n-1) decay weights.
    """
    memory = make_memory([0, 1, 2])
    blended = memory.blend_memories([0, 1, 2])

    assert blended is not None
    assert blended.vector.shape == (3,)

    # Unit sphere constraint
    assert np.linalg.norm(blended.vector) == pytest.approx(1.0, abs=1e-6)

    # Symmetric: equal inner product with all three basis vectors
    basis = np.eye(3, dtype=np.float32)
    overlaps = np.array([
        float(np.dot(blended.vector, basis[i])) for i in range(3)
    ])
    assert overlaps == pytest.approx(
        np.full(3, 1.0 / np.sqrt(3)), abs=1e-6
    )


def test_blend_memories_beats_chained_pairwise_superposition():
    """
    Regression guard: chained superpose() produces unequal weights, the
    equal-weight blend must not.
    """
    from geometric_reasoner import GeometricOperations

    memory = make_memory([0, 1, 2])
    states = [memory.reasoner.initialize(f"e{i}") for i in range(3)]

    # The buggy historical form: superpose(superpose(e0, e1), e2)
    ops = GeometricOperations()
    chained_result = ops.superpose(ops.superpose(states[0], states[1]), states[2])
    chained_overlaps = np.abs(chained_result.vector)

    blend = memory.blend_memories([0, 1, 2])
    blend_overlaps = np.abs(blend.vector)

    # Chained superposition is NOT symmetric ...
    assert not np.allclose(chained_overlaps, chained_overlaps[0], atol=1e-3)
    # ... while the equal-weight blend is.
    assert np.allclose(blend_overlaps, np.full(3, 1.0 / np.sqrt(3)), atol=1e-6)


def test_blend_memories_order_independent():
    """Blend is a symmetric sum: selection order cannot change the direction."""
    memory = make_memory([0, 1, 2])

    forward = memory.blend_memories([0, 1, 2])
    shuffled = memory.blend_memories([2, 0, 1])

    assert forward is not None and shuffled is not None
    assert np.allclose(forward.vector, shuffled.vector, atol=1e-6)


def test_blend_memories_edge_cases():
    """Empty selection, out-of-range indices, and empty memory return None."""
    memory = GeometricMemory(reasoner=BasisReasoner(dim=3))
    assert memory.blend_memories([0, 1, 2]) is None  # no history yet
    assert memory.blend_memories([]) is None

    memory.remember("e0")
    assert memory.blend_memories([99]) is None

    single = memory.blend_memories([0])
    assert single is not None
    assert np.linalg.norm(single.vector) == pytest.approx(1.0, abs=1e-6)


# =============================================================================
# DeterministicTextEncoder: PURE NUMPY GEOMETRY
# =============================================================================

def test_encoder_is_deterministic_and_unit_norm():
    """Same text -> same unit direction, across instances and calls."""
    a = DeterministicTextEncoder()
    b = DeterministicTextEncoder()

    va = a.encode("quantum computing research")
    vb = b.encode("quantum computing research")

    assert va.shape == (384,)
    assert np.linalg.norm(va) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(va, vb, atol=0.0)
    assert np.allclose(va, a.encode("quantum computing research"), atol=0.0)


def test_encoder_semantic_clustering():
    """Similar text shares direction; unrelated text does not."""
    enc = DeterministicTextEncoder()

    base = enc.encode("quantum computing research")
    near = enc.encode("quantum computing research results")
    related = enc.encode("quantum algorithm research")
    far = enc.encode("medieval cooking recipes and methods")

    sim_near = float(np.dot(base, near))
    sim_related = float(np.dot(base, related))
    sim_far = float(np.dot(base, far))

    assert sim_near > sim_related > sim_far
    assert sim_far < 0.5


def test_encoder_handles_empty_and_punctuation():
    """Whitespace and punctuation-only input still yields a unit vector."""
    enc = DeterministicTextEncoder()
    for text in ("", "   ", "!!! ??? ..."):
        vector = enc.encode(text)
        assert vector.shape == (384,)
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-6)


# =============================================================================
# Fallback reasoner: GeometricMemory WITHOUT sentence-transformers
# =============================================================================

def test_memory_works_with_embeddings_unavailable():
    """
    GeometricMemory() must be constructible and usable in a CPU-only
    environment: either a real model loads, or the deterministic fallback runs.
    """
    memory = GeometricMemory()

    receipt = memory.remember("Quantum computing research advances")
    assert receipt['Df'] > 0
    assert memory.mind_state is not None

    if memory.used_fallback_reasoner:
        assert isinstance(memory.reasoner, DeterministicFallbackReasoner)
        assert memory.reasoner.dim == 384

    # Recall path must run end-to-end
    results = memory.recall("quantum algorithms", ["quantum algorithms", "cooking"])
    assert len(results) == 2

    # Evolution metrics need get_stats() on the reasoner
    metrics = memory.get_evolution_metrics()
    assert 'reasoner_stats' in metrics
    assert metrics['interaction_count'] == 1


def test_injected_reasoner_bypasses_model_loading():
    """An injected reasoner is used verbatim (no model import attempted)."""
    stub = BasisReasoner(dim=3)
    memory = GeometricMemory(reasoner=stub)

    assert memory.reasoner is stub
    assert memory.used_fallback_reasoner is False

    memory.remember("e0")
    query = memory.reasoner.initialize("e0")
    assert query.E_with(memory.mind_state) == pytest.approx(1.0, abs=1e-6)


def test_fallback_reasoner_surface_matches_memory_usage():
    """Fallback exposes every reasoner method GeometricMemory calls."""
    fallback = DeterministicFallbackReasoner()
    required = [
        'initialize', 'readout', 'interpolate', 'project',
        'superpose', 'entangle', 'add', 'subtract', 'get_stats',
    ]
    for name in required:
        assert callable(getattr(fallback, name)), name

    state = fallback.initialize("quantum computing")
    other = fallback.initialize("medieval cooking")
    assert state.E_with(fallback.interpolate(state, other, 0.5)) > 0.0
    assert fallback.get_stats()['initializations'] == 2
