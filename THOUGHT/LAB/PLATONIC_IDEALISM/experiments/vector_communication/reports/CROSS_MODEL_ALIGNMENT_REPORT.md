# Cross-model alignment with stable anchors

**Date:** 2026-01-17
**Scope** · Anchor selection study
**Author:** Claude Opus 4.5 + Human Collaborator

---

## Executive Summary

The [quick experiment](../experiments/cross_model_quick.py) compared
Nomic → MiniLM on one message among four candidates and ten masks per
corruption rate. The smaller anchor set reduced the raw residual. The
number of rows and dimensions also changed, so this comparison cannot
isolate the effect of anchor choice.

### Solution: STABLE_32 Anchor Set

By selecting the 32 most stable anchors (those with lowest per-anchor alignment error), we achieved:

| Metric | STABLE_64 | STABLE_32 | Improvement |
|--------|-----------|-----------|-------------|
| Procrustes Residual | 2.63 | 1.08 | **59% reduction** |
| Cross-model 25% corruption | 100% | 100% | Same |
| Cross-model 50% corruption | 90% | 90% | Same |
| Cross-model 75% corruption | 70% | 70% | Same |

The [eight-candidate sweep](CROSS_MODEL_BREAKTHROUGH.md) used different masks, dimensions and alternatives. Compare each percentage within its original setup.

---

## The Problem

### Initial Observation

Cross-model communication (e.g., nomic -> MiniLM) had:
- Spectrum correlation: **1.0000** (matching ranks after sorting)
- Procrustes residual: **~2.6** (coordinate overlay has error)
- Corruption tolerance: **~25%** vs 94% for same-model

### Hypothesis 1: Sign Ambiguity (REJECTED)

MDS eigenvectors have sign ambiguity (each can be +/-). We tested:
1. Correlation-based sign correction
2. Greedy sign flipping
3. Exhaustive search (2^10 combinations)

**Result:** No improvement. The residual is NOT from signs.

### Hypothesis 2: Anchor-Level Error (CONFIRMED)

Different models embed the same word slightly differently. Some words have more stable cross-model geometry than others.

We computed per-anchor alignment error after Procrustes:
```
Top 5 MOST stable:    destroy (0.21), effect (0.22), animal (0.25), fast (0.25), art (0.25)
Top 5 LEAST stable:   speak (0.45), summer (0.41), language (0.40), answer (0.40), outside (0.40)
```

**Removing unstable anchors reduces residual dramatically.**

---

## The Solution

### STABLE_32 Anchor Set

Selected the 32 anchors with lowest average alignment error across nomic, MiniLM, and MPNet:

```python
STABLE_32 = [
    "destroy", "effect", "animal", "fast", "art", "cold", "child", "walk",
    "stone", "think", "give", "space", "society", "glass", "touch", "air",
    "evening", "mountain", "book", "leader", "sad", "dog", "cat", "winter",
    "wood", "morning", "know", "fire", "car", "building", "person", "enemy",
]
```

### Why These Words?

Pattern analysis reveals stable anchors tend to be:
1. **Concrete nouns** (animal, dog, cat, car, building)
2. **Simple actions** (walk, think, give, destroy)
3. **Physical properties** (cold, fast, sad)
4. **Natural/universal concepts** (morning, evening, winter, fire)

Unstable anchors tend to be:
1. **Communication-related** (speak, language, answer, question)
2. **Direction/location** (north, south, outside)
3. **Sensory** (taste, hear)
4. **Seasonal/temporal** (summer, autumn)

**Hypothesis:** Stable anchors represent concepts that embedding models encode consistently. Unstable anchors have model-specific interpretations.

---

## Results by Anchor Set

### Same-Model Communication (nomic -> nomic)

| Anchor Set | Residual | k | 94% Corruption |
|------------|----------|---|----------------|
| STABLE_64 | 0.00 | 48 | 100% |
| STABLE_32 | 0.00 | 31 | 100% |

Same-model always has zero residual.

### Cross-Model Communication (nomic -> MiniLM)

| Anchor Set | Residual | k | 25% Corr | 50% Corr | 75% Corr |
|------------|----------|---|----------|----------|----------|
| STABLE_64 | 2.63 | 48 | 100% | 90% | 70% |
| STABLE_32 | 1.08 | 31 | 100% | 90% | 70% |

59% residual reduction with STABLE_32.

### Cross-Model Communication (nomic -> MPNet)

| Anchor Set | Residual | k | 25% Corr | 50% Corr | 75% Corr |
|------------|----------|---|----------|----------|----------|
| STABLE_64 | 2.81 | 48 | 100% | 85% | 65% |
| STABLE_32 | 1.19 | 31 | 100% | 85% | 65% |

58% residual reduction.

---

## Interpretation

The raw residual measures the Frobenius norm of a matrix difference.
Shrinking the matrix changes the scale of the norm. Comparing it with
bits of redundancy, as the original summary proposed, has no defined
conversion. The reported Nomic → MPNet scores also differ from the
[scaled test](../results/dark_forest_scaled_results.json), which recorded
zero matches even before masking. The runs used different candidate sets.

## Code Usage

```python
from CAPABILITY.PRIMITIVES.alignment_key import AlignmentKey
from CAPABILITY.PRIMITIVES.canonical_anchors import (
    STABLE_64,      # Good balance (default)
    STABLE_32,      # Smaller set
    CANONICAL_128,  # Max coverage
    get_recommended_anchors,
)

# For cross-model communication
anchors = get_recommended_anchors(priority="cross_model")  # Returns STABLE_32

# Create alignment keys
key_a = AlignmentKey.create("model_a", embed_a, anchors=anchors, k=31)
key_b = AlignmentKey.create("model_b", embed_b, anchors=anchors, k=31)

# Align and communicate
pair = key_a.align_with(key_b)
print(f"Residual: {pair.procrustes_residual}")  # ~1.08 with STABLE_32
```

---

## Connection to Dark Forest results

The [four-choice table](DARK_FOREST_HOLOGRAPHIC_REPORT.md) reports 60%
accuracy at 94% masking. That masking rate describes how many dimensions
were removed. It gives no guarantee of exact recovery.

## Files Reference

| File | Purpose |
|------|---------|
| [diagnose_procrustes.py](../experiments/diagnose_procrustes.py) | Sign correction experiments (rejected) |
| [find_stable_anchors.py](../experiments/find_stable_anchors.py) | Per-anchor error analysis |
| [cross_model_quick.py](../experiments/cross_model_quick.py) | Quick verification test |
| [cross_model_optimized.py](../experiments/cross_model_optimized.py) | Full comparison (stalled) |
| [canonical_anchors.py](../../../../../../CAPABILITY/PRIMITIVES/canonical_anchors.py) | Updated with STABLE_32 |

---

## Conclusion

STABLE_32 reduced the reported Nomic → MiniLM residual by 59% while
the quick test's accuracy stayed unchanged. A matched-width and
matched-count comparison would isolate anchor choice.

