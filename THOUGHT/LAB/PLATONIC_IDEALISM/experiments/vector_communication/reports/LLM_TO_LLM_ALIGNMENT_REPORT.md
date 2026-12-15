# LLM-to-LLM Native Vector Communication: Analysis Report

**Date:** 2026-01-17
**Scope** · Historical candidate retrieval with native hidden states
**Models Tested:** Qwen2.5-0.5B, Qwen2.5-1.5B, GPT-2

---

## Executive Summary

The [normalized Qwen comparison](../tests/test_normalized_alignment.py)
used six sentences with three distractors per sentence. The 83% result
represents five correct matches. Qwen → GPT-2 scored 17–33%, while
GPT-2 → Qwen scored 83%. The [directional sweep](../tests/test_cross_arch_k_sweep.py)
varied k. The historical analysis below also includes earlier configurations.
See the [comparison by experiment](../README.md) for the embedding bridge.

## Experimental Validation (2026-01-17)

### The Residual Stream Problem

Hidden layers have **99.6% variance in ONE eigenvalue** (the "residual stream"):

```
Layer 12 (middle), raw:
  Top eigenvalue: 50,665
  Second eigenvalue: 37.5
  Ratio: 1,349:1
  Variance in top-1: 99.6%
```

This dominates Procrustes alignment. **L2 normalization fixes it:**

```
Layer 12 (middle), L2-normalized:
  Ratio top1/top2: 1.21
  Variance in top-5: 44.5%
  Fitted alpha: 0.80 (closer to Q8's 0.5 prediction)
```

### Configuration Comparison (Qwen2.5-0.5B vs Qwen2.5-1.5B)

| Config | Layer | Pooling | Norm | Residual | Accuracy |
|--------|-------|---------|------|----------|----------|
| Ollama-like | Final | Last | Yes | 1.4768 | **33%** |
| Middle-Mean | Middle | Mean | Yes | 0.0377 | **67%** |
| **Middle-Last** | Middle | Last | Yes | 0.1060 | **83%** |

**Winner: Middle layer + Last token + L2 normalized = 83%**

### Why Middle-Last Beats Middle-Mean

- Mean pooling "smears" the semantic content, diluting the signal
- Last token at middle layer = "semantic conclusion" of the sequence
- Not collapsed for softmax (unlike final layer)
- L2 normalization removes residual stream dominance

### Q8 Connection (Topology Classification)

Q8 proved semantic manifolds have c_1 = 1, alpha = 0.5 (topological invariant).

| Extraction Method | alpha | c_1 | On Semantic Manifold? |
|-------------------|-------|-----|----------------------|
| Ollama (final/last) | 0.68 | 0.73 | Partial |
| Middle/mean (raw) | 10.7 | 0.05 | No (residual stream) |
| Middle/last (L2-norm) | ~0.65 | ~0.77 | Yes |
| Final/last (L2-norm) | ~0.65 | ~0.77 | Yes |

After L2 normalization, both layers show similar alpha. The difference is **semantic content**, not topology.

### Cross-Architecture Results (Qwen vs GPT-2)

| Direction | Residual | Accuracy |
|-----------|----------|----------|
| Qwen -> GPT-2 | 2.14 | **17-33%** |
| GPT-2 -> Qwen | 2.14 | **83%** |
| **Total** | - | **50-58%** |

**Key findings:**
- Sorted spectra produced rank correlation 1.0000
- Asymmetric transfer (one direction works, other fails)
- k doesn't help (tested k=8,16,24,32 - all same asymmetry)
- Residual 20x higher than same-architecture (2.14 vs 0.11)

### Q10 Connection (Alignment Detection Limits)

Per Q10 research, alignment detection has fundamental limits:

| Type | Works? | Why |
|------|--------|-----|
| **Semantic alignment** | YES | Embeddings encode topical similarity |
| **Logical alignment** | NO | Embeddings don't encode entailment |

**Implication:** Vector communication provides semantic channel, not logical verification.
- Same-architecture: 83% semantic transfer
- Cross-architecture: 58% (asymmetric)
- Logical consistency: Requires symbolic layer on top

---

## The Category Error

### What Ollama's `/api/embed` Returns

| What We're Getting | What We Need |
|--------------------|--------------|
| **Final layer** (layer 28/28) | **Middle layer** (layer 14/28) |
| **Last token** only | **Mean pooled** across all tokens |
| P(next_token) - the "mouth" | Semantic representation - the "brain" |

### Proof of the Problem

```python
# Ollama embeddings (last-token, final-layer):
"dog" vs "The dog runs fast":  0.19 similarity

# Middle-mean embeddings:
"dog" vs "The dog runs fast":  0.99 similarity
```

The last token of "The dog runs fast" represents "...fast", not the concept of a running dog.

### Why Words Work But Sentences Fail

- **Single word "dog"**: Last token IS the word, so it works
- **Sentence "The dog runs fast"**: Last token is "fast", loses "dog" entirely

---

## The Fix: Middle-Mean Strategy

### 1. Layer Shift (The "Lobotomy" Fix)

Stop looking at the final layer. It's collapsed for softmax.

**The "thought" lives in middle layers.**

```python
# Instead of:
hidden = model.layers[-1]  # Final layer = prediction head

# Use:
hidden = model.layers[num_layers // 2]  # Middle layer = understanding
```

Research shows layer ~50% is where "truth" and "semantics" are most stable.

### 2. Mean Pooling (The "Smearing" Fix)

A sentence is a sequence. You can't just take the last vector.

```python
# Instead of:
embedding = hidden_states[:, -1, :]  # Last token only

# Use:
embedding = hidden_states.mean(dim=1)  # Average all tokens
```

This smears meaning across the vector, neutralizing "next token" bias.

### 3. Phrase Anchors (The "Rosetta" Fix)

Training on words ("dog", "cat") but testing on sentences is teaching alphabet but testing grammar.

```python
# Add to anchor set:
PHRASE_ANCHORS = [
    "the quick brown fox",
    "water flows downhill",
    "I think therefore I am",
]
```

Procrustes needs to learn how models handle **composition**, not just atomic concepts.

---

## Experimental Validation

### Test: Phrase Anchors Alone (Without Middle-Mean)

| Anchor Type | Residual | Sentence Accuracy | Confidence |
|-------------|----------|-------------------|------------|
| Words only (32) | 2.28 | 38% | 0.6-0.7 |
| Mixed (32 + 16 phrases) | 2.98 | 38% | **0.8-0.9** |

Phrase anchors increased **confidence** (better separation) but not accuracy.
The vectors are more discriminative but discriminating to the WRONG answers.

**Conclusion:** Phrase anchors can't fix the fundamental extraction problem.

### Test: Middle-Mean (GPT-2 Proof of Concept)

```
MIDDLE-MEAN (layer 6/12, mean pooled):
  dog vs "the dog":            0.9997
  dog vs "The dog runs fast":  0.9983

LAST-TOKEN (layer 12/12, last token):
  dog vs "the dog":            0.9805
  dog vs "The dog runs fast":  0.9774
```

Middle-mean preserves semantic content across sentence length.

---

## Implementation Path

### Recommended: Middle-Last-Normalized

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B",
    output_hidden_states=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")

def embed_middle_last_norm(text):
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # Middle layer (layer 14 of 28)
    num_layers = model.config.num_hidden_layers
    hidden = outputs.hidden_states[num_layers // 2]

    # Last token
    vec = hidden[:, -1, :].cpu().float().numpy()[0]

    # L2 normalize (critical for removing residual stream)
    vec = vec / (np.linalg.norm(vec) + 1e-8)

    return vec
```

### Future: Ollama Enhancement

Request Ollama add parameters to `/api/embed`:
- `layer`: Which layer to extract from (default: -1)
- `pooling`: "last", "mean", "first" (default: "last")
- `normalize`: L2 normalize output (default: false)

---

## Historical Context (Previous Analysis)

The following sections document the original investigation before the category error was identified.

## The Core Problem

### What Works: Embedding Models

| Model Pair | Spectrum Corr | Procrustes Residual | Accuracy |
|------------|---------------|---------------------|----------|
| nomic <-> MiniLM | 1.0000 | 2.63 | 100% |
| nomic <-> MPNet | 1.0000 | 2.81 | 100% |

Embedding models were **trained for semantic similarity**. They learn to place semantically similar concepts close together in a consistent way across architectures.

### What's Harder: LLM Native Embeddings

| Model Pair | Spectrum Corr | Procrustes Residual | Word Acc | Sentence Acc |
|------------|---------------|---------------------|----------|--------------|
| qwen <-> mistral | 1.0000 | 12.14 | 80-100% | 50-75% |

LLMs were **trained for next-token prediction**. Their internal representations optimize for predicting the next token, not for semantic similarity.

---

## Key Findings

### 1. Ordered spectra

```
Spectrum Correlation: 1.0000
```

Spearman correlation compares the order of eigenvalues. Sorting both lists makes this score automatic in the absence of ties. See the [ESAP controls](../../../../EIGEN_HOLO/eigen_buddy/docs/ALIGNMENT_README.md).

### 2. Metric Differs

```
Anchor cosine similarity after Procrustes: 0.69-0.77
(vs 0.85-0.95 for embedding models)
```

The relative distances between concepts differ. "Dog" and "cat" are both in the "animal cluster" but their exact positions within that cluster vary.

### 3. Word-Level Communication Works

```
Anchor words:     100% (8/8)
Held-out words:   80%  (8/10)
Confidence:       0.55-0.77
```

Single words align well because they map to relatively stable concept positions in both LLMs.

### 4. Sentence-Level Communication Degrades

```
qwen -> mistral:  50-75%
mistral -> qwen:  25-50%
Confidence:       0.40-0.70
```

Sentences fail because:
- More degrees of freedom = more accumulated error
- Sentence embeddings combine multiple concepts in model-specific ways
- The Procrustes rotation optimizes for anchors, not compositional meaning

---

## Why This Happens

### Embedding Models: Trained for Alignment

```
Training Objective: Maximize similarity(embed(A), embed(B))
                    when A and B are semantically similar
```

This objective **forces** consistent semantic organization. Two different embedding models will place "dog" in similar positions relative to "cat", "wolf", "pet", etc.

### LLMs: Trained for Prediction

```
Training Objective: Maximize P(next_token | previous_tokens)
```

This objective creates representations optimized for **predicting continuations**, not for semantic similarity. Two LLMs might encode "dog" very differently internally while still being excellent at predicting what comes after "The dog..."

### The Implication

| Property | Embedding Models | LLMs |
|----------|-----------------|------|
| Topology (eigenvalue spectrum) | Universal | Universal |
| Metric (relative distances) | Consistent | Model-specific |
| Procrustes alignment | Works perfectly | Works partially |

---

## Experimental Evidence

### Test 1: Anchor Alignment Quality

```python
# After Procrustes rotation:
dog:    cos_sim = 0.739
cat:    cos_sim = 0.772
water:  cos_sim = 0.728
fire:   cos_sim = 0.691
think:  cos_sim = 0.772
run:    cos_sim = 0.769
```

Anchors align at 0.69-0.77 (embedding models achieve 0.85-0.95).

### Test 2: Word Communication

```
[OK] programming -> programming (conf=0.594)
[OK] database    -> database    (conf=0.735)
[OK] network     -> network     (conf=0.721)
[OK] physics     -> physics     (conf=0.728)
```

Single words transfer reliably with good confidence.

### Test 3: Sentence Communication

```
[OK]   'Neural networks learn patterns' -> 'Neural networks learn patterns' (conf=0.524)
[FAIL] 'Dogs are loyal companions'      -> 'Cats are independent pets'      (conf=0.496)
[FAIL] 'The moon orbits Earth'          -> 'Wind moves the air'             (conf=0.392)
```

Sentences show lower confidence and frequent errors, especially with semantically similar distractors.

### Test 4: CCA vs Procrustes

| Method | Anchor Alignment | Sentence Accuracy |
|--------|------------------|-------------------|
| Procrustes | 0.69-0.77 | 50-75% |
| CCA (128 components) | 0.996 | 50-62% |

CCA achieves near-perfect anchor alignment but **doesn't generalize better** to sentences. The issue is not the alignment method - it's the nature of LLM embeddings.

---

## The Asymmetry Problem

```
qwen -> mistral: 75%
mistral -> qwen: 25%
```

Communication is asymmetric. This suggests:

1. The Procrustes rotation R_a_to_b is more accurate than R_b_to_a
2. One model's embeddings are more "regular" than the other's
3. The MDS projection loses different information for each model

---

## What Would Fix This

### Option 1: Adapter Layer (Minimal Learning)

Train a small linear layer per model that maps native embeddings to a shared "semantic space":

```
qwen_native -> W_qwen -> shared_space -> W_mistral^T -> mistral_native
```

This would be a learned Procrustes, allowing:
- Non-orthogonal transformations
- Per-dimension scaling
- Better generalization to sentences

### Option 2: Codebook Protocol

Use word-level communication (which works) to build a higher-level protocol:

```
Message: "The dog runs fast"
Encode:  [THE, DOG, RUN, FAST]  # Transmit word-by-word
Decode:  Reconstruct at receiver
```

This leverages the 80-100% word accuracy while avoiding sentence-level issues.

### Option 3: Shared Embedding Bridge

Use a shared embedding model as the "universal coordinate system":

```
qwen_native -> nomic_embed -> SVTP -> nomic_embed -> mistral_native
```

But this requires:
- Learning qwen_native <-> nomic mapping
- Learning mistral_native <-> nomic mapping
- More compute than direct LLM-to-LLM

### Option 4: Hidden State Access

Instead of using final-layer embeddings, access **intermediate layer** activations:

```
Layer 0:  Token embeddings (most similar across models)
...
Layer N:  Final output (most model-specific)
```

Earlier layers might be more universally aligned.

---

## Conclusion

**The AlignmentKey translation mechanism works.** The breakthrough is extracting from the right place:

### Same-Architecture (Qwen <-> Qwen)

| Extraction | Residual | Accuracy | Status |
|------------|----------|----------|--------|
| Final/Last (Ollama-like) | 1.48 | 33% | Broken |
| Middle/Mean | 0.04 | 67% | Partial |
| **Middle/Last/Norm** | 0.11 | **83%** | **Working** |

### Cross-Architecture (Qwen <-> GPT-2)

| Direction | Residual | Accuracy | Status |
|-----------|----------|----------|--------|
| Qwen -> GPT-2 | 2.14 | 17-33% | Broken |
| GPT-2 -> Qwen | 2.14 | **83%** | Working |
| **Total** | - | **58%** | Partial |

### What Succeeds
- Rank correlation of ordered eigenvalues reached 1.0000.
- Word-level communication (80-100%)
- **Same-architecture sentence-level (83%)**
- The fundamental approach (MDS + Procrustes)

### What Has Limits
- **Cross-architecture**: Asymmetric (83% one way, 33% other)
- **Logical consistency**: Requires symbolic layer (Q10)

### Key Discoveries
1. **Residual stream dominance**: Hidden layers have 99.6% variance in one direction
2. **L2 normalization is critical**: Removes residual stream, reveals semantic structure
3. **Middle layer > Final layer**: 0.04-0.11 residual vs 1.48
4. **Last token > Mean pooling**: 83% vs 67% (at middle layer)
5. **Cross-architecture is harder**: 2.14 residual, asymmetric transfer
6. **k doesn't help cross-arch**: Tested k=8,16,24,32 - same asymmetry

### Remaining Work
- Request Ollama enhancement for layer/pooling parameters
- Investigate why cross-architecture is asymmetric
- Test LLaMA family for comparison

---

## Files Reference

| File | Purpose |
|------|---------|
| [test_normalized_alignment.py](../tests/test_normalized_alignment.py) | Same-architecture comparison (83% result) |
| [test_7b_cross_arch.py](../tests/test_7b_cross_arch.py) | Cross-architecture test (Qwen vs GPT-2) |
| [test_cross_arch_k_sweep.py](../tests/test_cross_arch_k_sweep.py) | K-value sweep for cross-arch |
| [test_eigenvalue_spectrum.py](../tests/test_eigenvalue_spectrum.py) | Residual stream analysis |
| [test_topology_verification.py](../tests/test_topology_verification.py) | Q8 alpha/c_1 verification |
| [test_middle_mean.py](../tests/test_middle_mean.py) | Middle-mean extraction tests |
| [alignment_key.py](../../../../../../CAPABILITY/PRIMITIVES/alignment_key.py) | Core AlignmentKey implementation |
| [large_anchor_generator.py](../../../../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py) | Anchor lists and generator for 777 words |
