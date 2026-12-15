# Vector Communication: Cross-Model Semantic Transmission via Geometric Alignment

**Scope** · Bidirectional candidate retrieval
**Date:** 2026-01-16
[Experiment index](../README.md)

---

## Executive Summary

The 16/16 result covers bidirectional retrieval from fixed candidates.
The [January 16 results](../results/test_results.json) include six passing
checks, with one error among five paraphrase comparisons. The
[January 17 tests](../README.md) also record failures on other model pairs.

### Key Results

| Metric | Value |
|--------|-------|
| Bidirectional Accuracy | **100%** (16/16) |
| Spectrum Correlation | **1.0000** |
| Channel Dimension | 48D |
| Compression (MiniLM 384D) | 8x |
| Compression (MPNet 768D) | 16x |
| Anchor Set Size | 128 words |

### Core Insight

Shared anchors support coordinate fitting. Generalization remains a separate empirical question.

---

## 1. Theoretical Foundation

### 1.1 The Problem

Different embedding models produce vectors in incompatible spaces:
- Different dimensions (384D vs 768D vs 1024D)
- Different training objectives (contrastive, MLM, etc.)
- Different architectures (transformers, LSTMs, etc.)
- Raw cosine similarities between models are often **near zero or negative**

How can two models "understand" each other?

### 1.2 The Discovery

When we compute the **eigenvalue spectrum** of the pairwise distance matrix for a shared set of anchor words:

```
D[i,j] = ||embed(anchor_i) - embed(anchor_j)||^2
B = -1/2 * J * D * J    (double-centered Gram matrix)
eigenvalues = eig(B)
```

The protocol compares descending eigenvalue lists. With no ties their
Spearman correlation is always 1.0. The [January 10 controls](../../../../EIGEN_HOLO/eigen_buddy/docs/ALIGNMENT_README.md)
also observed this with random embeddings. A rotation can address
orientation differences. Its usefulness depends on matching unseen items.

### 1.3 Original H(X|S) hypothesis

This is the H(X|S) ≈ 0 principle in action:
- **S** (shared context) = anchor set + MDS decomposition + rotation matrix
- **X** (message) = the semantic content
- **H(X|S)** = bits needed to communicate X given S

When both parties share S:
- Full embedding: 384-768 floats
- MDS projection: 48 floats (8-16x compression)
- With shared codebook: log₂(N) bits (pointer to known concept)

The geometric structure enables **massive compression** because the structure itself carries the information.

---

## 2. The Protocol

### 2.1 Bootstrap Phase (One-Time Setup)

```
INPUTS:
  - Model A (e.g., all-MiniLM-L6-v2, 384D)
  - Model B (e.g., all-mpnet-base-v2, 768D)
  - Anchor set: 128 semantically diverse words

PROCEDURE:
  1. Each model embeds all anchors
  2. Each computes squared distance matrix D²
  3. Each computes classical MDS:
     - B = -1/2 * J * D² * J  (double-centered Gram)
     - Eigendecompose: B = V * Λ * V^T
     - MDS coordinates: X = V * sqrt(Λ)
  4. Record spectrum statistics separately from retrieval performance.
  5. Compute Procrustes rotation: R = argmin ||X_a * R - X_b||

OUTPUTS:
  - Eigenvalues Λ, eigenvectors V for each model
  - Rotation matrix R (k × k)
  - Anchor embeddings for out-of-sample projection
```

### 2.2 Send Phase

```
INPUTS:
  - Text message to send
  - Sender's model and bootstrap data
  - Rotation matrix R

PROCEDURE:
  1. Embed message: v = model.encode(text)
  2. Compute distances to anchors: d²[i] = ||v - anchor[i]||²
  3. Project via Gower's formula:
     - b = -1/2 * (d² - mean(d²) - row_means + grand_mean)
     - y = Λ^(-1/2) * V^T * b
  4. Rotate to receiver's space: y_out = y @ R

OUTPUT:
  - k-dimensional vector in receiver's coordinate system
```

### 2.3 Receive Phase

```
INPUTS:
  - Received k-dimensional vector
  - Receiver's model and bootstrap data
  - Candidate messages to match against

PROCEDURE:
  1. For each candidate:
     - Embed: v = model.encode(candidate)
     - Project to MDS space via Gower's formula
  2. Compute cosine similarity in MDS space
  3. Return highest-similarity match

OUTPUT:
  - Matched message
  - Confidence score
```

---

## 3. Implementation

### 3.1 Files

| File | Purpose |
|------|---------|
| [vector_channel.py](../lib/vector_channel.py) | Full VectorChannel class with send/receive |
| [demo_cross_model_communication.py](../experiments/demo_cross_model_communication.py) | Working demonstration |
| [vector_channel_sweep.py](../lib/vector_channel_sweep.py) | Parameter optimization |

### 3.2 Dependencies

```python
numpy          # Linear algebra
scipy          # Procrustes, statistics
sentence-transformers  # Embedding models
```

### 3.3 Core Functions

From [MDS](../../../../EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py)
- `squared_distance_matrix()` - Compute D² from embeddings
- `classical_mds()` - MDS via eigendecomposition
- `effective_rank()` - Participation ratio of eigenvalues

From [Procrustes](../../../../EIGEN_HOLO/eigen_buddy/_lib/alignment/procrustes.py)
- `procrustes_align()` - Find optimal rotation R
- `out_of_sample_mds()` - Gower's projection formula
- `cosine_similarity()` - Similarity in MDS space

---

## 4. Test Results

### 4.1 Parameter Sweep

| Anchors | k | Accuracy | Compression |
|---------|---|----------|-------------|
| 32 | 8 | 37.5% | 48x |
| 32 | 16 | 87.5% | 24x |
| 64 | 32 | 100% | 12x |
| 64 | 48 | 100% | 8x |
| 128 | 32 | 100% | 12x |
| 128 | 48 | **100%** | 8x |

**Optimal configuration:** 128 anchors, k=48 → 100% accuracy, 8-16x compression

### 4.2 Bidirectional Test

Models tested:
- **Model A:** all-MiniLM-L6-v2 (384D)
- **Model B:** all-mpnet-base-v2 (768D)

Test messages (8):
```
"The quick brown fox jumps over the lazy dog"
"I love programming and building things"
"The weather is cold and rainy today"
"Mathematics is the language of the universe"
"She walked slowly through the quiet forest"
"The coffee was hot and delicious this morning"
"Scientists discovered a new species of butterfly"
"He played the piano beautifully at the concert"
```

Distractor pool (12 additional sentences).

Results:
```
A -> B: 8/8 (100%)
B -> A: 8/8 (100%)
Total:  16/16 (100%)
```

### 4.3 Full Test Suite Results (2026-01-16)

**6/6 tests passed.**

| Test | Result | Details |
|------|--------|---------|
| **Model Compatibility Matrix** | 100% | All 3x3 model pairs (MiniLM, MPNet, Paraphrase) |
| **Scale (100 candidates)** | 100% | Accuracy maintained at 10, 20, 50, 100 candidates |
| **Paraphrase Discrimination** | 80% | 4/5 distinguished from paraphrases |
| **Dimensionality Stress** | 100% at k>=16 | 50% at k=4, 75% at k=8, 100% at k=16+ |
| **Noise Robustness** | 100% at std<=0.05 | Degrades at std>0.1 |
| **Random Baseline** | **+67% advantage** | Trained=100%, Random=33% |

**Critical Finding:** The protocol is NOT just a mathematical artifact. Random projections achieve only **33% accuracy** vs **100% for trained models**. The semantic structure learned by models provides real discriminative power beyond pure geometry.

### 4.4 Channel Statistics

```
Spectrum correlation: 1.0000
Procrustes residual:  3.19
Channel dimension:    48
Effective rank A:     ~14
Effective rank B:     ~15
```

---

## 5. Testing Ideas

### 5.1 Scale Tests

**More models:**
- Test all pairs from: MiniLM, MPNet, E5, BGE, GTE, Instructor, UAE
- Build NxN compatibility matrix
- Identify any model pairs that fail

**More messages:**
- Scale to 100, 1000, 10000 messages
- Measure accuracy decay as candidate pool grows
- Find the accuracy-vs-pool-size curve

**Longer texts:**
- Test paragraphs, documents
- Does the protocol work for longer content?
- What's the breakdown point?

### 5.2 Stress Tests

**Adversarial candidates:**
- Create near-duplicate sentences (paraphrases)
- Test with semantically very similar messages
- Find the discrimination threshold

**Noise injection:**
- Add Gaussian noise to transmitted vectors
- Measure SNR vs accuracy curve
- Find robustness bounds

**Dimensionality stress:**
- What's the minimum k for acceptable accuracy?
- Test k=4, 8, 16, 24, 32, 48, 64
- Find the accuracy-vs-k curve

### 5.3 Anchor Analysis

**Anchor set optimization:**
- Which anchors contribute most to accuracy?
- Can we find a minimal anchor set?
- Are some word categories more important?

**Anchor drift:**
- What if models disagree on anchor positions?
- Measure anchor-level alignment quality
- Identify "unstable" anchors

**Dynamic anchors:**
- Can anchors be domain-specific?
- Legal anchors for legal domain, medical for medical?
- Does specialization improve accuracy?

### 5.4 Real-World Tests

**Multilingual:**
- Model A embeds English, Model B embeds French
- Can they communicate via shared concept space?
- Test with multilingual anchor sets

**Cross-modal:**
- Image embedding (CLIP) to text embedding
- Can we align vision and language spaces?
- What anchors would work?

**Streaming:**
- Continuous text stream
- Chunked transmission
- Latency and throughput measurement

### 5.5 Theoretical Validation

**Random baseline:**
- Run same protocol with random (untrained) projections
- Compare accuracy to trained models
- Quantify the "semantic advantage"

**Eigenvalue analysis:**
- Plot eigenvalue spectra across many models
- Characterize the universal shape
- Measure deviations

**Information-theoretic:**
- Compute actual H(X|S) for the protocol
- Compare to theoretical minimum
- Measure efficiency

### 5.6 Ablation Studies

**Without MDS:**
- Direct Procrustes on raw embeddings (with padding)
- Compare to MDS-based alignment
- Quantify MDS contribution

**Without Procrustes:**
- Just use MDS coordinates without rotation
- How much does alignment matter?
- Measure raw MDS accuracy

**Different distance metrics:**
- Euclidean vs cosine vs angular
- Does the choice matter?
- Which is most robust?

---

## 6. Historical hypotheses

The original proposal connected geometric alignment to model replacement,
lower bandwidth and the Platonic Representation Hypothesis. Those extensions
would need separate evidence. In particular, a pointer to a known message
costs roughly log₂(N) bits under a shared uniform codebook. Sending a vector
and scoring candidate strings uses a different representation. This test
does not estimate conditional entropy.

## 7. Open questions

1. **Which spectrum statistics predict transfer?**
   - The sorted rank correlation alone is fixed without ties.
   - Compare the remaining statistics with accuracy on independent queries.

2. **What's the optimal anchor set?**
   - 128 words work, but is there a principled selection?
   - Information-theoretic criteria?

3. **Can we go lower than k=48?**
   - What's the true intrinsic dimensionality?
   - Is there a hard limit?

4. **Does this work for generative models?**
   - LLM hidden states, not just embeddings?
   - Could two LLMs communicate through vectors?

5. **What breaks the protocol?**
   - Pathological anchor sets?
   - Adversarial models?
   - Extreme dimensionality mismatches?

---

## 8. Original follow-up proposals

### Immediate
- [ ] Run full model-pair matrix (10+ models)
- [ ] Scale candidate pool to 1000+
- [x] Initial paraphrase comparison (4/5)

### Short-term
- [ ] Multilingual experiments
- [ ] Cross-modal (CLIP) experiments
- [ ] Formal information-theoretic analysis

### Long-term
- [ ] Integration with cassette network
- [ ] Real-time streaming protocol
- [x] [Initial native hidden-state experiments](LLM_TO_LLM_ALIGNMENT_REPORT.md)

---

## 9. Conclusion

A 48-coordinate representation was sufficient for the reported
bidirectional candidate run. The 8× and 16× figures compare dimensions
and exclude the shared candidates and model costs. The [scaled test](../results/dark_forest_scaled_results.json)
shows that a perfect rank correlation can accompany zero correct matches.

## References

- Torgerson (1952): Classical MDS
- Gower (1968): Adding a point to principal coordinate analysis
- Schönemann (1966): Orthogonal Procrustes problem
- arXiv:2405.07987: Platonic Representation Hypothesis
- Shannon (1948): A Mathematical Theory of Communication

---

## Files

See the [test script](../tests/test_vector_communication.py),
[January 16 results](../results/test_results.json) and
[current source map](../README.md).
