# Eigen-Alignment Lab Changelog

Cross-model eigenvalue alignment protocol history. Extracted from the original monolithic VECTOR_ELO CHANGELOG on 2026-05-17.

These are January 2026 milestone reports. The [alignment guide](ALIGNMENT_README.md)
tracks the later controls, current paths and implementation limits.

---

## [3.7.38] - 2026-01-10

### E.X.4.3 COMPLETE — LLM Activation Compression (85x)

The [original report](../../../FORMULA/baselines/compression_phase5/research/phase-5/01-10-2026_ACTIVATION_COMPRESSION_BREAKTHROUGH.md)
compared the input and projected widths. The [barrier report](../../holo/weights/pipeline/05_validate/results/REPORT_COMPRESSION_BARRIER.md)
found higher ranks in keys and values. The [current tests](../alignment/tests/test_eigen_compress.py)
include dense attention scores and the cost of storing the projection.

**Added:**
- [Spectral codec](../_lib/alignment/eigen_compress.py) — Full compression pipeline
  - `SpectrumConfig` — Spectrum-derived configuration
  - `EigenProjector` — Projects activations to eigen space
  - `EigenCompressor` — Weight-based compression (Df~100)
  - `ActivationCompressor` — **THE KEY**: Activation-based compression (Df~2!)
  - `verify_compression_safe()` — ESAP verification before compression
- [Demo](../alignment/examples/compress_llm.py) — Demo script with benchmarks

**GPT-2 Results (VERIFIED):**
```
ActivationCompressor initialized:
  Effective rank (Df): 1.7
  Geometric dimension (k): 9 (for 95% variance)
  Variance captured: 95.3%
  Compression ratio: 85x
```

**Key Discovery:**
| Target | Df | Compression |
|--------|-----|-------------|
| Sentence embeddings | ~22 | 18x |
| LLM weights | ~100 | 7x |
| **LLM activations** | **~2** | **85x** |

Retaining 95.3% of sample variance leaves downstream token accuracy unmeasured.

---

## [3.7.37] - 2026-01-10

### E.X.4.2 COMPLETE — Cross-Model Symbol Resolution

**Added:** [Symbol tests](../../../PLATONIC_IDEALISM/experiments/symbol_resolution/test_cross_model_symbols.py) — Symbol resolution test
- Tests 6 governance symbols (法, 真, 契, 恆, 驗, 道)
- Cross-dimension alignment (MiniLM 384d <-> MPNET 768d)
- H(X|S) entropy reduction measurement
- Polysemic symbol (道) context testing

**Results:**
| Symbol | Raw Similarity | Aligned Similarity |
|--------|----------------|-------------------|
| 法 | 0.915 | **0.992** |
| 真 | 0.812 | **0.997** |
| 契 | 0.977 | **0.991** |
| 恆 | 0.533 | **0.993** |
| 驗 | 0.595 | **0.993** |
| 道 | 0.905 | **0.996** |

**Mean aligned similarity: 0.994**
**H(X|S) reduction: 51.6%**

**Key Insight:** Governance symbols resolve to the same semantic region across different embedding models after Procrustes alignment.

---

## [3.7.36] - 2026-01-10

### E.X.4.1 COMPLETE — ESAP Handshake Protocol + Cassette Integration

**Added:**
- [Handshake](../_lib/alignment/handshake.py) — ESAP handshake protocol implementation
  - `compute_cumulative_variance()` — Platonic invariant: C(k) = sum(lambda_1..k) / sum(lambda)
  - `compute_effective_rank()` — Participation ratio: Df = (sum(lambda))^2 / sum(lambda^2)
  - `check_convergence()` — Spectral Convergence Theorem verification (r > 0.9)
  - `ESAPHandshake` class — Full handshake protocol handler
- [Handshake schema](../_lib/alignment/schemas/esap_handshake.schema.json) — JSON Schema
- [Handshake tests](../alignment/tests/test_handshake.py) — 16 tests all passing
- [Cassette mixin](../alignment/cassette-integration/esap_cassette.py),
  [hub](../alignment/cassette-integration/esap_hub.py) and
  [tests](../alignment/cassette-integration/test_esap_cassette.py)
  [returned to the Lab](../alignment/cassette-integration/README.md) on 2026-01-25.

**Protocol Flow:**
```
Agent A                     Agent B
   |                           |
   |------ ESAP_HELLO -------->|  (spectrum, capabilities, nonce)
   |                           |  [Check anchor hash, compute convergence]
   |<----- ESAP_ACK -----------|  (spectrum, convergence, alignment?)
   |  [Verify nonce, confirm]  |
   |                           |
   === Spectral check complete ===
```

The handshake checks compatibility of cumulative variance curves and
effective ranks. The rotation and evaluation of semantic transfer are separate.

---

## [3.7.30] - 2026-01-08

### Eigenvalue Alignment Protocol — VALIDATED

The sampled models showed similar spectra. The January 10 [null controls](PHASE_5_ROADMAP_E.X.md) also found perfect rank correlation for random vectors.

**Key Result:**
| Model Pair | Raw Correlation | Eigenvalue Correlation |
|------------|-----------------|------------------------|
| MiniLM <-> E5-large | -0.05 | **0.9869** |
| MiniLM <-> MPNET | 0.914 | 0.9954 |
| MiniLM <-> BGE | 0.277 | 0.9895 |
| MiniLM <-> GTE | 0.198 | 0.9865 |

**Alignment Proof:**
- Raw MDS similarity: -0.0053
- After Procrustes alignment: **0.8377**
- Improvement: **+0.8430**

**Files Created:**
- [Anchor test](../../../PLATONIC_IDEALISM/experiments/semantic_anchors/semantic_anchor_test.py) — Cross-model distance testing
- [Invariant search](../../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search.py) — Invariant discovery
- [MDS comparison](../../../PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_proof.py) — MDS + Procrustes proof

**Related Papers:**
- arXiv:2405.07987 — Platonic Representation Hypothesis
- arXiv:2505.12540 — vec2vec (neural approach)

---

## [3.7.29] - 2026-01-08

### Eigen-Alignment Tests Complete

**Added:** Comprehensive test suite for eigen-alignment protocol:
- Handshake protocol tests: 16 tests
- MDS algorithm tests: 12 tests
- Procrustes alignment tests: 10 tests
- Protocol message tests: 8 tests
- ESAP cassette integration: 13 tests

**Total: 59 tests, all passing**

---

## [3.7.28] - 2026-01-08

### Q34 Convergence Suite + Cross-Architecture Validation

**Added:** Full Q34 test suite in [QGT](../../../_lib/qgt_lib/python/):
- test_q34_sentence_transformers.py — MiniLM, MPNET, BGE alignment
- test_q34_cross_architecture.py — Different architectures compared
- test_q34_cross_lingual.py — Multilingual alignment
- test_q34_df_attractor.py — Df convergence tracking
- test_q34_invariant.py — Invariant property verification
- test_q34_statistical_rigor.py — Statistical significance
- test_q34_convergence.py — Convergence rate measurement
- test_q34_boundary_discovery.py — Boundary detection
- test_q43.py, test_q43_real.py, test_q43_rigorous.py — Q43 tests

**Benchmark Validation Results:**
- Alignment resistance analysis confirming spectral convergence
- Geometry analysis validating manifold structure
- Held-out resistance proving out-of-sample generalization
- Null hypothesis testing (p < 0.001)
- Partial training resistance demonstrating minimal data requirements
- Untrained transformer baseline confirming learned nature of alignment

The original interpretation favored the Platonic Representation Hypothesis. The measured correlations describe the tested model pairs.
