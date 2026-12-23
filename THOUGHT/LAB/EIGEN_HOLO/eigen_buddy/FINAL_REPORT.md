# Eigen Buddy · Native Eigen Architecture

**Active research.** Start with the [CPU checks](HANDOFF.md#7-quick-verification).
The [evidence timeline](KNOWN_LIMITATIONS.md#evidence-timeline) places reported
scores alongside later checks. The [roadmap](ROADMAP.md#5-open-targets-each-with-a-falsifier)
defines the open tests.

| Task | Start here |
| --- | --- |
| Process complex vectors | [NativeEigenCore](core/engine.py) returns complex vectors and batch coherence. [Attention](core/attention.py) exposes the imaginary scores `si`. |
| Predict tokens | Import `NativeEigen` from [`_lib.native_eigen`](../../_lib/native_eigen.py) at the Lab root. [The local script](native_eigen.py) re-exports it and trains on WikiText when run. |
| Follow Feral integration | [NativeEigenReasoner](feral/reasoner.py) implements the adapter. [Vector Brain](../../AGENTS/feral_resident/cognition/vector_brain.py) selects it with `FERAL_EIGEN=1`. |
| Align embeddings | See the [Eigen-Spectrum Alignment Protocol](docs/ALIGNMENT_README.md), [implementation](_lib/alignment/) and [tests](alignment/tests/). |
| Test a spectral projection | Run the [offline demo](alignment/examples/compress_llm.py) with `--demo`. The [shared codec](_lib/alignment/eigen_compress.py) also powers [HOLO's model adapter](../holo/weights/pipeline/03_adapter/README.md). |
| Distill weights | [HOLO weights](../holo/weights/README.md) owns the [Qwen distiller](../holo/weights/pipeline/01_distill/distill_qwen.py). See the [input and output requirements](HANDOFF.md#3-distillation). |

The [v1 attention implementation](core/attention.py) uses a signed phase rotation, and the historical [calculator](models/holographic_calc.py) reads products from a table. For the opt-in v2 reversible architecture (`CatalyticCoreV2`, `NativeEigenCoreV2`), `R1–R6` December 2026 benchmarks, and live `S_clean=0` catalytic dirty-tape restoration tests, see [ARCHITECTURE.md](ARCHITECTURE.md) and [benchmarks/frontier_r1_r2_r5/README.md](benchmarks/frontier_r1_r2_r5/README.md).

---

## Historical Phase 1 report · 2026-05-19

The original status line claimed completion of 15/15 sections and a proof of
catalytic behavior. The summary below says 14/15. Cite the individual results
in sections 3 and 4. Section 7 records the original interpretation of phase
reuse. Check the [current limitations](KNOWN_LIMITATIONS.md) before treating
signal transport as restoration.

## 1. Executive Summary

The May summary reported that a complex-plane transformer with Hermitian
attention, phase accumulation and geometric initialization passed 14 of 15
sections at ≥90% accuracy. A unified model reached 100% on 6 of 7 domains.
The team attributed multi-step computation to reuse of the phase channel.

## 2. Original Roadmap Completion

| Phase | Status | Key Metric |
|-------|--------|-----------|
| 0 — Mathematical Proofs | ✅ | C^1 phase rotation cos=0.999, C^d Hermitian +17.1%, curvature 100% |
| 1 — Cybernetic Loop | ✅ | Cassette self-correction 87.5→96.0%, phase coherence gate 83.0% |
| 2 — Infrastructure | ✅ | Facts cassette, Cassette network, TruthfulQA, LFM 2.5 |
| 3 — Multi-Head Scaling | ✅ | C^8 multiplication 93.3% (was 0.4%) |
| 4 — Language | ✅ | WikiText-2 +25.6% phase delta with geometric init |
| 5 — Cybernetic Loop | ✅ | Cassette batching, phase gate fix, Q21 dR/dt detector, head management |
| 6 — Scale | ✅ | Sweep d=8→32, sweet spot d=16 L=6 +66.3%, GPU overhead analysis |
| 7 — Integration | ✅ | NativeEigenReasoner drop-in for Feral Resident, FERAL_EIGEN=1 flag |

## 3. Math Curriculum (15 Sections)

| # | Section | Result | Key Architecture |
|---|---------|--------|-----------------|
| 1 | +, -, *, // | 100/100/100/98% | Separate operand embeddings for * |
| 2 | Modular + | 100% all mod | Per-modulus training |
| 3 | ax+b=c | 98% | BidiAttn |
| 4 | Polynomials | 99.2% | Iterative spiral (4 cycles) |
| 5 | f(g(x)) | 99.9% | BidiAttn |
| 6 | Sequences | 93% | BidiAttn |
| 7 | 2x2 Systems | **98.5%** | Cramer structural bias + classification |
| 8 | Derivatives | 100% | BidiAttn |
| 9 | Trig | 99.8% | BidiAttn |
| 10 | Complex | 100% | Separate operand embeddings |
| 11 | Linear Algebra | 99.6% | BidiAttn |
| 12 | Logic | 100% | BidiAttn |
| 13 | Sets | 55→**100%** | Catalytic rounds (+45pp) |
| 14 | GCD | 32→**100%** | Classification + catalytic |
| 15 | Graph | 33→**93.7%** | Catalytic rounds (+61pp) |

## 4. Unified Math Model

One architecture, 7 domains, 492K params. Domain-tag routing with per-section A/B embeddings.

| Domain | Result |
|--------|--------|
| add | 100% |
| mult | 100% |
| linear | 100% |
| seq | 100% |
| deriv | 100% |
| sin | MAE 9.5 |
| bool | 100% |

## 5. Key Architectural Unlocks

1. **Separate operand embeddings** — bilinear operations (a*b) require distinct embedding pathways for the two operands. Shared embeddings give linear operations 100% but bilinear 78% → 100%.

2. **Classification over discrete tokens** — regression on continuous output fails for tasks with discrete answer spaces (systems at 85.4%, GCD at 32%). Switching to classification (cross-entropy) pushed GCD to 100% and systems to 98.5%.

3. **Cramer structural bias** — for 2x2 systems, biasing attention heads toward specific token pairs (a1↔b2, a2↔b1, etc.) relieves Q/K routing burden. Without bias: 51%. With bias: 98.5%.

4. **Catalytic rounds** — the curriculum reported gains of 45 percentage points on sets and 61 on graphs with repeated attention passes.

5. **Position encoding** — fixed sinusoidal complex phase rotation before attention. Without it, subtraction is 2% (model can't distinguish a-b from b-a). With it, 100%.

## 6. Architecture Ceilings

| Section | Ceiling | Root Cause |
|---------|---------|-----------|
| S7 Systems | 98.5% | Boundary smearing on large determinants |
| S15 Graph | 93.7% | Adjacency row ambiguity |
| S1 // | 98.0% | Long-tail quotient starvation |
| S9 Sin | MAE 9.5 | Continuous regression limit |

## 7. Catalytic Phase Theory

The original argument treated reuse of `si` as catalytic and repeated Feistel
rounds as extra depth. A [phase rotation](core/phase.py) has an inverse, but
that alone leaves restoration of the whole state unverified. Check the
state before and after each round in [CatalyticCore](core/catalytic_core.py).

## 8. Feral Resident Integration

[NativeEigenReasoner](feral/reasoner.py) uses MiniLM for initialization and
readout, and the Core for multi-vector operations. The report measured
+18.9% phase delta on the Feral DB with the trained Core at d=64.

The [compatibility module](../../AGENTS/feral_resident/cognition/native_eigen_reasoner.py)
loads this implementation. The [daemon](../../AGENTS/feral_resident/autonomic/feral_daemon.py)
checks for `E_with()` when `FERAL_EIGEN=1`.

**Feral DB:** 8904 vectors, 4381 edges, 99 paper sequences. Core trained on these geodesics at +74.3% phase delta (6x compression). Phase hops across concept-paper boundaries at +11.4%.

## 9. Gemini Unlocks

| Unlock | Result |
|--------|--------|
| 3 — Narrow Boundary | d_token=16, d_model=64: +96.9% phase delta (+4.2pp over wide flat) |
| 1 — Contrastive Loss | Scaffolded, needs task-specific triplets |
| 2 — Thermodynamic Daemon | Kuramoto r monitoring, polar e^(iθ) entropy injection, Core integration ready |

## 10. GPU Analysis

The original run reported 0.05 s on CPU and 0.08 s on GPU at batch 128,
dimension 64 and six tokens. The projected GPU advantage at dimension ≥256
and batch ≥512 remains a prediction.

## 11. Original Phase 2 directions

The [original plan](_archive/roadmaps_v1/ROADMAP_2.md) is archived. See the
[unified roadmap](ROADMAP.md) for the current targets.

1. **Holographic phase encoding** — operations as phase signatures on S1, zero-training computation
2. **Modular generalization** — train on mod 2-12, test >90% on mod 13, 17, 19
3. **Multi-step catalytic chains** — continuous si persistence for unlimited algorithmic depth
4. **Autonomous daemon loop** — Core + Feral DB production deployment
5. **Scaling** — d=256, GPU, 50K+ data per domain, more math domains
6. **Contrastive discrimination** — destructive interference for unrelated concepts

## 12. Repository Structure

```
THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/
├── core/               # Physics engine
│   ├── attention.py    # MultiHeadComplexAttention
│   ├── curvature.py    # CurvatureModulator
│   ├── phase.py        # PhaseAccumulator
│   ├── position.py     # ComplexPositionEncoding
│   ├── engine.py       # NativeEigenCore
│   ├── catalytic.py    # CatalyticFeistel
│   ├── catalytic_core.py # CatalyticCore
│   └── hybrid.py       # HybridCore
├── models/             # Math curriculum + capstone
│   ├── math.py         # Sections 1-2
│   ├── s3_linear.py → s11_15.py  # Sections 3-15
│   ├── unified.py      # Unified math model (7 domains)
│   ├── catalytic.py    # Catalytic GCD
│   ├── holographic.py  # Holographic ensemble
│   ├── hologram_verify.py  # Phase encoding proof
│   ├── narrow.py       # Narrow boundary (Unlock 3)
│   ├── contrastive.py  # Contrastive loss (Unlock 1)
│   └── generalize.py   # Modular generalization test
├── training/           # Training pipelines
│   ├── feral.py        # Feral DB training
│   ├── iterative.py    # Iterative processing
│   └── thermo.py       # Thermodynamic daemon (Unlock 2)
├── retrieval/          # Knowledge retrieval
├── feral/              # Feral Resident integration
│   └── reasoner.py     # NativeEigenReasoner
├── proofs/             # Original mathematical proofs
├── config.json         # Centralized parameters
├── HANDOFF.md          # Setup and CPU checks
├── KNOWN_LIMITATIONS.md # Open failures and closing conditions
└── ROADMAP.md          # Unified plan
```

---

*"Phase turns information into meaning. The Core navigates geodesics. The database stores knowledge. Cosine measures resonance. 0.16 gates between them. The hologram enfolds the operation into the geometry. The spiral IS the computation."*
