# EIGEN_BUDDY ROADMAP (UNIFIED)

This plan consolidates the 2026-05-20 research targets. See the
[guide and Phase 1 report](FINAL_REPORT.md), [open limitations](KNOWN_LIMITATIONS.md)
and [handoff](HANDOFF.md) for current code and checks.

## 0. What this file replaces

The [five archived roadmaps](_archive/roadmaps_v1/) disagree about the
completion of phases 2.2–2.4. They preserve the original proposals.
Section 5 below defines the open tests.

## 1. Historical measurements

- Core: complex attention Q.K^dagger, curvature modulation d2theta/ds2, phase accumulation, catalytic Feistel. Frozen.
- The roadmap reported 15/15 sections at >= 90%. The [report summary](FINAL_REPORT.md#1-executive-summary) says 14/15. Reported scores include S7 98.5, S15 93.7, S1 integer division 98, S9 sin MAE 9.5, S13 55 -> 100 and S14 32 -> 100.
- Unified model: 7 domains, 492K params, 6/7 at 100%, sin MAE 9.5.
- The Phase 1 report described `si` as reusable. [Attention](core/attention.py) computes fresh scores and rotates values in each layer. The report supplied no SHA-256 borrow/restore check for those scores.
- The historical Qwen3.6 27B run reported 46.5 s for 143 matrices at K=128, 915 MB of inputs and 1.6 MB of output. The old 34,212× figure compared that [phase summary](../holo/weights/pipeline/01_distill/distill_qwen.py) to a 54 GB model. It does not measure recoverable weight compression.
- Language: single layer, CE 12.4 -> 0.003, correct first 2-3 tokens, then drift.
- Native hologram (no attention, no gradients): bAbI state tracking 3/3, pointer resolution at 0.5B and 27B, one-step autoregressive token.
- Catalytic tape tracks: root cache 21 mean pointer states at 99.65% resonance, cross-block transfer 99.93%, Rust F16 decode 4.9x, 8 orthogonal cores at cross-talk < 1e-10.
- [Open failures](KNOWN_LIMITATIONS.md) include 33% learned multiplication, 0% on unseen moduli, a 33% Df drop, near-zero untrained output and an unmeasured arithmetic benefit from phase readout.

## 2. Forward-only versus backprop, reconciled

Three results exist and all three are true. They describe different objects, and the corpus error was to let one stand for another.

(a) Forward-only Hebbian/catalytic training of attention weights: six independent attempts, all stall at CE 12.42, the uniform guess over a 248K vocabulary. The Hebbian outer product has the right direction and the wrong functional form, because the error has to pass through softmax and through a complex phase rotation before it reaches a weight.

(b) Manual SGD with .backward(): CE 12.4 -> 0.003 and correct first tokens on phrases and code. This is the only proven trainer for token prediction in this tree. That is a measured fact, not a licence to call it physical.

(c) The zero-backprop path that does work removes attention entirely: the embedding table as semantic prism, HRR binding and unbinding with directional conjugation. Proven for state tracking and pointer resolution, not for syntax, because the grammar lived in the attention matrices that were removed.

Planning resolution: catalysability is a property of the substrate (tape, phase, restoration), not of the optimiser. Do not claim zero-backprop training of attention. Do not claim backprop is unphysical. The open research track is non-Hebbian, phase-native credit assignment: transport the error as a phase adjoint through the unitary stack. That track has a falsifier (Section 5, R3) and no result yet. Until it has one, .backward() is the trainer of record and the six failures are the null it must beat.

## 3. Absorbed peers

- EIGEN_ALIGNMENT became the [ESAP library](_lib/alignment/), [experiments](alignment/) and [vector communication](vector_communication/). The [QGT library](../../_lib/qgt_lib/) is shared across the Lab.
- VECTOR_ELO contributed [invariant search](_lib/invariant_search.py) and [its documentation](docs/vector_elo/).
- HOLO_WEIGHTS became [HOLO weights](../holo/weights/README.md). See [distillation](HANDOFF.md#3-distillation) for inputs and generated artifacts.

## 4. Phase and track status in May 2026

Phase 1 (frozen): proofs, cybernetic loop, curriculum, unified model, Feral integration. Do not rewrite.
Phase 2 (active): A holographic phase encoding implemented, multiplication open. B dynamic modulus mitigated by post-hoc modulo, not solved. C Born-rule demux implemented, boundary smearing remains. D thermodynamic cycling implemented, 10% stability criterion unmet.
Phase 2.3 (0-RAM distillation): Track A NVMe stride harness implemented. Track C closed-loop distillation implemented at 88% resonance. Track B teacher-to-sponge pending (flagship download).
Phase 2.4 (tape universality): Tracks A, D, E, F, G implemented. Tracks B (dimension gate cache) and C (phase memory cache) pending. The duplicated Track G heading is dropped.

## 5. Open targets, each with a falsifier

| Target | Success | Falsifier |
| --- | --- | --- |
| R1 · Learned multiplication | ≥90% held out with the odd component available, no [product lookup](models/holographic_calc.py) or per-operation scale or bias | ≤40% at 3× width and 100 epochs |
| R2 · Modulus | ≥90% on unseen moduli with the modulus in the compute path | 0% persists at mod ≥23 |
| R3 · Non-Hebbian credit assignment | CE <4.0 on a 248K vocabulary without `.backward()` | Plateau at 12.42 |
| R4 · Df stability | Within 10% of initial after 100 cycles | 33% drop persists under per-dimension noise |
| R5 · Phase readout | Re+Im beats Re-only by ≥10 percentage points on arithmetic | No separation in the matched comparison |
| R6 · Syntax without attention | ≥2 correct code tokens from VSA alone | Zero grammar at any binding depth |

## 6. Frozen code

Preserve [attention](core/attention.py), [engine](core/engine.py),
[position](core/position.py), [phase](core/phase.py), the curriculum scripts
and the Feral wiring flag. [Eigen Buddy](feral/reasoner.py) now owns the
reasoner and [Feral](../../AGENTS/feral_resident/cognition/native_eigen_reasoner.py)
imports it.

## 7. Verification

Start with the [offline CPU checks](HANDOFF.md#7-quick-verification).
[Sections 1–2](models/math.py), [section 7](models/push_s7.py) and
[the unified model](models/unified.py) are training runs. Their historical
scores appear in the [Phase 1 tables](FINAL_REPORT.md#3-math-curriculum-15-sections).

## 8. Honesty rule

A phase closes only when the metric is named, a null could have killed it, and (if catalytic) restoration is verified. A document is not a result, and an archived roadmap is not a state.
