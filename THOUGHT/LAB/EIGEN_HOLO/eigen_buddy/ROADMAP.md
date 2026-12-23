# EIGEN_BUDDY ROADMAP (UNIFIED)

Research-Gate: diagnostic roadmap status update pointing to recorded December 2026 benchmarks; no new optimization, no gate promotion, and no complexity-wall crossing claimed.

This plan consolidates the 2026-05-20 research targets and links their December 2026 measurements. See [ARCHITECTURE.md](ARCHITECTURE.md), the [December frontier benchmarks](benchmarks/frontier_r1_r2_r5/README.md), the [Phase 1 report](FINAL_REPORT.md), [open limitations](KNOWN_LIMITATIONS.md), and [handoff](HANDOFF.md) for current code and checks.

## 0. What this file replaces

The [five archived roadmaps](_archive/roadmaps_v1/) disagree about the
completion of phases 2.2–2.4. They preserve the original proposals.
Section 5 below defines the open tests.

## 1. Historical measurements

- Core: complex attention Q.K^dagger, curvature modulation d2theta/ds2, phase accumulation, catalytic Feistel.
- The roadmap reported 15/15 sections at >= 90%. The [report summary](FINAL_REPORT.md#1-executive-summary) says 14/15. Reported scores include S7 98.5, S15 93.7, S1 integer division 98, S9 sin MAE 9.5, S13 55 -> 100 and S14 32 -> 100.
- Unified model: 7 domains, 492K params, 6/7 at 100%, sin MAE 9.5.
- The Phase 1 report described `si` as reusable. [Attention](core/attention.py) computes fresh scores and rotates values in each layer. The report supplied no SHA-256 borrow/restore check for those scores.
- The historical Qwen3.6 27B run reported 46.5 s for 143 matrices at K=128, [915,584 KB of phase gratings and a 1.6 MB archive](distill/eval/run_output.txt). The old 34,212× figure compared that [phase summary](../holo/weights/pipeline/01_distill/distill_qwen.py) to a 54 GB model. It does not measure recoverable weight compression.
- Language: single layer, CE 12.4 -> 0.003, correct first 2-3 tokens, then drift.
- Native hologram (no attention, no gradients): bAbI state tracking 3/3, pointer resolution at 0.5B and 27B, one-step autoregressive token.
- Catalytic tape tracks: root cache 21 mean pointer states at 99.65% resonance, cross-block transfer 99.93%, Rust F16 decode 4.9x, 8 orthogonal cores at cross-talk < 1e-10.
- [Open failures](KNOWN_LIMITATIONS.md) include 33% learned multiplication, 0% on unseen moduli, a 33% Df drop, near-zero untrained output and an unmeasured arithmetic benefit from phase readout.

## 2. Forward-only versus backprop, reconciled

The [May 24 handoff](distill/HANDOFF.md) grouped six trials as forward-only
failures at CE 12.42. Three of the retained scripts call `.backward()`.
The log reports a mixture of loss plateaus, incoherent output and unstable
gradients. Use CE 12.42 as a uniform-guess reference for 248K tokens.

- [Code training](distill/train/train_code.py) used gradients and reported CE
  0.003 on training examples. Its generation examples repeat training prompts.
- [Phase adapters](distill/train/train_adapters.py) tried local updates. A
  held-out token comparison with matched data would test the proposed effect
  of softmax and phase rotation on credit assignment.
- [Native Hologram](distill/train/native_hologram_v2.py) used embeddings and
  directed binding for pointer retrieval. [Guided inference](distill/inference.py)
  supplied additional grammar and intent. Score syntax without those hints
  separately under R6.

R3 tests phase-native credit assignment. A hand-coded chain rule still uses
backpropagation. Restoration of any borrowed state needs an independent check.

## 3. Absorbed peers

- EIGEN_ALIGNMENT contributed the [ESAP library](_lib/alignment/), [benchmark](alignment/benchmarks/) and [vector communication](../../PLATONIC_IDEALISM/experiments/vector_communication/). The [QGT library](../../_lib/qgt_lib/) is shared across the Lab.
- VECTOR_ELO contributed [invariant search](../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search.py) and [its documentation](docs/vector_elo/).
- HOLO_WEIGHTS became [HOLO weights](../holo/weights/README.md). See [distillation](HANDOFF.md#3-distillation) for inputs and generated artifacts.

## 4. Phase and track status in May 2026

Phase 1 covered proofs, the cybernetic loop, curriculum, unified model and Feral integration.

Phase 2 (active): A holographic phase encoding implemented, multiplication open. B dynamic modulus mitigated by post-hoc modulo, not solved. C Born-rule demux implemented, boundary smearing remains. D thermodynamic cycling implemented, 10% stability criterion unmet.
Phase 2.3 (0-RAM distillation): Track A NVMe stride harness implemented. Track C closed-loop distillation implemented at 88% resonance. Track B teacher-to-sponge pending (flagship download).
Phase 2.4 (tape universality): Tracks A, D, E, F, G implemented. Tracks B (dimension gate cache) and C (phase memory cache) pending. The duplicated Track G heading is dropped.

## 5. Open targets, each with a falsifier

All six targets below have recorded December 2026 benchmark measurements in [benchmarks/frontier_r1_r2_r5/README.md](benchmarks/frontier_r1_r2_r5/README.md) and [ARCHITECTURE.md](ARCHITECTURE.md) (keep the recorded scope limits attached to every score):

| Target | Success | Falsifier | Dec 2026 Recorded Status |
| --- | --- | --- | --- |
| R1 · Learned multiplication | ≥90% held out with the odd component available, no [product lookup](models/holographic_calc.py) or per-operation scale or bias | ≤40% at 3× width and 100 epochs | **Cleared on `1..30` split** (`CatalyticCoreV2` `96.49%` `*`, `98.75%` overall; compact head `96.0%` zero-shot `31..40` vs `2.0%` real-only; see [frontier README](benchmarks/frontier_r1_r2_r5/README.md)) |
| R2 · Modulus | ≥90% on unseen moduli with the modulus in the compute path | 0% persists at mod ≥23 | **Cleared on unseen primes `23..59`** (pure-attention `95.11%` `(a+b)` vs `54.00%` real; plus Wave 64A phase-native `81.25%` unseen primes / `100%` dihedral; see [ARCHITECTURE.md](ARCHITECTURE.md)) |
| R3 · Non-Hebbian credit assignment | CE <4.0 on a 248K vocabulary without `.backward()` | Plateau at 12.42 | **Cleared on structured `V=248K` suite** (`CE = 0.6296 < 4.0`, `86.96%` top-1, zero `.backward()`, zero weight transport; synthetic code vocab, not 27B pretraining) |
| R4 · Df stability | Within 10% of initial after 100 cycles | 33% drop persists under per-dimension noise | **Cleared** (`-1.04%` under per-dim phase jitter, `-6.46%` orthogonal mean-repulsion across 100 cycles) |
| R5 · Phase readout | Re+Im beats Re-only by ≥10 percentage points on arithmetic | No separation in the matched comparison | **Mixed / regime-dependent** (`+41.1 pp` on pure-attention unseen mod `R2`; tied `Real-MLP` on stateless Wave 64A `p=0.77`; **`+16.4 pp` over matched `Real-Feistel` (`75.4%` vs `59.0%`, `p=3.22e-5`) and `+75.4 pp` over all 6 irreversible nets (`p=1.59e-58`) on `S_clean=0` catalytic dirty-tape Wave 65A**; see [ARCHITECTURE.md](ARCHITECTURE.md)) |
| R6 · Syntax without attention | ≥2 correct code tokens from VSA alone | Zero grammar at any binding depth | **Cleared on controlled Python suites** (`mean_consec = 4.70`, `96.1%` tok acc, `9/10` AST valid, `10/10` SHA-256 restored vs `0.00` phase-stripped null; not full HumanEval NL-to-code) |

## 6. Baseline and ownership

The [May baseline](HANDOFF.md#5-phase-1-baseline) identifies the modules used
in the original comparison. [Eigen Buddy](feral/reasoner.py) owns the reasoner
and [Feral](../../AGENTS/feral_resident/cognition/native_eigen_reasoner.py)
imports it.

## 7. Verification

Start with the [offline CPU checks](HANDOFF.md#7-quick-verification).
[Sections 1–2](models/math.py), [section 7](models/push_s7.py) and
[the unified model](models/unified.py) are training runs. Their historical
scores appear in the [Phase 1 tables](FINAL_REPORT.md#3-math-curriculum-15-sections).

## 8. Honesty rule

A phase closes only when the metric is named, a null could have killed it, and (if catalytic) restoration is verified. A document is not a result, and an archived roadmap is not a state.
