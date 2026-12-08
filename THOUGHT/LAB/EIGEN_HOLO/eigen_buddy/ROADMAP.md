# EIGEN_BUDDY ROADMAP (UNIFIED)

Status: 2026-05-20. Single source of truth for EIGEN_HOLO/eigen_buddy/.
Supersedes ROADMAP.md, ROADMAP_2.md, ROADMAP_2_2.md, ROADMAP_2_3.md, ROADMAP_2_4.md.
Evidence front door: FINAL_REPORT.md. Failure record: KNOWN_LIMITATIONS.md. Handoff: HANDOFF.md.

## 0. What this file replaces

The five earlier roadmaps were written in sequence and disagree about status (one calls Phase 2.2 complete, another calls 2.3 operational, another calls 6/7 tape tracks operational, and 2_4 lists Track G twice). They are archived verbatim in _archive/roadmaps/ and are historical evidence only. Nothing in _archive/ is a current claim. This file is the plan.

## 1. Measured state (numbers only, no adjectives)

- Core: complex attention Q.K^dagger, curvature modulation d2theta/ds2, phase accumulation, catalytic Feistel. Frozen.
- Curriculum: 15/15 sections at >= 90%. S7 98.5, S15 93.7, S1 integer division 98, S9 sin MAE 9.5, S13 55 -> 100, S14 32 -> 100, remainder 99-100.
- Unified model: 7 domains, 492K params, 6/7 at 100%, sin MAE 9.5.
- Phase channel: si = Im(Q.K^dagger) is carried across layers unconsumed. Catalytic in the carry sense only; no SHA-256 borrow/restore has been run on it.
- Distillation: Qwen3.6 27B, 143 matrices, K=128, 46.5 s, 915 MB -> 1.6 MB (34,212x).
- Language: single layer, CE 12.4 -> 0.003, correct first 2-3 tokens, then drift.
- Native hologram (no attention, no gradients): bAbI state tracking 3/3, pointer resolution at 0.5B and 27B, one-step autoregressive token.
- Catalytic tape tracks: root cache 21 mean pointer states at 99.65% resonance, cross-block transfer 99.93%, Rust F16 decode 4.9x, 8 orthogonal cores at cross-talk < 1e-10.
- Open failures: multiplication 33%, 0% unseen moduli, Df 33% drop, zero-shot near-zero output, si unread. Details in KNOWN_LIMITATIONS.md.

## 2. Forward-only versus backprop, reconciled

Three results exist and all three are true. They describe different objects, and the corpus error was to let one stand for another.

(a) Forward-only Hebbian/catalytic training of attention weights: six independent attempts, all stall at CE 12.42, the uniform guess over a 248K vocabulary. The Hebbian outer product has the right direction and the wrong functional form, because the error has to pass through softmax and through a complex phase rotation before it reaches a weight.

(b) Manual SGD with .backward(): CE 12.4 -> 0.003 and correct first tokens on phrases and code. This is the only proven trainer for token prediction in this tree. That is a measured fact, not a licence to call it physical.

(c) The zero-backprop path that does work removes attention entirely: the embedding table as semantic prism, HRR binding and unbinding with directional conjugation. Proven for state tracking and pointer resolution, not for syntax, because the grammar lived in the attention matrices that were removed.

Planning resolution: catalysability is a property of the substrate (tape, phase, restoration), not of the optimiser. Do not claim zero-backprop training of attention. Do not claim backprop is unphysical. The open research track is non-Hebbian, phase-native credit assignment: transport the error as a phase adjoint through the unitary stack. That track has a falsifier (Section 5, R3) and no result yet. Until it has one, .backward() is the trainer of record and the six failures are the null it must beat.

## 3. Absorbed peers

- EIGEN_ALIGNMENT is absorbed as alignment/ and vector_communication/; qgt_lib moves to THOUGHT/LAB/_lib/qgt_lib/.
- VECTOR_ELO contributes _lib/invariant_search.py and docs/vector_elo/.
- HOLO_WEIGHTS is not duplicated here: canonical distiller and weight artifacts live in EIGEN_HOLO/holo/weights/ and eigen_buddy imports from that path only.
Net: one alignment module, one invariant search, one distiller.

## 4. Phases and track status

Phase 1 (frozen): proofs, cybernetic loop, curriculum, unified model, Feral integration. Do not rewrite.
Phase 2 (active): A holographic phase encoding implemented, multiplication open. B dynamic modulus mitigated by post-hoc modulo, not solved. C Born-rule demux implemented, boundary smearing remains. D thermodynamic cycling implemented, 10% stability criterion unmet.
Phase 2.3 (0-RAM distillation): Track A NVMe stride harness implemented. Track C closed-loop distillation implemented at 88% resonance. Track B teacher-to-sponge pending (flagship download).
Phase 2.4 (tape universality): Tracks A, D, E, F, G implemented. Tracks B (dimension gate cache) and C (phase memory cache) pending. The duplicated Track G heading is dropped.

## 5. Open targets, each with a falsifier

R1 multiplication: read the odd component instead of the even projection. Success: >= 90% held-out multiplication with no per-operation scale or bias. Falsifier: <= 40% at 3x width and 100 epochs.
R2 modulus: success >= 90% on unseen moduli with the modulus inside the compute path. Falsifier: 0% at mod >= 23 persists.
R3 non-Hebbian credit assignment: success CE < 4.0 on 248K vocab without .backward(). Falsifier: plateau at 12.42.
R4 Df stability: success within 10% of initial after 100 cycles. Falsifier: 33% drop persists under per-dimension noise.
R5 unread si: success when a decoder reading Re and Im beats Re-only by >= 10pp on arithmetic. Falsifier: no separation, which means the odd component is information-absent at that stage.
R6 syntax without attention: success >= 2 correct code tokens from VSA only. Falsifier: zero grammar at any binding depth.

## 6. Refactor boundary: cleanup versus freeze

Do: create _archive/roadmaps/ and _archive/handoffs/. One ROADMAP.md, one HANDOFF.md. Move distill artifacts to EIGEN_HOLO/holo/weights/ and leave a pointer in distill/. Replace the forked feral/reasoner.py with an import of THOUGHT/LAB/FERAL_RESIDENT/cognition/native_eigen_reasoner.py. Add config/paths.json and delete every F:, D:, E: literal. IMPLEMENTATION_ISSUES.md becomes KNOWN_LIMITATIONS.md.

Freeze: core/attention.py, core/engine.py, core/position.py, core/phase.py, and the 15 curriculum scripts after one smoke run. They are the good part; a refactor that rewrites them is a regression.

## 7. Verification

python core/engine.py -> NativeEigenCore OK
python models/math.py -> S1 100/100/100/98, S2 all 100
python models/push_s7.py -> S7 98.5
python models/unified.py -> 6/7 domains at 100
python distill/distill_qwen.py --model <path> --k 128 -> .holo written to holo/weights/

## 8. Honesty rule

A phase closes only when the metric is named, a null could have killed it, and (if catalytic) restoration is verified. A document is not a result, and an archived roadmap is not a state.
