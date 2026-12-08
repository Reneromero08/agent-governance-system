# HANDOFF (CONSOLIDATED)

Replaces HANDOFF.md (2026-05-18) and HANDOFF_V2.md (2026-05-19). Originals archived in _archive/handoffs/ and are historical only. Conflict order: KNOWN_LIMITATIONS.md, then FINAL_REPORT.md, then ROADMAP.md, then this file.

## 1. Read order

1. ROADMAP.md: current state and open targets. 2. KNOWN_LIMITATIONS.md: what is broken and what is not. 3. FINAL_REPORT.md: curriculum evidence. 4. This file.

## 2. What exists and works

- core/: NativeEigenCore (12K params), MultiHeadComplexAttention, ComplexPositionEncoding, CurvatureModulator, PhaseAccumulator, CatalyticFeistel, HybridCore, CatalyticCore. Stable.
- models/: 15-section curriculum, unified 7-domain model (492K params, 6/7 at 100%), hologram_verify (scalar phase arithmetic confirmed), narrow (Unlock 3, +97% phase delta), contrastive scaffold.
- training/: feral (Core trained on Feral geodesics, +74.3% phase delta), iterative, thermo (Kuramoto r monitor, polar noise injection).
- feral/: NativeEigenReasoner, wired through FERAL_EIGEN=1 into vector_brain.py, geometric_chat.py, feral_daemon.py. The local copy is a fork; the canonical file is THOUGHT/LAB/FERAL_RESIDENT/cognition/native_eigen_reasoner.py and the fork must become an import.
- distill/: distill_qwen.py (safetensor shards -> SVD K=128 -> phase angles on S^1 -> .holo), train/train_code.py (single-layer CatalyticLM, CE+Kuramoto, manual SGD; the only proven trainer), sandbox/ (torus_proof, three laws, no autograd), the VSA native-hologram scripts.

Measured numbers live in ROADMAP.md Section 1. Do not re-derive them; cite them.

## 3. Where the distill artifacts live (pointer, not a copy)

Canonical location: EIGEN_HOLO/holo/weights/.

- distilled/eigenbuddy_distilled.holo.npz (1.6 MB, gitignored binary)
- distilled/eigenbuddy_distilled.json (D_pr, k, dim, singular values)
- LAB_HISTORY.md (canonical honest record)
- MANIFEST.md (counts reconciled after the move, before any other move)
- DEDUPE_REPORT.md (SHA-256 duplicate retirement, extend this method)

distill/ keeps scripts plus POINTER.md and nothing else. No script may read a local distilled/ directory; resolve the path through config/paths.json key weights_root. The weights tree is read after the move, not written.

## 4. Load-bearing rules (violating these collapses accuracy)

1. Separate operand embeddings for bilinear operations. Shared embeddings: 78% on multiplication; separate: 100% in the curriculum setting.
2. Classification over regression for discrete answer spaces. Systems 85.4 -> 98.5; GCD 32 -> 100.
3. Position encoding is mandatory. Without it subtraction is 2%; with it 100%.
4. Cramer structural bias for multi-bilinear routing. Without bias 51%, with bias 98.5%.
5. Catalytic rounds for iterative tasks. Sets +45pp, graphs +61pp; si persists across rounds.
6. Standard attention is already catalytic in the carry sense. si passes through unconsumed.
7. CPU beats GPU at d=64, batch=128, 6 tokens. GPU pays off at d >= 256, batch >= 512.

## 5. Do not modify

core/attention.py, core/engine.py, core/position.py, core/phase.py, models/math.py through models/s11_15.py, and the Feral wiring flag. Read them.

## 6. Next steps

R1 first, one file: models/holographic_calc.py, read the odd component on multiplication. Then R5 (readout reads Re and Im). Then R3 (phase adjoint credit assignment) only after R1 and R5 report, because R3 needs a trustworthy readout before it can measure an error. All three are specified with falsifiers in ROADMAP.md Section 5.

## 7. Quick verification

python core/engine.py -> NativeEigenCore OK
python models/math.py -> S1 100/100/100/98
python models/push_s7.py -> S7 98.5
python models/unified.py -> 6/7 domains at 100

## 8. Environment

No drive letters. config/paths.json holds weights_root, data_root, feral_db, scratch. Windows absolute paths are a defect, not a convention, and are being removed across distill/ and core/.

## 9. The one lesson

Six forward-only attempts stalled at CE 12.42. One .backward() run reached 0.003. One attention-free VSA path reached state tracking and pointers. Do not relitigate this from memory; it is recorded, with numbers, in KNOWN_LIMITATIONS.md.
