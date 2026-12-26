# Eigen Buddy and HOLO

Pick the question you need to answer. Each guide points to the implementation,
its checks and the limits of the evidence.
From the Lab, `ags-graph find EIGEN_HOLO` returns this overview and both
project guides. Former names such as `EIGEN_ALIGNMENT` and `TINY_COMPRESS`
lead directly to the relevant sections.

| Question | Start here |
| --- | --- |
| **What are we searching for, and what is the Unified Boundary-Crossing Law (Track 3 — `18/18` Lean 4.37.1 proofs + Ed25519 `.holo` v5 seal)?** | [**North Star & Unified Boundary-Crossing Law**](holo/NORTH_STAR_BOUNDARY_LAW.md) · [Lean 4.37.1 core](holo/container/boundary_law_v5.lean) · [Verifier & sealer](holo/container/boundary_law_v5.py) |
| How do phase attention, the curriculum and Feral reasoning work? | [Eigen Buddy](eigen_buddy/README.md) |
| Can two embedding models share a coordinate system? | [Alignment protocol](eigen_buddy/docs/ALIGNMENT_README.md) and [reported limits](eigen_buddy/KNOWN_LIMITATIONS.md#evidence-timeline) |
| How do unified `.holo` v5 (`HFS5`), true complex holography (`optics_v5`), Dimensional Shannon, Git-for-weights, `.safetensors`/`.gguf` cartridges, and bare-metal QEMU `.holo` boots work? | [HOLO](holo/README.md) · [Unified `.holo` v5 (`HFS5`) spec](holo/container/HOLO_SPEC_V5.md) · [Layout & tier map](holo/LAYOUT_MAP.md) · [Deep accounting](holo/ACCOUNTING_REPORT.md) |
| What survived evaluation? | [Eigen Buddy evidence](eigen_buddy/KNOWN_LIMITATIONS.md#evidence-timeline) and [HOLO evidence](holo/EVIDENCE.md#dated-evidence) |

## Where changes belong

- [Exact thin SVD](low_rank.py) supplies [Eigen Buddy calibration](eigen_buddy/cybernetic_truth/_components.py),
  [HOLO distillation](holo/weights/pipeline/01_distill/distill_0_5b_holo.py) and
  [MERA rotations](holo/weights/pipeline/02_wormhole/7_modular_compress.py).
  HOLO stores `U, S·Vh`. MERA splits `√S` across the two factors for low-rank
  rotations and residuals. Keep centered PCA and randomized SVD separate.
- Eigen Buddy owns [projection and reconstruction](eigen_buddy/_lib/alignment/eigen_compress.py).
  HOLO uses it for [model archives](holo/weights/pipeline/03_adapter/run_eigen.py)
  and [activations](holo/weights/pipeline/03_adapter/activation_compress.py).
  Run [codec](eigen_buddy/alignment/tests/test_eigen_compress.py) and
  [adapter](holo/tests/test_eigen_adapter.py) checks together.
- HOLO produces [phase gratings](holo/weights/pipeline/01_distill/distill_qwen.py).
  [Eigen Buddy distillation](eigen_buddy/distill/HANDOFF.md) describes the related
  experiments. The grating lacks the singular vectors needed to rebuild weights.
- For shared code outside these two projects, follow the [Feral entry point](eigen_buddy/feral/reasoner.py)
  or [CAT_CAS source pointers](holo/weights/native/DEDUPE_REPORT.md).

## What to keep together

- Eigen Buddy maintains the [alignment tools](eigen_buddy/alignment/),
  [math](eigen_buddy/_lib/alignment/) and [anchor generator](eigen_buddy/vector_communication/lib/large_anchor_generator.py).
  [Platonic Idealism](../PLATONIC_IDEALISM/README.md) holds the original EIGEN_ALIGNMENT studies and vector experiments.
  The [QGT library](../_lib/qgt_lib/) is shared across the Lab.
- Former `TINY_COMPRESS` work spans [compression](holo/compression/) and
  [weight adapters](holo/weights/pipeline/03_adapter/). The
  [symbol compressor](../FORMULA/_lib/spc/canon_symbol/) belongs to FORMULA.
- Preserve the two benchmark aliases and the CAT_CAS entry points for callers.
  Use [GPT-2](holo/compression/models/gpt2/) for the former rank-200 tokenizer.
  The [sweep report](holo/compression/llm_spectral/sweeps/SWEEP_REPORT.md)
  identifies which historical runs have saved scores.

## File coverage

For a specific file use the [Eigen Buddy catalog](eigen_buddy/FILES.md) or
[HOLO catalog](holo/FILES.md). Both include historical material. At family level
keep [this guide](README.md), the [shared math](low_rank.py) and the
[coverage checks](test_navigation.py).
From `THOUGHT/LAB`, run `python3 -IB EIGEN_HOLO/test_navigation.py` to check
the catalogs, guide links and shared file hashes.

## Find the teacher tools

[Measured one-pass fit](holo/analytic.py) accepts floating point observation,
target and initial factor matrices. Save the returned factor per layer.
Loss measures predictions with that factor, including truncation and rounding.
Check held-out decisions independently. The old [Infinity report](holo/weights/pipeline/02_wormhole/PUSHED_REPORT_AUTOTUNE.md)
has been corrected. [Projection calibration](holo/weights/pipeline/04_inference/run_calibrate2.py)
fits Qwen corrections over several rounds. [One-shot memory](eigen_buddy/distill/train/native_hologram.py)
fits next-token transitions. [Temporal calibration](eigen_buddy/cybernetic_truth/_temporal_real.py)
uses [observe_modes](eigen_buddy/cybernetic_truth/_components.py) to write a
residual along observed modes. Neutral gains preserve the base output.
Earlier down-only runs with a zero output projection provide no evidence
for teacher transfer. Reload restores the forward mapping. Start new
calibration from a fresh adapter because the running mean is session-local.

From the Lab with NumPy, PyTorch and pytest, run
`python -B -m pytest -p no:cacheprovider EIGEN_HOLO/holo/tests/test_teacher_paths.py`.
The local EigenBuddy student, one-pass protocol and result live under
`Neo3000/tools/eigen252/` and `Neo3000/lab/OP252.md`.
