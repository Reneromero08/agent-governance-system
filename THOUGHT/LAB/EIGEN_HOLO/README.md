# Eigen Buddy and HOLO

Pick the question you need to answer. Each guide points to the implementation,
its checks and the limits of the evidence.
From the Lab, `ags-graph find EIGEN_HOLO` returns this overview and both
project guides. Former names such as `EIGEN_ALIGNMENT` and `TINY_COMPRESS`
lead directly to the relevant sections.

| Question | Start here |
| --- | --- |
| How do phase attention, the curriculum and Feral reasoning work? | [Eigen Buddy](eigen_buddy/README.md) |
| Can two embedding models share a coordinate system? | [Alignment protocol](eigen_buddy/docs/ALIGNMENT_README.md) and [reported limits](eigen_buddy/KNOWN_LIMITATIONS.md#evidence-timeline) |
| Which program can read a model or image artifact? | [HOLO](holo/README.md) |
| What survived evaluation? | [Eigen Buddy evidence](eigen_buddy/KNOWN_LIMITATIONS.md#evidence-timeline) and [HOLO evidence](holo/HOLO_HISTORY.md#dated-evidence) |

## Where changes belong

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

- Former `EIGEN_ALIGNMENT` work lives in Eigen Buddy’s [tools](eigen_buddy/alignment/),
  [math](eigen_buddy/_lib/alignment/) and [vector experiments](eigen_buddy/vector_communication/).
  The [QGT library](../_lib/qgt_lib/) is shared across the Lab.
- Former `TINY_COMPRESS` work spans [compression](holo/compression/) and
  [weight adapters](holo/weights/pipeline/03_adapter/). The
  [symbol compressor](../FORMULA/_lib/spc/canon_symbol/) belongs to FORMULA.
- Preserve the two benchmark aliases and the CAT_CAS entry points for callers.
  The [empty sweep records](holo/compression/llm_spectral/sweeps/SWEEP_REPORT.md)
  contain no scores. The [rank-200 tokenizer](holo/compression/models/eigen_gpt2_k200/)
  duplicates the [baseline](holo/compression/models/gpt2/) and has no model weights.
  Check external callers before retiring an entire tokenizer path.

## File coverage

For a specific file use the [Eigen Buddy catalog](eigen_buddy/FILES.md) or
[HOLO catalog](holo/FILES.md). Both include historical material. The only
family-level files are [this guide](README.md) and the [coverage checks](test_navigation.py).
From `THOUGHT/LAB`, run `python3 -IB EIGEN_HOLO/test_navigation.py` to check
the catalogs, guide links and shared file hashes.
