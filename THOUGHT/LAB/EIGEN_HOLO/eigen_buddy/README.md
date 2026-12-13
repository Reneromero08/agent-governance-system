# Eigen Buddy

Start with the task below. The [evidence timeline](KNOWN_LIMITATIONS.md#evidence-timeline)
qualifies earlier reports. The [roadmap](ROADMAP.md) lists open tests.

| Task | Code and evidence |
| --- | --- |
| Change phase attention | [Complex vector core](core/__init__.py) and [original curriculum results](FINAL_REPORT.md). The [shared token model](../../_lib/native_eigen.py) returns logits. [CPU parity](../../_refactor/test_native_eigen_contract.py) covers its legacy entry point. |
| Trace Feral reasoning | [Reasoner](feral/reasoner.py) and [Feral caller](../../AGENTS/feral_resident/cognition/vector_brain.py). Verify the checkpoint loaded before interpreting a result. |
| Align embeddings | [ESAP](docs/ALIGNMENT_README.md), [shared math](_lib/alignment/) and [benchmark](alignment/benchmarks/results/report.md). Check anchor overlap and direction before comparing scores. |
| Investigate a cross-model claim | [Vector communication](vector_communication/README.md) and [invariant search](_lib/invariant_search.py). A spectrum match alone cannot establish message recovery. |
| Compress a model | [Projection code](_lib/alignment/eigen_compress.py) feeds the [HOLO adapter](../holo/weights/pipeline/03_adapter/README.md). |
| Review training experiments | [Distillation record](distill/HANDOFF.md). Separate trained, guided and held-out outputs. |

## Shared implementations

- [Complex attention](core/attention.py) computes causal scores and merges heads.
  The core rotates values using the imaginary score. The [language model](models/language.py)
  and [tokenizer](eigen_buddy_tokenizer.py) return that score separately without
  rotating values. The language and catalytic cores use the same
  [phase accumulator](core/phase.py). Check [gradients and checkpoint layouts](alignment/tests/test_phase_attention.py)
  when changing these rules.
- Use [circular order](core/phase.py) for synchronization. The core normalizes
  active heads before averaging and excludes silent heads. HOLO uses the same
  math on the [analytic phase of head norms](../holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md).
  These experiments measure different signals.
- Edit [curriculum layers](models/_curriculum.py) for shared attention, position
  encoding and equation sampling. The short and long class names preserve
  different checkpoint keys. From the Lab use module mode, for example
  `python -m EIGEN_HOLO.eigen_buddy.models.s7_system`, to run an experiment.
- [Feral search](retrieval/feral_search.py) and [phase hopping](retrieval/hop.py)
  use [the same iterative core](training/iterative.py) with four cycles by default.
- For the 0.5B experiments use the [shared adapters](cybernetic_truth/_components.py)
  and [cassette loader](cybernetic_truth/_cassette.py). The loader needs a local
  checkpoint to supply weights omitted from the cassette. Calibration keeps the
  [right singular vectors](../low_rank.py) in FP32 and rounds each projection
  factor to BF16 before multiplying.

Use the [handoff](HANDOFF.md#7-quick-verification) for local checks.
Earlier roadmaps in `_archive/` record former decisions. For an unfamiliar
file, use the [file catalog](FILES.md). [Family overview](../README.md)
