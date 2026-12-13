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

Use the [handoff](HANDOFF.md#7-quick-verification) for local checks.
Earlier roadmaps in `_archive/` record former decisions. For an unfamiliar
file, use the [file catalog](FILES.md). [Family overview](../README.md)
