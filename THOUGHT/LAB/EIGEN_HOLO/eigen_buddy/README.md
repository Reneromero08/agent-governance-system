# Eigen Buddy

Start with the task below. The [evidence timeline](KNOWN_LIMITATIONS.md#evidence-timeline)
qualifies earlier reports. The [May roadmap](ROADMAP.md) defines the R1–R6
targets. For subsequent runs, start with the [December frontier benchmarks](benchmarks/frontier_r1_r2_r5/README.md).
Check each split and ablation before comparing a recorded score with a target.

| Task | Code and evidence |
| --- | --- |
| Understand v2/v3/v4 mechanics vs. MLPs & Feistel nets | [Eigen Buddy v2/v3/v4 architecture & comparison](ARCHITECTURE.md) (`CatalyticCoreV2`, `NativeEigenCoreV2`, `EigenBuddyV3`, `NonAbelianGroupFeistelV3`, `EigenBuddyV4` v4.7 + `ReversibleSetPairScorerV4` with `unitary_cayley` `euler4`/`analytic_2x2` `U(d)` 3-shear modes, `auto_trans_scale`, fused cuDNN `nn.GRU` clean control, cached-op `(2*B)` `batch_2pass` multi-layer Triton v4.10 acceleration, 2-round edge-gated Hermitian MP with exact `0.0` FP64 set pooling, `PhaseQueryAttentionReadoutV4`, nested `SpeculativeTapeSession`, and Waves 63–77 results). |
| Change phase attention | [Complex vector core](core/__init__.py) and [original curriculum results](FINAL_REPORT.md). The [shared token model](../../_lib/native_eigen.py) returns logits. [CPU parity](../../_refactor/test_native_eigen_contract.py) covers its legacy entry point. |
| Trace Feral reasoning | [Reasoner](feral/reasoner.py) and [Feral caller](../../AGENTS/feral_resident/cognition/vector_brain.py). Verify the checkpoint loaded before interpreting a result. |
| Align embeddings | [ESAP](docs/ALIGNMENT_README.md), [shared math](_lib/alignment/) and [benchmark](alignment/benchmarks/results/report.md). Use random embeddings as a baseline on held-out pairs and measure retrieval separately. |
| Investigate a cross-model claim | [Vector communication](../../PLATONIC_IDEALISM/experiments/vector_communication/README.md) and [invariant search](../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search.py). A spectrum match alone cannot establish message recovery. |
| Compress a model | [Projection code](_lib/alignment/eigen_compress.py) feeds the [HOLO adapter](../holo/weights/pipeline/03_adapter/README.md). |
| Review training experiments | [Distillation record](distill/HANDOFF.md). Separate trained, guided and held-out outputs. |

In the [January 10, 2026 control](alignment/benchmarks/validation/results/held_out_resistance.json),
random and trained embeddings both fit the anchors at about 0.96 cosine.
On 50 disjoint words the means were −0.0045 and 0.5185. Keep this
single-pair result separate from the earlier three-pair benchmark.

## Shared implementations

- The [v2 engine](core/engine_v2.py), unified reversible [v3 engine](core/eigen_buddy_v3.py), 4-shear `SL(2d)` [non-abelian group core](core/nonabelian_v3.py), and GPU-ready continuous `SL(2d)`/`U(d)` [v4.7 engine](core/eigen_buddy_v4.py) are opt-in. Use the [v2 regression tests](alignment/tests/test_core_v2.py), [v3 regression tests](alignment/tests/test_core_v3.py), [non-abelian v3 tests](alignment/tests/test_nonabelian_v3.py), and [v4 regression tests](alignment/tests/test_core_v4.py)
  for their attention, catalytic core, Q16 exact-lattice reversibility, `unitary_cayley` `euler4` & closed-form `analytic_2x2` `U(d)` 3-shear blocks, `auto_trans_scale`, fused cuDNN `nn.GRU` clean control, cached-op `(2*B)` `batch_2pass` multi-layer Triton v4.10 FP32/Int64-Q16 acceleration (`use_triton_v410=True`), `ReversibleSetPairScorerV4` (exact `0.0` `S_N` variable-`N` via `exact_equiv_pool=True` + 2-round edge-gated Hermitian MP + `complement_ctx`), Paeth 3-shear orthogonality, `PhaseQueryAttentionReadoutV4`, `O(1)` tape-activation reversible autograd, nested exception-safe `SpeculativeTapeSession` (`with tape.branch()`), lockstep adaptive branching, thermostat, verified checkpoint tamper rejection, and DFA checks. Historical replays
  still use the original modules.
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

### Local Qwen inputs

The tokenizer and auto-feedback trainer use the [Lab model resolver](../../_lib/env_paths.py).
Set `THOUGHT_QWEN_05B_DIR` to an available local Qwen2.5-0.5B directory with
`model.safetensors` and `tokenizer.json`. Auto-feedback also needs `config.json`.
Neither entry point fetches weights. Leave archived models offline until needed.

For a random embedding smoke test, explicitly pass `--synthetic-embeddings` to
`eigen_buddy_tokenizer.py`. It excludes `--data` and writes `eigen_buddy_synthetic.pt`.
The default perturbed training examples still require real Qwen embeddings.
