# Eigen Buddy handoff

Research-Gate: diagnostic handoff index pointing to recorded checks and v2 architecture documentation; no optimization, no gate promotion, and no crossing claimed.

## 1. Choosing a source

Use the [project guide](README.md) to locate code, [ARCHITECTURE.md](ARCHITECTURE.md) for how v2 (`CatalyticCoreV2`, `NativeEigenCoreV2`) works vs. MLPs/Feistel nets, and the [Phase 1 report](FINAL_REPORT.md) for original measurements.
Use the [evidence timeline](KNOWN_LIMITATIONS.md#evidence-timeline) for dated results, the [December frontier benchmarks](benchmarks/frontier_r1_r2_r5/README.md) for `R1–R6` results, and the [roadmap](ROADMAP.md) for targets and falsifiers.
The [May 18](_archive/roadmaps_v1/HANDOFF.md) and [May 19](_archive/roadmaps_v1/HANDOFF_V2.md) handoffs are historical.

## 2. Code ownership

- [`core`](core/__init__.py) exports both pinned v1 (`NativeEigenCore`, `MultiHeadComplexAttention`) and opt-in v2 (`CatalyticCoreV2`, `CatalyticFeistelV2`, `NativeEigenCoreV2`, `MultiHeadComplexAttentionV2`, `CatalyticForwardAdapterV2`).
  The original handoff described a 12K-parameter v1 configuration.
  [`NativeEigen`](../../_lib/native_eigen.py) takes token IDs and returns logits.
  The [training entry point](native_eigen.py) loads WikiText when run directly.
- [`feral/reasoner.py`](feral/reasoner.py) owns `NativeEigenReasoner`.
  [Vector Brain](../../AGENTS/feral_resident/cognition/vector_brain.py) selects it
  via [Feral's import shim](../../AGENTS/feral_resident/cognition/native_eigen_reasoner.py)
  with `FERAL_EIGEN=1`. Check the checkpoint before interpreting results.
  A missing file or a mismatched `d` leaves the Core randomly initialized.
- [ESAP](docs/ALIGNMENT_README.md) lives in [`_lib/alignment`](_lib/alignment/).
  [`lib`](lib/__init__.py) supports older imports. [Procrustes](_lib/alignment/procrustes.py)
  re-exports the shared AGS primitives.
- [Models](models/) and [training scripts](training/) cover the curriculum,
  Feral geodesics and thermodynamic cycling. See the [reported measurements](FINAL_REPORT.md)
  for the original results.

## 3. Distillation

[HOLO weights](../holo/weights/README.md) maintains the [distiller](../holo/weights/pipeline/01_distill/distill_qwen.py),
[history](../holo/weights/docs/LAB_HISTORY.md) and [manifest](../holo/weights/MANIFEST.md).
Pass `--model` with a local safetensor shard directory and `--out` with a
managed disk-backed Scratch destination outside it. Both arguments are required.

At `--k 128` the distiller requests up to 128 singular components. It writes
`eigenbuddy_distilled.holo.npz` and `eigenbuddy_distilled.json` under `--out`.
This pair summarizes singular values and omits the vectors needed for weight
reconstruction. For a restorable model use the [Eigen adapter](../holo/weights/pipeline/03_adapter/README.md).
The historical [code trainer](distill/train/train_code.py)
still needs CUDA. Point `THOUGHT_QWEN_27B_DIR` at the local checkpoint and
`THOUGHT_EIGEN_DISTILL_DIR` at the directory containing that pair. See the
[distillation inputs](distill/HANDOFF.md#5-reproduction-limits-and-open-tests).

## 4. Lessons from the original runs

1. Separate operand embeddings raised curriculum multiplication from 78% to 100%.
2. Classification raised systems from 85.4% to 98.5% and GCD from 32% to 100%.
3. Position encoding raised subtraction from 2% to 100%.
4. Cramer structural bias for multi-bilinear routing. Without bias 51%, with bias 98.5%.
5. The curriculum reported gains of 45 percentage points for sets and 61 for graphs with repeated rounds.
6. [Native attention](core/attention.py) rotates values using `si`. A catalytic claim also requires a restoration check.
7. The original CPU run beat the GPU at d=64, batch=128 and 6 tokens. A GPU advantage at d >= 256 and batch >= 512 was a prediction.

## 5. Phase 1 baseline

The original baseline combined [attention](core/attention.py), [engine](core/engine.py),
[position](core/position.py), [phase](core/phase.py), the [curriculum](models/)
and the Feral flag. Record which configuration a comparison uses.

## 6. Next steps

`R1–R6` initial December 2026 benchmarks are recorded in [benchmarks/frontier_r1_r2_r5/README.md](benchmarks/frontier_r1_r2_r5/README.md) and Waves 63–65 `S_clean=0` catalytic comparisons in [ARCHITECTURE.md](ARCHITECTURE.md). Open follow-ups are multi-seed and nonlinear streaming XOR / longer-horizon (`T = 8..16`) catalytic dirty-tape scaling for `CatalyticCoreV2`, plus natural-codebase `R3`/`R6` stress tests. See [ROADMAP.md](ROADMAP.md) and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for exact caveats.

## 7. Quick verification

From `THOUGHT/LAB`, use the AGS Python environment with PyTorch, NumPy and pytest.
All commands use local inputs (`0% GPU`) and need no model download.

```sh
../../.venv-linux/bin/python -B -m pytest -q -p no:cacheprovider EIGEN_HOLO/eigen_buddy/alignment/tests _refactor/test_native_eigen_contract.py
../../.venv-linux/bin/python -IB EIGEN_HOLO/test_navigation.py
../../.venv-linux/bin/python -IB EIGEN_HOLO/eigen_buddy/alignment/examples/compress_llm.py --demo
```

The first checks [ESAP](alignment/tests/), opt-in v2 invariants ([`test_core_v2.py`](alignment/tests/test_core_v2.py), including the `S_clean=0` causal Feistel uncompute contract), and [CPU equivalence to FORMULA Q12](../../_refactor/test_native_eigen_contract.py).
The second verifies `EIGEN_HOLO` file catalogs, Markdown links/anchors, import roots, and native source hashes.
The third fits a projection on synthetic data, reports held-out error and estimates attention tensor sizes.
Running `core/engine.py` alone only defines the class. The curriculum scripts train models.

## 8. Environment

[Lab path resolution](../../_lib/env_paths.py) uses `THOUGHT_MODELS_DIR`,
then `models_dir` in the optional Lab `.env.paths.json`, then `THOUGHT/LAB/_models`.
The default Feral checkpoint is `eigen_buddy/feral.pt` under that root.
[Local configuration](config.json) describes model and training parameters.

## 9. Training evidence

The [May runs](distill/HANDOFF.md) include a training loss of 0.003 on
reused prompts, failed phase updates near 12.42 and separate attention-free
pointer tests. The six attempts used different methods and metrics.
See the [training comparison](ROADMAP.md#2-forward-only-versus-backprop-reconciled).
