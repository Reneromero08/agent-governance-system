# Eigen Buddy handoff

## 1. Read order

Start with the [project guide and Phase 1 report](FINAL_REPORT.md).
For conflicting research claims, give precedence to [known limitations](KNOWN_LIMITATIONS.md),
then the report, then the [roadmap](ROADMAP.md), then this handoff.
The [May 18](_archive/roadmaps_v1/HANDOFF.md) and
[May 19](_archive/roadmaps_v1/HANDOFF_V2.md) handoffs are historical.

## 2. Code ownership

- [`core`](core/__init__.py) exports `NativeEigenCore` for complex vectors.
  The original handoff described a 12K-parameter configuration.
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
expects local artifacts, a Windows model path and CUDA.

## 4. Lessons from the original runs

1. Separate operand embeddings raised curriculum multiplication from 78% to 100%.
2. Classification raised systems from 85.4% to 98.5% and GCD from 32% to 100%.
3. Position encoding raised subtraction from 2% to 100%.
4. Cramer structural bias for multi-bilinear routing. Without bias 51%, with bias 98.5%.
5. The curriculum reported gains of 45 percentage points for sets and 61 for graphs with repeated rounds.
6. [Native attention](core/attention.py) rotates values using `si`. A catalytic claim also requires a restoration check.
7. The original CPU run beat the GPU at d=64, batch=128 and 6 tokens. A GPU advantage at d >= 256 and batch >= 512 was a prediction.

## 5. Do not modify

core/attention.py, core/engine.py, core/position.py, core/phase.py, models/math.py through models/s11_15.py, and the Feral wiring flag. Read them.

## 6. Next steps

For R1, isolate the learned multiplication readout in [the calculator](models/holographic_calc.py)
from its product table and per-operation parameters. For R5, compare matched
real-only and complex readouts. Interpret R3 credit assignment only after
both report. See the [targets and falsifiers](ROADMAP.md#5-open-targets-each-with-a-falsifier).

## 7. Quick verification

From `THOUGHT/LAB`, use the AGS Python environment with PyTorch, NumPy and pytest.
Both commands use local inputs and need no model download.

```sh
../../.venv-linux/bin/python -B -m pytest -q -p no:cacheprovider EIGEN_HOLO/eigen_buddy/alignment/tests _refactor/test_native_eigen_contract.py
../../.venv-linux/bin/python -IB EIGEN_HOLO/eigen_buddy/alignment/examples/compress_llm.py --demo
```

The first checks [ESAP](alignment/tests/) and [CPU equivalence to FORMULA Q12](../../_refactor/test_native_eigen_contract.py).
The [second](alignment/examples/compress_llm.py) fits a projection on synthetic
data, reports held-out error and estimates attention tensor sizes.
Running `core/engine.py` alone only defines the class. The curriculum scripts train models.

## 8. Environment

[Lab path resolution](../../_lib/env_paths.py) uses `THOUGHT_MODELS_DIR`,
then `models_dir` in the optional Lab `.env.paths.json`, then `THOUGHT/LAB/_models`.
The default Feral checkpoint is `eigen_buddy/feral.pt` under that root.
[Local configuration](config.json) describes model and training parameters.

## 9. The one lesson

Six forward-only attempts stalled at CE 12.42. One `.backward()` run reached
0.003. One attention-free VSA path reached state tracking and pointers.
See the [training comparison](ROADMAP.md#2-forward-only-versus-backprop-reconciled).
