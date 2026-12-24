# HOLO model experiments

> **Tier-2 legacy experiment wrappers:** See [LAYOUT_MAP.md](../LAYOUT_MAP.md) for the three-tier architecture and the side-by-side mapping against `weights/pipeline/01..05` and Tier-1 [HFS5](../container/HOLO_SPEC_V5.md).

Start with the model and the artifact you have. The five numbered folders
group experiments by task. A DeepSeek extraction can feed an engine directly.
Qwen calibration starts with per-layer teacher factors and a compressed
student. Use the [weights guide](../weights/README.md) to identify a file
format or change its writer, decoder or patcher.

## Qwen calibration and evaluation

For a small offline example, [bench_ranks.py](../analysis/bench_ranks.py)
builds a seeded three-layer Qwen2 checkpoint, varies rotation rank and writes
per-run reports and `summary.json`. From `THOUGHT/LAB`, set `OUT` to a new
directory name under managed Scratch. The script creates that directory.

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$PY" -IB EIGEN_HOLO/holo/analysis/bench_ranks.py --output "$OUT"
```

For a local model, keep the independent teacher and the numbered MERA
student separate. [bench_compare.py](../analysis/bench_compare.py) compares
the original checkpoint in `--model-dir` with `--compressed`, `--calibrated`
and `--autotuned` cassettes. Both calibration methods start from the same student.

| Goal | Entry point | Result and check |
| --- | --- | --- |
| Scale shared factors and residuals | [Temporal calibration](../weights/pipeline/02_wormhole/15_temporal_calibration.py) | Retains the original records for each weight type where the update increases [projection error](../tests/test_wormhole_reconstruction.py). |
| Tune shared right factors | [04 · Autotune](04_calibrate/autotune.py) | Fits `SVh` to teacher hidden states and [reloads the selected checkpoint](../tests/test_autotune_roundtrip.py). |
| Correct equal-shaped left factors | [04 · Correction tape](04_calibrate/correction_tape.py) | Writes rank-one updates to `U` and a [receipt](../weights/lib/holo_receipt.py). [05 · Corrected inference](05_inference/corrected_inference.py) takes `--compressed` and `--corrections`. |
| Compare different teacher and student ranks | [03 · MTP correction](03_wormhole/mtp_correction.py) | Computes rank-one updates to the full weight, bound to the student's SHA-256. [MTP inference](03_wormhole/mtp_infer.py) takes `--mtp` and an optional `--corrections`. |

Both inference commands require `--model-dir` and call `bench_compare.py`.
Keep the two tape types separate. The left-factor tape writer accepts a positional
directory or `HOLO_MODELS_DIR` and can replace earlier output.

Change evaluation logic in the shared runner. [bench_safe.py](../analysis/bench_safe.py)
and [test_patcher.py](../tests/test_patcher.py) both select compressed mode.
[test_cal.py](../tests/test_cal.py) selects calibrated mode. The
[benchmark tests](../tests/test_inference_benchmark.py) exercise these entry points.

## DeepSeek inputs and engines

Use `--model-dir` or `THOUGHT_MODELS_DIR` for the local store. The
[shared reader](../weights/pipeline/02_wormhole/_deepseek_weights.py) resolves
the indexed checkpoint under `deepseek-ai/DeepSeek-V4-Flash` unless the
extractor receives `--source-dir`.

- [01 · Original attention](01_distill/extract_attn.py) writes
  `ds_attn_original.pt` in FP32 for inspection. The engines read separate
  `deepseek_v4_flash_attention_k256.holo` factors.
- [01 · Auxiliary weights](01_distill/extract_aux.py) forwards to
  [the indexed extractor](../weights/pipeline/02_wormhole/_extract_aux.py)
  for `ds_aux_weights.holo`.
  [01 · Shared FFN](01_distill/pre_extract_ffn.py) forwards to
  [the shard reader](../weights/pipeline/02_wormhole/_pre_extract_ffn.py)
  to build `ds_shared_ffn.holo` from [expert shards](../weights/pipeline/02_wormhole/_shard_experts.py).
  See the [preprocessing checks](../tests/test_deepseek_preprocessing.py).
- [04 · Expert residuals](04_calibrate/residual_correct.py) calls the
  [rank-limited builder](../weights/pipeline/02_wormhole/_residual_correct.py).
  Its `--model-dir` points directly to the indexed source and `--shards-dir`
  selects the expert shards.
- [05 · HolographicBrain](05_inference/holographic_engine.py) keeps query
  and key/value projections factorized and materializes `wo_a`. The
  [engine tests](../tests/test_deepseek_engines.py) compare it with
  [UnifiedEngine](../weights/pipeline/02_wormhole/_unified.py) and exercise
  [optional FFN](../weights/pipeline/02_wormhole/_tape_engine.py) and
  [selective expert loading](../weights/pipeline/02_wormhole/_infinity_engine.py).

## Qwen 0.5B experiments

The historical [02 · Single-layer](02_cavity/phase_cavity_test.py),
[full attention](02_cavity/cavity_full.py), [bit-reordered](02_cavity/fractal_cavity.py)
and [03 · Combined cavity](03_wormhole/unified_cavity.py) probes share a
[local loader](02_cavity/_cavity.py). Run a probe explicitly with
`--model-dir "$QWEN_05B"` or set `THOUGHT_QWEN_05B_DIR`. Supply a local
`model.safetensors` and configuration. The default rank is 128.
[Offline tests](../tests/test_cavity_entrypoints.py) use small fixtures.
For pruning existing factors before compression, use the
[shared mask sieve](../weights/pipeline/02_wormhole/10_cavity_sieve.py).

Despite their filenames, [05 · Native](05_inference/native_27b.py) trains a
0.5B student against 27B subspaces and [05 · Catalytic](05_inference/catalytic_27b.py)
runs a lattice experiment using the [0.5B engine bindings](qwen_05b.py).
The student trainer uses the [catalytic input selection](../weights/README.md#locations-and-ownership)
and saves a new `holo/native_27b/student_distilled.pt` under the Lab output root.
The [CAT_CAS input checks](../../../CAT_CAS/tests/test_lattice_inputs.py)
cover the shared bindings and lattice inputs.
