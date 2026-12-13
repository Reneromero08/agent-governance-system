# HOLO weights

Choose the reader by the stored keys. For calibration, correction tapes
and inference, use the [model experiment guide](../pipeline/README.md).
The [HOLO overview](../README.md) explains the two numbering schemes.

## Match the artifact to the code

| Stored representation | Producer | Reader or check |
| --- | --- | --- |
| Qwen attention phase gratings in `.holo.npz` and JSON | [01 · Phase summary](pipeline/01_distill/distill_qwen.py) | [Shard and output checks](../tests/test_distill_qwen.py). Only singular values and rank positions contribute to the grating. |
| Flat v1 factors, one `.U` and `.SVh` pair per matrix | [01 · Indexed Qwen shards](pipeline/01_distill/run_distill.py) or [0.5B single file](pipeline/01_distill/distill_0_5b_holo.py) | [Factor shapes](lib/holo_linear_spec.py) define `W ≈ U @ SVh`. The [04 · Qwen hybrid engine](pipeline/04_inference/qwen35_holo_engine.py) also reads exact tensors from the original checkpoint. |
| DeepSeek `int8_dedup` with `_svh`, `_svh_scales` and `_svh_ref` | [01 · Historical INT8 writer](pipeline/01_distill/distill_deepseek_flash_2.py) | [v2 loader](lib/load_holo_v2.py) expands references. [Receipt tests](../tests/test_holo_receipt.py) cover hashing and restoration. |
| MERA cassette with `.L0.U`, `.L1.R` or `.R_A` and `.R_B`, optional `.res_idx` and `.res_max` | [02 · Modular writer](pipeline/02_wormhole/7_modular_compress.py) also supplies the [single-file writer](pipeline/02_wormhole/5_wormhole_compressor.py) | [Layer reader](pipeline/02_wormhole/_wormhole_loader.py), [module decoder](pipeline/02_wormhole/8_modular_decoder.py) and [patcher](pipeline/02_wormhole/13_patch_model.py) share the [reconstruction checks](../tests/test_wormhole_reconstruction.py). |
| Packed `wormhole_v1` with numeric layer IDs and `.res_q`, `.res_scale`, `.res_shape` | [02 · Packed writer](pipeline/02_wormhole/run_wormhole.py) | Its own packing checks and sampled weight comparisons apply. The MERA reader expects `.L<number>` records and cannot decode this layout. |
| Eigen Buddy `model.eigen` plus config and tokenizer | [03 · Adapter commands](pipeline/03_adapter/README.md) | [Generation and training checks](../tests/test_eigen_adapter.py) rebuild dense weights. |

## Qwen phase summary

From `THOUGHT/LAB`, set `MODEL` to the local folder with `model-*.safetensors`
shards and `OUT` to a fresh managed Scratch destination outside the model folder.
The CPU distiller writes `eigenbuddy_distilled.holo.npz` and
`eigenbuddy_distilled.json`. It refuses to replace either file.

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$PY" -IB EIGEN_HOLO/holo/weights/pipeline/01_distill/distill_qwen.py --model "$MODEL" --out "$OUT" --k 128
```

The [historical 34,212× comparison](../../eigen_buddy/ROADMAP.md) used 1.6 MB
of phase summaries from 143 matrices against the entire model. These summaries
omit the singular vectors needed to reconstruct weights.

## Evaluate the right quantity

- **MERA.** The [27B report](pipeline/02_wormhole/REPORT.md) gives 0.862 for
  `gate_proj` and 0.889 for `q_proj` after residual correction. These scores
  measure the left factor `U`. The [dated evidence](../HOLO_HISTORY.md#dated-evidence)
  separates factor, weight and next-token scores. Use the
  [benchmark](../analysis/bench_compare.py) with an independent `--teacher`
  for projection error alongside held-out token scores. The
  [memory hierarchy](pipeline/02_wormhole/12_memory_hierarchy.py) has separate
  [tests for borrowed buffers](../tests/test_memory_hierarchy.py).
- **04 · Flat Qwen.** [Layer corrections](pipeline/04_inference/run_calibrate.py)
  and [projection adapters](pipeline/04_inference/run_calibrate2.py) feed
  [eval_corrected.py](pipeline/04_inference/eval_corrected.py) via
  `--corrections` and `--adapters` respectively. An existing adapter file takes
  priority. Pass `--adapters ""` to evaluate layer corrections alone.
  The [August 2026 log](docs/LAB_HISTORY.md) records the
  [phase controls](pipeline/04_inference/b8_freshness4.py)
  and [expert replay audit](pipeline/04_inference/moe8_audit.py). The measured
  Q8 expert results support selective residency, with substantial error from
  low-rank reconstruction.
- **05 · Separate validation experiments.** Follow the
  [GPT-2 phase report](pipeline/05_validate/phase/PHASE_REPORT.md),
  [adapter sweeps](pipeline/05_validate/sweeps/sweep.py) or
  [Gemma cache trials](pipeline/05_validate/gemma/FINAL_REPORT.md) for those
  models. Some scripts fetch checkpoints or write beside the source.

## Locations and ownership

Keep checkpoints external and pass fresh Scratch outputs explicitly. The
[recorded paths](config/paths.json) include historical mount points and a
988-byte residual stub. [MERA paths](pipeline/02_wormhole/_paths.py) use
`THOUGHT_MODELS_DIR`. Some early scripts still hard-code Windows drives.
The [GGUF prototype](pipeline/01_distill/distill_gguf_catalytic.py) casts
quantized bytes directly, so its output cannot establish dequantized fidelity.

Edit MERA algorithms in [02_wormhole](pipeline/02_wormhole/).
The [CAT_CAS entry points](../../../CAT_CAS/4_holographic/33_mera_compression/)
delegate here, as checked by the [paired tests](../../../CAT_CAS/tests/test_mera_pairs.py).
For provenance, see the [original import manifest](MANIFEST.md) and
[native pointer record](native/DEDUPE_REPORT.md). For current paths, see the
[HOLO file index](../FILES.md).
