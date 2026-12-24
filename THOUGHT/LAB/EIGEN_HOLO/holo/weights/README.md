# HOLO weights

> **Tier-2 legacy weight formats:** For new unified `.holo` v5 (`HFS5`) storage, zero-copy 4K `SVD`/`MERA`/`BF16-palette` codecs, and cross-format CLI, start with [LAYOUT_MAP.md](../LAYOUT_MAP.md) and [HOLO_SPEC_V5.md](../container/HOLO_SPEC_V5.md).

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
| Packed `wormhole_v1` with numeric layer IDs and `.res_q`, `.res_scale`, `.res_shape` | [02 · Packed codec](pipeline/02_wormhole/run_wormhole.py) | `load_packed_wormhole(path)` rebuilds flat v1 factors on CPU. [Round-trip checks](../tests/test_packed_wormhole.py) cover quantized residuals and malformed records. |
| Eigen Buddy `model.eigen` plus config and tokenizer | [03 · Adapter commands](pipeline/03_adapter/README.md) | [Generation and training checks](../tests/test_eigen_adapter.py) rebuild dense weights. |

The two exact Qwen distillers, cavity probes and MERA compression share
[thin SVD](../../low_rank.py). The [expert sweep](pipeline/02_wormhole/_k_sweep.py)
reuses one decomposition per matrix across ranks. Its endpoint score compares
the layer 42 basis with its projection into the layer 0 subspace. Measure
generation quality separately.

## B7 and B8 phase probes

The [shared inputs and stage math](pipeline/04_inference/_phase_probe.py) need
a local indexed Qwen3.5-4B checkpoint and its flat v1 factors. Pass
`--model-dir` and `--holo` or set `THOUGHT_QWEN_4B_DIR` and
`THOUGHT_QWEN_4B_HOLO`. Use `--device cpu` to force CPU execution and
`--seed` to repeat a control. Help works without weights.

| Question | Start here |
| --- | --- |
| Does the phase carry information beyond magnitude or support? | [B7 purification](pipeline/04_inference/b7_purify.py) isolates these sources. [B7 reference](pipeline/04_inference/b7_refcheck.py) compares post-MLP states to native prefill. |
| Does a fresh phase improve the immediate output? | [B8 freshness 4](pipeline/04_inference/b8_freshness4.py) scores local outputs. [Versions 1–3](pipeline/04_inference/b8_freshness.py) retain historical suffix diagnostics. |
| Does real frame replacement help? | [B8 frame](pipeline/04_inference/b8_frame.py) stays on the real trajectory. The manual probes use FP32 with RMS epsilon `1e-5`. Native prefill uses the embedding dtype and `1e-6`. |
| Does a packet survive transport? | [B8-min](pipeline/04_inference/b8min_transport.py) uses the polar factor of `current.T @ previous` and preserves the unframed output. [Additive B8](pipeline/04_inference/b8_transport.py) keeps the historical reverse direction for comparison. |

B8 extracts after layer 3 and tests mixer and MLP stages 08–15. The first
prompt borrows from the last. Short donors repeat their final token.
See the [dated evidence](../EVIDENCE.md#dated-evidence) before citing old scores.

## Decode a packed cassette

From the Lab, supply a packed file and a new path in managed Scratch.

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$PY" -IB EIGEN_HOLO/holo/weights/pipeline/02_wormhole/run_wormhole.py --decode --input "$PACKED" --output "$NEW_FLAT"
```

Decoding uses the anchor, successive rotations, 2-bit residuals and shared
right factor. Compression is lossy. No checkpoint is needed to decode.
Use the separate MERA reader for `.L<number>` keys.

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
  measure the left factor `U`. The [dated evidence](../EVIDENCE.md#dated-evidence)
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
  models. The [Gemma loader](lib/gemma.py) can fetch the checkpoint when
  launched. New Gemma reports go to fresh files under `holo/gemma/` in
  the Lab output root. The [adapter summary](../compression/llm_spectral/gemma/adapters/test_generation.py)
  accepts a report path and defaults to the historical May results.

## Locations and ownership

Keep checkpoints external and pass fresh Scratch outputs explicitly. The
[recorded paths](config/paths.json) include historical mount points and a
988-byte residual stub. [MERA paths](pipeline/02_wormhole/_paths.py) use
`THOUGHT_MODELS_DIR`. Override individual inputs with `THOUGHT_QWEN_27B_DIR`,
`THOUGHT_GGUF_PATH` (Qwen MTP), `THOUGHT_DEEPSEEK_DIR`, `THOUGHT_GEMMA_GGUF`,
`THOUGHT_LFM_GGUF` or `THOUGHT_QWEN_35B_GGUF`.

The [shared distillation code](lib/distillation.py) separates writers under
`holo/<script name>/` in the Lab output root. Set `THOUGHT_OUTPUT_DIR` to the
same fresh managed folder for related commands. Flat Qwen readers prefer
`holo/run_distill/qwen_27b_k256.holo`, then the historical file under
`weights/output/`. For a custom writer destination pass `--input` to the
packer or `--holo` to the engine.

For catalytic or MTP factors, set `THOUGHT_CATALYTIC_27B` or `THOUGHT_MTP_27B`
to select a specific file. Otherwise an existing file in the configured model
store wins. Next come generated outputs (`distill_catalytic` before
`distill_flash` for catalytic factors), then the legacy location.
The [path tests](../tests/test_distillation.py) cover these routes.

The [GGUF prototype](pipeline/01_distill/distill_gguf_catalytic.py) casts
quantized bytes directly, so its output cannot establish dequantized fidelity.

Edit MERA algorithms in [02_wormhole](pipeline/02_wormhole/).
The [CAT_CAS entry points](../../../CAT_CAS/4_holographic/33_mera_compression/)
delegate here, as checked by the [paired tests](../../../CAT_CAS/tests/test_mera_pairs.py).
For provenance, see the [original import manifest](MANIFEST.md) and
[native pointer record](native/DEDUPE_REPORT.md). For current paths, see the
[HOLO file index](../FILES.md).
