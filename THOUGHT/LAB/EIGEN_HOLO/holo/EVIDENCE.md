# HOLO evidence

Research-Gate: diagnostic HOLO evidence index and container verification timeline; no optimization, no gate promotion, and no complexity-wall crossing claimed.

## Start here

Use this page for measured results and working entry points. The
[format history](HOLO_HISTORY.md#format-history) preserves the June 2026 design essay.

Use the [HOLO guide](README.md) for current commands. Several readers share
the `.holo` suffix. Identify the producer and the fields before choosing a loader.

| Goal | Implementation | Verification |
| --- | --- | --- |
| Inspect image spectra and choose a rank | [Image codec](compression/image/holo_core.py) | [Rank recovery and rate sensitivity](compression/image/test_holo_math.py) |
| Read patch coefficients or sparse Fourier modes | [Image formats](compression/image/README.md) | [Topology signature and sampling](compression/docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md) |
| Summarize Qwen attention spectra | [Phase grating distiller](weights/pipeline/01_distill/distill_qwen.py) | [Synthetic shards](tests/test_distill_qwen.py) |
| Reconstruct and generate from an Eigen Buddy archive | [Model adapter](weights/pipeline/03_adapter/README.md) | [Offline generation and checkpoint tests](tests/test_eigen_adapter.py) |
| Inspect layer factors, rotations and residuals | [Wormhole loader](weights/pipeline/02_wormhole/_wormhole_loader.py) | [Reconstruction tests](tests/test_wormhole_reconstruction.py) |
| Check GPT-2 compression | [Cache and generation](weights/pipeline/05_validate/phase/gpt2_generation.py) | [Held-out scores and next steps](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| Compare Gemma hooks | [Shared loader and projection capture](weights/lib/gemma.py) | [Original report and limitations](weights/pipeline/05_validate/gemma/FINAL_REPORT.md) and [offline checks](tests/test_gemma.py) |
| Compare next-token predictions | [Inference benchmark](analysis/bench_compare.py) | [Qwen2.5-0.5B rank-128 results](analysis/qwen_05b_rank128.json) |

The [weights guide](weights/README.md) distinguishes these formats and points to
the external inputs. The [Eigen Buddy report](../eigen_buddy/FINAL_REPORT.md)
links the shared projection code and the original research.

## Dated evidence

The experiments answer different questions. File size measures storage.
Reconstructing a basis is one step toward recovering a weight matrix. To
check the whole model, compare its predictions on the same held-out inputs.
Dates below come from the linked records unless marked as Git dates.

| Date | What the evidence supports |
| --- | --- |
| 2026-01-10 | [Image vector quantization](compression/image/results/REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md) produced 72 KB at 29.3 dB PSNR or 134 KB at 30.2 dB on one 2,165 KB JPEG. The 30× and 16× ratios compare bytes. The study did not match JPEG quality. |
| 2026-05-16 to 2026-05-18 | [GPT-2 projections](compression/docs/FINAL_REPORT.md#3-line-1-llm-spectral-compression) reduced 768 coordinates to 9 and produced poor text. [Adapter sweeps](compression/llm_spectral/sweeps/SWEEP_REPORT.md) measured attention cosine and [feedback runs](compression/llm_spectral/auto_feedback/IMPL_REPORT.md) measured perplexity. The 85× width ratio establishes neither whole-model savings nor preserved generation quality. |
| 2026-05-17 | [Gemma](weights/pipeline/05_validate/gemma/GAMMA_REPORT.md) recorded 40% accuracy before in-place projection hooks and 0% after. The [separate eight-prompt run](weights/pipeline/05_validate/gemma/FINAL_REPORT.md) saved its last compressed score as the baseline. Its JSON cannot establish the original score. |
| 2026-05-20 | The [math tests](compression/docs/HOLO_MATH_TEST_REPORT.md) recovered rank 4 on synthetic data. On another fixed spectrum the preferred rank fell from 6 to 2 to 1 as storage cost rose. Effective dimension describes the spectrum. Rank selection also depends on the policy. |
| 2026-05-23 | The [DeepSeek engine report](docs/ENGINE_REPORT.md) recorded a 43-layer pass with shared feed-forward weights. Routed experts were missing. Token diversity and pass timing alone leave language quality open. |
| 2026-05-28 (Git `65deecbf`) | The [topology experiment](compression/docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md) stored sparse complex Fourier modes. Its 10.6× at 65,536 modes compares against raw RGB. Its baseline differs from the JPEG study. |
| 2026-08-03 | The [Qwen 27B log](weights/docs/LAB_HISTORY.md) distinguishes [rotation scores](weights/pipeline/02_wormhole/REPORT.md) of 0.84–0.89 on selected left singular vectors from 0.34–0.57 cosine on reconstructed weights at rank 256. The 64-layer test missed the top token. |
| 2026-08-04 to 2026-08-05 | In the [same log](weights/docs/LAB_HISTORY.md), the corrected B8 phase experiment showed no consistent advantage over controls. A separate routed-expert audit on a Q8 Qwen checkpoint found 0.731 output cosine at rank 128 across 848 clean samples. |
| 2026-12-12 | [Qwen2.5-0.5B on CPU](analysis/qwen_05b_rank128.json) scored 192/494 next tokens correct on the extended set. The rank-128 `compressed`, `autotuned` and `mtp` variants each scored 0/494. Better scores on isolated projections did not carry through the full model. |
| 2026-12-13 (Git `ebfc962e`) | A [tiny GPT-2 round trip](tests/test_eigen_adapter.py) checks generation after dense reconstruction. The [Qwen shard test](tests/test_distill_qwen.py) checks a separate phase summary that omits the factors needed for generation. |
| 2026-12-13 | [B7](tests/test_b7_controls.py), [B8 transport](tests/test_b8_transport.py) and [freshness](tests/test_phase_probes.py) CPU checks cover corrected controls. The historical B8-fresh3 wiring error of 0.39 compared different tokens and baselines. The revised identity checks decoder algebra only. The August 4B results have not been rerun. |
| 2026-12-13 | [GPT-2 phase checks](weights/pipeline/05_validate/phase/PHASE_REPORT.md) compared three seeds across 118 separate prompts. A phase weight of 0.001 improved rank-9 attention cosine by 0.000267 and reduced rank-3 cosine by 0.000117. The May loss call disabled its penalty. |
| 2026-12-13 | [Full GPT-2 generation](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) exposed repeated newlines with trained adapters at ranks 9 and 3. Rank 9 on only the last six layers saved 49.4% of persistent K/V bytes but raised perplexity from 145.55 to 201.64. The [next experiment](weights/pipeline/05_validate/phase/PHASE_REPORT.md#if-we-resume) is paused. |
| 2026-12-13 | The [Gemma trainer](compression/llm_spectral/gemma/adapters/ADAPTER_REPORT.md) captured queries twice per prompt. Treat its 22 historical adapter rows as provisional. The shared collector now checks pairing, and both generation probes keep their baseline separate. No new model scores were measured. |
| 2026-12-24 | [Unified `.holo` v5 (`HFS5`) container](container/HOLO_SPEC_V5.md), [unified codecs](container/codecs_v5.py), [zero-AVX C11 accelerator](container/hfs5_accel.c), [cross-format CLI](container/cli.py), and [deep accounting & real-corpus benchmarks](ACCOUNTING_REPORT.md) scanned all `892` `.holo` files (`1.216 GB`) across `THOUGHT/LAB/` with `0` errors (`863` `catcas_geometry_v14`, `20` `catcas_audio_holo`, `9` `catcas_phase_prog`), packed all `863` real Lab `v1.4.0` files (`1,159.74 MiB`) into a single Merkle-sealed `155.39 MiB` `HFS5` drive (`7.46x` lossless compression, `28.09 ms` cold mount, `4.75 ms` hybrid / `0.20 ms` IDF query, `2.03 s` `full_audit()` on `2,593` blocks, `6.28 s` zero-recompression `compact()` down from `59.03 s`), benchmarked a `3,670,016`-weight (`1024 x 3584`) `HOLO_ARITHMETIC` BF16 palette slice (`11.0875 bits/weight`, `0.0 MiB` streaming delta, exact `uint32` bit-for-bit FP32 direct-product dot with `0` fallbacks at `34.90 ms` vs `6.70 ms` OpenBLAS SIMD), and passed `15/15` adversarial checks (`0` warnings) across [test_holo_v5_container.py](tests/test_holo_v5_container.py) and [test_holo_v5_codecs_and_accel.py](tests/test_holo_v5_codecs_and_accel.py). Software container & arithmetic parity only; no hardware-speedup, physical restoration, or complexity-wall claim. |
