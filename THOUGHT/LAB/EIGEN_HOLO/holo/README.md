# HOLO

Identify the producer and stored fields before loading a file — or run the
unified `.holo` v5 (`HFS5`) container & cross-format inspector CLI, which
detects, verifies, and bridges all `.holo` formats across the Lab.

| Task | Start here |
| --- | --- |
| Use the unified `.holo` v5 (`HFS5`) container, full-tree Merkle audit, zero-copy 4K tensors, generation DAG, `SVD`/`MERA`/`BF16-palette` codecs, zero-AVX C11 accelerator, `compact()`, or cross-format CLI | [Unified `.holo` v5 (`HFS5`) spec](container/HOLO_SPEC_V5.md) · [Layout & tier map](LAYOUT_MAP.md) · [Deep accounting & real-corpus benchmarks](ACCOUNTING_REPORT.md) · [Runtime](container/holo_v5.py) · [Codecs](container/codecs_v5.py) · [Universal bridge](container/universal.py) |
| Identify factors, phase summaries, rotations or residuals | [Weights and readers](weights/README.md) |
| Run calibration, correction or inference | [Model experiments](pipeline/README.md) |
| Project a local model with Eigen Buddy | [Adapter commands](weights/pipeline/03_adapter/README.md) and [codec](../eigen_buddy/_lib/alignment/eigen_compress.py) |
| Test whether phase helps KV compression | [GPT-2 generation, layer scores and commands](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| Render an image | [PCA and sparse Fourier readers](compression/image/README.md) |
| Investigate older image, audio or language experiments | [Compression guide](compression/docs/README.md) |
| Locate a former native copy | [Verified CAT_CAS pointers](weights/native/DEDUPE_REPORT.md) |

## Two numberings

See [LAYOUT_MAP.md](LAYOUT_MAP.md) for the three-tier architecture (`container/`
Tier-1 active infrastructure vs legacy `pipeline/` and `weights/pipeline/`
Tier-2 experiments vs `compression/` Tier-3 history) and the exact side-by-side
mapping of `pipeline/01..05` against `weights/pipeline/01..05`. Use full paths
when referencing legacy scripts.

## Evidence

The [December 13, 2026 GPT-2 check](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation)
saved 49.4% of persistent K/V bytes by compressing layers 6–11 at rank 9.
Perplexity rose from 145.55 to 201.64. In the separate all-layer rank-9
test, adding phase loss raised perplexity from 746.48 to 746.73.

On 2026-12-12 the [Qwen2.5-0.5B evaluation](analysis/qwen_05b_rank128.json)
recorded 192 correct next tokens out of 494 for the original and zero for each
of three rank-128 variants. The [dated evidence](EVIDENCE.md#dated-evidence)
separates that result from layer reconstruction and image quality.
[Offline tests](tests/) cover individual implementations.

[File catalog](FILES.md) · [Family overview](../README.md)
