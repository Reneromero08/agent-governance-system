# HOLO Directory & Tier Layout Map

[HOLO guide](README.md) · [Unified `.holo` v5 (`HFS5`) spec](container/HOLO_SPEC_V5.md) · [Deep accounting & benchmarks](ACCOUNTING_REPORT.md) · [HOLO evidence](EVIDENCE.md) · [File catalog](FILES.md) · [Family overview](../README.md)

Research-Gate: diagnostic architectural layout map resolving legacy folder overlaps inside `EIGEN_HOLO/holo/`; preserves all historical experiments, tests, and canonical pointers without breaking callers.

---

## 1. Three-Tier Architecture of `EIGEN_HOLO/holo/`

To eliminate confusion between active `.holo` infrastructure and historical 2026 compression experiments, `EIGEN_HOLO/holo/` is organized into three explicit tiers:

| Tier | Path | Role | Status |
| --- | --- | --- | --- |
| **Tier 1 — Active Unified `.holo` v5 (`HFS5`) Infrastructure** | [`container/`](container/HOLO_SPEC_V5.md) | Single canonical `.holo` container (`spec_v5.py`, `holo_v5.py`), zero-AVX C11 accelerator (`hfs5_accel.c`, `accel_v5.py`), unified weight codecs (`codecs_v5.py`: SVD `HoloLinear`, MERA, and NEO `HOLO_ARITHMETIC` BF16 palette direct-product), cross-format bridge (`universal.py`), and CLI (`cli.py`). | **Active primary infrastructure** (start all new `.holo` work here) |
| **Tier 2 — Legacy Model Experiments & Format-Specific Readers** | [`pipeline/`](pipeline/README.md) · [`weights/`](weights/README.md) · `analysis/` | Historical Qwen/DeepSeek/Gemma/GPT-2 calibration, wormhole, B7/B8 phase probes, and older standalone format readers (`flat v1`, `int8_dedup`, `MERA`, `wormhole_v1`, `model.eigen`). Kept intact for reproducibility and the `256` regression tests. | **Maintained compatibility / frozen experiments** (migrate new weight outputs into Tier-1 `HFS5` via `codecs_v5.py`) |
| **Tier 3 — Historical Compression Studies & Docs** | [`compression/`](compression/docs/README.md) · `docs/` | Early May–August 2026 image, audio, vector-quantization, and GPT-2/Gemma spectral compression prototypes (`former TINY_COMPRESS`). Redundant tokenizer copies and superseded `_archive/` prototypes retired in Phase 4 (see [ACCOUNTING_REPORT.md](ACCOUNTING_REPORT.md)). | **Historical record only** |

---

## 2. Resolving the Historical "Two Numberings"

Earlier refactors left two numbered trees (`pipeline/` vs `weights/pipeline/`) with colliding folder numbers (`01`..`05`). Use this side-by-side table whenever reading or tracing legacy code:

| Number | `pipeline/0X_*` (Task-level experiment wrappers) | `weights/pipeline/0X_*` (Format-level distillers, codecs & probes) | Tier-1 `HFS5` Replacement |
| --- | --- | --- | --- |
| **`01`** | `pipeline/01_distill/` — DeepSeek attention/aux/FFN wrapper entry points | `weights/pipeline/01_distill/` — Raw SVD distillers (`run_distill.py`, `distill_qwen.py`, `distill_0_5b_holo.py`, `distill_deepseek_flash_2.py`) | [`codecs_v5.py`](container/codecs_v5.py) (`put_svd_layer`, `put_bf16_palette_tensor`) |
| **`02`** | `pipeline/02_cavity/` — Qwen 0.5B phase-cavity probes | `weights/pipeline/02_wormhole/` — MERA/wormhole compressor, decoder, patcher, DeepSeek engines (`run_wormhole.py`, `7_modular_compress.py`, `15_temporal_calibration.py`) | [`codecs_v5.py`](container/codecs_v5.py) (`put_mera_cassette`, `decode_mera_layer_u`) |
| **`03`** | `pipeline/03_wormhole/` — MTP rank-one correction & combined cavity | `weights/pipeline/03_adapter/` — Eigen Buddy model projection adapters (`run_eigen.py`, `flat_llm_adapter.py`, `activation_compress.py`) | [`holo_v5.py`](container/holo_v5.py) (`put_state_dict`, `borrow_tensor`) |
| **`04`** | `pipeline/04_calibrate/` — Autotune & left-factor correction tape | `weights/pipeline/04_inference/` — Flat Qwen hybrid engine, B4–B8 phase probes, MoE audits | [`holo_v5.py`](container/holo_v5.py) + [`accel_v5.py`](container/accel_v5.py) |
| **`05`** | `pipeline/05_inference/` — DeepSeek `HolographicBrain` & Qwen 0.5B student | `weights/pipeline/05_validate/` — Held-out GPT-2 KV phase validation & Gemma probes | [`tests/test_holo_v5_container.py`](tests/test_holo_v5_container.py) · [`tests/test_holo_v5_codecs_and_accel.py`](tests/test_holo_v5_codecs_and_accel.py) |

---

## 3. Shared Cross-Lab `.holo` Interoperability

- **CatOS `HFS4` (`catos/v4/`):** Untouched read-only; inspect or losslessly upgrade any `HFS4` drive into `HFS5` via `import_hfs4_into_v5()` (including unpacking CatOS `weights_f32` brain slots into 4K-aligned zero-copy tensors).
- **Compass / Primon / LPN `CAT_CAS_HOLO_GEOMETRY` v1.4.0 (`863` files):** Untouched read-only; inspect, verify, or archive losslessly into searchable, compressed, Merkle-sealed `HFS5` via `import_v14_into_v5()`.
- **NEO `HOLO_ARITHMETIC` (`Neo3000/lab/HOLO_ARITHMETIC.md`):** Implemented natively inside [`codecs_v5.py`](container/codecs_v5.py) + zero-AVX [`hfs5_accel.c`](container/hfs5_accel.c) with pinned `source_raw_sha256` / `source_file_sha256`, per-group SHA-256 authentication, and explicitly counted IEEE-754 fallback parity.
