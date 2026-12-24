# HOLO Deep Accounting, Real-Corpus Benchmarks & Retirement Audit

[HOLO guide](README.md) · [Layout & tier map](LAYOUT_MAP.md) · [Unified `.holo` v5 (`HFS5`) spec](container/HOLO_SPEC_V5.md) · [HOLO evidence](EVIDENCE.md) · [File catalog](FILES.md)

Research-Gate: diagnostic forensic accounting of `EIGEN_HOLO/holo/` and measured real-corpus `HFS5` infrastructure benchmarks (`LAW/CONTRACTS/_runs/_tmp/holo_v5_bench/`); read-only across all peer directories (`CAT_CAS/`, `catos/v4/`, `Neo3000/`, `FORMALGEN/`); approved retirement (`R1 + R2 + R3`, `12` files / `10.69 MiB`) moved to managed recoverable trash with SHA-256 manifest; no hardware-speedup or complexity-wall claim.

---

## 1. Directory & Byte-Size Accounting (`EIGEN_HOLO/holo/`)

Full census across `EIGEN_HOLO/holo/` prior to this report (**`302` files, `16,109,687` bytes = `15.36 MiB`**):

| Directory | Tier | Files | Bytes | MiB | Share | Tested | Code-only | Doc-only / Zero-ref |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compression/` | Tier 3 (History) | 87 | 7,636,639 | 7.28 | 47.4% | 19 | 14 | 54 |
| `models/` | Orphaned asset | 2 | 6,367,947 | 6.07 | 39.5% | 0* | 0* | 2* |
| `weights/` | Tier 2 (Legacy) | 136 | 1,377,482 | 1.31 | 8.6% | 70 | 18 | 48 |
| `tests/` | Test suite | 25 | 219,775 | 0.21 | 1.4% | — | — | — |
| `container/` | **Tier 1 (`HFS5`)** | 11 | 177,041 | 0.17 | 1.1% | 11 | — | — |
| `.` (root guides) | Navigation/docs | 7 | 112,829 | 0.11 | 0.7% | — | — | — |
| `docs/` | Tier 3 (History) | 6 | 84,745 | 0.08 | 0.5% | 0 | 0 | 6 |
| `pipeline/` | Tier 2 (Legacy) | 19 | 74,977 | 0.07 | 0.5% | 13 | 0 | 6 |
| `analysis/` | Tier 2 (Legacy) | 5 | 29,310 | 0.03 | 0.2% | 2 | 0 | 3 |
| `_archive/` | Superseded | 4 | 28,942 | 0.03 | 0.2% | 0 | 0 | 4 |
| **Total** | | **302** | **16,109,687** | **15.36** | **100.0%** | | | |

*\*Exact path-verified status: generic basename scanners match `tokenizer.json`, but exact path inspection confirms **zero** tests or live code load `EIGEN_HOLO/holo/models/` (see Section 2).*

**Headline finding:** **`86.9%`** of the entire `EIGEN_HOLO/holo/` byte footprint sits in just two folders (`compression/` + `models/`), and **`69.4%` (`10.66 MiB` / `11,181,591` bytes)** is redundant or orphaned tokenizer JSON/BPE copies with **zero live code or test callers**.

---

## 2. Cryptographic & Semantic Duplicate Audit

### 2.1 Exact SHA-256 Byte-Identical Duplicates (`2` groups)

| SHA-256 Prefix | Size | Paths | Verdict |
| --- | ---: | --- | --- |
| `1ce1664773c5` | 456,318 B | `compression/models/compressed_gpt2/merges.txt` · `compression/models/gpt2/merges.txt` | **Redundant duplicate.** `compression/models/gpt2/` is the canonical bundle referenced by `weights/pipeline/05_validate/sweeps/sweep.py:69` and `EIGEN_HOLO/README.md:44`. |
| `331e9d7a634c` | 458 B | `analysis/bench_safe.py` · `tests/test_patcher.py` | **Test-pinned alias.** Both module paths are explicitly imported and asserted by `tests/test_inference_benchmark.py:191`. Keep unless test suite is explicitly pruned. |

### 2.2 Semantic Duplicates & Orphaned Large Assets (Path-Verified)

1. **`compression/models/compressed_gpt2/` (`4,830,921` B = `4.61 MiB`, 7 files):**
   - Contains **no model weights** — only a redundant GPT-2 tokenizer copy plus `compression_stats.json` (`17,367` B, the sole unique historical metric file).
   - Verified semantic equality against canonical `compression/models/gpt2/`:
     - `merges.txt` (`456,318` B): **exact SHA-256 match** (`1ce1664773c5...`).
     - `vocab.json` (`798,156` B vs `999,186` B): **`dict` equality `True`** (all `50,257` tokens identical; compact vs indented JSON).
     - `tokenizer.json` (`3,557,680` B): **`model.vocab` equality `True`** (same `50,257` GPT-2 tokens in fast-tokenizer JSON).
     - `config.json` (`852` B vs `880` B): identical GPT-2 architecture (`n_layer=12`, `n_embd=768`, `vocab_size=50257`; differs only in `transformers_version` `4.57.3` vs `4.52.4`).
   - **Callers:** **0 tests** and **0 live code paths** load `compression/models/compressed_gpt2/` (only two CLI docstring examples in `weights/pipeline/03_adapter/spectral_llm.py:14-15`).
2. **`models/tokenizer.json` + `models/tokenizer_config.json` (`6,367,947` B = `6.07 MiB`, 2 files):**
   - DeepSeek 128k BPE fast tokenizer (`vocab_len=128,000`, `added_tokens=1,283`, `<｜begin▁of▁sentence｜>`) parked without weights or `config.json`.
   - **Callers:** **0 tests**. The single path mention (`weights/pipeline/02_wormhole/14_self_contained.py:224-230`) checks `list(md.glob('*.safetensors')) or (md / 'config.json').exists()` — which evaluates `False` on `holo/models/`, so even that legacy script skips it.
3. **Test-Pinned Legacy Alias Wrappers (DO NOT delete silently):**
   - `analysis/bench_safe.py`, `tests/test_patcher.py`, `tests/test_cal.py`, `pipeline/05_inference/corrected_inference.py`, `pipeline/03_wormhole/mtp_infer.py` are explicitly imported by `tests/test_inference_benchmark.py:191-192`.
   - `analysis/k_sweep.py`, `pipeline/01_distill/{extract_aux,pre_extract_ffn}.py`, `pipeline/04_calibrate/residual_correct.py` are explicitly imported by `tests/test_deepseek_preprocessing.py` and `tests/test_wormhole_reconstruction.py:472`.
4. **Other Notable Historical Artifacts (Low-Byte, Retained by Default):**
   - `compression/llm_spectral/phase/plv_matrix.json` (`541,514` B) — referenced by `PHASE_REPORT.md:281`.
   - `compression/llm_spectral/auto_feedback/facts.db` (`253,952` B, SQLite: `60` triples, `15` docs) — loaded by `facts_cassette.py:100`.
   - `weights/native/CANONICAL_POINTERS.json` (`192,134` B, `431` CAT_CAS SHA-256 pointers) — **mandatory invariant** checked by `EIGEN_HOLO/test_navigation.py`.
   - `_archive/` (`28,942` B, `4` files) — `0` code callers, `0` test callers.

---

## 3. Python Hygiene Accounting (`202` `.py` Files)

- **Syntax / AST parse (`202` `.py` files):** **`0` syntax errors**.
- **Tier-1 `container/` + `tests/`:** **`0` non-ASCII bytes**, `py_compile -B -O -W error` clean, `15/15` `pytest -W error` (`0` warnings).
- **Tier-2 / Tier-3 legacy `.py` files:** **`60` files** contain historical non-ASCII UTF-8 punctuation/math symbols in comments/print strings (`—` x 127, `→` x 34, `×` x 30, `²` x 11, Greek letters, plus `1` functional GPT-2 BPE `Ġ` literal). Left untouched in Phase 4 to avoid unrequested diff churn on frozen historical experiments; all new or edited `.py`/`.c` files remain strictly 7-bit ASCII.

---

## 4. Real Large-Scale `HFS5` Benchmarks & Fixes Landed in Phase 4

All scratch containers were generated under managed disk-backed scratch (`LAW/CONTRACTS/_runs/_tmp/holo_v5_bench/`) and deleted after capturing JSON receipts (`bench_a_v14_all863.json`, `bench_b_bf16.json`).

### 4.1 Scale Bottlenecks Caught & Fixed During Stress Testing

1. **Pre-compressed block staging (`holo_v5.py:_stage_block`):** Compressing `BLOCK_CODEC_ZLIB` blocks once at stage time instead of buffering uncompressed bytes until `commit()` kept peak RSS at `~450-503 MiB` while ingesting `1,159.74 MiB` of raw JSON in a single commit and eliminated duplicate SHA-256 + zlib passes.
2. **Exact `raw_bytes` geometry preservation & collision-free `import_v14_into_v5()` (`holo_v5.py`, `universal.py`):** Passing verified source UTF-8 JSON bytes into `add_geometry(..., raw_bytes=...)` avoided re-running `json.dumps(sort_keys=True)` over `1.216 GB` of coordinates (**`72.43 s -> 53.61 s`**, **`1.35x` faster**), preserved **byte-for-byte original file SHA-256**, fixed nested-directory `geo_id` collisions via relative POSIX paths, and capped summary snippets to `512` chars.
3. **Zero-copy `memoryview` RAW verification in `full_audit()` (`holo_v5.py:_verify_ref_on_mm`):** Hashes uncompressed 4K/64B blocks directly off `mmap` without copying tensor buffers to Python heap.
4. **Zero-recompression `HoloDriveV5.compact()` (`holo_v5.py:compact`):** Copies already-verified compressed `HBLK` payloads directly from `src._mm` into the compacted container instead of decompressing, JSON-parsing, re-serializing, and re-compressing every geometry — cutting full-corpus compaction from **`59.03 s` down to `6.28 s` (`9.4x` speedup)** while preserving exact source SHA-256 and still enforcing fail-closed `full_audit=True` both before and after compaction.

### 4.2 Benchmark A — Full Real Lab `v1.4.0` `.holo` Corpus (`863` Files, `1.216 GB`)

All `863` live `CAT_CAS_HOLO_GEOMETRY` v1.4.0 `.holo` files across `THOUGHT/LAB/CAT_CAS/` (`863` unique SHA-256s, `0` exact byte duplicates, min `1.5 KB`, p50 `77 KB`, p90 `4.94 MB`, max `20.84 MB` `predict59_1.holo`; `29` non-v1.4.0 `.holo` files cleanly skipped):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Raw corpus size (`863` JSON files) | `1,216,073,137` B (`1,159.74 MiB`) | Untouched read-only in `CAT_CAS/` |
| Single Merkle-sealed `HFS5` drive | **`162,936,512` B (`155.39 MiB`)** | **`7.4635x` compression (`86.60%` space saved — `1.00 GiB` reclaimed)** |
| Ingest + index + commit time | **`53.61 s`** (down from `72.43 s`) | `1.35x` speedup via `raw_bytes`; peak RSS `503.2 MiB` |
| Cold `HoloDriveV5.mount()` | **`28.09 ms`** | `863` geometries + `863` searchable pages; `0` geometry bytes copied |
| `query()` hybrid (cold / warm persisted index) | **`7.16 ms` / `4.75 ms`** | C11 zero-AVX `T^128` + IDF; top hit `predict59_1.holo` (`0.9928`) |
| `query()` IDF-only (warm index) | **`0.20 ms`** | `200` microseconds across `863` indexed geometries |
| Largest (`20.84 MB`) geometry round-trip | **`371.7 ms`**, `exact_json = True` | **`exact_source_sha256_match = True`** (byte-for-byte verbatim!) |
| Exhaustive `full_audit()` (`2,593` blocks) | **`2.03 s`** (`ok = True`) | `~599 MB/s` uncompressed SHA-256 verification throughput |
| `O(delta)` 1-page incremental commit | **`80.30 ms`**, **`+219,072` B** | Appends `0.13%` of drive size instead of rewriting `155.39 MiB` |
| `HoloDriveV5.compact(keep_generations=[2])` | **`6.28 s`** (down from `59.03 s`) | **`9.4x` speedup**; reclaims `219,264` B; preserves exact source SHA-256; pre+post `full_audit = True` |

### 4.3 Benchmark B — Calibrated `HOLO_ARITHMETIC` BF16 Palette Slice (`1024 x 3584` = `3,670,016` Weights)

Calibrated to NEO's `HOLO_ARITHMETIC.md` `Qwen3.5-0.8B` `blk.12.ffn_down.weight` distribution (`3,670,016` BF16 weights, `7,340,032` B = `7.00 MiB` raw, `26` exponents in `[98, 124]`, entropy `2.5419` bits, `1,024` independent row groups):

| Metric | Measured Result | Honest Interpretation |
| --- | --- | --- |
| Pack + commit time (`2,052` HFS5 blocks) | **`1.111 s`** | Per-group SHA-256 + palette + `source_raw_sha256` pinned |
| Encoded palette payload | **`5,086,415` B (`11.0875 bits/weight`)** | **`1.4431x`** lossless vs raw BF16 (matches NEO `11.0903` bits/weight budget) |
| Full sealed `HFS5` file (incl. 64B headers + manifest) | **`5,415,488` B (`5.16 MiB`)** | **`1.3554x`** lossless container ratio |
| Cold `mount()` / `full_audit()` (`2,052` blocks) | **`23.28 ms` / `25.67 ms`** | `mmap_backed = True`, `stream_rss_delta = 0.0 MiB` across all `1,024` groups |
| C11 zero-AVX direct-product matvec (verify / no-reverify) | **`40.25 ms` / `34.90 ms`** | Exact `uint32` bit-for-bit match vs IEEE-754 left-to-right scalar ref (`0 / 3,670,016` fallback reconstructions) |
| NumPy OpenBLAS FP32 SIMD matvec (baseline) | **`6.70 ms`** | **Honest negative speed boundary:** scalar zero-AVX C11 is `~5.2x` slower than hardware SIMD BLAS (consistent with NEO `OP234`); advantage is exact arithmetic parity + `1.36x-1.44x` lossless storage + `0.0 MiB` streaming RSS, NOT CPU FLOP speed |

---

## 5. Executed Retirement / Recoverable Trash Ledger (Approved `R1 + R2 + R3`)

Following explicit owner approval, all **`12` approved files (`11,210,533` B = `10.69 MiB`, `69.6%` of the pre-cleanup `holo/` footprint)** were moved to managed disk-backed recoverable trash (`LAW/CONTRACTS/_runs/_tmp/recoverable_trash/holo_phase4_retirement_20261224/` with full SHA-256 `TRASH_MANIFEST.json`), reducing `EIGEN_HOLO/holo/` from **`15.36 MiB` (`302` files)** down to **`~4.69 MiB` (`291` files)** with zero broken tests or navigation links:

| Option | Target Paths | Files | Reclaimed | Status & Test Impact |
| --- | --- | ---: | ---: | --- |
| **R1** | `compression/models/compressed_gpt2/{tokenizer.json,vocab.json,merges.txt,config.json,tokenizer_config.json,special_tokens_map.json}` *(kept `compression_stats.json` `17 KB`)* | 6 | **`4.59 MiB`** (`4,813,644` B) | **Retired to recoverable trash** (`0` test/code impact) |
| **R2** | `models/tokenizer.json`, `models/tokenizer_config.json` | 2 | **`6.07 MiB`** (`6,367,947` B) | **Retired to recoverable trash** (`0` test/code impact) |
| **R3** | `_archive/archives/{eigen_layer_mapping.py,holographic_text_generator.py}`, `_archive/deprecated/{_autotune.py,superconducting_cavity.py}` | 4 | **`28.3 KiB`** (`28,942` B) | **Retired to recoverable trash** (`0` test/code impact) |
| **Total retired** | `R1 + R2 + R3` | **12** | **`10.69 MiB` (`69.6%`!)** | **`271/271` `holo/tests/` + `test_navigation.py` green** |
| **Kept intact** | `compression/models/gpt2/` (`1.39 MiB`), `weights/native/CANONICAL_POINTERS.json` (`192 KB`), all test-pinned aliases (`analysis/`, `pipeline/`, `tests/`), all Tier-2/Tier-3 study records (`plv_matrix.json`, `facts.db`, reports) | 291 | `0` B | Preserves full Lab reproducibility, `431` CAT_CAS pointers, and `271/271` tests |
