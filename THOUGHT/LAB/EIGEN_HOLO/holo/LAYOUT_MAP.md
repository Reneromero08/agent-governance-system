# HOLO Directory & Tier Layout Map

[HOLO guide](README.md) · [Unified `.holo` v5 (`HFS5`) spec](container/HOLO_SPEC_V5.md) · [Deep accounting & benchmarks](ACCOUNTING_REPORT.md) · [HOLO evidence](EVIDENCE.md) · [File catalog](FILES.md) · [Family overview](../README.md)

Research-Gate: diagnostic architectural layout map resolving legacy folder overlaps inside `EIGEN_HOLO/holo/`; preserves all historical experiments, tests, and canonical pointers without breaking callers.

---

## 1. Three-Tier Architecture of `EIGEN_HOLO/holo/`

To eliminate confusion between active `.holo` infrastructure and historical 2026 compression experiments, `EIGEN_HOLO/holo/` is organized into three explicit tiers:

| Tier | Path | Role | Status |
| --- | --- | --- | --- |
| **Tier 1 — Active Unified `.holo` v5 (`HFS5`) & True Holography Infrastructure** | [`container/`](container/HOLO_SPEC_V5.md) | Canonical `.holo` container (`spec_v5.py` Zlib/Zstd, `holo_v5.py` + public `export_verified_extents`, `records_v5.py`, `phase_v5.py`), Git-for-weights & cryptographic DAG merge (`git_weights_v5.py`), zero-JSON 4K-mmap binary CSR+SimHash index (`index_v5.py`), true complex holography, superposed adapter banks & Dimensional Shannon / Three-Regime EH-01/EH-04 entropy (`optics_v5.py`), native SPC `H(X) -> H(X|S)` conditional compression, Merkle-diff auto-sync & paged KV-cache (`spc_v5.py`), sharded `O(1)`-RAM local/HTTP-Range constellations & multi-file erasure (`constellation_v5.py`), Ed25519 proof-carrying Lean 4.37.1 envelopes (`proof_v5.py`), Phase-9 Primon/GRH character-orthogonal holography & `abc_rh_437` CAT(0)/Liouville/two-place adelic catalysis (`adelic_catalytic_v5.py`, `ABC_RH_CATALYTIC_BRIDGE.md`), freestanding zero-SIMD/AVX `CR0.WP` hardware-paged bare-metal QEMU cartridge & RPC tape machine (`hfs5_guest.h`, `qemu_cartridge_v5.py`), pure-Python `.safetensors`/`.gguf` packers + opt-in AVX2 oracle parity (`model_cartridge_v5.py`, `hfs5_simd_opt.c`), golden zero-AVX C11 accelerator (`hfs5_accel.c`, `accel_v5.py`), unified weight/image codecs (`codecs_v5.py`), glass-box HTML optical bench X-Ray & doctor (`xray_v5.py`), cross-format bridge (`universal.py`), and CLI (`cli.py`). | **Active primary infrastructure** (start all new `.holo` work here) |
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
| **`05`** | `pipeline/05_inference/` — DeepSeek `HolographicBrain` & Qwen 0.5B student | `weights/pipeline/05_validate/` — Held-out GPT-2 KV phase validation & Gemma probes | [`tests/test_holo_v5_container.py`](tests/test_holo_v5_container.py) · [`tests/test_holo_v5_codecs_and_accel.py`](tests/test_holo_v5_codecs_and_accel.py) · [`tests/test_holo_v5_super_pillars.py`](tests/test_holo_v5_super_pillars.py) · [`tests/test_holo_v5_optics_and_shannon.py`](tests/test_holo_v5_optics_and_shannon.py) · [`tests/test_holo_v5_spc_and_conditional.py`](tests/test_holo_v5_spc_and_conditional.py) · [`tests/test_holo_v5_infinity_pillars.py`](tests/test_holo_v5_infinity_pillars.py) · [`tests/test_holo_v5_adelic_catalytic.py`](tests/test_holo_v5_adelic_catalytic.py) |

---

## 3. Shared Cross-Lab `.holo` Interoperability

- **CatOS `HFS4` (`catos/v4/`):** Untouched read-only; inspect or losslessly upgrade any `HFS4` drive into `HFS5` via `import_hfs4_into_v5()` (including unpacking CatOS `weights_f32` brain slots into 4K-aligned zero-copy tensors).
- **Compass / Primon / LPN `CAT_CAS_HOLO_GEOMETRY` v1.4.0 (`863` files):** Untouched read-only; inspect, verify, or archive losslessly into searchable, Zstd/Zlib-compressed, Merkle-sealed `HFS5` via `import_v14_into_v5()` (`8.72x` lossless with stdlib Zstd).
- **NEO `HOLO_ARITHMETIC` (`Neo3000/lab/HOLO_ARITHMETIC.md`):** Implemented natively inside [`codecs_v5.py`](container/codecs_v5.py) + golden zero-AVX [`hfs5_accel.c`](container/hfs5_accel.c) + opt-in AVX2+FMA [`hfs5_simd_opt.c`](container/hfs5_simd_opt.c) + pure-Python `.safetensors`/`.gguf` packers ([`model_cartridge_v5.py`](container/model_cartridge_v5.py)).
- **Bare-Metal QEMU (`DIRECTION_LOCK.md`):** Freestanding zero-libc/zero-SIMD/AVX [`hfs5_guest.h`](container/hfs5_guest.h) + [`qemu_cartridge_v5.py`](container/qemu_cartridge_v5.py) mounts live `.holo` v5 files directly into `qemu-system-x86_64 -initrd` for SHA-256 verification and reversible phase-conjugate dirty-tape catalysis.
- **Dimensional Shannon & Three-Regime Entropy (`HOLO_THEORY.md`, `ENTROPY_BUDGET.md`, `eh01`, `eh04`):** Implemented natively inside [`optics_v5.py`](container/optics_v5.py) (`D_pr`, `D_shannon`, `H_min`, `I(o;x)+H(x|o)=H(x)`, classical vs pure-bulk quantum `S(A|B)`, non-local cut-in-half complex plates, erasure shards, and bitwise-exact progressive aperture) + interactive HTML5 `<canvas>` optical bench in [`xray_v5.py`](container/xray_v5.py).
- **Native Semantic Pointer Compression (`PAPER_SPC.md`, `FORMULA/_lib/spc/canon_symbol/`):** Implemented natively inside [`spc_v5.py`](container/spc_v5.py) turning marginal Shannon entropy $H(X)$ into conditional entropy $H(X \mid S) = H(X) - I(X;S)$ across text, neural weight fine-tunes (`cond-pack` / `cond-reconstruct`), multi-agent Merkle-diff auto-sync, conditional paged KV-cache checkpoints, and holographic plates with Merkle-sealed `super_root_sha256` synchronization, fail-closed `E_CODEBOOK_MISMATCH`, and `ECR = 1.0`.
- **Phase-8 Infinity Substrate (`constellation_v5.py`, `proof_v5.py`, `qemu_cartridge_v5.py`):** Public verified extent handoff (`export_verified_extents` for NEO `OP238`), `O(1)`-RAM local/HTTP-Range sharded constellations + multi-file holographic erasure, superposed multi-skill holographic adapter banks, Ed25519 asymmetric signatures + Lean 4.37.1 proof-carrying envelopes, and `CR0.WP` hardware-paged bare-metal QEMU serial RPC dirty-tape machine (`CCC 2.0` space-safe).
- **Phase-9 `abc_rh_437` / Primon / GRH Catalytic Bridge (`adelic_catalytic_v5.py`, `ABC_RH_CATALYTIC_BRIDGE.md`):** Forensic Lean 4.37.1 module audit (`Lib.Circuit`, `Lib.CatZero`, `Lib.Entropy`, `New.Seed.Main`, `New.Model.Geodesic`, `New.Model.Adelic`), GRH Dirichlet character-orthogonal zero-crosstalk holographic adapter banks (`cos = 1.000` full, `0.748` at 50% cut), Primon Mobius hypercube `D_J(s)` isolation, CAT(0)/Liouville/dual-metric auditors, and coupled two-place dirty-tape catalysis.
