# HOLO

Unified `.holo` v5 (`HFS5`) container, true complex holography & Dimensional
Shannon engine, bare-metal QEMU hardware cartridge, and cross-format inspector
CLI — plus the maintained legacy model/image experiment archives.

| Task | Start here |
| --- | --- |
| **Read the Lab North Star (what we are searching for) & verify the Track-3 Unified Boundary-Crossing Law (`18/18` zero-Mathlib Lean 4.37.1 proofs + Ed25519 proof-carrying `.holo` v5 cartridge)** | [**North Star & Unified Boundary-Crossing Law**](NORTH_STAR_BOUNDARY_LAW.md) · [Lean 4.37.1 core](container/boundary_law_v5.lean) · [Verifier & Ed25519 sealer](container/boundary_law_v5.py) · [Tests](tests/test_holo_v5_boundary_law.py) |
| Use the unified `.holo` v5 (`HFS5`) container, full-tree Merkle audit, Zstd/Zlib, 4K zero-copy tensors, Git-for-weights (`diff-weights`, `merge`), zero-JSON binary CSR+SimHash index, `.safetensors`/`.gguf` cartridges, glass-box `xray` / `doctor`, or cross-format CLI | [Unified `.holo` v5 (`HFS5`) spec](container/HOLO_SPEC_V5.md) · [Layout & tier map](LAYOUT_MAP.md) · [Deep accounting & benchmarks](ACCOUNTING_REPORT.md) · [Runtime](container/holo_v5.py) · [Git-for-weights](container/git_weights_v5.py) · [Binary index](container/index_v5.py) · [Model cartridges](container/model_cartridge_v5.py) · [X-Ray & doctor](container/xray_v5.py) |
| Run true complex `(Re, Im)` holography (cut-in-half non-local plates, associative superposition, erasure shards, progressive 0-ULP Shannon aperture, `shannon-audit`, Three-Regime EH-01/EH-04 entropy, & interactive optical bench) | [True holography & Shannon engine](container/optics_v5.py) · [Dimensional Shannon theory](compression/docs/HOLO_THEORY.md) · [Optics & Shannon tests](tests/test_holo_v5_optics_and_shannon.py) |
| Compress text, neural weights, KV caches, or holographic plates conditionally (`H(X) -> H(X|S)`) via synchronized `@H:<sha12>` SPC codebooks, Merkle-diff auto-sync, fail-closed `E_CODEBOOK_MISMATCH` handshakes, chained `TokenReceipt`s (`ECR = 1.0`), and `spc-pack` / `cond-pack` CLI | [Native SPC conditional compression](container/spc_v5.py) · [SPC & conditional tests](tests/test_holo_v5_spc_and_conditional.py) |
| Stream sharded `O(1)`-RAM constellations (local `pread` or HTTP/1.1 Range), export NEO verified extents, superpose multi-skill holographic adapter banks, sign Ed25519 Lean 4.37.1 proof-carrying envelopes, or drive the `CR0.WP` hardware-paged bare-metal QEMU RPC tape machine | [Constellations](container/constellation_v5.py) · [Ed25519 proof envelopes](container/proof_v5.py) · [QEMU RPC machine](container/qemu_cartridge_v5.py) · [Infinity tests](tests/test_holo_v5_infinity_pillars.py) |
| Run GRH character-orthogonal zero-crosstalk holographic adapter banks (`cos = 1.000`), Primon Mobius hypercube isolation `D_J`, `abc_rh_437` CAT(0)/Liouville/dual-metric audits (`adelic-audit`), and coupled two-place adelic dirty-tape catalysis | [Adelic catalytic bridge](container/adelic_catalytic_v5.py) · [Forensic `abc_rh_437` audit](container/ABC_RH_CATALYTIC_BRIDGE.md) · [Adelic tests](tests/test_holo_v5_adelic_catalytic.py) |
| Boot a live `.holo` v5 file as a bare-metal QEMU dirty-tape hardware cartridge (freestanding zero-SIMD/AVX C11 + phase-conjugate quadrature catalysis) | [Freestanding guest header](container/hfs5_guest.h) · [QEMU cartridge runner](container/qemu_cartridge_v5.py) |
| Identify legacy factors, phase summaries, rotations or residuals | [Weights and readers](weights/README.md) |
| Run legacy calibration, correction or inference | [Model experiments](pipeline/README.md) |
| Project a local model with Eigen Buddy | [Adapter commands](weights/pipeline/03_adapter/README.md) and [codec](../eigen_buddy/_lib/alignment/eigen_compress.py) |
| Test whether phase helps KV compression | [GPT-2 generation, layer scores and commands](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| Render a legacy PCA or sparse Fourier image | [PCA and sparse Fourier readers](compression/image/README.md) |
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
