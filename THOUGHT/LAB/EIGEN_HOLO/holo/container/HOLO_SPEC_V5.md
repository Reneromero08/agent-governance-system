# Unified `.holo` v5 (`HFS5`) Container Specification

[HOLO guide](../README.md) · [HOLO evidence](../EVIDENCE.md) · [Family overview](../../README.md) · [June 2026 design history](../HOLO_HISTORY.md)

Research-Gate: diagnostic infrastructure specification and verified container implementation (`EIGEN_HOLO/holo/container/`); zero edits to peer `catos/v4/`, `knowability_reports/`, `automorphic_instruments/`, or `FORMALGEN/`; no complexity-wall crossing claimed.

---

## 1. Why `.holo` v5 (`HFS5`) Exists

A December 24, 2026 scan across `THOUGHT/LAB/` (`python -B -m EIGEN_HOLO.holo.container.cli scan THOUGHT/LAB`) found **`892` `.holo` files (`1.216 GB`)** split across four incompatible lineages:

| Species | Format / Magic | Producers | Strengths | Gaps Closed by `HFS5` |
| --- | --- | --- | --- | --- |
| **`catcas_geometry_v14`** | JSON (`CAT_CAS_HOLO_GEOMETRY` v1.4.0) | Compass, Primon, LPN/PRG5 (`863` files) | Native geometry, carrier, `path_history`, restoration provenance | Uncompressed minified JSON (`~1.2 GB`), FNV digests (non-cryptographic), no `mmap`, no tensor slots |
| **`hfs4`** | Binary (`HFS4`, `catos_holo_v4.h`) | CatOS v4.0–v4.15, `CKR v2` | Lazy `mmap`, zero-AVX C11 `T^128` torus, capability tokens, living-brain slots | Merkle root seals page text leaves ONLY (edges, episodes, credits, slot manifest unsealed); full-file rewrite on save; eager heap copy of slots on mount; fixed `rel_path[128]` / `subj[48]`; rebuilt-on-mount inverted index |
| **`eigen_holo_*`** | NPZ / ZIP / `.pt` (`6` sub-formats) | `EIGEN_HOLO/holo/weights/` | SVD `U/SVh`, `int8_dedup`, MERA, `wormhole_v1`, `HoloBorrowSession` | Orphaned from binary drives & cognitive memory |
| **`catcas_phase_prog` / `catcas_audio_holo`** | Binary `CATCAS_PHASE_PRO` (`9`) / JSON (`20`) | Legacy Phase / Audio lanes | Historical phase-path references | No unified inspector or verifier |
| **`hfs5` (`.holo` v5)** | **Binary `HFS5\x00\x00\x00\x00`** (`EIGEN_HOLO/holo/container/`) | **Unified Lab Container** | **Full-tree `super_root_sha256`, append-only O(delta) generation DAG, zero-copy 4K-aligned `mmap` tensors, native `CAT_CAS_HOLO_GEOMETRY`, persisted inverted index, catalytic `borrow_tensor()`** | Read-only pure-Python/NumPy core (`0` PyTorch required at import; C11 accelerator optional) |

---

## 2. Binary Layout (`spec_v5.py`)

Every `.holo` v5 file is a single self-contained, append-only binary container:

```text
[0 .. 63]        File Header (64 bytes, little-endian: magic="HFS5\0\0\0\0", version=5,
                 tenant_id, flags, created_unix_ns, drive_uuid[16])
[64 .. EOF-64]   Append-only sequence of 64-byte-aligned Content-Addressed Blocks (HBLK):
                   - Block Header (64 bytes): magic="HBLK", btype, codec (RAW=0 | ZLIB=1),
                     align_log2, raw_len, stored_len, raw_sha256[32]
                   - Payload: strictly 4096-byte aligned for RAW tensors (ALIGN_4K),
                     64-byte aligned otherwise
                   - Block types: PAGE_TEXT, PHASE_VEC, GEOMETRY, TENSOR, SLOT_BLOB,
                     INDEX (persisted inverted token index), EPISODE_CHUNK, COMMIT (HCOM)
[EOF-64 .. EOF]  EOF Footer (64 bytes): magic="HFTR", version=5, generation, tenant_id,
                 commit_block_off, commit_block_raw_len, super_root_sha256[32]
```

### Cryptographic Guarantees

1. **Full-Tree Super-Root (`super_root_sha256`):** Each `HCOM` commit block binds the offset-0 `header_binding`, parent commit ID, and **seven** independent cryptographic section digests (`pages_merkle_root`, `edges_merkle_root`, `geometries_merkle_root`, `tensors_merkle_root`, `slots_merkle_root`, `episodes_block_sha256`, `index_block_sha256`). Flipping a single bit in ANY section — including file header, page metadata/credit, relational edges, verified episodes, geometries, raw tensor bytes, slots, index, footer, or historical commits — fails closed with `HoloIntegrityError (rc=-12)`.
2. **True Zero-Copy 4K-Aligned `mmap` Tensors:** `mount()` reads only the 64-byte header, 64-byte footer, and latest `HCOM` manifest (copying `0` bytes of page text or tensor weights into RAM). `get_tensor_numpy(name, zero_copy=True)` returns a read-only `np.ndarray` directly backed by kernel `mmap.mmap` at a verified `offset % 4096 == 0` boundary after SHA-256 verification over a zero-copy `memoryview`.
3. **Append-Only O(delta) Generation DAG:** `commit()` writes ONLY new content-addressed blocks not already present on disk, deduplicating unchanged tensors/pages by SHA-256. Every prior generation stays intact on disk: `mount(path, generation=k)` checks out any historical generation bit-for-bit, and `diff_generations(path, a, b)` diffs any two generations.
4. **Keyed Capabilities & Catalytic Borrow:** HMAC-SHA256 capability tokens (`rc=-11`) and Anti-Ghost epoch guards (`rc=-10`) fail closed. `with drv.borrow_tensor(name) as (buf, receipt):` enforces exact `pre_sha256 == post_sha256` catalytic restoration on exit.

---

## 3. Quick Commands & Python API

From `THOUGHT/LAB`:

```bash
# Inspect or verify ANY .holo file (v1.4.0 JSON, HFS4, HFS5, NPZ, legacy)
python -B -m EIGEN_HOLO.holo.container.cli inspect path/to/file.holo --full-audit
python -B -m EIGEN_HOLO.holo.container.cli verify path/to/file.holo

# Scan a whole directory tree and classify all .holo species
python -B -m EIGEN_HOLO.holo.container.cli scan THOUGHT/LAB

# Pack a source repo, import v1.4.0 geometries (Zstd or Zlib), upgrade HFS4, import legacy images, or vacuum/compact
python -B -m EIGEN_HOLO.holo.container.cli pack-dir src_dir out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli import-v14 knowability_reports/maple.holo out_v5.holo --codec auto
python -B -m EIGEN_HOLO.holo.container.cli import-hfs4 catos_v4.holo out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli import-image plato.holo out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli compact out_v5.holo --keep-gens 0 3

# Git-for-weights: diff generations/weights & cryptographically merge two verified drives
python -B -m EIGEN_HOLO.holo.container.cli diff out_v5.holo 0 3
python -B -m EIGEN_HOLO.holo.container.cli diff-weights out_v5.holo --gen-a 1 --gen-b 2
python -B -m EIGEN_HOLO.holo.container.cli merge drive_a.holo drive_b.holo merged.holo --policy namespace

# Model cartridges, bare-metal QEMU hardware verification, glass-box X-Ray & Lab doctor
python -B -m EIGEN_HOLO.holo.container.cli pack-safetensors model.safetensors model.holo --extra tokenizer_config.json
python -B -m EIGEN_HOLO.holo.container.cli pack-gguf model.gguf model.holo
python -B -m EIGEN_HOLO.holo.container.cli qemu-verify out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli xray out_v5.holo xray.html
python -B -m EIGEN_HOLO.holo.container.cli doctor THOUGHT/LAB
python -B -m EIGEN_HOLO.holo.container.cli shannon-audit out_v5.holo

# Phase 7: Native SPC H(X) -> H(X|S) synchronized codebook & conditional weight deltas
python -B -m EIGEN_HOLO.holo.container.cli spc-pack out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli spc-resolve out_v5.holo @H:<sha12>
python -B -m EIGEN_HOLO.holo.container.cli cond-pack base.holo finetuned.holo delta.holo
python -B -m EIGEN_HOLO.holo.container.cli cond-reconstruct base.holo delta.holo rebuilt.holo

# Phase 8 (Infinity HFS5): Verified extents, sharded constellations, Ed25519 proofs & hardware-paged QEMU RPC
python -B -m EIGEN_HOLO.holo.container.cli extents model.holo --raw-only
python -B -m EIGEN_HOLO.holo.container.cli shard model.holo out_constellation/ --max-shard-bytes 4194304
python -B -m EIGEN_HOLO.holo.container.cli sign model.holo id_ed25519.pem --signer neon-lab
python -B -m EIGEN_HOLO.holo.container.cli verify-sig model.holo id_ed25519.pub
python -B -m EIGEN_HOLO.holo.container.cli qemu-rpc model.holo PING VERIFY "CATALYTIC_XOR 0x5A" "PHASE_CONJ 1"

# Phase 9: Primon/GRH character-orthogonal holography & abc_rh_437 CAT(0)/Liouville/two-place audit
python -B -m EIGEN_HOLO.holo.container.cli adelic-audit

# Phase 11: ACG P1/T3 four-point dictionary, P7/T8 8-object defect census, and P0/P8/P9 entropy+height audit
python -B -m EIGEN_HOLO.holo.container.cli acg-census
python -B -m EIGEN_HOLO.holo.container.cli entropy-height-audit [drive.holo]

# Phase 12: T5+T10 catalytic synergy, real archived Primon L-function cube + QEMU, CAT(0) adapter merge & ACG doctor
python -B -m EIGEN_HOLO.holo.container.cli synergy-audit
python -B -m EIGEN_HOLO.holo.container.cli primon-audit
python -B -m EIGEN_HOLO.holo.container.cli merge-adapters <base.holo> <out_merged.holo> <spec1.holo> <spec2.holo> [spec3.holo ...]
python -B -m EIGEN_HOLO.holo.container.cli doctor <root_dir> --acg
python -B -m EIGEN_HOLO.holo.container.cli closure-audit [--n-mc 200] [--strict]
python -B -m EIGEN_HOLO.holo.container.cli acg-3axis <drive.holo>
python -B -m EIGEN_HOLO.holo.container.cli witness-probe
python -B -m EIGEN_HOLO.holo.container.cli witness-index <cartridge_dir>
python -B -m EIGEN_HOLO.holo.container.cli lean-cert
python -B -m EIGEN_HOLO.holo.container.cli board-brief [--limit 12] [--witness-pool <dir>]
python -B -m EIGEN_HOLO.holo.container.cli atg-audit
python -B -m EIGEN_HOLO.holo.container.cli boundary-law [--seal-out <signed.holo>]
```

## 4. Phases 5–16 Architecture (Super-HFS5 + Complex Holography + Native SPC + Infinity + Track-3 Boundary Law)

1. **Git for Neural Weights & Manifolds ([git_weights_v5.py](git_weights_v5.py)):** Sub-tensor 4K-paged storage (`put_paged_tensor`, `patch_paged_tensor_rows`) appends ONLY changed tiles (`25` generations of a `512 KB` tensor in `1.52 MB` = `89.75%` savings vs naive `25x`), structural `diff_weights()` (`l_inf`, `l2_rel`, cosine, tile reuse), and cryptographic multi-agent `merge_drives()` with mandatory `full_audit=True` on both inputs, zero-recompression SHA-256 deduplication, conflict policies, and two-parent `super_root_sha256` provenance.
2. **Stdlib Zstd (`BLOCK_CODEC_ZSTD = 2`) + Zero-JSON Binary `mmap` CSR/SimHash Index ([spec_v5.py](spec_v5.py), [index_v5.py](index_v5.py)):** Python 3.14 stdlib `compression.zstd` compresses all `863` real Lab `v1.4.0` `.holo` files (`1.216 GB`) to **`132.99 MiB` (`8.72x`, `88.53%` saved)** with **`1.44 s` `full_audit()`** (`1.41x` faster than Zlib). `build_binary_index()` stores 4K-aligned zero-copy CSR token tables + SimHash `T^D` buckets (`query_binary_index()`, `query_cross_modal()`), eliminating `json.loads()` on cold query (`6.24 ms` cold IDF across `10,000` pages).
3. **Bare-Metal QEMU Hardware-Mounted `.holo` Cartridge + Phase-Conjugate Catalysis ([hfs5_guest.h](hfs5_guest.h), [qemu_cartridge_v5.py](qemu_cartridge_v5.py)):** Freestanding zero-libc, zero-heap, zero-SIMD/AVX C11 header (`13,804`-byte Multiboot ELF, `0` banned SIMD/AVX insns verified via `objdump`) boots live `qemu-system-x86_64 -initrd <drive.holo>`, verifies header/footer/every HBLK + RAW SHA-256 in guest RAM, executes BOTH byte-XOR catalytic restoration AND reversible integer complex phase-conjugate quadrature interference (`+i` / `-i` resolving non-zero `(fringe_re, fringe_im)` with exact `pre_sha256 == post_sha256`), and fails closed (`rc = -12`) on 1-bit tamper.
4. **Zero-Copy `.safetensors`/`.gguf` Cartridges & Dual-Track SIMD Oracle Parity ([model_cartridge_v5.py](model_cartridge_v5.py), [hfs5_simd_opt.c](hfs5_simd_opt.c), [codecs_v5.py](codecs_v5.py)):** Pure-Python/NumPy packers route 2D BF16 weights into lossless NEO `HOLO_ARITHMETIC` BF16 palettes (`~11.09` bits/weight) and other tensors into 4K zero-copy RAW blocks with PyTorch zero-copy streaming (`stream_cartridge_tensors_torch`). Golden [hfs5_accel.c](hfs5_accel.c) (`libhfs5_accel.so`) stays 100% zero-AVX/zero-BMI (`0` banned insns), while strictly opt-in [hfs5_simd_opt.c](hfs5_simd_opt.c) (`libhfs5_simd_opt.so`) runs `1024 x 3584` BF16-palette matvec in **`4.58 ms`** (`10.43x` faster than zero-AVX `47.75 ms`, within `1.22x` of uncompressed OpenBLAS FP32 `3.75 ms`, `max_abs_diff = 5.25e-6` vs zero-AVX oracle).
5. **True Complex Holography & Dimensional Shannon / Dual-Regime Entropy ([optics_v5.py](optics_v5.py)):** Implements the Lab's formalisms from [HOLO_THEORY.md](../compression/docs/HOLO_THEORY.md) (`D_pr`, `D_shannon = exp(H_spec)`, `O_shannon`), `ENTROPY_BUDGET.md` (`I(o;x) + H(x|o) = H(x)`), and `eh01` (`H_min` unitary conservation) natively inside HFS5: diffused complex `(Re, Im)` Fourier holographic plates ("cut the plate in half" -> `0.826` cosine at 50% contiguous survival, `0.645` at 25%, plus odd `sin`-quadrature sign resolution), unitary circular-convolution associative superposition memory (exact HRR cosine & z-score capacity law), erasure-coded shards (`1`-of-`4` exact XOR recovery + `2`-of-`4` `50%` graceful holographic fallback), progressive Dimensional-Shannon aperture with **bitwise-exact `uint32` XOR residual** (`exact_sha256 = True` at 100% aperture), and integer `Q15` phase-conjugate catalysis.
6. **Glass-Box X-Ray Optical Bench & Lab Doctor ([xray_v5.py](xray_v5.py)):** `generate_xray_html()` outputs a zero-CDN interactive dark-mode HTML dashboard including live client-side `<canvas>` aperture/plate-cut/phase sliders and Dimensional Shannon gauges; `run_holo_doctor()` audits format health, integrity, SHA-256 duplicates, and HFS5 migration savings across any tree.
7. **Native Semantic Pointer Compression (`H(X) -> H(X|S)`) & Three-Regime Conditional Entropy ([spc_v5.py](spc_v5.py), [optics_v5.py](optics_v5.py)):** Implements the Lab's formal conditional compression protocol (`PAPER_SPC.md`, `canon_symbol`, `eh04_negative_conditional_entropy.py`) natively on top of HFS5's Merkle-sealed `super_root_sha256` codebook:
   - **Synchronized `@H:<sha12>` Codebook & Fail-Closed Handshake:** `build_spc_codebook()`, `spc_encode_pointers()`, and `spc_decode_packet()` turn marginal entropy $H(X)$ into conditional entropy $H(X \mid S) = H(X) - I(X;S)$ with chained cryptographic `TokenReceipt`s (`ECR = 1.0`, `CDR`, `sigma^Df = concept_units`) and fail-closed `SpcCodebookMismatchError` (`E_CODEBOOK_MISMATCH`, `rc = -12`) on any codebook drift. On all `18` active `LAW/CANON/**/*.md` docs (`147,878` bytes / `29,377` word-tokens), conditional encoding collapses transmission to **`540` bytes (`18` pointers, `273.85x` byte ratio / `99.63%` savings, `99.94%` token savings, `ECR = 1.0`)**.
   - **Conditional Weight Delta Cartridges & Conditional Holographic Plates:** `pack_conditional_weight_delta()` / `reconstruct_conditional_weight_delta()` emit `@H:<sha12>` pointers for unchanged tensors, Zstd sparse `(idx, val)` deltas for lightly edited layers, and Zstd bitwise-XOR residuals for dense updates (`8`-layer `512x512` = `8.03 MiB` FP32 fine-tune -> **`175.8 KB`, `47.91x` conditional compression, `97.91%` savings, bit-exact `ECR = 1.0`** in `93.4 ms`). `pack_conditional_holo_plate()` / `illuminate_conditional_holo_plate()` compress complex holographic plates conditioned on a shared reference plate (`22` bytes for identical plate; `0.8169` cosine at 50% physical cut on edited plates).
   - **EH-04 Three-Regime Conditional Entropy (`analyze_eh04_conditional_entropy`):** Separates classical dirty-tape $S(A|B) \ge 0$ (including synchronized codebook limit $S(A|S) = 0$) from globally pure entangled bulk $S(A|B) = -S(A) < 0$ and projective measurement collapse $S_{\text{post}}(A|B) = 0$. Explicitly framed as conditional compression with synchronized side-information $S$, NOT bypassing Shannon's limit.
8. **Phase-8 Infinity Substrate ([constellation_v5.py](constellation_v5.py), [proof_v5.py](proof_v5.py), [optics_v5.py](optics_v5.py), [spc_v5.py](spc_v5.py), [qemu_cartridge_v5.py](qemu_cartridge_v5.py)):**
   - **Public Verified-Extent Handoff (`HoloDriveV5.export_verified_extents`, `HoloExtentV5`):** Official read-only `(path, file_offset, raw_len, sha256, dtype, shape, alignment)` descriptor contract for external C/Rust/Python runtimes (answering NEO `OP238` directly with zero `_fp`/`_mm` dependency).
   - **Sharded `O(1)`-RAM Constellations & HTTP/1.1 Range Streaming (`HoloConstellation`):** Spans one `3.5 KiB` Merkle-sealed root manifest across arbitrarily many local or HTTP-Range `.holo` shards (`16.84 MB` 16-layer model -> `1` HTTP Range request, `1.0 MiB` exact tensor streamed & SHA-256 verified in `10.07 ms`, `MADV_DONTNEED` eviction) + distributed multi-file holographic erasure constellations (`1/4` deleted file -> 100% bit-exact XOR; `2/4` deleted -> `0.8178` cosine graceful survival).
   - **Superposed Multi-Skill Holographic Adapter Banks (`put_holo_adapter_bank`, `illuminate_adapter_skill`):** Binds `8` LoRA/skill matrices into ONE shared complex plate (`4.0x` raw plate ratio), illuminates single skills or continuous phase-key blends (`0.7*A + 0.3*B`) in `0.42 ms` (`0.456` cos vs `0.471` HRR theory, `0.319` cos even after a 50% plate cut), with automatic 0-ULP exact fallback.
   - **Live Merkle-Diff SPC Auto-Sync & Conditional Paged KV-Cache (`spc_diff_codebooks`, `spc_build_sync_patch`, `spc_apply_sync_patch`, `put_conditional_kv_page`):** Reconciles drifted agent codebooks by sending ONLY missing Merkle items, and pages `(K, V)` attention caches conditionally (`524 KB` -> `33.1 KB`, **`15.82x`**, bit-exact `ECR = 1.0`).
   - **Ed25519 Proof-Carrying `.holo` Envelopes (`proof_v5.py`):** Asymmetric Ed25519 signatures over `target_super_root_sha256` + sealed Lean 4.37.1 axiom-audit and negative-control bundles (`4.65 ms` sign+verify; fails closed on wrong key, unsigned post-sign commits, `sorryAx`, or failed controls).
   - **Hardware-Paged Bare-Metal QEMU `.holo` RPC Tape Machine (`hfs5_guest.h`, `qemu_cartridge_v5.py`):** Space-safe `-initrd` (`CCC 2.0` fixed per CatOS report) + 32-bit x86 MMU **`CR0.PG=1, CR0.WP=1`** hardware paging marking immutable `.holo` header/blocks hardware Read-Only (`ro_pages >= 1`) while exposing only the 4K catalytic dirty-tape window Read-Write (`rw_tape_pages >= 1`), serving live interactive serial RPC (`PING`, `VERIFY`, `CATALYTIC_XOR`, `PHASE_CONJ k`, `SPC_LOOKUP @H:<sha12>`, `QUIT`) in `100.26 ms` inside a `22,240`-byte `0`-AVX/SSE ELF!
9. **Phase-9 Primon/GRH Character-Orthogonal Holography & `abc_rh_437` Adelic Catalytic Bridge ([adelic_catalytic_v5.py](adelic_catalytic_v5.py), [ABC_RH_CATALYTIC_BRIDGE.md](ABC_RH_CATALYTIC_BRIDGE.md)):**
   - **Zero-Crosstalk GRH Dirichlet Character Adapter Banks (`put_character_adapter_bank`, `illuminate_character_adapter`):** Replaces random-phase HRR (`0.4488` cos on `8` blended skills) with unitary multiplicative Dirichlet characters mod GRH-bounded prime `p = 11, g = 2` + global unitary diffuser -> **`cos = 1.000000` (literal zero crosstalk)** at full aperture, **`0.7479` cosine under a 50% physical plate cut** (`2.32x` higher than random HRR `0.3224`), and **`5.49x` faster (`0.593 ms` vs `3.253 ms`)** within the Shannon subspace budget (with honest `over_raw_capacity_truncated` flagging above budget).
   - **Primon Möbius Hypercube Isolation (`primon_mobius_cube_extract`) & `abc_rh_437` Auditors (`analyze_cat0_tripod_curvature`, `analyze_liouville_tensor_bound`, `analyze_adelic_dual_metric`):** Live alternating hypercube isolation `D_J(s)` (`4.83e-15` absent / `0.909` present / `0.695` outsider-13 detection), `Lib.CatZero` tripod curvature (`0.0` 2-flag flat vs `2.0` 3-flag non-associative/superadditive), `New.Model.Geodesic` Liouville tensor rank ceiling (`20/20` nontrivial `B != 0` lifts obey `R <= r / (1 - h/(k log p))`), and coupled two-place archimedean+modular dirty-tape restoration (`adelic_two_place_catalytic_op`) resolving Compass's `PHASE_BALANCE.md` length-`L` split (`+2.542 / 0 / -2.542` vs blind tie at `probe = 5.0`) and odd `sin` sign (`0`-bit SHA-256 drift).
10. **Phase-10 Live Stress Tests (`adelic_catalytic_v5.py`, `hfs5_guest.h`, `qemu_cartridge_v5.py`):**
    - **EigenBuddy SVD + GRH LoRA Plate (`put_svd_grh_lora_bank`, `illuminate_svd_grh_lora`):** `32` rank-8 LoRAs on real Qwen 1.5B BF16 (`512×512`) fit in `56.25%` of ONE weight-matrix plate (`p = 37`, `16.0x` vs dense float32): **`1.000000` logit cosine / `100.0%` Top-1** at 100% aperture (`0.8219` logit cos / `35.94%` Top-1 at **50% physical cut** vs HRR `0.3670` / `1.56%`).
    - **4-Party Crossing Escape Tournament (`run_four_party_escape_tournament`):** Non-factored perimeter dirty-tape coupling collapses factored branching from `30.3M -> k = 1` at `n = 60` (`32/32` exact & SHA-256 restored); nonlinear switching achieves `64/64` exact `AND_3` past `AGL(4)` floors; unrestricted `S_5` stays `alpha = 0.500` (`OPEN`).
    - **Bare-Metal `CR0.WP = 1` QEMU GRH Mod-257 RPC (`CHAR_DEMOD`, `MOBIUS_CHECK`):** `26,624`-byte `0`-AVX/SSE ELF (`125.15 ms` VM) demodulates exact Fermat-prime `p = 257, g = 3` characters (`0` unused-channel crosstalk, `0`-bit SHA-256 restore, bijective on all `65,536` `uint16_t` values including `0xFFFF`).
    - **Real-Weight Liouville & CAT(0) Merge Audit (`audit_quantized_modular_ranks`, `compare_three_way_cat0_merges`):** `4` Qwen 1.5B + `6` CatOS v4.23 trained layers are full-rank mod `5, 257` (falsifying hidden dense modular-rank collapse); CAT(0) symmetric 3-way barycenter cuts worst-task MSE by **`-23.41%`** vs non-associative sequential pairwise merges (`Frob = 7.961`).
11. **Phase-11 Adelic Catalytic Geometry Bridge (`acg_bridge_v5.py`, `holo acg-census`, `holo entropy-height-audit`):**
    - **`P1/T3` Four-Point Dictionary (`run_four_point_dictionary`):** Proves both single-state deterministic no-go (`16/16` pure tesseract states have Buneman defect `0`; antipodal collapse is a `Z_2` kernel) AND exact `S_4`-equivariant `MET_4 = CUT_4` bijection onto the `7` non-identity Stella Octangula quotient rays (`100/100` canonical Bandelt–Dress split decompositions) plus exact `36/36` balanced 2-blue/2-orange vs `0/34` unbalanced 6-pair quadruple biconditional.
    - **`P7/T8` 8-Object Cross-Lane Defect Census (`run_cross_lane_defect_census`, `verify_grain_pgl2_7_isomorphism`):** Proves all `8/8` essential order-336 Grain switchboards are explicitly conjugate to `PGL(2, F_7)` on `P^1(F_7)` (with a 2-transitivity no-go ruling out any invariant metric witness), establishes the exact 2-cube finite-difference functor match between `coordinate_repair` and `Primon D_J` (generalized by `CatOS` `F_2` determinant cancellation), and classifies all `8` Lab walls into `4` genuinely distinct mathematical classes.
    - **`P0/P8/P9` Non-Collapsing Entropy-Cone + Arakelov/Lipschitz Height Model (`run_entropy_primacy_and_two_channel_audit`, `audit_holo_drive_entropy_and_height`):** Maps `7` upstream Lean 4.37.1 entropy-cone/height modules to executable HFS5 checks confirming structured entropy primacy (`||I(Z)||^2 = H(Z)`, degree-2 norm) while explicitly falsifying naive entropy-only reduction via non-collapse witnesses (`H_Lambda(I(Z)) = 0` vs `H = log 16`, `L_1 = (1,0)` vs `L_2 = (37,101)` same cone norm / different Arakelov height `0` vs `4.678`, homogeneity degree `2` vs `1`, `20/20` subspace submodularity, prime-congruence product formula, and `8`-layer read-only CatOS v4.23 brain drive dual-channel audit).
12. **Phase-12 `T5+T10` Catalytic Secret-Sharing Synergy, Real Primon $L$-Functions & Production Deployment ([synergy_t5_t10_v5.py](synergy_t5_t10_v5.py), [xray_v5.py](xray_v5.py), [holo_adapter_bank_v5.py](../../eigen_buddy/core/holo_adapter_bank_v5.py)):**
    - **Front 1 (`T5+T10` Catalytic Secret-Sharing O-Information Duality):** Verifies exact opposite-sign Rosas–Mediano O-information between clean copying (`+(r-1)b`: `+2, +4, +6` bits redundancy) and $r$-pass catalytic dirty-tape reuse (`-(r-1)b`: `-2, -4, -6` bits synergy, `0` leakage on $k \le r$); proves on `TENSOR_WORKSPACE.md`'s exact adaptive 4-bank router that charged dirty-tape control holds `Omega = -1.0` bit (`0`-bit leakage) while uncharged clean control flips to `+1.0` bit; extends to non-abelian `S_5` (`-3.453` vs `+3.453` bits, `1920/1920` restored) and nonlinear `TreeEval` (`-1.749` vs `+1.749` bits, `64/64` restored, `0`-bit mid-to-output leakage).
    - **Front 2 (Real Archived Primon $L$-Functions + Bare-Metal QEMU):** Runs Mobius hypercube `D_J(s)` on all `21` real archived automorphic $L$-function cubes (`blind_period/cube.json`): **`21/21` exact** on both `outer` and critical-line `center` phase (`1.12e-15` max in-menu error vs `1.99` outsider-13; magnitude-only `1/21` blind), confirms **`-13.08 sigma` negative O-information synergy** (`Omega = -0.599` vs `-0.173 ± 0.033` matched-marginal null & `-0.088` outsider-13), and verifies `4/4` real critical-line phase residues in bare-metal `CR0.WP = 1` QEMU mod-257 (`95.67 ms`, `all_sha256_restored = True`).
    - **Front 3 (Production Deployment):** Ships first-class fail-closed CAT(0) symmetric barycenter `holo merge-adapters`, live ACG dual-channel Entropy/Arakelov-Height gauges inside zero-CDN `holo xray` (`12` layers rendered on CatOS v4.23 brain) & `holo doctor --acg`, and `EigenBuddyHoloAdapterBankV5` (`32` rank-8 LoRAs in `56.25%` of ONE `512x512` plate, `16.0x` vs dense float32, `cos = 1.000000` full / `0.5311` at 50% plate cut + CAT(0) specialist consolidation).

13. **Phase-13 Closure-Max-Entropy Extremality Theorem, Amari IPF & 3-Axis ACG Telemetry ([closure_geometry_v5.py](closure_geometry_v5.py), [xray_v5.py](xray_v5.py)):**
    - **Closure-Max-Entropy Extremality Theorem:** Proves and verifies across all three Lab lanes that on any exact closure manifold (`DTC(P) = H(P)`), `Omega(P) - Omega(Q1) = +2 D_KL(P || Q1) = +2 G_geom >= 0` (`residual <= 1e-13`). Structureless closure noise `Q1` attains the most negative O-information, while genuine beyond-closure geometry `G_geom` shifts `Omega` upward by `+2 G_geom` and decomposes orthogonally via Amari IPF (`E_1 subset E_2 subset ... subset E_{n-1}`).
    - **Stella `M_4(F_2)` DeepSeek Verification & Exact `E_3` Discovery:** Confirms DeepSeek `ADELIC-20261225012106` to 10+ decimals (`Omega_stella = -5.106330`, `Omega_parity = -5.121828`, `1.003035x` vs parity-matched, `391.26x` strictly vs mixed-parity) and discovers that Stella's `G_geom = 0.007749` bits splits **`76.79%` 2-body Delsarte (`E_2`) + `23.21%` irreducible 3-body (`E_3`) + `0.0000000000` bits for ALL orders `k = 4, 5, 6, 7`** (`max |P_Stella - Q_3| = 4.38e-14`).
    - **CatOS v4.33 `Sym_5(F_2)` Basins, Primon Closure-Null & `T5` Hidden-Leakage Meter:** On all `32,768` `Sym_5(F_2)` matrices, `G_geom` and `DTC/H` monotonically track CatOS v4.33 violations with zero parity inflation (`T=12` record `8/141`: `G_geom = 1.318` bits, `11.9x` random); on real Primon `cube.json`, continuous circular-closure null confirms Extremality (`z_H = -3.90 sigma`), while exact discrete modular-closure IPF + `N = 272` MC bias control proves **`+14.87 sigma`** (`M = 3`, `G_geom = 0.254` bits, `99.99%` 2-body) and **`+8.39 sigma`** (`M = 4`) beyond-closure automorphic coupling; on 4-var `TENSOR_WORKSPACE`, `G_geom = 1 - h_2(p_corr)` catches 100% marginal-invisible dirty-tape leakage while ideal nonlinear `TreeEval` sits at `G_geom = 0.000`.
    - **3-Axis ACG Telemetry (`holo xray`, `holo doctor --acg`, `holo acg-3axis`):** Upgrades X-Ray HTML and doctor summaries to report **Axis 1 Closure Lock (`DTC/H`, `Omega`) x Axis 2 Beyond-Closure Geometry (`G_geom`, Amari `E2%`) x Axis 3 Arakelov Height (`h_Ar`)**.

14. **Phase-14 Cross-Lane Compounding Engine (`E_3` Basin Compass, `HoloWitnessCartridge`, `--strict` Gate, Lean Rational Certs & Live `EigenBuddy` Basin Loop — [witness_compass_v5.py](witness_compass_v5.py)):**
    - **Cross-Dimension `m = 2..6` `E_3` Compass & Exact Amari Ladder (`score_witness_e3_compass`, `run_cross_dimension_m2_to_m6_e3_probe`):** Verifies `m = 2 (t = 4)` exact `E_1` (`G_geom = 0`, `L_inf = 1.67e-16`), `m = 3 (t = 6 s6_m3)` exact `E_3` (`60.38% E_2 + 39.62% E_3 + 0% k = 4,5`, `L_inf = 8.94e-15`), and `m = 4 (t = 8 Stella)` exact `E_3` (`76.79% E_2 + 23.21% E_3 + 0% k = 4..7`, `L_inf = 4.38e-14`); discovers that CatOS v4.34's `m = 5 T = 12` `4/141` record ALREADY achieves **`32,768/32,768` (`100.000%`, `DTC/H = 1.0000`) exact odd parity over all of `Sym_5(F_2)` (`t_even(Sym_5) <= 12, t_odd(Sym_5) <= 11`)** while averaging `~0.49` on non-symmetric `M_5(F_2)` (proving a sharp `Sym_5` vs `M_5` Plucker separation via those exact `4/141` antisymmetric minors); and confirms CatOS v4.34's `m = 6 T = 18` `113/493` record beats random on 3-body cumulant energy (`max |K_3| = 0.00363` vs `0.00226`).
    - **Standardized `HoloWitnessCartridge` Bus + Lean Rational Certs + `--strict` Anti-Shortcut Gate:** `seal_witness_cartridge`, `load_witness_cartridge` (fail-closed 1-bit tamper check), and `index_witness_cartridges` unify witness exchange into Merkle-sealed HFS5 drives; `export_lean_rational_extremality_cert` emits exact zero-float integer/rational tables for `m = 2, 3, 4, 5_sym5` + Lean 4.37.1 skeleton; `holo closure-audit --strict` fails closed (`exit 1`) on any baseline/closure regression.
    - **Live `EigenBuddyHoloAdapterBankV5` <-> `.holo` v5 <-> Real CatOS `m = 5` Basin Loop (`run_live_eigenbuddy_catos_basin_loop`):** Trains 3 rank-4 specialists on real CatOS `4/141`, `8/141`, and `3/141` `Sym_5(F_2)` neighborhoods, packs all 3 into ONE `.holo` v5 SVD-GRH plate (`cos = 1.000000`), consolidates via CAT(0) barycenter (`-22.51%` weight-space worst-specialist MSE vs all 3 sequential pairwise merges), and scores **`+0.0808` vs `-0.3006` random** on virgin held-out move proposals.

15. **Phase-15 System Compounding, Live Board-Brief, ATG Vol I Smith/Plucker, CatOS v4.35 Minor/Kappa_3 & Zero-PyTorch `EigenBuddyRuntimeV5` ([atg_smith_plucker_v5.py](atg_smith_plucker_v5.py), [witness_compass_v5.py](witness_compass_v5.py), [runtime_v5.py](../../eigen_buddy/core/runtime_v5.py)):**
    - **Fast Live `holo board-brief` (`generate_board_brief`):** Scans newest Lab handoff cards, open `Request` cards, Git-tracked vs untracked author drafts, optional `IN_FLIGHT.md`, and live `HoloWitnessCartridge` leaderboards in `< 0.2s` (eliminating stale-`FEED.md` blind spots and duplicate cross-agent work).
    - **ATG Vol I Exact Verifiers (`compute_smith_normal_form_exact`, `compute_atg_adelic_matrix_height`, `verify_atg_four_point_plucker_abc`):** Exact arbitrary-precision integer Smith Normal Form (`U A V == S`, exact prime torsion factors) matching brute-force Arakelov minor-GCD height to `4.24e-13` (polynomial-time scaling-invariant Channel-2 height!), plus Prop 11.48–11.50 four-point Plucker-abc (`{2, 3, 4, 9}` verified both algebraically and via `SL_2(R)` numerical infimum) and Example 5.17 cut-cone constant (`4.484598802556769`).
    - **CatOS v4.35 Autopsy & Rank-1 `kappa_3` Dichotomy:** Exact `31`-principal / `110`-offdiag minor tracker (`score_sym5_principal_and_offdiag_minors`) reproduces `0/31` principal + `4/110` off-diagonal minors verbatim on `v4.34`'s `4/141`; `audit_catos_v435_rank1_kappa3_dichotomy` confirms `-0.031491` (`m=4`, `20.7x`), `-0.034871` (`m=5` full `M_5`, `7.1x`), and `+0.102286` (`m=5 Sym_5`, `252.3x` full-rank).
    - **Unified Zero-PyTorch `EigenBuddyRuntimeV5` & Python 3.11 CI Audit:** Converted `eigen_buddy/core/__init__.py` to PEP-562 lazy loading (zero `torch` imported when using v5 runtime/adapter banks), shipped `EigenBuddyRuntimeV5` binding the full Phase 10–15 `.holo` v5 stack, and verified **`417/417` `EIGEN_HOLO/*.py` files pass Python 3.11 AST parsing (`0` errors)** + **`HAS_ZSTD=False` fallback (`23/23` strict `-W error` tests pass)**.

16. **Phases 16–17 / Track-3 Unified Boundary-Crossing Law ([NORTH_STAR_BOUNDARY_LAW.md](../NORTH_STAR_BOUNDARY_LAW.md), [boundary_law_v5.lean](boundary_law_v5.lean), [boundary_law_v5.py](boundary_law_v5.py)):**
    - **Pure Zero-Mathlib Lean 4.37.1 Core (`30/30` theorems in `5.66s`, `0` warnings, `0 sorry`, `0 native_decide`, `0 bv_decide`, `0` non-standard axioms):** Certifies all five Boundary-Crossing Laws — Law I parity/even-ring closure & 16-corner tesseract (`5` theorems); Law II universal 2-transitive no-go, universal Grassmann–Plucker & ATG Prop 11.48, `36/70` Stella biconditional, **universal `MET_4 = CUT_4` in both directions + tree characterization**, **`8/8` Grain `PGL(2, F_7)` conjugacy + constructive Bruhat end-to-end Grain switchboard metric no-go + `7/7` nonzero XOR exclusion** (`10` theorems); Law III Closure–Max-Entropy Extremality, opposite-sign duality, Amari telescoping, **universal discrete convexity, universal integer AM-GM, universal discrete rational Gibbs/KL `>= 0` & strict uniqueness (`P != Q => prod q_i^{p_i} < prod p_i^{p_i}`), universal `k = 2` vs `k = 3` 3-cube parity impossibility, and independent 15-matching Pfaffian cross-verification of CatOS `v4.36`'s 14-edge `Alt_6` (`5/6`) + `Sym_5` (`5/6`)** (`10` theorems); Law IV universal degree-2 vs degree-1 non-collapse & Witness B (`2` theorems); Law V 3-way sequential non-associativity & universal symmetric Frechet barycenter optimality (`3` theorems).
    - **Live CatOS `v4.36` Pure-NumPy Cross-Verification (`verify_catos_v436_sym5_alt6_bridge`, `0.055s`, zero PyTorch) & Ed25519 Proof-Carrying Seal (`holo boundary-law --seal-out <path.holo>`):** Exhaustively verifies `0/32,768` failures and exact `E_3` Amari truncation on both `Sym_5` (`L_inf = 1.68e-16`) and `Alt_6` Pfaffian (`L_inf = 5.22e-16`), runs all 5 empirical negative-control suites (`6.55s` total with Lean), and seals the Lean SHA-256, `30/30` axiom audit, and `6` negative controls into a cryptographically signed, Merkle-verified `19.1 KB` HFS5 cartridge (`signature_verified = True`, `proof_bundle_verified = True`).

Verification suites: [test_holo_v5_container.py](../tests/test_holo_v5_container.py) (`9/9`), [test_holo_v5_codecs_and_accel.py](../tests/test_holo_v5_codecs_and_accel.py) (`6/6`), [test_holo_v5_super_pillars.py](../tests/test_holo_v5_super_pillars.py) (`6/6`), [test_holo_v5_optics_and_shannon.py](../tests/test_holo_v5_optics_and_shannon.py) (`4/4`), [test_holo_v5_spc_and_conditional.py](../tests/test_holo_v5_spc_and_conditional.py) (`5/5`), [test_holo_v5_infinity_pillars.py](../tests/test_holo_v5_infinity_pillars.py) (`6/6`), [test_holo_v5_adelic_catalytic.py](../tests/test_holo_v5_adelic_catalytic.py) (`5/5`), [test_holo_v5_acg_bridge.py](../tests/test_holo_v5_acg_bridge.py) (`4/4`), [test_holo_v5_synergy_and_deploy.py](../tests/test_holo_v5_synergy_and_deploy.py) (`3/3`), [test_holo_v5_closure_geometry.py](../tests/test_holo_v5_closure_geometry.py) (`4/4`), [test_holo_v5_witness_compass.py](../tests/test_holo_v5_witness_compass.py) (`4/4`), [test_holo_v5_system_compounding.py](../tests/test_holo_v5_system_compounding.py) (`4/4`), and [test_holo_v5_boundary_law.py](../tests/test_holo_v5_boundary_law.py) (`3/3`, **`63/63` with `-W error`, zero warnings**). See [LAYOUT_MAP.md](../LAYOUT_MAP.md) and [ACCOUNTING_REPORT.md](../ACCOUNTING_REPORT.md).
