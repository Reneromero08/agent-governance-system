# CatOS v2.1 (V31) -- Permanent Modular Catalytic Operating System

Research-Gate: catos-v30-99pct-os/002

## 1. Overview & Architecture

`catos/` is the permanent, modular home of **CatOS** (preserving frozen CatOS v2.0 / V30 gate `catos-v30-99pct-os/001` and frozen exploratory snapshots `v10..v29` 100% untouched). **CatOS v2.1 (V31)** adds three integrated subsystems on top of the verified v2.0 core across GPU (`sm_86` RTX 3060 + portable `sm_50+` scalar PTX, zero CUDA SDK), Linux OS + hot-loaded `.so` plugins (`0` AVX/AVX2/BMI1/BMI2, zero `/dev/shm`), bare-metal x86 QEMU (`-m 16M`), and Zero-Mathlib Lean 4.35.0 kernel proofs:

1. **Door 1 -- True `4,096`-Token Live Capacity + Physical 50% Rolling H2O + `.holo` Cold-KV SVD + Bit-Exact `.holo` v2 Session Snapshots:** Closes Neon Wave 56C's `V30-CATCH-1` (`sscores[1024]`/`d_cos[1024]`/`d_mask[1024]`) with shared-memory-tiled 128B-coalesced `B=8` `Q8_0` prefill, unbounded online tiled streaming GQA attention (`qwen_gqa_attn_streaming_bf16`), split RoPE-position/KV-slot decode (`qwen_rope_kv_slot_bf16`), race-free physical `4,096 -> 2,048` (`224 -> 112 MiB`, `2.00x` GPU KV capacity) compaction, real Layer-14 evicted cold-KV archival via hot-loaded `plugin_holo_kv_svd.so` (`15.98x`, `cos=0.912643`), and live signed `.holo` v2 KV snapshot save, full GPU KV wipe, and bit-exact `152,064`-float logit resume!
2. **Door 2 -- Active Interlocking Compass (`catos_active_compass.py`) + Live `9.115 GB` Qwen2.5-7B Surgical In-Place Persistent KV Belief Patching:** Answers NEO `OP203`/`OP205` (`0/6` blind, `0/6` passive `stat`, `6/6` Active Compass `magic_header` + Qwen-7B) and Compass `047`/`049` (`0/6` fixed order `S0->S1->S2`, `6/6` Active Interlocking Compass `S2->S0->S1` with `0` wasted probes + Qwen-7B), and scales Neon Wave 55B surgical persistent KV belief revision up to live `99.4%`-VRAM Qwen2.5-7B (`10.33x` frozen / `10.61x` replay with honest 3-way attribution, `12/12` Alpha revised + `12/12` Beta preserved, `0/12` stateless Beta, `0/12` foil false flips)!
3. **Door 3 -- Dynamic `dlopen()` Zero-AVX `.so` Plugin ABI + Portable 3-Tier Hardware Dispatcher + Unified Zero-Sidecar Binary `.holo` v2 Container:** Stable C11 ABI v1 (`catos_plugin_abi.h`) loading 3 zero-AVX `.so` plugins (`plugin_b3_wall3.so`, `plugin_qpr_osw26.so`, `plugin_holo_kv_svd.so`), portable `sm_86 dp4a` vs `sm_50+ scalar` (`384/384` exact cross-tier parity, `2.54x`), and unified binary `.holo` v2 container (`8.66 ms` warm boot, `2,538x` faster than cold build, **`0` sidecar `.bin` files**)!

```text
catos/
  lean/
    CatOS_RingAndB3_Theorems.lean   # 10 Zero-Mathlib Lean 4.35.0 kernel theorems (leanchecker-paranoid)
  include/
    catos_osw26_fast.h              # Radix-4 QPR NTT (1.331x) + 8-way Lazy-Accum Catalytic Strassen (1.508x)
    catos_ptx_qwen7_v4.h            # Vectorized v4 Qwen2.5-7B (~23.9 ms/tok) + 28-layer causal self-cat PTX
    catos_ptx_v30_dp4a.h            # Zero-SDK sm_86 FP16 Tensor Core (mma.m16n8k16) self-cat + dp4a 65K RAG
    catos_plugin_abi.h              # [v2.1] Stable C11 dynamic .so plugin ABI v1 + capability bitmask
    catos_ptx_v31_longctx.h         # [v2.1] Shared-mem B=8 Q8_0, streaming GQA/H2O, split RoPE/slot, sm_50+ scalar
  plugins/                          # [v2.1] Zero-AVX/BMI hot-loadable .so plugins (dlopen + ABI self-tests)
    plugin_b3_wall3.c               # Wall-3 B_3 4096-state + B_3^2 t=16 vs t=65 (1.44x CPU)
    plugin_qpr_osw26.c              # Radix-4 QPR NTT ED_n + Lazy-Accum Catalytic Strassen (1024/1024 exact)
    plugin_holo_kv_svd.c            # Pure-C11 Block Subspace SVD + int8/scale cold-KV .holo compressor (15.98x)
  substrates/
    catos_linux_os.c                # Zero-AVX Linux OS client on Neon Wave 52C catmemd_hardened_v2.c
    catos_gpu_runtime.c             # [v2.0 frozen] ~99.2% VRAM single-chunk OOM runtime + 3-stream PCIe gate
    catos_v21_runtime.c             # [v2.1] Unified 4-mode GPU runtime (4K H2O, surgical 7B KV, .holo v2, RPC)
  python/
    catos_corpus.py                 # [v2.0] 15 ms warm SHA-256-verified cached .holo v1.4.0 + 65,536 chunks
    catos_verifiers.py              # [v2.0] 6-Regime (24 prompt) live cognitive suite
    catos_cli.py                    # [v2.0] Permanent 8-command interactive CLI
    catos_v30_gate_suite.py         # [v2.0 frozen] Master gate & replay suite for catos-v30-99pct-os/001
    catos_holo_container.py         # [v2.1] Unified zero-sidecar binary .holo v2 container (8.66 ms warm boot)
    catos_active_compass.py         # [v2.1] Door 2A 12-episode Active Interlocking Compass on live Qwen-7B
    catos_v31_gate_suite.py         # [v2.1] Master 4-pillar pilot, freeze & replay for catos-v30-99pct-os/002
  catos_v30_pairs.json              # [v2.0 frozen] 36-pair virgin gate evidence (SHA-256 locked, untouched)
  catos_v30_results.json            # [v2.0 frozen] Full 4-pillar v2.0 record
  catos_v31_pairs.json              # [v2.1 frozen] 36-pair virgin gate evidence (SHA-256 locked)
  catos_v31_results.json            # [v2.1 frozen] Full 4-pillar v2.1 record
```

## 2. Verified Preregistered Gate Results (`catos-v30-99pct-os/002`, CatOS v2.1, 36 Virgin Pairs)

Hardware: NVIDIA GeForce RTX 3060 (`sm_86`, `11,909.8 MiB` GDDR6), running live pre-trained `Qwen/Qwen2.5-7B-Instruct-GGUF` (`9.115 GB` weights) plus dynamically sized `32,256-36,352`-token real 28-layer BF16 KV cache reaching **`99.31%-99.47%` physical VRAM occupancy**, where **EVEN ONE SINGLE `112.00 MiB` (`117,440,512 B`) `cuMemAlloc` fails with `CUDA_ERROR_OUT_OF_MEMORY` (`rc = 2`)** and zero extra `cuMemAlloc` calls occur afterward.

| Virgin Holdout Stratum (12 pairs each) | VRAM Occ (`kv_max_seq`) | CatOS v2.1 Mean | Baseline Mean | Speedup (Frozen / Replay) | 95% t-CI Net Margin | Kill-1 Signal | Noise / Drift / Sidecars |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `virgin_v31_surgical_kv_7b_s310101` (Door 2B: live 7B surgical KV belief patch vs fast `B=8` replay) | `99.41%` (`32,256`, `oom=2`) | `309.86 ms` | `3,199.94 ms` | **`10.33x`** / **`10.61x`** | **`+2,845.33 ms`** (`hw=44.75`) | `2,890.08 ms` | `0` (`12/12` A+B, `0/12` sl/foil) / `0` / `0` |
| `virgin_v31_4k_holo_h2o_s310102` (Door 1A+1B: `4,096->2,048` physical H2O + `.holo` SVD + snapshot) | `99.47%` (`33,792`, `oom=2`) | `2,111.50 ms` | `2,528.99 ms` | **`1.20x`** / **`1.20x`** | **`+395.71 ms`** (`hw=21.79`) | `417.50 ms` | `0` (`12/12` H2O vs `0/12` Rec50) / `0` / `0` |
| `virgin_v31_holo2_plugin_dispatch_s310103` (Door 3: `.so` plugins + cross-tier + `.holo` v2 RAG vs 3-stream PCIe) | `99.31%` (`36,352`, `oom=2`) | `289.80 ms` | `408.22 ms` | **`1.41x`** / **`1.35x`** | **`+85.24 ms`** (`hw=33.18`) | `416.98 ms` | `0` (`384/384` tier, `4608/4608` RAG) / `0` / `0` |

### Key Verified CatOS v2.1 Highlights
- **Honest 3-Way Attribution on Door 2B (Stratum 1):** `ordinary_full_replay = 3,199.94 ms`, `plain_selective_kv (zero catalysis) = 306.57 ms`, `catalytic_selective_kv = 309.86 ms` (pure Layer-14 `Z/2^32Z` catalytic transport overhead = `+3.29 ms`; speedup comes from selective in-place GPU KV reuse while Layer-14 catalysis verifies zero-drift cryptographic transport of the belief receipt). `min_sel_vs_ord_cos = 0.99568`, `12/12` Alpha revised, `12/12` Beta preserved, `0/12` stateless Beta, `0/12` foil false flips, `0` drift, Kill-2 caught.
- **True `4,096`-Token Physical KV Compaction + `.holo` Cold-KV + Bit-Exact Snapshot (Stratum 2):** `224.00 MiB -> 112.00 MiB` (`2.00x` physical GPU KV capacity), `12/12` early-needle recovery (`~160..400` inside `4,096` tokens) vs `0/12` for Recency-50%; hot-loaded `plugin_holo_kv_svd.so` compressed real evicted Layer-14 BF16 KV rows (`2,048 x 512`) by **`15.98x`** (`2,097,152 -> 131,216 B`, `cos = 0.912643`, `141.48 ms`); signed `.holo` v2 session snapshot (`117,440,560 B`) survived full GPU KV zero-wipe and restored in `535.39 ms` with `152,064/152,064` bit-exact float logits (`memcmp == 0`).
- **Door 2A Active Interlocking Compass (Pillar 2, `99.34%` VRAM, `oom_rc=2`, `0` drift):** `0/6` blind and `0/6` passive `stat`-only vs **`6/6`** Active Compass `magic_header` (`a < b, j = b`) on misleading-suffix OP203 artifacts; `0/6` fixed-order `S0->S1->S2` vs **`6/6`** Active Interlocking Compass `S2->S0->S1` (`0` wasted probes) on forced-order 3-station interlocks; all 12 traces cryptographically sealed in binary `.holo` v2 (`5,792 B`).
- **Door 3 Modularity, Portability & Unified `.holo` v2 (Pillar 1 + 2 + Stratum 3):** `0` AVX/AVX2/BMI1/BMI2 across all 3 `.so` plugins + `catos_v21_runtime`; `384/384` bit-exact cross-tier parity (`sm_86 dp4a` `6.486 ms` vs `sm_50+ scalar` `16.444 ms` = `2.54x`); unified `.holo` v2 container (`5,805,152 B`, `0` sidecar `.bin` files) warm-boots in **`8.66 ms`** (`2,538x` faster than `21,982.93 ms` cold build).
- **Frozen Regressions Verified Intact (Pillar 1 + 4):** `10/10` Zero-Mathlib Lean 4.35.0 theorems (`leanchecker-paranoid`), QEMU `-m 16M`, Neon Wave 52C Linux OS, frozen V30 `catos_v30_pairs.json` (`7c2d9e1c65e3ee392c10bebd9b3f8d71f61ff196ff50a0b755751bfcd4bdb580`), `v16 --verify == True`, and `v10` (`b6717206614077cb`).

## 3. Prior Frozen Gate Summary (`catos-v30-99pct-os/001`, CatOS v2.0, 36 Virgin Pairs)

Preserved 100% untouched in `catos_v30_pairs.json` and `catos_v30_results.json`:
- `virgin_v30_99pct_selfcat_s300101`: `110.09 ms` vs `169.07 ms` 3-stream PCIe (`1.54x` frozen / `1.90x` replay, `+57.39 ms` net, `112 MiB/L`).
- `virgin_v30_99pct_dp4a_rag_s300102`: `290.75 ms` vs `377.99 ms` 3-stream PCIe (`1.30x` frozen / `1.39x` replay, `+83.93 ms` net, `192 MiB/L`, `4,608/4,608` RAG).
- `virgin_v30_99pct_wall3_b3_s300103`: `223.81 ms` vs `337.34 ms` 3-stream PCIe (`1.51x` frozen / `1.40x` replay, `+101.29 ms` net, `194.25 MiB/L`, `12/12` `K_2` SAT).

## 4. Independent Replay & Interactive Usage

Independent scratch-only CatOS v2.1 replay (leaves frozen `catos_v31_*` and `catos_v30_*` untouched):

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_v31_gate_suite.py
```

Independent scratch-only CatOS v2.0 replay:

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_v30_gate_suite.py
```

## 5. Honest Scope & Open Problems

- Single local RTX 3060 (`sm_86`); `sm_50+` scalar fallback parity is verified on `sm_86` hardware rather than physical Maxwell/Phenom silicon.
- Door 2B surgical 7B KV speedup (`10.33x-10.61x`) comes from selective in-place GPU KV recomputation, not catalytic weight transport (pure Layer-14 transport adds `+3.29 ms` while verifying zero-drift cryptographic staging).
- Door 1A cold-KV `.holo` SVD archival (`15.98x`, `cos=0.912643`) verifies spectral reconstruction of real evicted Layer-14 KV rows without re-injecting compressed cold rows into mid-attention; full `4,096`-token prefill takes `~60s/episode` on one RTX 3060.
- Door 2A Active Interlocking Compass uses constructed diagnostic probe menus and 3-station interlock graphs rather than open-ended shell sessions.
- All five formal complexity-theory C-Walls (`C-Wall 0..4`) and `NC^2 <= CL` remain **`OPEN`**.
