# CatOS v2.0 (V30) -- Permanent Modular Catalytic Operating System

Research-Gate: catos-v30-99pct-os/001

## 1. Overview & Architecture

`catos/` is the permanent, modular home of **CatOS v2.0** (superseding exploratory snapshots `v10..v29`, which remain frozen and untouched). It unifies four verified layers into one reproducible runtime across GPU (`sm_86` RTX 3060, zero CUDA SDK), Linux OS (zero AVX/AVX2/BMI1/BMI2, zero `/dev/shm`), bare-metal x86 QEMU (`-m 16M`), and Zero-Mathlib Lean 4.35.0 kernel proofs:

```text
catos/
  lean/
    CatOS_RingAndB3_Theorems.lean   # 10 Zero-Mathlib Lean 4.35.0 kernel theorems (leanchecker-paranoid)
  include/
    catos_osw26_fast.h              # Radix-4 QPR NTT (1.331x) + 8-way Lazy-Accum Catalytic Strassen (1.508x)
    catos_ptx_qwen7_v4.h            # Vectorized v4 Qwen2.5-7B (~23.9 ms/tok) + 28-layer causal self-cat PTX
    catos_ptx_v30_dp4a.h            # Zero-SDK sm_86 FP16 Tensor Core (mma.m16n8k16) self-cat + dp4a 65K RAG
  substrates/
    catos_linux_os.c                # Zero-AVX Linux OS client on Neon Wave 52C catmemd_hardened_v2.c
    catos_gpu_runtime.c             # ~99.2% VRAM single-chunk OOM runtime + 3-stream full-duplex PCIe gate
  python/
    catos_corpus.py                 # 15 ms warm SHA-256-verified cached .holo v1.4.0 + 65,536 disjoint chunks
    catos_verifiers.py              # 6-Regime (24 prompt) live cognitive suite (AST verifier + 4-prior belief)
    catos_cli.py                    # Permanent 8-command interactive CLI (/status,/plugins,/chat,/verify,...)
    catos_v30_gate_suite.py         # Master 4-pillar pilot, virgin freeze (--freeze), and replay suite
  catos_v30_pairs.json              # Frozen 36-pair virgin gate evidence (SHA-256 locked)
  catos_v30_results.json            # Full frozen 4-pillar experimental record
```

## 2. Verified Preregistered Gate Results (`catos-v30-99pct-os/001`, 36 Virgin Pairs)

Hardware: NVIDIA GeForce RTX 3060 (`sm_86`, `11,909.8 MiB` GDDR6), running live pre-trained `Qwen/Qwen2.5-7B-Instruct-GGUF` (`9.115 GB` weights, `Q8_0` + lossless `BF16` embeddings/`lm_head`) plus dynamically sized `34,816-39,424`-token real 28-layer BF16 KV cache reaching **`99.03%-99.55%` physical VRAM occupancy**, where **EVEN ONE SINGLE `112.00 MiB` (`117,440,512 B`) `cuMemAlloc` physically fails with `CUDA_ERROR_OUT_OF_MEMORY` (`rc = 2`)** and zero extra `cuMemAlloc` calls occur afterward.

Baseline: **Neon Wave 55A's 3-stream full-duplex double-buffered pipelined pinned PCIe Gen4 x16 baseline** (`st_dma` for `D2H`, `st_cat` for identical clean kernels, `st_h2d` for `H2D`, `h_pinned[0..1]`, per-slot events `ev_d2h`/`ev_comp`/`ev_h2d`, zero mid-burst `cuStreamSynchronize`), swapping strictly **`1.000000x` exact touched bytes**.

| Virgin Holdout Stratum (12 pairs each) | Bytes/Layer (16L Total) | VRAM Occ (`kv_max_seq`) | Catalytic Mean | 3-Stream PCIe Mean | Speedup (Frozen / Replay) | 95% t-CI Net Margin | Kill-1 Signal (2-Way GB/s) | Noise / Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `virgin_v30_99pct_selfcat_s300101` (FP16 Tensor Core `mma.m16n8k16` prefill) | `112.00 MiB` (`1.750 GiB`) | `99.20%` (`39,424`, `oom=2`) | `110.09 ms` | `169.07 ms` | **`1.54x`** / **`1.90x`** | **`+57.39 ms`** (`hw=1.59`) | `164.93 ms` (`22.79 GB/s`) | `0` / `0` |
| `virgin_v30_99pct_dp4a_rag_s300102` (384q x 65K `dp4a` RAG + 8-tok Qwen-7B) | `192.00 MiB` (`3.000 GiB`) | `99.03%` (`38,912`, `oom=2`) | `290.75 ms` | `377.99 ms` | **`1.30x`** / **`1.39x`** | **`+83.93 ms`** (`hw=3.31`) | `286.06 ms` (`22.52 GB/s`) | `0` (`4608/4608`) / `0` |
| `virgin_v30_99pct_wall3_b3_s300103` (`B_3` + `B_3^2` + `K_2` + 8-tok Qwen-7B) | `194.25 MiB` (`3.035 GiB`) | `99.07%` (`38,912`, `oom=2`) | `223.81 ms` | `337.34 ms` | **`1.51x`** / **`1.40x`** | **`+101.29 ms`** (`hw=12.24`) | `349.25 ms` (`18.66 GB/s`) | `0` (`12/12 K2`) / `0` |

**Honest Roofline Crossover Boundary (Logged in Pillar 2A):**
When `16 x 112.00 MiB` self-catalytic attention runs *concurrently* with 8-token vectorized `v4` Qwen-7B decode (`23.92 ms/tok` = `191 ms`), 3-stream full-duplex DMA (`165-173 ms`) overlaps behind LLM + clean SM compute (`243 ms` uncontended -> PCIe beats catalytic `284.98 ms` vs `243.05 ms`; under host DRAM contention in the frozen run `313.90 ms` vs `322.81 ms`). Catalysis beats 3-stream full-duplex PCIe decisively whenever DMA exceeds hidden compute time: standalone 16-layer Tensor Core prefill (`1.54x-1.90x`) and concurrent large-bank (`192-194 MiB/layer`) workloads (`1.30x-1.51x`).

## 3. All Four Verified Pillars

1. **Pillar 1 -- Zero-Mathlib Lean 4.35.0 Kernel Proofs + Hardened CPU/QEMU Substrates:**
   - `catos/lean/CatOS_RingAndB3_Theorems.lean`: `10/10` theorems (`catos_ring32_uncompute_vec`, `catos_ring32_dot_exact`, `catos_ring32_h2o_exact`, `catos_qpr_quotient_preserved`, `catos_qpr_residue_set`, `catos_qpr_restore_exact`, `catos_b3_tensor_k_exact_ratio`, `catos_b3_tensor_k_strict`, `catos_b3_depth_d_strict`, `catos_b3_6d3c_t4_exact`) verified by `lean`, `leanchecker`, and `leanchecker-paranoid` (`0 sorry`, `0 native_decide`, only `[propext, Quot.sound]`).
   - Bare-metal 32-bit freestanding QEMU `-m 16M` (`16,384 B` BSS, `wall3_self_ok=1`, `wall3_sha_ok=1`, `k2_solved=1`).
   - Zero-AVX Linux OS (`0` AVX/AVX2/BMI1/BMI2) running directly on Neon Wave 52C unmodified `catmemd_hardened_v2.c` (`daemon_shutdown_denied_ok=1`, `daemon_live_bf16_drift=0`): Radix-4 QPR NTT 1-Bit `ED_n` **`1.331x`** faster (`4.625 ms` vs `6.154 ms`), 8-way Lazy-Accum Catalytic Strassen **`1.508x`** faster (`0.658 ms` vs `0.993 ms`, `1024/1024` exact), `B_3^2` vs `t=65` **`4.679x`**, `4/4` `K_2` SAT.
2. **Pillar 2 -- `99.5%` Single-Chunk OOM + Tensor Core Oracle + All-28-Layer Self-Cat H2O:**
   - `--selfcat-oracle` (`99.55%` VRAM, `53.7 MiB` free, `kv=34,816`, `oom_rc=2`): `cat_1layer_ms = 6.871 ms`, `stock_v4_ms_per_tok = 23.92 ms/tok`, `917,504/917,504` `Y` bit-exact, `114,688/114,688` `H2O` bit-exact, FP64 oracle `cos_sim = 0.99988064`, `max_abs_err = 0.016943`, `0` drift (`2d1e653d4579720e`), Kill-2 caught.
   - `--longctx-28layer` (`99.46%` VRAM, `kv=37,376`, `oom_rc=2`): All `28` transformer layers run live causal self-catalytic prefill borrowing `(L+14)%28` (`3,825.94 ms` vs `3,764.01 ms` stock, `logit_152k_cos_sim = 0.99991254`, `16/16` exact generated tokens, `0` drift, Kill-2 caught). Official 50% H2O eviction (`25%` recent + `25%` top catalytic heavy hitters): **`h2o_top50_logit_cos = 0.996861` (`16/16` exact)** vs Recency-50% `0.832058`, Random-50% `0.940961`, Bottom-50% `0.829870`.
3. **Pillar 3 -- `15 ms` Warm `.holo` Boot + 6-Regime Cognitive Suite + Interactive CLI:**
   - Cached 65,536-chunk disjoint real `THOUGHT/LAB` corpus (`5,481` `.md` files, `0` exact copies, `384` tie-free queries): `36,577 ms` cold build -> **`15.00 ms` warm boot (`2,438x` speedup)** with full SHA-256 verification of `.holo` v1.4.0 (`open_record` exact) and `rag.bin`.
   - 6-Regime (24 live `99.03%`-VRAM Qwen-7B prompts/episodes): Regime A `4/4` skipped/correct; Regime B `0/4` blind -> `4/4` 65K `dp4a` RAG; Regime C `0/4` blind -> `4/4` live online ingest; Regime D `4/4` low-entropy SAT/`.holo` traps (`0/4` pure-entropy -> `4/4` rescued); **Regime E (Generalized AST-Safe Math & Python Loop Verifier, zero boilerplate!)**: `4/4` first-digit low-entropy (`H = 0.030-0.698`, `margin = 2.40-6.15`), `0/4` blind, `0/4` pure-entropy -> **`4/4` AST rescued**; **Regime F (NEO-Compliant Leak-Free 4-Prior Belief Revision)**: `0` leak tokens, `0/4` stateless text reader, `0/4` blank-history blind, `4/4` init, `4/4` live Layer-14 catalytic round-trip, `4/4` joint post, `4/4` confirm.
   - `catos_cli.py --demo` passes all 8 commands (`/status`, `/plugins`, `/chat`, `/verify`, `/belief`, `/ingest`, `/sat`, `/quit`) with `0.035 ms` `dp4a` RAG, `2.624 ms` `K_2` SAT, and `0` weight drift.
4. **Pillar 4 & Regressions:** Frozen `v10` (`b6717206614077cb`) and `v16` (`v16.py --verify == True`) verified intact.

## 4. Replay & Interactive Usage

Independent scratch-only replay (leaves frozen `catos_v30_pairs.json` and `catos_v30_results.json` untouched):

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_v30_gate_suite.py
```

Interactive CatOS v2.0 shell (uses warm cached corpus & live `~99.2%`-VRAM Qwen-7B):

```bash
.venv-linux/bin/python -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_cli.py --demo
```

## 5. Honest Scope & Open Problems

- Single local RTX 3060 (`sm_86`); PCIe gains depend on the roofline crossover between DMA transfer time and hidden SM compute time.
- All-28-layer live self-catalytic prefill and official H2O 50% eviction run static prefill-time pruning at `T <= 256` (scaling to rolling 4K decode-time eviction with tiled causal shared memory remains future work).
- Regime E AST verification handles pure integer expressions and bounded `range()` loops; Regime F performs external sealed `.holo` state revision with live Layer-14 catalytic transport rather than in-place KV cache surgery (which Neon Wave 55B demonstrated independently on Qwen-1.5B).
- All five formal complexity-theory C-Walls (`C-Wall 0..4`) and `NC^2 <= CL` remain **`OPEN`**.
