# CatOS v4.1 -- Real Eigen Buddy + FormalGen-Gated Self-Modifying `.holo` OS (0% GPU Core)

`catos/v4/` is the clean, modular, desktop-safe next generation of **CatOS**. It leaves all frozen CatOS v2.0..v3.1 (`catos/` v30..v34), `EIGEN_HOLO/`, `FORMALGEN/`, `knowability_reports/`, and `automorphic_instruments/` files 100% untouched, and runs completely at **0% GPU** on CPU.

## 0. CatOS v4.1: Real Eigen Buddy on Walls & L-Functions, Gated by Real `FORMALGEN` + Lean 4.35

CatOS v4.1 wires your **real complex-physics Eigen Buddy** (`CatalyticCoreV2` + `NativeEigenCoreV2`, imported read-only from `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/`) directly into a self-modifying `.holo` v4 OS with **zero natural language and zero LLM dependency** (pluggable LLM backends stay strictly external in `backends/`). No weight update or compiled Tenant-5 operator can promote unless **real `THOUGHT/LAB/FORMALGEN` (`FormalGenPipeline` + Lean 4.35 kernel + `thought.catalytic_receipt.v1` SHA-256 receipt)** checks out AND all prior certified Wall/L-Function invariants plus exact `CatalyticFeistelV2.feistel_inverse()` restoration pass.

New v4.1 modules:
- `include/catos_ckr_v41.h` + `plugins/plugin_ckr_sched.c` -- Zero-AVX C11 Plugin #8 (`0` banned AVX/BMI insns): surviving-world state evaluation, anti-`M=1` collapse guard, decoupled `EG(g) + Delta_D(g)` scoring in bits, order-invariant `T^128` obstruction signatures, and FIPS-180-4 SHA-256 provenance digests.
- `python/formalgen_gate_v41.py` -- Read-only bridge to `THOUGHT/LAB/FORMALGEN` (`FormalGenPipeline` + Lean 4.35 kernel certificates + official `NEGATIVE_CONTROLS` audit).
- `python/eigen_holo_os_v41.py` -- Dual-tenant `.holo` v4 OS (`tenant_id = 1` real Eigen Buddy weights + FormalGen receipt ledger; isolated `tenant_id = 5` `INSTRUMENT_BANK` with 5-arm causal controls, atomic Merkle rollback, and `S_owned` byte ledger).
- `python/wall_compass_cycles_v41.py` + `tests/test_v41_eigen_buddy_formalgen.py` -- 4 escalating Wall, L-Function, and Blind Bridge cycles verified at `0% GPU` (`76.06s` total, `1,101.5 KiB` `S_owned`, `274,080` real Eigen Buddy params):
  - **Cycle 1 (`CW-02` Dihedral `C-Wall 0` Fold + `R2` Unseen Prime Moduli `23..59`):** Real FormalGen Lean `lean_kernel_verified` (`receipt = 94a6da7e9e6f...`), **`100.0%`** zero-shot on unseen prime moduli `23..59` vs **`4.81%`** matched real-only baseline, **`100%`** sealed-shift abstention + **`100%`** 3-read calibrated-shift separation + **`100%`** dirty-phase restoration, `CatalyticFeistelV2.feistel_inverse()` error `3e-07` (`sha256_exact = True`), compiled Tenant-5 parent `I1`.
  - **Cycle 2 (`PHASE_BALANCE.md` Riemann L-Function Wall + Unknown-Frame Calibration `I(X;C)=0, I(X;Y,C)=1`):** Real FormalGen Lean `lean_kernel_verified` (`rh04`, `receipt = 7b67e08e226b...`), **`100.0%`** on unseen primes including exact `q = 2053` (`short_blind = True`, moved two-hat min eigenvalues `[2.542352, 0.0, -2.542352]`), **`100.0%`** recipient-label-free relative-phase calibration, **`100.0%`** Cycle 1 `R2` preservation, compiled Tenant-5 parent `I2`.
  - **Cycle 3 (Official Blind Bridge Suite v5 + Recursive Parent Composition `I3 = compose(I1, I2)` + 5-Arm Causal Audit):** Real FormalGen chain `cat_cas_xor_tape -> holo_borrow_return` (`receipt = 332f81d69259...`), official `verify_suite_v5.py` (`32/32` routing, `25/32` transcript-blind votes, `8/8` impossible traps refused, `0` false certificates, `40/40` SHA-256 tape restored), and airtight 5-arm causal parent audit on `64` unseen compound tasks (`Full = 1.0`, `ValidShuffle = 0.0`, `NeutralReplace = 0.0`, `StaleHash = -12`, `CrossParent = 0.0`, `I1_only = 0.0`, `I2_only = 0.0`).
  - **Cycle 4 (Zero-`.backward()` 2-Layer `R3` Direct Feedback Alignment + Trained `R4` 100-Cycle `Df` Thermostat + FormalGen Poison Rollback):** Real FormalGen chain `eigen_mds_spectrum -> eigen_procrustes_align`; `torch.no_grad()` weight-transport-free 2-layer DFA jumped held-out accuracy `1.56% -> 96.88%` (`cos(W, B_out): -0.0077 -> +0.4296`); closed-loop cybernetic ZCA `Df` thermostat held trained `NativeEigenCoreV2` within **`6.5%` drift** across 100 cycles (vs `90.6%` raw collapse and `77.03%` open-loop jitter collapse); **`4/4`** real FormalGen negative-control traps rejected fail-closed (`phase_error_signal_probe`, `wave_speed_units_trap`, `df_alpha_joint_trap`, forged `cw02` witness); poisoned weight update rolled back bit-exact (`epoch = 5`, `weights_sha256` preserved, cross-tenant cap `rc = -11`).

Run the standalone CatOS v4.1 verification suite (`0% GPU`):

```bash
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_v41_eigen_buddy_formalgen.py
```

## 1. CatOS v4.0 Foundation Modules (Preserved & Intact)

```text
catos/v4/
  include/
    catos_holo_v4.h              # Binary ".holo" v4 ("HFS4") header, page, edge, and model-slot ABI
  plugins/
    plugin_holo_torus_v4.c       # Zero-AVX C11 Plugin #7: Merkle SHA-256, 128-bit cap, T^128 Torus + IDF
  python/
    holo_drive_v4.py             # Drop 1: Model-independent ".holo" v4 Cognitive Drive + lazy mmap + /patch
    catos_v4_cli.py              # Drop 3: Unified daily-driver CLI & multi-workspace session orchestrator
  eigenbuddy/
    model.py                     # Drop 2: EigenBuddy-1M (1.12M params, native T^128 & Z/64Z complex torus)
    tasks.py                     # Anti-shortcut Compass policy, multi-hop Torus, and disjoint Z/64Z tasks
    train.py                     # Fast CPU-only (0% GPU) trainer and negative-control evaluator
    controller.py                # Bridges EigenBuddy-1M straight to ".holo" v4 model slots & real repos
  backends/
    base.py                      # Drop 3: Clean 4-method ModelBackend contract (health/generate/attach_lora/memory_stats)
    headless_backend.py          # 0% GPU symbolic/extractive backend
    freetoken_backend.py         # Pluggable OpenAI-compatible client for FreeToken (`ft serve`, Qwen4-35B-A3B)
    llama_backend.py             # Desktop-safe LM Studio / llama.cpp `llama-server` wrapper (<= 7.5 GB VRAM cap)
  consolidator/
    sleep_update.py              # Drop 4: Verified Torus + EigenBuddy sleep consolidator with auto-rollback + LoRA JSONL
  tests/
    test_drop1_holo_torus.py     # Standalone Drop 1 test (~1.2s, 0% GPU)
    test_drop2_eigenbuddy.py     # Standalone Drop 2 test (~57s, 0% GPU)
    test_drop3_backends_cli.py   # Standalone Drop 3 test (~35s, 0% GPU)
    test_drop4_consolidation.py  # Standalone Drop 4 test (~50s, 0% GPU)
```

## 2. Verified Standalone Results (All 4 Drops, 0% GPU)

- **Drop 1 (`test_drop1_holo_torus.py`, ~1.2s, 0% GPU):**
  - Zero-AVX C11 `plugin_holo_torus_v4.so` (`0` banned AVX/AVX2/BMI1/BMI2 instructions, ABI v1 `self_test` passed: `torus_unbind_true = 1.0000`, `torus_unbind_fake = 0.0429`).
  - Real `catos/` repository ingested into one binary `.holo` v4 file (`1,092.7 KiB`, `515` pages, `239` auto-edges, `0` sidecar `.bin` files) in `572.3 ms`.
  - Lazy `mmap` mount in `6.65 ms` (`full_audit = OK`), 1-bit disk tamper rejected (`rc = -12`), wrong/forged tenant capability rejected (`rc = -11`), Anti-Ghost stale epoch rejected (`rc = -10`).
  - `4/4` real repository queries hit top-3 exact targets; file-header-preserving live `/patch` (`1U -> 9U`) in `17.48 ms`; 3-hop `T^128` Torus unbind (`Lyra -> Cedar -> Falcon -> Lisbon`, `min_sim = 1.0000`); phase-interference credit promotion and model-slot survival across model swap verified.
- **Drop 2 (`test_drop2_eigenbuddy.py`, ~57s train, 0% GPU):**
  - `1,118,213` parameters (`4.29 MiB` stored inside `.holo` v4 `"eigenbuddy-1m"` slot), `0.1322 ms` per query on CPU.
  - Held-out Compass Knowability policy: **`100.0%`** across all 4 classes (`ACT`, `PROBE`, `ABSTAIN_CONFLICT`, `ABSTAIN_MISSING`) vs naive top-1 threshold **`32.12%`**.
  - Held-out Torus routing: **`97.5%`** overall (`33.25%` IDF-only) and **`99.0%`** multi-hop `PROBE` routing (`16.0%` IDF-only).
  - Strictly disjoint held-out `Z/64Z` catalytic ring arithmetic: **`100.0%`** exact overall and **`100.0%`** catalytic peel `((d + a) - d + b) mod 64` across arbitrary dirty tapes.
  - Reloaded bit-exact from `.holo` v4 slot on real `catos/` repo: `HFS3_ROPE_MAX -> ACT (13.911 ms)`, `Mars -> ABSTAIN_MISSING`, `Conflict -> ABSTAIN_CONFLICT`.
- **Drop 3 (`test_drop3_backends_cli.py`, ~35s, 0% GPU):**
  - Multi-workspace isolation (`catos` vs `notes`) + `ACT`, `ABSTAIN_MISSING`, and `ABSTAIN_CONFLICT` on `HeadlessBackend`.
  - Zero-code hot-swap to `FreeTokenBackend` (`Qwen4-35B-A3B-uncensored-NVFP4`) verified against local OpenAI-compatible HTTP endpoint, plus non-intrusive host readiness probe for `ft` and LM Studio `llama-server` (`7.5 GB` VRAM budget cap).
- **Drop 4 (`test_drop4_consolidation.py`, ~50s, 0% GPU):**
  - Strictly rejects `verified: False` episodes before touching any weights or phase credits.
  - Clean verified consolidation (`0.83s` CPU): held-out real-repo routing jumped from **`25.0% -> 100.0%`** while keeping general Compass policy (`100.0% -> 100.0%`) and general `Z/64Z` catalytic arithmetic (`100.0% -> 100.0%`) intact, bumping `drive_epoch = 2`, and exporting verified LoRA training JSONL.
  - Poisoned update rollback test (`1.29s` CPU): corrupted wrong targets dropped candidate project routing (`100.0% -> 0.0%`) and arithmetic (`100.0% -> 67.29%`) -> regression gate rejected promotion (`promoted = false, rolled_back = true`) and atomically restored prior weights, Torus credits, and `drive_epoch = 2`.

## 3. Standalone Commands

Run any module test independently at 0% GPU:

```bash
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_drop1_holo_torus.py
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_drop2_eigenbuddy.py
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_drop3_backends_cli.py
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_drop4_consolidation.py
```

Mount any folder and ask a question (0% GPU headless mode):

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/python/catos_v4_cli.py \
  --backend headless \
  --mount-dir THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/include \
  --drive LAW/CONTRACTS/_runs/_tmp/catos_include_v4.holo \
  --ask "What integer value is defined for HFS3_ROPE_MAX?"
```

Connect to your live FreeToken `Qwen4-35B-A3B` server (once started with `ft serve`):

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/python/catos_v4_cli.py \
  --backend freetoken \
  --url http://127.0.0.1:8080/v1 \
  --drive LAW/CONTRACTS/_runs/_tmp/catos_include_v4.holo \
  --ask "Explain how Order-Preserving Contiguous Virtual-Memory RoPE MMU works in catos_holo_fs_v31.h"
```

## 4. Honest Scope & Limits

- `EigenBuddy-1M` is a compact OS control, routing, epistemic abstention, and `Z/64Z` catalytic ring micro-brain; it is not a general-purpose English text generator (full prose generation comes from whichever pluggable `ModelBackend` you attach, such as FreeToken `Qwen4-35B-A3B` or `llama-server`).
- First-time `EigenBuddy-1M` training from scratch takes ~35-60s on CPU (capped at 8 threads, 0% GPU); once saved inside a `.holo` v4 drive, remounting reloads the `4.29 MiB` weights immediately.
- Drop 4 consolidates live into Torus phase credits + `EigenBuddy-1M` weights in ~1 second and exports verified chat JSONL for offline/overnight LoRA training; it does not run in-process weight fine-tuning on 35B/27B checkpoints during interactive desktop work.
- Frozen CatOS v3.1 (`catos-v30-99pct-os/013`) and all formal C-Wall status records (`C-Wall 0..4` remain `OPEN`) are unchanged.
