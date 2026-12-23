# CatOS v4.0 -- Modular Plugin Architecture (0% GPU Core)

`catos/v4/` is the clean, modular, desktop-safe next generation of **CatOS**. It leaves all frozen CatOS v2.0..v3.1 (`catos/` v30..v34) files 100% untouched and splits the OS into four independently upgradeable modules that run and test at **0% GPU** on CPU while plugging cleanly into any real local model runtime when you want full prose generation.

## 1. Four Independent Modules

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
