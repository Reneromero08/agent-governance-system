# CatOS v4.3 -- Unified EigenBuddyV3 + Fast C11 Phase Kernel + DoS-Safe Tenant-5 + Real L-Functions (0% GPU Core)

Research-Gate: diagnostic local CatOS v4.2/v4.3 and EigenBuddyV3 ablation and microbenchmark report only (no Wall-2 crossing or formal promotion claim)

`catos/v4/` is the clean, modular, desktop-safe next generation of **CatOS**. It leaves all frozen CatOS v2.0..v3.1 (`catos/` v30..v34), pinned v1/v2 `EIGEN_HOLO` cores, `FORMALGEN/`, `riemann_holtz_2612/`, `neo_catalytic_bridge/`, `knowability_reports/`, and `automorphic_instruments/` files 100% untouched, and runs completely at **0% GPU** on CPU.

## 0B. CatOS v4.3 / EigenBuddyV3 Upgrades (Verified `192.90s`, `0% GPU`)

Opt-in unified brain in `THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v3.py`, paired with zero-AVX C11 Plugin #9 (`include/catos_eigen_v3.h`, `plugins/plugin_eigen_v3.c`), `.holo` v4 + `FORMALGEN` bridge (`python/eigen_v3_holo_bridge.py`), and 5-seed verification suite (`tests/test_v43_eigen_buddy_v3.py`):

- **G0 (Zero-AVX C11 Plugin #9 & Full-Stack Reversibility):** `plugin_eigen_v3.so` (`0` banned AVX/BMI insns) verified **`1000/1000` 0-bit exact Q15 catalytic dirty-tape restorations** across `T = 8` steps (`d = 32` complex) in **`110.74 us/episode`**. `EigenBuddyV3` is end-to-end invertible across all layers (`Q16` exact-lattice error = **`0.0`**, SHA-256 exact; continuous Cayley unitary error = `2.68e-5`) and runs **`1.47x` faster** on CPU than the v2 dual-core pair (`CatalyticCoreV2 + NativeEigenCoreV2`).
- **G1 (Wave 65A `S_clean = 0` Catalytic Dirty-Tape Crucible, 256 Unseen Tapes):**
  - `EigenBuddyV3 (Q16)`: **`95.70%`** task accuracy, **`100.00%` (`256/256`)** bit-exact SHA-256 restore (`max_abs_err = 0.0`), **`95.70%`** joint task+restore.
  - `CatalyticCoreV2` (under fresh arbitrary dirty tapes): `49.61%` task, `0.0%` exact restore (`0.0%` joint); matched irreversible `Real-GRU`: `0.0%` joint; `freeze_tape` kill control: `50.39%` (chance).
- **G2 (Official `EIGEN_BUDDY` Open Targets `R1`, `R2`, `R5` across 5 Seeds):**
  - `R1` (held-out multiplication, zero lookup table, zero per-op params): **`94.67% +/- 0.56%`** (vs `NativeEigenCoreV2` `93.33%`, clearing `L1 >= 90%`).
  - `R2` (zero-shot unseen prime moduli `23..59` natively inside core, zero external `za * zb`): **`98.82%`** vs `Real-MLP` `96.53%` at `2.8x` fewer parameters (clearing `L2 >= 90%`).
  - `R5` (signed phase arithmetic, `Re+Im` vs matched `Re-Only` readout): **`95.1%` vs `43.8%` (`+51.3%` margin**, clearing `L5 >= +10%`).
- **G3 (Built-In `R3` Zero-`.backward()` DFA + `R4` Cybernetic `Df` Thermostat + `.holo` `FORMALGEN` Self-Mod):**
  - `DirectFeedbackTrainerV3` (`torch.no_grad()`): **`10.0% -> 100.0%`** (`cos(W2, B_out): 0.0357 -> 0.5471`).
  - `CyberneticDfThermostatV3` (100 cycles): **`1.59%` drift** vs **`97.94%` raw collapse** (clearing `L3`/`R4 < 10%`).
  - Live `.holo` v4 + real `FORMALGEN` Lean 4.35 promotion (`True`) and bit-exact atomic rollback on poisoned weight blowup (`sha256_exact = True` in RAM and on disk).
- **G4 (Real Frontier Benchmarks):**
  - 20 real `moonshot_core/candidates/*.py` Wall-2 files (5-fold CV, generic AST + early `w=8,16` ratios only, zero hook-name flags): **`100.0%`** (`0` false crossings, `wall2_branch_status = OPEN`).
  - 9 strictly unseen real arithmetic L-functions (`prime_phase_forms.py`, 5 seeds): **`100.0% +/- 0.0%`**, including **`5/5` seeds** detecting completely unseen `Davenport-Heilbronn (DH)` and keeping unseen `RS` clean.

Run the standalone CatOS v4.3 / EigenBuddyV3 verification suite (`0% GPU`):

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_v43_eigen_buddy_v3.py
```

## 0A. CatOS v4.2 Upgrades (Verified `57.91s`, `0% GPU`, 100% Backward Compatible with Waves 61-64)

1. **Native C11 Phase-Numeric & Log-Scale Encoders + 62x Query Speedup (`catos_holo_v4.h`, `plugin_holo_torus_v4.c`, `holo_drive_v4.py`):**
   - Added zero-AVX C11 `hfs4_torus_encode_numeric_phases` (32 default non-mod-12 bases `{2..35}` across 4 octaves), `hfs4_torus_encode_log_phases`, `hfs4_torus_batch_similarity` (16384-entry `cos` LUT), and `hfs4_tokenize_hashes` (`0` banned AVX/AVX2/BMI1/BMI2 instructions via `objdump`).
   - Added cached inverted token-hash index + C-contiguous phase buffers in `HoloDriveV4.query()`: **`0.941 ms/query`** vs **`58.7 ms`** full-scan C11 (**`62.4x` faster**, `0.000000` max score diff on `1,191` real repo pages) and **`118.7x` faster** batch torus similarity vs Python loop.
2. **DoS-Safe AST-Sandboxed Executable Tenant-5 Runtime (`python/ckr_sandbox_v42.py`):**
   - First-class executable `def run(ctx, obs)` Tenant-5 instruments stored in an isolated `tenant_id = 5` `.holo` v4 drive, gated fail-closed by real `FORMALGEN` receipts, C11 `plugin_ckr_sched.so` provenance SHA-256, cross-tenant cap denial (`rc = -11`), and 1-byte Merkle tamper rejection (`rc = -12`).
   - Compile-time `_DoSGuardTransformer` injects `_ckr_tick()` step caps, `_ckr_pow()`, `_ckr_mul()`, and `_ckr_range()` caps: **`10/10`** security & DoS attack vectors (`import os`, `eval`, `open`, dunders, missing `run`, `while True:`, `range(10**9)`, `9**9**9`, `"A"*10**9`, `try/except` bypass) blocked fail-closed in **`<= 0.89 ms`**.
   - Passive `CkrExperienceLoggerV42` (`114` logged records, zero mid-run weight updates) and live `plugin_ckr_sched.so` evidence scoring with zero hardcoded probability literals.
3. **Real Arithmetic L-Functions Suite (`python/arithmetic_lfunc_v42.py`, `2.09s`):**
   - Imports `coefficients`, `log_derivative`, and `form` strictly read-only from `THOUGHT/LAB/CAT_CAS/active/riemann_holtz_2612/prime_phase_forms.py` and gates Tenant-5 instruments via real `FORMALGEN` + Lean 4.35 (`rh01` & `rh04`, `lean_kernel_verified`).
   - Evaluates **19 genuine arithmetic L-functions**: 12 on-line Euler-product L-functions (`zeta`, `chi_mod3/4/5/7`, `Delta`, `RS`, monic Heegner class-number-1 Epstein zetas `Z_1, Z_2, Z_3, Z_4, Z_7`) vs 7 off-line L-functions (`Davenport-Heilbronn DH` and Epstein `Z_55, Z_64, Z_81, Z_100, Z_121, Z_144`), plus the blind `q = 2053` local radial crossing.
   - Single `W2` catches `DH` (`-0.786`) but misses all 6 Epstein `Z_k` (`13/19 = 68.4%`); single unfiltered `W9` catches all 6 Epstein `Z_k` but misses `DH` (`18/19 = 94.7%`); Stage-2 composed `W2+W9` (live `ctx.call_parent()`) and `W9_filtered` both hit **`19/19 (100.0%)`** (`5-arm causal: full=1.0, valid_shuffle=0.6316, neutral/corrupt/no_parent=0.0`).
4. **Open-Ended Empty-Bank Synthesis on 100% Non-Overlay Real Codebases & Live Wall-2 Hunter (`python/open_synthesizer_v42.py`):**
   - Pluggable `ModelBackendV42` (`FreeTokenBackendV42` Qwen4-35B-A3B, `LlamaServerBackendV42`, or fast `0% GPU` `DeterministicASTSynthesizerV42`) + optional CPU `nomic-embed-text-v1.5` (`-ngl 0`) projector with C11 fallback.
   - **Non-Overlay Real Codebases (`3.66s`, ZERO planted `REF_TARGET` files):** Boots Tenant 5 empty, synthesizes Stage-1 C+Python primitives on `catos/v4/`, composes Stage-2 cross-file resolver via `ctx.call_parent()`, and transfers zero-shot to `30` natural cross-file episodes across `catos/include` (`100%`), `FORMALGEN/formalgen` (`100%`), and `EIGEN_HOLO/eigen_buddy/core` (`90%`): **`96.67%` vs equal-budget Cold-Flat `60.0%` (`+36.67%`)**; 5-arm causal (`full=0.9667, valid_shuffle=0.40, neutral/corrupt/no_parent=0.0`).
   - **Autonomous Wall-2 Hunter (`0.25s`):** Mounts read-only `TREE_LEDGER.md` + `core_wall2_harness.py` in `.holo` v4, skips 4 pruned families (`pebbling`, `tiling`, `Redheffer`, `Savitch`), screens 8 live candidates across all 3 unrestricted Wall-2 families (`8/8` exact verdict matches, `0` false crossings, positive sensitivity trigger fires `CANDIDATE_CROSSING`, `wall2_branch_status = OPEN`).
5. **Honest 5-Seed Matched-Control Ablations (`tests/test_v42_universal_knowability.py`, `0% GPU`):**
   - **Static C11 Phase-Numeric Unseen Prime (`1009..4999`) + Dihedral (`N=32..126`) 4-Way Pools (5 seeds):**
     - `CatalyticCoreV2 (NoGram, 35,141 params)`: **`100.0% +/- 0.0%`** (Feistel inverse max err `2.5e-7`, SHA-256 exact; poisoned sleep rolled back bit-exact).
     - `Matched Real-MLP (NoGram, 74,305 params)`: `98.96% +/- 0.93%` (`2.1x` more params).
     - `CatalyticCoreV2 + 528-Gram (55,309 params)`: `97.92% +/- 2.19%`; `Real-MLP + 528-Gram (67,757 params)`: `94.17% +/- 1.25%`; `Linear Ridge (193 params)`: `65.62%`.
     - *Honest takeaway:* Fixing the text-hash representation in C11 is the primary win over Wave 63's `20.8%` collapse; pure `CatalyticCoreV2` (without extra Gram bloat) hits `100.0% +/- 0.0%` at half the parameters while preserving exact reversible Feistel catalysis.
   - **Continuous Zero-Shot Unseen Prime Moduli `R2` (`q in 23..59`, 5 seeds):**
     - `CatalyticCoreV2 (2,597 params)`: **`100.0% +/- 0.0%`** across all 5 seeds (`9.1x` fewer params!).
     - `Matched Real-MLP (Raw Phases, 23,552 params)`: `85.69% +/- 2.47%` (`CatV2` wins `5/5` seeds, `+14.31%`).
     - `Matched Real-MLP + Explicit Bilinear Products (30,720 params)`: `100.0% +/- 0.0%` (confirming complex multiplication `za * zb` is the exact algebraic inductive bias).

Run the standalone CatOS v4.2 master verification suite (`0% GPU`):

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/tests/test_v42_universal_knowability.py
```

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
