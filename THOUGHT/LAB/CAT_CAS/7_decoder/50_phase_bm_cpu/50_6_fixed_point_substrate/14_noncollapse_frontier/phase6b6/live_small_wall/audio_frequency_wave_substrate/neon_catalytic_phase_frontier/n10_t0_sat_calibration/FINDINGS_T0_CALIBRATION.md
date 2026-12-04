# Stage N10 Track T0 -- Brutal Reality Calibration (`GEN5_UNIFIED` vs `Kissat 4.0.4` on 50 Public SAT Competition 2024 Main-Track Instances)

**Branch:** `neon/catalytic-phase-frontier`  
**Scope Directory:** `n10_t0_sat_calibration/`  
**Solvers Tested (1 Thread Each, Identical 300.0s Wall-Clock Cutoff, 6 GiB `RLIMIT_AS`):**
- **External SOTA Control:** `Kissat 4.0.4` (unmodified upstream `rel-4.0.4`, `--time=300`)
- **Lab Solver Under Test:** Unmodified `GEN5_UNIFIED` (`../n9a_gen5_sat_frontier/gen5_solver.c` wrapped with `#define GEN5_NO_MAIN` in `gen5_cli.c`, streaming arbitrary-line-length DIMACS I/O only, zero heuristic/algorithm edits)

---

## L0. Executive Verdict

| Gate / Claim | Measured Result | Verdict |
|---|---:|---|
| **Opus 5.5 Binary Kill Rule** (`GEN5_solved >= 0.50 * Kissat_solved`) | **`21 / 31 = 67.74%`** (`>= 50.0%` by `+5.5` instances) | **`KEEP` (PASSES `>= 50%` THRESHOLD)** |
| **"Beats Kissat" Claim** (general SAT Competition performance) | **`21/50` vs `31/50`** (`-10` instances); **PAR-2 `366.17s` vs `284.15s`** (`+82.02s` worse); **UNSAT `4/11 = 36.4%`** | **RETIRED / FALSIFIED -- DROP "BEATS KISSAT" LANGUAGE** |
| **Soundness & Verification** (`verify_t0.py`, pure Python) | `50/50` CNF SHA-256; `20/20` Kissat + `17/17` GEN5 SAT witnesses verified (`0` unsat clauses); **`0` solver disagreements**; **`0` GBD ground-truth disagreements**; **`0` crashes/OOMs** | **100% CLEAN & SOUND** |

**Bottom Line:** Unmodified `GEN5_UNIFIED` is **neither a broken toy nor a Kissat-beater**. On 50 blind, deterministically sampled public **SAT Competition 2024 Main Track** instances (`24` distinct families, `n = 237 .. 282,525`, `m = 632 .. 1,748,363`, `300s` timeout), `GEN5_UNIFIED` survives all 50 instances with **zero crashes/OOMs** and **zero soundness errors**, solving **21/50 (42.0%)** versus `Kissat 4.0.4`'s **31/50 (62.0%)** -- a **`67.74%`** ratio that **passes** Opus 5.5's `50%` keep threshold (`KEEP`). **However, Kissat 4.0.4 decisively beats `GEN5_UNIFIED` overall** (`+10` more instances, `284.15s` vs `366.17s` PAR-2, `12` Kissat-only vs `2` GEN5-only, and a glaring **`11` vs `4` UNSAT gulf**). The lab's prior Stage N9-A "beats Kissat" framing was an artifact of lab-generated XOR/planted-3SAT corpora and 2-second timeouts, and **must be permanently retired**.

---

## L1. Zero-Cherry-Picking Benchmark Acquisition Protocol

- **Official Public Source:** Global Benchmark Database (GBD) official SAT Competition 2024 Main Track (`https://benchmark-database.de/getinstances?track=main_2024`, 400 instances across 67 families; metadata from official GBD `meta.db` and `base.db`).
- **Deterministic Blind Selection Rule (`acquire_satcomp50.py`):**
  1. Sort all `400` official `main_2024` GBD MD5 hashes lexicographically.
  2. Apply only a disk-practicality cap of uncompressed CNF size `<= 50,000,000` bytes (`334 / 400 = 83.5%` of the full track; excludes 66 multi-hundred-MB to 3.02 GB files). Zero filtering on family name, SAT/UNSAT ground truth, author, XOR/factoring structure, or solver runtime.
  3. Select exactly `50` instances by uniform integer stride `sorted_pool[(i * 334) // 50]` for `i = 0..49`.
- **Resulting Corpus (`manifest_satcomp50.json`):**
  - `50` genuine unaltered `.cnf` instances (`225.6 MB` total uncompressed, `24` distinct families).
  - Variable range: `n = 237` to `282,525` (`7` instances with `n > 50,000`).
  - Clause range: `m = 632` to `1,748,363` (`4` instances with `m > 500,000`).
  - Every instance's official URL, compressed `.cnf.xz` SHA-256, uncompressed `.cnf` SHA-256, and GBD family label are recorded in `manifest_satcomp50.json`.

---

## L2. Head-to-Head 50-Instance Scoreboard (`300.0s`, 1 Thread)

| Metric | Kissat 4.0.4 | GEN5_UNIFIED | Ratio / Delta |
|---|---:|---:|---:|
| **Solved (of 50)** | **31 (62.0%)** | **21 (42.0%)** | **`21 / 31 = 0.6774` (67.7%)** |
| **SAT Solved** | **20** | **17** | `17 / 20 = 85.0%` (`-3`) |
| **UNSAT Solved** | **11** | **4** | **`4 / 11 = 36.4%` (`-7`)** |
| **Timeouts (`300s`)** | 19 | 29 | `+10` |
| **Crashes / OOMs (`6 GiB` cap)** | 0 | 0 | `0` |
| **PAR-2 Mean (`s`, lower is better)** | **284.15 s** | **366.17 s** | `+82.02 s` (`+28.9%` worse) |
| **PAR-2 Total (`s`)** | 14,207.5 s | 18,308.6 s | `+4,101.1 s` |
| **Head-to-Head Overlap** | -- | -- | Both: `19` \| Kissat-only: **`12`** \| GEN5-only: **`2`** \| Neither: `17` |
| **Median Solved Wall Time** | 84.56 s (on 31) | 10.94 s (on 21) | -- |
| **Geom-Mean Time Ratio (19 Common)** | 1.00x | 0.34x | Skewed by 5/5 `heule-folkman` via ProbSAT |
| **Peak RSS / Median RSS** | `480.5 MB` / `39.2 MB` | `1,534.3 MB` / `106.9 MB` | GEN5 uses ~2.7x-3.2x more RAM |

*Operational note:* During execution the host experienced an unrelated OOM reboot (when `95/100` runs were already checkpointed to `logs/t0_results_stream.jsonl`), which cleared `/tmp/opencode/kissat-build/build/kissat`. Exact upstream `Kissat 4.0.4` (`rel-4.0.4`, byte-identical `579,112`-byte binary) was rebuilt inside `logs/kissat-4.0.4/build/kissat` solely to complete the final 2 Kissat jobs (`sc24_47`, `sc24_49`) cleanly at `workers=2`.

---

## L3. Diagnostic Breakdown: Where GEN5 Survives vs. Where Kissat Crushes It

### 1. GEN5 Structural Router Path Breakdown (50 Instances)
| GEN5 Internal Path | Count | GEN5 Solved | Kissat Solved | Notes |
|---|---:|---:|---:|---|
| `structured_stage0a_cdcl` | 44 | 15 (12 SAT, 3 UNSAT) | 26 (15 SAT, 11 UNSAT) | **Core CDCL gap:** Kissat wins `26` vs `15` (`11` vs `3` UNSAT!) |
| `physics_kikuchi_bp_probsat` | 5 | 5 (5 SAT) | 5 (5 SAT) | All 5 `heule-folkman` pure 3-CNFs: GEN5's ProbSAT/BP solves in `0.14-83s` vs Kissat `41-187s` (`17.1s` vs `116.7s` PAR-2) |
| `xor_hybrid_cavity_mrb_cdcl` | 1 | 1 (1 UNSAT) | 0 | `sc24_09` `tseitin-formulas` (`n=237`): GEN5 GF(2) RREF proves UNSAT in `0.01s`; Kissat lacks Gauss-Jordan and times out |

### 2. Size-Bucket & Memory Breakdown (Zero Fixed-Array Crashes Up to `n = 282,525`)
| Variable Bucket | `N` | Kissat Solved | GEN5 Solved | GEN5 Crashes | Kissat Peak RSS | GEN5 Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Small (`n <= 1,000`) | 14 | 7 | 4 | 0 | 109.9 MB | 292.8 MB |
| Medium (`1,001 .. 10,000`) | 15 | 11 | 5 | 0 | 480.5 MB | 954.0 MB |
| Large (`10,001 .. 50,000`) | 14 | 8 | 7 | 0 | 181.4 MB | 186.3 MB |
| Very Large (`n > 50,000`) | 7 | 5 | 5 | 0 | 204.1 MB | **1,534.3 MB** |

GEN5's streaming wrapper + dynamic arenas avoided crashes even on `sc24_10` (`n=282,525, m=1,748,363`, which GEN5 solved SAT in `12.25s` vs Kissat `43.46s`), `sc24_22` (`cryptography-ascon`, `n=158,749`, solved in `94.06s` vs Kissat `94.76s` -- though GEN5 spiked to **`1,534.3 MB` RSS vs Kissat `102.2 MB`, 15x higher RAM**), `sc24_14` (`summle`, `n=93,724`), `sc24_44` (`cryptography`, `n=66,892`), and `sc24_30` (`equivalence-chain-principle`, `n=54,411` UNSAT).

### 3. Family-by-Family Breakdown (All 24 Families)
| Family | `N` | Kissat Solved | GEN5 Solved | Kissat PAR-2 (s) | GEN5 PAR-2 (s) | Who Wins |
|---|---:|---:|---:|---:|---:|---|
| `scheduling` | 9 | **5** | 3 | **329.6** | 410.9 | Kissat (`+2` UNSAT) |
| `heule-folkman` | 5 | 5 | 5 | 116.7 | **17.1** | GEN5 speed (`6.8x` better PAR-2 via ProbSAT) |
| `hamiltonian` | 4 | **4** | 2 | **101.9** | 303.8 | Kissat (`+2` UNSAT; GEN5 faster on 2 SAT) |
| `cryptography-simon` | 3 | 3 | 3 | **0.0** | 0.7 | Tie (both instant SAT) |
| `maxsat-optimum` | 3 | 1 | 1 | **465.1** | 475.7 | Tie (both solve `sc24_39` UNSAT) |
| `minimum-disagreement-parity` | 3 | **1** | 0 | **427.9** | 600.0 | Kissat (`+1` SAT) |
| `miter` | 3 | 0 | 0 | 600.0 | 600.0 | Tie (both 0/3) |
| `argumentation` | 2 | **1** | 0 | **359.2** | 600.0 | Kissat (`+1` UNSAT) |
| `random-circuits` | 2 | **1** | 0 | **312.6** | 600.0 | Kissat (`+1` SAT) |
| `rbsat` | 2 | 1 | 1 | 355.5 | **341.8** | Split (`sc24_06` GEN5-only; `sc24_45` Kissat-only) |
| `tseitin-formulas` | 1 | 0 | **1** | 600.0 | **0.0** | GEN5-only (`0.01s` GF(2) UNSAT) |
| `or_randxor` | 1 | **1** | 0 | **1.9** | 600.0 | Kissat (`1.90s` UNSAT; GEN5 misses non-3-XOR parity) |
| `heule-nol` | 1 | **1** | 0 | **51.4** | 600.0 | Kissat |
| `quantum-kochen-specker` | 1 | **1** | 0 | **191.7** | 600.0 | Kissat |
| `mutilated-chessboard` | 1 | **1** | 0 | **197.2** | 600.0 | Kissat |
| `cryptography-ascon` | 1 | 1 | 1 | 94.8 | **94.1** | Tie (`15x` lower RAM for Kissat) |
| `cryptography` | 1 | 1 | 1 | 151.2 | **146.6** | Tie |
| `equivalence-chain-principle` | 1 | 1 | 1 | **14.4** | 63.0 | Kissat speed (`4.4x`) |
| `stedman-triples` | 1 | 1 | 1 | **7.6** | 82.0 | Kissat speed (`10.8x`) |
| `summle` | 1 | 1 | 1 | **5.6** | 10.9 | Kissat speed (`1.9x`) |
| `coloring`, `independent-set`, `polynomial-multiplication`, `relativized-pigeon-hole` | 4 | 0 | 0 | 600.0 | 600.0 | Tie (both 0/4) |

**Root Cause of GEN5's UNSAT Collapse (`4/11 = 36.4%`):** On non-XOR industrial UNSAT proofs, Kissat's full inprocessing stack (bounded variable elimination on arbitrary clause lengths, congruence closure, sweeping, backbone extraction, bounded variable addition/factoring, chronological + focused/stable schedule switching, and tuned tier reductions) cuts search trees exponentially relative to GEN5's leaner CDCL core (`Stage 0B` BVE doesn't even trigger when `long_ratio > 0` or `n <= 2500`). Meanwhile, GEN5's two genuine edges -- `Cool ProbSAT` on sparse pure 3-SAT (`heule-folkman`) and GF(2) RREF on pure 3-XOR (`tseitin-formulas`) -- are standard techniques already well-known in portfolio / hybrid solvers (`probSAT`, `CryptoMiniSat`), confirming Opus 5.5's critique in `#3`.

---

## L4. Complete 50-Instance Per-Instance Scoreboard

| `#` | Instance ID | Family | `n` | `m` | GBD | Kissat 4.0.4 | GEN5_UNIFIED (Path) |
|---:|---|---|---:|---:|---|---|---|
| 00 | `sc24_00_00d1fe07ab94` | `miter` | 5,068 | 15,159 | unsat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 01 | `sc24_01_05ed64e4e622` | `argumentation` | 990 | 20,950 | unsat | **UNSAT 118.44s** | TMO (300.0s, CDCL) |
| 02 | `sc24_02_08ccc34df5d8` | `cryptography-simon` | 2,688 | 8,896 | sat | SAT 0.01s | SAT 0.01s (CDCL) |
| 03 | `sc24_03_0ac6aaf6db6a` | `scheduling` | 2,010 | 12,813 | unsat | **UNSAT 96.41s** | TMO (300.0s, CDCL) |
| 04 | `sc24_04_0ef029cb7616` | `or_randxor` | 1,020 | 6,888 | unsat | **UNSAT 1.90s** | TMO (300.1s, CDCL) |
| 05 | `sc24_05_12b4a08e412a` | `heule-folkman` | 15,222 | 18,688 | sat | SAT 40.64s | **SAT 0.40s** (PHYS) |
| 06 | `sc24_06_16c27d738cb4` | `rbsat` | 760 | 43,649 | sat | TMO (300.0s) | **SAT 83.68s** (CDCL) |
| 07 | `sc24_07_195852083a05` | `hamiltonian` | 550 | 4,950 | sat | SAT 157.22s | **SAT 13.28s** (CDCL) |
| 08 | `sc24_08_1e7421216812` | `minimum-disagreement-parity` | 994 | 5,682 | unsat | TMO (300.0s) | TMO (300.0s, CDCL) |
| 09 | `sc24_09_24bdfb34654b` | `tseitin-formulas` | 237 | 632 | unsat | TMO (300.0s) | **UNSAT 0.01s** (XORH) |
| 10 | `sc24_10_2a15a30186af` | `scheduling` | 282,525 | 1,748,363 | sat | SAT 43.46s | **SAT 12.25s** (CDCL) |
| 11 | `sc24_11_2dd4b14a8a82` | `relativized-pigeon-hole` | 2,560 | 94,968 | unsat | TMO (300.1s) | TMO (300.2s, CDCL) |
| 12 | `sc24_12_3184e52e950a` | `minimum-disagreement-parity` | 761 | 4,322 | unsat | TMO (300.0s) | TMO (300.0s, CDCL) |
| 13 | `sc24_13_3593875d75d6` | `scheduling` | 37,028 | 187,772 | sat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 14 | `sc24_14_3bf8ba6bb4e4` | `summle` | 93,724 | 198,976 | sat | **SAT 5.64s** | SAT 10.94s (CDCL) |
| 15 | `sc24_15_4214f45042f8` | `argumentation` | 802 | 48,038 | unsat | TMO (300.0s) | TMO (300.0s, CDCL) |
| 16 | `sc24_16_461df1a70565` | `heule-folkman` | 17,020 | 20,444 | sat | SAT 186.60s | **SAT 1.65s** (PHYS) |
| 17 | `sc24_17_4c54efa61599` | `miter` | 5,253 | 15,714 | unsat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 18 | `sc24_18_5432e4dd4448` | `scheduling` | 24,101 | 255,206 | sat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 19 | `sc24_19_576ebc1333f2` | `scheduling` | 18,913 | 85,707 | sat | SAT 159.30s | **SAT 85.76s** (CDCL) |
| 20 | `sc24_20_5b0f16de2c54` | `miter` | 4,595 | 13,744 | unsat | TMO (300.0s) | TMO (300.0s, CDCL) |
| 21 | `sc24_21_61069e0e3339` | `quantum-kochen-specker` | 3,264 | 50,832 | unsat | **UNSAT 191.66s** | TMO (300.1s, CDCL) |
| 22 | `sc24_22_6969c86fbc58` | `cryptography-ascon` | 158,749 | 373,345 | sat | SAT 94.76s | SAT 94.06s (CDCL, 1.53GB) |
| 23 | `sc24_23_6fc528fc3d0f` | `scheduling` | 17,854 | 226,744 | sat | TMO (300.0s) | TMO (300.2s, CDCL) |
| 24 | `sc24_24_768956cc8d1f` | `coloring` | 273 | 6,196 | unsat | TMO (300.0s) | TMO (300.0s, CDCL) |
| 25 | `sc24_25_7cbc3ce2052b` | `cryptography-simon` | 3,648 | 12,160 | sat | SAT 0.01s | SAT 0.02s (CDCL) |
| 26 | `sc24_26_7f7109dce621` | `scheduling` | 1,101 | 5,037 | unsat | UNSAT 0.49s | UNSAT 0.48s (CDCL) |
| 27 | `sc24_27_870409495169` | `mutilated-chessboard` | 480 | 1,596 | unsat | **UNSAT 197.25s** | TMO (300.0s, CDCL) |
| 28 | `sc24_28_8ffd718f763e` | `minimum-disagreement-parity` | 1,042 | 5,874 | sat | **SAT 83.66s** | TMO (300.0s, CDCL) |
| 29 | `sc24_29_94571e8a1081` | `maxsat-optimum` | 32,717 | 462,722 | unsat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 30 | `sc24_30_9cd3acdb765c` | `equivalence-chain-principle` | 54,411 | 437,952 | unsat | **UNSAT 14.45s** | UNSAT 63.03s (CDCL) |
| 31 | `sc24_31_a45a03586858` | `hamiltonian` | 500 | 4,506 | sat | SAT 46.74s | **SAT 1.98s** (CDCL) |
| 32 | `sc24_32_a917b02a7c31` | `independent-set` | 33,117 | 1,168,520 | unsat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 33 | `sc24_33_adf6dacdd64c` | `random-circuits` | 3,248 | 192,064 | sat | **SAT 25.30s** | TMO (300.1s, CDCL) |
| 34 | `sc24_34_b3167d999edd` | `heule-folkman` | 17,955 | 22,138 | sat | SAT 160.77s | **SAT 83.06s** (PHYS) |
| 35 | `sc24_35_b7273af3d468` | `hamiltonian` | 500 | 4,507 | unsat | **UNSAT 119.16s** | TMO (300.0s, CDCL) |
| 36 | `sc24_36_bd12a2b66110` | `scheduling` | 249,117 | 778,566 | sat | TMO (300.2s) | TMO (300.1s, CDCL) |
| 37 | `sc24_37_c0293283432a` | `polynomial-multiplication` | 52,731 | 208,936 | sat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 38 | `sc24_38_c6568fc88051` | `hamiltonian` | 500 | 4,496 | unsat | **UNSAT 84.56s** | TMO (300.0s, CDCL) |
| 39 | `sc24_39_c9f511adbb3d` | `maxsat-optimum` | 25,851 | 326,840 | unsat | **UNSAT 195.24s** | UNSAT 227.04s (CDCL) |
| 40 | `sc24_40_cdce6277b01a` | `cryptography-simon` | 2,848 | 9,440 | sat | **SAT 0.04s** | SAT 1.97s (CDCL) |
| 41 | `sc24_41_d40a68825bdb` | `heule-folkman` | 16,109 | 19,268 | sat | SAT 127.80s | **SAT 0.20s** (PHYS) |
| 42 | `sc24_42_dafc03ea784f` | `scheduling` | 14,112 | 167,638 | unsat | **UNSAT 267.19s** | TMO (300.0s, CDCL) |
| 43 | `sc24_43_de7a6b03999e` | `heule-nol` | 1,419 | 7,839 | sat | **SAT 51.36s** | TMO (300.0s, CDCL) |
| 44 | `sc24_44_e0bf26a7527c` | `cryptography` | 66,892 | 279,248 | sat | SAT 151.21s | SAT 146.61s (CDCL) |
| 45 | `sc24_45_e99e266b4225` | `rbsat` | 760 | 43,649 | sat | **SAT 110.94s** | TMO (300.1s, CDCL) |
| 46 | `sc24_46_eed5189b7373` | `heule-folkman` | 16,092 | 19,102 | sat | SAT 67.54s | **SAT 0.14s** (PHYS) |
| 47 | `sc24_47_f16b7329ef57` | `maxsat-optimum` | 21,894 | 248,471 | unsat | TMO (300.0s) | TMO (300.1s, CDCL) |
| 48 | `sc24_48_f50eaf02a804` | `stedman-triples` | 2,345 | 61,876 | sat | **SAT 7.59s** | SAT 82.02s (CDCL) |
| 49 | `sc24_49_fa50d69adc71` | `random-circuits` | 932 | 604,864 | sat | TMO (300.0s) | TMO (300.1s, CDCL) |

---

## L5. Verbatim Verification Receipt (`python3 verify_t0.py`, exit `0`)

```text
================================================================================================
STAGE N10 TRACK T0 -- INDEPENDENT PURE-PYTHON VERIFICATION RECEIPT
================================================================================================
CNF SHA-256 Integrity : 50/50 PASS (FAIL=0)
Kissat 4.0.4 Witnesses: 20/20 VERIFIED (FAIL=0)
GEN5_UNIFIED Witnesses: 17/17 VERIFIED (FAIL=0)
SAT/UNSAT Disagreements (GEN5 vs Kissat): 0
SAT/UNSAT Disagreements (vs GBD truth)  : 0
------------------------------------------------------------------------------------------------
Kissat 4.0.4 : Solved 31/50 (SAT=20, UNSAT=11, TMO=19, CRASH= 0) | PAR-2=284.15s | MedSolved=84.5581s
GEN5_UNIFIED : Solved 21/50 (SAT=17, UNSAT= 4, TMO=29, CRASH= 0) | PAR-2=366.17s | MedSolved=10.9434s
Overlap      : Both=19, Kissat-only=12, GEN5-only=2, Neither=17
Common-Solved Speed: GEN5 geometric-mean slowdown vs Kissat = 0.34x
Ratio        : GEN5 / Kissat = 21 / 31 = 0.6774 (67.7%) vs 50.0% kill threshold
VERDICT      : KEEP GEN5 (PASSED >= 50% OF KISSAT THRESHOLD)
================================================================================================
```

---

## L6. T0(a) Email Check Prep (Local Draft Only -- NOT Sent)

A concise, copy-paste-ready 12-line technical verification note for A. S. Donahue and Vinciguerra covering our Lean 4.35.0 kernel results (`prog4reg_t6_x13` at `r=4, t=6, N=13, log_13 6 = 0.698555` resolving Open Problem 6.2 `op:r4`, plus `prog8_d2_x13` at `r=3, d=2, N=13, log_13 8 = 0.810714` with $\Theta(m^4)$ matrix lift) and exact `lake build` + `AxiomAudit.lean` + `leanchecker` reproduction commands is prepared locally at `T0A_DONAHUE_VINCIGUERRA_NOTE.txt`. No email was sent.

---

## L7. Artifact Inventory & Explicit Scope Limitations

**Tracked files inside `n10_t0_sat_calibration/`:**
- `acquire_satcomp50.py` -- Deterministic blind GBD `track=main_2024` acquisition & SHA-256 verification script.
- `manifest_satcomp50.json` -- Complete manifest of all 50 instances (URLs, `.xz` & `.cnf` SHA-256 digests, GBD families, sizes).
- `gen5_cli.c` -- Minimal standalone DIMACS CLI wrapper around unmodified `../n9a_gen5_sat_frontier/gen5_solver.c` (`#define GEN5_NO_MAIN`).
- `run_t0_benchmark.py` -- Resumable head-to-head harness (`300s` wall timeout, `6 GiB` `RLIMIT_AS`, exact `os.wait4` rusage, `<= 4` concurrency cap).
- `verify_t0.py` -- Independent pure-Python CNF SHA-256 & SAT witness verifier + disagreement checker.
- `evidence_t0_calibration.json` -- Full machine-readable verification receipt, scoreboard, PAR-2, family/size breakdowns, and per-instance metrics.
- `FINDINGS_T0_CALIBRATION.md` -- This report.
- `T0A_DONAHUE_VINCIGUERRA_NOTE.txt` -- 12-line copy-paste technical note for T0(a) (local draft only).
- `.gitignore` -- Excludes `gen5_cli`, `corpus_satcomp50/*.cnf*`, `logs/`, `*.db`, `__pycache__/`.

**Explicit Scope Limitations (L8):**
1. **50 MB size cap:** Our blind sample covers the `334/400` (`83.5%`) of SAT Competition 2024 Main Track instances with uncompressed CNF `<= 50 MB`. On the remaining `66/400` gigantic instances (up to `3.02 GB` / `48.5M` vars), GEN5's higher memory footprint (`1.53 GB` already at `n=158k`) and 32-bit literal arrays would likely widen Kissat's lead further.
2. **UNSAT proof certificates:** SAT witnesses were 100% independently verified in pure Python (`20/20` Kissat, `17/17` GEN5), while UNSAT proofs (`11` Kissat, `4` GEN5) were cross-checked against both solver agreement (`0` disagreements) and GBD recorded ground-truth results (`0` disagreements); `GEN5_UNIFIED` does not emit DRAT proofs.
3. **Strategic takeaway:** Even though `GEN5_UNIFIED` passes Opus 5.5's `>= 50%` keep threshold (`67.7%`), it trails `Kissat 4.0.4` cleanly (`21` vs `31`, `+82s` PAR-2, `4` vs `11` UNSAT). Keep `GEN5` in the toolbox as a verified standalone baseline (and retire all "beats Kissat" language permanently), without spending further moonshot effort trying to turn it into a SAT Competition contender.
