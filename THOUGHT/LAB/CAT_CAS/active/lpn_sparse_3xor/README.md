# Sparse 3-LPN and Goldreich P_5 Local PRG Cryptanalysis via Matrix-Free Kikuchi K_2 + Catalytic S^1 Cavity

**FRAME:** exploration
**CARRIER:** catalytic_tape
**REPRO:** `.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/lpn_sparse_3xor/run_lpn_and_prg5_cryptanalysis.py`
**MOONSHOT_BRANCH:** branch_4_lpn_prg5_cryptanalysis
**CORE_TARGET:** `MISSION_MOONSHOT_Tier1_Tier3_sparse_3LPN_and_Goldreich_P5`
**BRANCH_STATUS:** OPEN

---

## 1. Executive Summary and Honest Claim Boundaries

This campaign adapts our single-threaded native C/AVX2 matrix-free Level-2 Kikuchi spectral engine
(`lpn_kikuchi_torus_avx2.c`, zero external C dependencies, `-O3 -march=native -Wall -Wextra -Werror`)
with a load-bearing `Z / 2^32 Z` `S^1` modular catalytic tape (`CatalyticPhaseTape`, pure-C FIPS 180-4
SHA-256 pre/mid/post digests) directly to two canonical cryptographic problems:

1. **Sparse 3-LPN (`LPN(n, m, k=3, eta)`):** Recover secret `s in {0, 1}^n` from `m` noisy 3-XOR
   equations `s_i ^ s_j ^ s_k = y_a ^ e_a` (`e_a ~ Bernoulli(eta)`).
2. **Goldreich `P_5` Local PRG Inversion:** Invert `y_a = x_{i1} ^ x_{i2} ^ x_{i3} ^ (x_{i4} & x_{i5})`
   (`2`-resilient; zero 1-body or 2-body bias; exact `eta_eff = 0.25`, `delta = 0.50` on the 3-XOR
   core) to a bit-exact `0 / m` preimage using `K_2` on the 3-XOR core followed by an exact 5-variable
   `P_5` nonlinear cavity/BP + greedy polish executed inside the borrowed dirty buffer.

### Literature Attribution and Scope (Anti-Crank Discipline)
- **Prior theoretical foundation:** Level-2 Kikuchi / quartic spectral recovery at `m = Omega(n^{3/2})`
  for 3-XOR and sparse 3-LPN is established in Wein-El Alaoui-Moore (2019), Guruswami-Kothari-Manohar
  (STOC 2022), and Hsieh-Kothari-Mohanty (2023), and the `m = n^{1.5}` stretch boundary for 2-resilient
  Goldreich `P_5` is standard in Applebaum-Lovett and O'Donnell-Witmer. We do NOT claim to have invented
  Kikuchi matrices or to break deployed sub-`n^{1.5}` LPN / 3-resilient PRG cryptography.
- **Zero secret smuggling:** Every solver receives ONLY raw public `.lpn3`, `.prg5`, or `.cnf` files.
  Secret keys and noise rates never enter any solver. Ground-truth comparison and exact `0 / m` preimage
  checks run strictly outside the solvers in pure Python.
- **What IS established (`L4` empirical + mechanical verification):**
  1. **Sparse 3-LPN (`32/32` = `100%` bit-exact key recovery across `n = 200..1,500`, `eta = 0.10..0.35`):**
     At `25%` noise (`eta = 0.25, c = 1.00`), our single-threaded C/AVX2 `kikuchi_hybrid` sweeps
     **`17/17` (`100%`, `0 / n` bit errors, `17/17` SHA-256 restored)** in `68.5 ms` (`n = 200`) to
     `1.38 s` (`n = 1,000`) and `7.38 s` (`n = 1,500`, `m = 58,095`), and **`15/15` (`100%`)** across
     `eta = 0.10..0.35` at `n = 500` (including `822.7 ms` at `35%` corrupted equations!), versus
     `k2_only` (`15/32`), unseeded Sum-Product BP (`0/17`), unseeded `T^n` (`0/17`), and compute-matched
     native C 64-bit Prange + `p=1` Lee-Brickell ISD (`0/32`, theoretical cost `2^{83}` to `2^{622.6}`).
  2. **External bounded-error SAT on noisy 3-LPN (`eta = 0.10`):** Even when external SAT solvers are
     given the favorable exact Sinz sequential-counter error cap `tau = true_err + 2`, `CryptoMiniSat 5.18.1`
     (native XOR) times out (`> 10 s`) by `n = 48` and `Kissat 4.0.4` times out by `n = 60` (`CaDiCaL`
     `1,914 ms`), while ours finishes bit-exact in `3.2 ms` (`n=36`), `4.0 ms` (`n=48`), and `13.8 ms` (`n=60`).
  3. **Goldreich `P_5` exact inversion vs compiled external SOTA SAT (`c = 0.80, n = 200..1,500`, `15 s` cap):**
     Ours (`kikuchi_hybrid`) inverts **`16/17` (`94.1%`; `7/8` at `n >= 800`, `5/5` at `n >= 1,000`, `3.36 s`
     for `n = 1,500, m = 46,476` with `0 / 46,476` violations)** vs `Kissat 4.0.4` (`9/17`; `0/8` at `n >= 800`),
     `CaDiCaL 3.1.0` (`9/17`; `0/8` at `n >= 800`), `CryptoMiniSat 5.18.1` XOR (`3/17`; `0/14` at `n >= 400`),
     `k2_only` (`2/17`), and unseeded BP (`0/17`).
  4. **Universal `K_2` BBP phase-transition collapse (`verify_universal_threshold_law.py`, `75` instances):**
     Across `eta in {0.10, 0.15, 0.20, 0.25, 0.30}` (`4.0x` span of `1 / (1 - 2*eta)^2`), all 5 noise curves
     collapse onto the single universal threshold `m_crit(n, eta) = C_0 * n^{1.5} / (1 - 2*eta)^2` with
     `C_0 = 0.10` (`2/15`), `0.13` (`7/15`), `0.16` (`13/15`), `0.19` (`15/15`), `0.22` (`15/15`), `75/75`
     SHA-256 restored.
  5. **Honest sub-`n^{1.5}` cryptographic wall:** At linear stretch `m = 10 * n`, `c_eff = 10 / sqrt(n)`
     drops below `0.16 / delta^2 = 0.64`, causing complete collapse (`0/3`, `ov <= 0.022`) on both Sparse
     3-LPN (`eta = 0.25`) and Goldreich `P_5` for `n >= 600`.
  6. **Load-bearing catalytic tape controls & `.holo` v1.4.0 seal:** Normal `4/4` (`0` violations, `4/4`
     SHA-256 restored), `--corrupt-tape` `0/4` (proving live state is load-bearing), `--skip-uncompute` `0/4`
     restored and rejected with `H6` by `_lib/holo_schema.py` (`0` schema errors on valid seal).

---

## 2. Verbatim Benchmark Results

All benchmarks executed via `run_lpn_and_prg5_cryptanalysis.py` (`576.15 s` wall time, `-W error`, exit `0`)
and `verify_universal_threshold_law.py` (`53.67 s`, `-W error`, exit `0`). Compiled binaries reside strictly
in gitignored `LAW/CONTRACTS/_runs/_tmp/sat_bench/`.

### 2.1 Experiment 1A: Sparse 3-LPN Scaling (`eta = 0.25`, `c = 1.00`)

| `n` | `m` | `kikuchi_hybrid` (Ours) | `k2_only` | `unseeded_bp` | `prange_isd` (C 64-bit) | Prange Theory |
| ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| 200 | 2,828 | **`3/3` (`68.5 +- 3.7 ms`, SHA `3/3`)** | `2/3` (`ov=0.997`) | `0/3` (`ov=0.023`) | `0/3` (`ov=0.083`) | `2^{83.0}` |
| 400 | 8,000 | **`3/3` (`217.7 +- 23.3 ms`, SHA `3/3`)** | `0/3` (`ov=0.995`) | `0/3` (`ov=0.032`) | `0/3` (`ov=0.023`) | `2^{166.0}` |
| 600 | 14,697 | **`3/3` (`531.2 +- 5.4 ms`, SHA `3/3`)** | `0/3` (`ov=0.989`) | `0/3` (`ov=0.027`) | `0/3` (`ov=0.030`) | `2^{249.0}` |
| 800 | 22,627 | **`3/3` (`983.0 +- 21.9 ms`, SHA `3/3`)** | `3/3` (`ov=1.000`) | `0/3` (`ov=0.039`) | `0/3` (`ov=0.058`) | `2^{332.0}` |
| 1,000 | 31,623 | **`3/3` (`1,383.5 +- 115.9 ms`, SHA `3/3`)** | `1/3` (`ov=0.997`) | `0/3` (`ov=0.014`) | `0/3` (`ov=0.030`) | `2^{415.0}` |
| 1,500 | 58,095 | **`2/2` (`7,378.1 +- 5,065.8 ms`, SHA `2/2`)** | `1/2` (`ov=0.999`) | `0/2` (`ov=0.012`) | `0/2` (`ov=0.020`) | `2^{622.6}` |
| **Total** | | **`17/17` (`100%`)** | **`7/17` (`41%`)** | **`0/17` (`0%`)** | **`0/17` (`0%`)** | |

### 2.2 Experiment 1B: Extreme Noise Sweep (`n = 500`, `eta = 0.10..0.35`)

| `eta` | Bias `delta` | `c` (`m`) | `kikuchi_hybrid` (Ours) | `k2_only` | `prange_isd` | Prange Theory |
| ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| 0.10 | 0.80 | `0.45` (`5,031`) | **`3/3` (`ov=1.0000`, `228.6 ms`)** | `3/3` (`ov=1.0000`) | `0/3` | `2^{76.0}` |
| 0.20 | 0.60 | `0.70` (`7,826`) | **`3/3` (`ov=1.0000`, `265.2 ms`)** | `1/3` (`ov=0.9507`) | `0/3` | `2^{161.0}` |
| 0.25 | 0.50 | `1.00` (`11,180`) | **`3/3` (`ov=1.0000`, `365.2 ms`)** | `3/3` (`ov=1.0000`) | `0/3` | `2^{207.5}` |
| 0.30 | 0.40 | `1.40` (`15,652`) | **`3/3` (`ov=1.0000`, `447.2 ms`)** | `1/3` (`ov=0.9907`) | `0/3` | `2^{257.3}` |
| 0.35 | 0.30 | `2.20` (`24,597`) | **`3/3` (`ov=1.0000`, `822.7 ms`)** | `0/3` (`ov=0.9493`) | `0/3` | `2^{310.7}` |

### 2.3 Experiment 2: External Bounded-Error SAT on Noisy 3-LPN (`eta = 0.10`, `10 s` cap)

| `n` | `m` | True Errors (`tau`) | `kikuchi_hybrid` | `prange_isd` | `CMS5-XOR` | `Kissat 4.0.4` | `CaDiCaL 3.1.0` |
| ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 36 | 162 | `18` (`20`) | **`EXACT` (`3.2 ms`)** | `EXACT` (`2,000 ms`) | `SAT` (`3,145 ms`) | `SAT` (`2,667 ms`) | `SAT` (`157 ms`) |
| 48 | 249 | `32` (`34`) | **`EXACT` (`4.0 ms`)** | `EXACT` (`2,000 ms`) | `TO` (`> 10 s`) | `SAT` (`5,371 ms`) | `SAT` (`2,836 ms`) |
| 60 | 349 | `33` (`35`) | **`EXACT` (`13.8 ms`)** | `EXACT` (`2,006 ms`) | `TO` (`> 10 s`) | `TO` (`> 10 s`) | `SAT` (`1,914 ms`) |

### 2.4 Experiment 3: Goldreich `P_5` Local PRG Inversion vs External SOTA SAT (`c = 0.80`, `15 s` cap)

| `n` | `m` | `kikuchi_hybrid` (Ours) | `k2_only` | `unseeded_bp` | `CMS5-XOR` | `Kissat 4.0.4` | `CaDiCaL 3.1.0` |
| ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 200 | 2,263 | `3/3` (`109.5 ms`) | `1/3` | `0/3` | `3/3` (`290 ms`) | `3/3` (`75 ms`) | `3/3` (`47 ms`) |
| 400 | 6,400 | **`3/3` (`266.1 ms`)** | `1/3` | `0/3` | `0/3` (`TO`) | `3/3` (`842 ms`) | `3/3` (`532 ms`) |
| 600 | 11,758 | **`3/3` (`461.8 ms`)** | `0/3` | `0/3` | `0/3` (`TO`) | `3/3` (`4,737 ms`) | `3/3` (`8,688 ms`) |
| 800 | 18,102 | **`2/3` (`5,273.6 ms`)** | `0/3` | `0/3` | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) |
| 1,000 | 25,298 | **`3/3` (`5,744.9 ms`)** | `0/3` | `0/3` | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) |
| 1,500 | 46,476 | **`2/2` (`3,364.2 ms`)** | `0/2` | `0/2` | `0/2` (`TO`) | `0/2` (`TO`) | `0/2` (`TO`) |
| **Total** | | **`16/17` (`94.1%`)** | **`2/17`** | **`0/17`** | **`3/17`** | **`9/17`** | **`9/17`** |

### 2.5 Experiment 4 & Universal Scaling Law (`C_0` Collapse and Honest Sub-`n^{1.5}` Wall)
- **Near-threshold `P_5` (`n = 400, c = 0.60, m = 4,800`, 10 paired seeds):**
  `k2_only = 0/10` (`ov = 0.500`), `unseeded_bp = 0/10` (`ov = 0.041`), while `k2_polish`, `kikuchi_torus`,
  and `kikuchi_hybrid` all solve **`7/10`** (`ov = 0.71`). On ultra-weak Ritz seeds (`seed=160`), `kikuchi_bp`
  / `kikuchi_hybrid` additionally lifts `ov = 0.02 -> 1.00` (`0 / 4,800`) where `k2_polish` and `kikuchi_torus` stall.
- **Universal data collapse (`n = 400`, 75 instances across `eta = 0.10..0.30`):**
  `C_0 = 0.10`: `2/15` (`ov = 0.184`); `C_0 = 0.13`: `7/15` (`ov = 0.471`); `C_0 = 0.16`: `13/15` (`ov = 0.866`);
  `C_0 = 0.19`: **`15/15` (`ov = 0.9993`)**; `C_0 = 0.22`: **`15/15` (`ov = 1.0000`)**.
- **Honest linear-stretch wall (`m = 10 * n`):**
  `n = 200` (`c_eff = 0.707`): `LPN3 2/3`, `PRG5 3/3`; `n = 400` (`c_eff = 0.500`): `LPN3 0/3 (ov=0.673)`,
  `PRG5 2/3`; `n = 600` (`c_eff = 0.408`): `LPN3 0/3 (ov=0.021)`, `PRG5 0/3 (ov=0.015)`; `n = 800`
  (`c_eff = 0.354`): `LPN3 0/3 (ov=0.022)`, `PRG5 0/3 (ov=0.006)`.

---

## 3. Files and Next Step

- `lpn_kikuchi_torus_avx2.c` -- Single-threaded native C/AVX2 Kikuchi `K_2` + catalytic `S^1` `T^n`/BP
  + exact greedy/WalkP5 engine and native C Prange + `p=1` Lee-Brickell ISD baseline.
- `run_lpn_and_prg5_cryptanalysis.py` -- Complete 5-experiment benchmark & `.holo` v1.4.0 seal verifier.
- `verify_universal_threshold_law.py` -- 75-instance universal `C_0 / (1 - 2*eta)^2` collapse verifier.

## Next step

carrier: catalytic_tape
- **Next:** Generalize the matrix-free Kikuchi operator to `k = 4` pairwise-quadruple contractions (`4-LPN`
  at `m = Omega(n^2)`) or apply the unified C/AVX2 spectral-cavity engine to algebraic ZK / higher-resilience
  Goldreich predicates (`XOR-MAJ_5`), while preserving the verified `m = Omega(n^{1.5})` security boundary.
