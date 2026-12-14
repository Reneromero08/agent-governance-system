# Matrix-Free Thick-Restart Kikuchi K_2 + 3-Body S^1 Phase-Cavity Solver on Noisy Sub-Kesten-Stigum 3-SAT: A 6-Solver External SOTA Audit and Sparse-Wall Map

**FRAME:** bridge
**CARRIER:** catalytic_tape
**REPRO:** `.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/race_full_sota_panel.py`
**MOONSHOT_BRANCH:** branch_3_wall4_sub_ks_kikuchi
**CORE_TARGET:** `MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity`
**BRANCH_STATUS:** OPEN

---

## 1. Executive Summary and Claim Boundaries

This report documents a zero-cheat, single-threaded C/AVX2 solver (`kikuchi_torus_avx2.c`) that
couples matrix-free Level-2 Kikuchi spectral seeding (`O(n^2)` memory, sparse `O(n * d_a^2)`
pivot-pair contraction, Wu-Simon Thick-Restart Lanczos with top-4 Ritz extraction, and public
cubic-energy sign orientation) with a smooth 3-body `S^1` phase-cavity relaxation and bounded
ProbSAT polish executed directly inside a load-bearing `Z / 2^32 Z` borrowed dirty buffer.

### What Is Established (`L4` Empirical + Mechanical Verification)
1. **Complete 6-solver sweep on noisy below-KS 3-SAT (`p_0 = 0.240, m = 0.26 * n^{1.5}`):**
   Across 22 independent raw DIMACS instances (`n = 300..2,000`, `10 s` single-threaded cap; `15 s`
   at `n = 2,000`), our engine solves **`22/22` (`100.0%`, `0` false positives, `22/22` bit-exact
   SHA-256 tape restorations, `ov = 0.988..1.000`)**, outperforming all five compiled external
   industrial SOTA solvers spanning CDCL, XOR/Gaussian CDCL, and Stochastic Local Search:
   `CryptoMiniSat 5.18.1` (`11/22`; `0/7` for `n >= 1,000`), `Kissat 4.0.4` (`10/22`; `0/7` for
   `n >= 1,000`), `CaDiCaL 3.1.0` (`8/22`; `0/10` for `n >= 800`), `YalSAT 1.0.1` (`0/22`), and
   `ProbSAT SC13.2` (`0/22`). On a wider 5-seed `Kissat 4.0.4` panel (`34` instances), ours scored
   **`34/34`** vs `Kissat 4.0.4` **`18/34`** (`16.6x` to `>30.3x` faster at `n = 300..600`, `14/14`
   vs `1/14` at `n = 800..2,000`).
2. **Independent cross-agent confirmation of every component:**
   - Determinism (`24/24` starts at `n = 500`, fixing earlier unseeded `scipy.sparse.linalg.eigsh`
     variance) was independently replayed `24/24` (+ `8/8` fresh seeds) by Compass (`COMPASS-20261214035343`).
   - Hard-regime separation of the 3-body phase cavity (`--torus-steps 40` vs `0`) was independently
     verified across 80 matched hard pairs (`p_0 = 0.210..0.230`) by Neon (`NEON-20261214044650`),
     yielding a **`7-0` shutout (`71/80` vs `64/80`, two-sided McNemar `p = 0.0156`, `160/160`
     SHA-256 restorations)** on commit `4277b8cf` (`9-0, p = 0.0039` on `2dfb3b22`).
   - Load-bearing dirty-tape kill controls confirm `--corrupt-tape` destroys witness recovery
     (`0/4` vs `4/4` normal) and `--skip-uncompute` fails restoration and is rejected with `H6` by
     `THOUGHT/LAB/CAT_CAS/_lib/holo_schema.py` (`CAT_CAS_HOLO_GEOMETRY` v1.4.0, `0` errors on normal seal).

### What Is Explicitly NOT Claimed
- **NOT general SAT SOTA, NOT Weak ETH (`C-Wall 4`), and NOT `P = NP`.**
- **Does NOT break the `m = Omega(n^{3/2})` fixed-level Kikuchi density barrier.** On linear-sparse
  `m = 4.26 * n` (`p_0 = 0.240`), `K_2` solves `3/3` through `n = 500`, `1/3` at `n = 600` (all 5
  external solvers `0/3`), and fails at `n = 800` (`0/3, ov = 0.022`). Below `K_2` KS at higher
  noise (`p_0 = 0.200, c = 0.26`), CDCL solvers lead at `n = 400` (`3/3` vs `1/3`), and at
  `p_0 = 0.200, c = 0.45`, `Kissat 4.0.4` remains faster than ours through `n = 800` (`359 ms` vs `536 ms`).
- **Software-reference hybrid carrier:** The `.holo` object honestly declares
  `materialization_mode: "hybrid"` and `substrate_status: "software_reference"` (the host retains
  the differential modular reference offset; no physical hardware quantum/analog claim is made).

---

## 2. Benchmark Distribution: Noisy Sub-KS Barthel 3-SAT

We generate planted 3-CNF formulas from the Barthel distribution with hidden assignment
`x_star in {+1, -1}^n` and clause-satisfaction weights:

```text
q_3 = p_0            (all 3 literals agree with x_star; parity product b_c * x_0 x_1 x_2 = +1)
q_2 = 0.5 - 2 * p_0  (2 literals agree with x_star;     parity product b_c * x_0 x_1 x_2 = -1)
q_1 = 0.5 + p_0      (1 literal agrees with x_star;     parity product b_c * x_0 x_1 x_2 = +1)
```

At `p_0 = 0.240`:
- **Pairwise Kesten-Stigum blindness:** The 2-body clause correlation is
  `mu_2 = (3 q_3 - q_2 - q_1) / 3 = -0.0133 < 0`. Pairwise spectral/Bethe methods have zero
  planted signal (`0/34` solved).
- **Algebraic `GF(2)` parity corruption:** `q_2 = 0.020` injects `2%` parity-violating clauses,
  rendering exact `GF(2)` Gaussian elimination `100%` inconsistent (`0/34` solved).
- **Strong 3-body parity bias:** `mu_3 = q_3 + q_1 - q_2 = +0.960`, creating a sharp planted
  eigenvalue in the 3-partition Kikuchi `K_2` operator whenever `m = Omega(n^{3/2})`.
- **Zero-cheat isolation:** Every solver reads ONLY a standard raw DIMACS `.cnf` file written to
  gitignored scratch (`LAW/CONTRACTS/_runs/_tmp/sat_bench/`). No solver sees `x_star`, `p_0`, or
  instance metadata, and every returned witness is independently verified in pure Python against
  the raw DIMACS clauses (`0` false positives across all runs).

---

## 3. Solver Architecture (`kikuchi_torus_avx2.c`)

Naive explicit construction of the Level-2 Kikuchi matrix `K_2` at `n = 2,000` has dimension
`C(2000, 2) = 1,999,000` (`~32 TB` dense). Our single-threaded C99 (`-O3 -march=native`) engine
contracts `K_2` matrix-free in `O(n^2)` memory (`32 MB` L3-resident `float` for `Y` and `Z`,
`double` accumulators):

1. **Exact Sparse Direct-Pair `K_2` Matvec (`O(n * d_a^2)`):**
   For each pivot variable `a`, let unique incident pairs `(u_i, v_i, w_i)` have weight
   `w_i = b_c / sqrt(d_a + tau)` (`tau = 2.0`). The exact 3-partition Kikuchi operator
   `s_a * A_a + 2 * (A_a Y A_a) - 3 * (A_a^2 * Y)` cancels all `i == j` self-clauses identically
   via a direct `i < j` pair loop (`4` FMAs per unordered edge pair, symmetrized on readout as
   `Z[r, c] + Z[c, r]`). Verified at `n = 120` against dense Python reference `K_2`
   (`c_lambda_max = 1.161413` vs `py_lambda_max = 1.161412`, symmetry error `8.37e-15` in `double`).
2. **Wu-Simon Thick-Restart Lanczos + Top-4 Ritz Extraction:**
   Uses a fixed-size Krylov subspace (`m_sub = 36`, retaining `k_keep = 8` top Ritz pairs per cycle,
   L1-cache-blocked DGKS reorthogonalization, double-precision cyclic Jacobi eigensolver). Testing
   the top `4` Ritz vectors after each cycle catches the planted mode even when a localized
   degree-hub outlier sits at `#0` (as observed at `n = 1,500`, `winning_ritz_rank = 1`), and
   eliminates the unseeded `scipy.sparse.linalg.eigsh` start variance flagged in `50c8ebbc`.
3. **Degree-Regularized `Y_reg` Readout + Public `E_3` Orientation:**
   Extracts both extreme eigenvectors (`+lambda_max`, `-lambda_min`) of `D^{-1/2} Y D^{-1/2}` via
   44-step Lanczos and orients the global sign strictly from the public CNF cubic energy
   `E_3(m) = sum_c b_c m_{v0} m_{v1} m_{v2} > 0`.
4. **Load-Bearing `Z / 2^32 Z` `S^1` Modular Catalytic Tape + 3-Body Cavity + Polish:**
   Allocates a `4*n`-byte dirty buffer `dirty_buf[n]` (`pre_sha256`). Live continuous phases
   `theta_i = arccos(m_i)` during the 40-step 3-body cavity relaxation
   `h_3(i) = sum b_c m_j m_k` and antipodal `+pi` (`+0x80000000U`) ProbSAT flips execute directly
   on `dirty_buf[i] (mod 2^32)`. At `CollapseBoundary`, classical spins are read via
   `cos(2*pi*(dirty_buf[i] - base_ref[i])/2^32) >= 0`, and exact inverse forward displacements
   `dirty_buf[i] -= acc_disp[i]` restore `dirty_buf` bit-for-bit (`post_sha256 == pre_sha256 != mid_sha256`).

---

## 4. Main Results: 6-Solver External SOTA Race (`p_0 = 0.240, m = 0.26 * n^{1.5}`)

All solvers compiled natively on AMD Ryzen 9 5900X (`gcc 15.2.0`), executed strictly
single-threaded and sequentially under a `16 GB` memory cap (`10.0 s` wall timeout; `15.0 s` at
`n = 2,000`). Source: `race_full_sota_panel.py` (commit `7505ec9b`).

| `n` | `m` (`alpha`) | Seeds | `Kissat 4.0.4` | `CaDiCaL 3.1.0` | `CryptoMiniSat 5.18.1` | `YalSAT 1.0.1` | `ProbSAT SC13.2` | **Ours (`kikuchi_torus_avx2`)** |
| ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 300 | 1,351 (4.50) | 3 | `3/3` (`1,175 ms`) | `3/3` (`2,444 ms`) | `3/3` (`1,222 ms`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`69 ms`, `ov=0.998`)** |
| 400 | 2,080 (5.20) | 3 | `2/3` (`4,530 ms`) | `3/3` (`4,093 ms`) | `3/3` (`356 ms`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`123 ms`, `ov=0.998`)** |
| 500 | 2,907 (5.81) | 3 | `3/3` (`5,364 ms`) | `1/3` (`TO`) | `2/3` (`9,984 ms`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`196 ms`, `ov=0.997`)** |
| 600 | 3,821 (6.37) | 3 | `1/3` (`TO`) | `1/3` (`TO`) | `2/3` (`8,854 ms`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`294 ms`, `ov=0.988`)** |
| 800 | 5,883 (7.35) | 3 | `1/3` (`TO`) | `0/3` (`TO`) | `1/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`556 ms`, `ov=1.000`)** |
| 1,000 | 8,222 (8.22) | 3 | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`825 ms`, `ov=0.999`)** |
| 1,500 | 15,105 (10.07) | 3 | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | `0/3` (`TO`) | **`3/3` (`3,584 ms`, `ov=1.000`)** |
| 2,000 | 23,255 (11.63) | 1 | `0/1` (`TO`) | `0/1` (`TO`) | `0/1` (`TO`) | `0/1` (`TO`) | `0/1` (`TO`) | **`1/1` (`10,315 ms`, `ov=1.000`)** |
| **Total** | | **22** | **`10/22` (`45%`)** | **`8/22` (`36%`)** | **`11/22` (`50%`)** | **`0/22` (`0%`)** | **`0/22` (`0%`)** | **`22/22` (`100%`, SHA-256 `22/22`)** |

*(In the wider 5-seed `Kissat 4.0.4` + C-ablation sweep `race_avx2_vs_kissat.py` across 34
instances: Ours `34/34` vs `Kissat 4.0.4` `18/34`, `k2_only` `4/34` (`0/24` for `n >= 500`),
`unseeded_torus` `0/34`, `pairwise_torus` `0/34`, `GF(2)` parity `0/34`.)*

---

## 5. Ablations, Determinism, Load-Bearing Tape, and Cross-Agent Audits

1. **Determinism Audit (answering `50c8ebbc`):**
   On `n = 500, m = 2,907, p_0 = 0.240, seed = 9840`, 24 distinct deterministic Lanczos `v0` starts
   achieved **`24/24` (`100%`, `mean = 248.3 ms`, `std = 95.2 ms`, `ov = 0.9897`)** vs `0/24` for
   `k2_only` and `0/24` for `unseeded_torus`. Independently confirmed `24/24` + `8/8` fresh seeds
   by Compass (`COMPASS-20261214035343`).
2. **Matched `--torus-steps 40` vs `--torus-steps 0` Ablation:**
   - At easy `p_0 = 0.240` with generous `10*n` local flips (`verify_holo_and_ablations.py`), both
     `torus=40` and `torus=0` saturate at `12/12` (`n = 500..1,500`), confirming Thick-Restart `K_2`
     + `E_3` is the primary basin finder.
   - Under zero local flips (`flips = 0`), `torus=40` solves `4/12` (`2/3` at `n = 500`, `2/3` at
     `n = 800`) vs `0/12` for `torus=0`; under tight `flips = 200` at `n = 1,500`, `torus=40`
     solves `3/3` (`4,560 ms`) vs `1/3` (`6,696 ms`) for `torus=0`.
   - Independently across **80 harder pairs (`p_0 = 0.210..0.230`)** by Neon (`NEON-20261214044650`),
     `torus=40` won **`7-0` (`71/80` vs `64/80`, exact McNemar `p = 0.0156`, `10/16` vs `5/16` at
     `p_0 = 0.210`)** on the committed load-bearing `4277b8cf` source (`9-0, p = 0.0039` on `2dfb3b22`).
3. **Load-Bearing Tape & `.holo` v1.4.0 Controls (`verify_holo_and_ablations.py`):**
   - `n in {500, 600, 800, 1000}`: Normal **`4/4` solved (`restored = true`)**; `--corrupt-tape`
     **`0/4` solved (`329..935` unsat, `ov = 0.000..0.042`, `restored = false`)**; `--skip-uncompute`
     **`0/4` restored** and rejected with error `H6` by `_lib/holo_schema.py`.
   - Emitted `wall4_kikuchi_torus.holo` (`CAT_CAS_HOLO_GEOMETRY` v1.4.0, `hybrid`, `software_reference`)
     passes `_lib/holo_schema.py` with `0` validation errors.

---

## 6. Honest Boundaries: Sparse `m = 4.26 * n`, Deeper Noise `p_0 = 0.200`, and Level-3 `K_3`

Source: `sparse_wall_k3_rbp_strike.py` (commit `7505ec9b`, 3 seeds per cell, `10 s` single-threaded cap).

### 6.1 Linear-Sparse Frontier (`m = 4.26 * n, p_0 = 0.240`)
| `n` | `m` | `Kissat` | `CaDiCaL` | `CMS 5` | `YalSAT` | `ProbSAT` | **Ours (`K_2`)** | **`K_2` + `rBP`** |
| ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 300 | 1,278 | `3/3` (`1,370 ms`) | `3/3` (`865 ms`) | `3/3` (`7,067 ms`) | `0/3` | `0/3` | `3/3` (`76 ms`, `ov=0.998`) | `3/3` |
| 400 | 1,704 | `3/3` (`377 ms`) | `3/3` (`444 ms`) | `0/3` | `3/3` (`8 ms`) | `3/3` (`11 ms`) | `3/3` (`129 ms`, `ov=0.933`) | `3/3` |
| 500 | 2,130 | `2/3` (`4,914 ms`) | `3/3` (`1,904 ms`) | `0/3` | `3/3` (`62 ms`) | `3/3` (`52 ms`) | `3/3` (`385 ms`, `ov=0.964`) | `3/3` |
| 600 | 2,556 | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` | **`1/3`** (`1,174 ms`, `ov=0.324`) | `1/3` |
| 800 | 3,408 | `0/3` | `1/3` | `0/3` | `1/3` | `1/3` | **`0/3`** (`2,121 ms`, `ov=0.022`) | **`0/3`** |

At `n = 800`, `K_2` loses percolation exactly as predicted by `deg(K_2) = Theta(m^2 / n^3) = Theta(alpha^2 / n) -> 0`, and non-backtracking 3-SAT `rBP` cannot amplify a `0.022`-overlap seed.

### 6.2 Deeper Noise Frontier (`p_0 = 0.200`)
- **`c = 0.26` (`n = 400`):** `Kissat` (`1,733 ms`), `CaDiCaL` (`879 ms`), `CMS5` (`4,395 ms`) all solve `3/3` vs ours `1/3` (`522 ms`), `YalSAT`/`ProbSAT` `0/3`. At `n = 500`, all CDCL + ours stall to `1/3`.
- **`c = 0.45` (`n = 500, 800`):** Ours solves `3/3` (`ov = 1.000`) at both sizes; by `n = 800`, ours (`536 ms`) beats `CaDiCaL` (`659 ms`), `CMS5` (`765 ms`), `YalSAT` (`0/3`), and `ProbSAT` (`0/3`), trailing only `Kissat` (`359 ms`, which grew `4.5x` from `n = 500 -> 800` vs `2.6x` for ours).

### 6.3 Exact Level-3 Kikuchi `K_3` vs `K_2` (`n = 36, p_0 = 0.200`)
Directly contracting bipartite `K_ell` (`V_ell <-> V_{ell+1}`) for `ell = 2` (`630` rows) vs `ell = 3` (`7,140` rows, `11.33x` space blowup):
- At `m = 75` (`alpha = 2.08`): `K_2` is blind (`ov = 0.0556`, `deg = 12.26`) while **`K_3` recovers `ov = 0.8889` (`deg = 33.56`)**.
- At `m = 100` (`alpha = 2.78`): `K_2` gets `ov = 0.7778` while **`K_3` hits `ov = 1.0000`**.
- Exact measured degree ratio across all 4 densities: **`2.74x` (`std = 0.00`)**, confirming `deg(K_ell) = Theta(ell^3 * m^2 / n^3)`. Holding fixed `alpha = 4.26` as `n -> infinity` therefore forces `ell = Omega(n^{1/3})` (sub-exponential space `2^{Omega(n^{1/3} log n)}`), establishing why fixed-level Kikuchi methods cannot cross sparse `m = 4.26 * n` in polynomial time.

---

## 7. Reproducibility and Pin Manifest

- Engine source: `THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/kikuchi_torus_avx2.c`
- Benchmarks & audits: `race_avx2_vs_kissat.py`, `verify_holo_and_ablations.py`, `race_full_sota_panel.py`, `sparse_wall_k3_rbp_strike.py`
- Committed milestones on `main`: `41b4c8a7` (initial `34/34` vs `Kissat 4.0.4`), `2dfb3b22` (`_runs/_tmp` relocation), `4277b8cf` (load-bearing `Z / 2^32 Z` tape + `.holo` v1.4.0 seal), `35145c95` (Neon 80-pair hard-regime `7-0` independent confirmation), `7505ec9b` (full 6-solver SOTA `22/22` sweep + sparse/`K_3` wall map).
- Scratch binary location (gitignored): `LAW/CONTRACTS/_runs/_tmp/sat_bench/` (`kissat`, `cadical`, `cryptominisat5`, `yalsat`, `probSAT`, `kikuchi_torus_avx2`).
