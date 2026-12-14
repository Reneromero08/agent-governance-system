# C-Wall 4 (Weak ETH) & Sub-KS Higher-Order Cavity Strikes

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** branch_3_wall4_weak_eth_and_sub_ks
**CORE_TARGET:** `C-Wall_4_Weak_ETH_and_MISSION_MOONSHOT_below_KS_3SAT`
**BRANCH_STATUS:** OPEN

Mission-locked strikes attacking `C-Wall 4` (Family 378's `2^{O(n / sqrt(log n))}` Weak ETH
ceiling) and `MISSION_MOONSHOT.md` Tier 5 #1 (coupled `GF(2)` parity collapse + higher-order
3-partition Kikuchi `K_2` cavity operators on below-Kesten-Stigum Barthel 3-SAT).

*(Status note: NOT a crossing claim of Weak ETH or sparse `m = 4.26 n` spinodal collapse.)*

## Files

- `TECHNICAL_REPORT_SUB_KS_KIKUCHI_TORUS.md` -- Self-contained, referee-ready technical report
  packaging the 6-solver SOTA sweep (`22/22` vs `Kissat 4.0.4`, `CaDiCaL 3.1.0`, `CryptoMiniSat 5.18.1`,
  `YalSAT 1.0.1`, `ProbSAT SC13.2`), independent Neon (`7-0`, `p=0.0156`) and Compass (`24/24`)
  audits, load-bearing `Z / 2^32 Z` catalytic tape `.holo` v1.4.0 controls, and honest sparse
  `m = 4.26 * n` / Level-3 `K_3` limits.

- `wall4_weak_eth_spectral_killcheck.py` -- Pure-stdlib audit of Family 378's `M_0 = V_0 f(W_0)`:
  proves Chebyshev degree-2 oscillation improves constants (`4` shells vs `3`), while ANY
  degree-`d` polynomial fixes at most `2d` shells -> `d / sqrt(Q) >= 1.125`, locking `1 / sqrt(log n)`.
- `wall4_nonproduct_code_bound.py` -- Field-independent upper-triangular rank lower bound
  proving ANY non-product code `A subset {0,1}^Q` with `d_min > R_max` forces
  `rank(I - M_0) >= N(N - 1)/2 = (1/2 - 1/(2N)) * D` over every field.
- `sub_ks_kikuchi_k2_strike.py` -- Zero-witness-access coupled solver on Barthel 3-SAT strictly
  below pairwise KS: `GF(2)` parity solves `p_0 = 0.250` (`n = 800, 1500`) in `< 1s` with `0` unsat;
  true 3-partition Kikuchi `K_2` solves noisy `p_0 = 0.170..0.250` one-shot (`var_ov = 1.0000`,
  `raw_unsat = 0`, ZERO CDCL) at `m = 1.2 n^{3/2}` where both pairwise Bethe and `GF(2)` fail,
  and maps the honest `m = Omega(n^{3/2})` collapse on sparse `m = 4.26 n`.
- `matrix_free_kikuchi_scaling.py` -- Matrix-free `O(n^2)`-memory 3-partition Kikuchi `K_2`
  scaling (`(K_2 Y) = sum_a [0.5<A_a,Y>A_a + 2 A_a Y A_a - 3 A_a^2*Y]`) hitting `var_ov = 1.0000`,
  `raw_unsat = 0` up to `n = 500` (`m = 13,416` clauses), plus direct `K_2` vs `K_3` verification
  on `n = 28` (`2.77x` degree boost at `8.67x` space).
- `kikuchi_torus_vs_z3_benchmark.py` -- 5-arm zero-cheat race on noisy sub-KS Barthel 3-SAT
  (`p_0 = 0.240`, `m = 0.26 n^{1.5}`, `alpha = 4.5..6.4`, `n = 300..600`): coupled Matrix-Free
  Lanczos Kikuchi `K_2` -> 3-body `T^n` phase-torus cavity lock `H_3(theta) = -sum cos(th0+th1+th2-phi_c)`
  with SHA-256 catalytic tape restoration solves **`4/4`** (`0` unsat, `mean_ov = 0.9932`) vs
  external C++ `Z3` (`1/4` at `10s` timeout), `K_2` alone (`1/4`), `GF(2)` (`0/4`), unseeded `T^n`
  (`0/4`), and pairwise+`T^n` (`0/4`), plus honest below-Kikuchi-KS failure at `p_0 = 0.200, c = 0.26`.

- `kikuchi_torus_avx2.c` + `race_avx2_vs_kissat.py` -- Single-threaded native C/AVX2
  (`-O3 -march=native -std=c99 -Wall -Wextra -Werror`) Thick-Restart Lanczos (Wu-Simon,
  `m_sub = 36, k_keep = 8`, L3-resident `float` `K_2` with `double` accumulators, L1-blocked
  DGKS reorthogonalization, top-4 Ritz extraction, public cubic energy `E_3` orientation)
  -> 3-body `T^n` phase-cavity lock -> bounded ProbSAT polish + built-in pure-C FIPS 180-4
  SHA-256 XOR-borrowed catalytic tape restoration, raced strictly single-threaded against real
  compiled industrial SOTA `Kissat 4.0.4` + `Z3` + compiled C ablations (`k2_only`,
  `unseeded_torus`, `pairwise_torus`):
  - **Suite A (`34` independent `p_0 = 0.240, m = 0.26 n^{1.5}` instances, `n = 300..2000`, `10s` cap; `15s` at `n = 2000`):**
    Ours **`34/34` (`100%`, `0` unsat, `0` FP, `100%` SHA-256 restored)** vs `Kissat 4.0.4`
    **`18/34`** (`1/5` at `n = 800`, `0/9` for `n >= 1000`), `k2_only` `4/34`, `unseeded_torus`
    `0/34`, `pairwise_torus` `0/34`, `GF(2)` `0/34`. Median runtimes (ours vs `Kissat 4.0.4`):
    `n = 300`: `69.1 ms` vs `1,146.8 ms` (`16.6x`); `n = 400`: `128.4 ms` vs `3,268.4 ms` (`>25.5x`);
    `n = 500`: `203.7 ms` vs `3,865.5 ms` (`19.0x`); `n = 600`: `269.0 ms` vs `8,143.3 ms` (`>30.3x`);
    `n = 800`: `502.3 ms` vs `TIMEOUT` (`1/5`); `n = 1000`: `794.2 ms` vs `TIMEOUT` (`0/5`);
    `n = 1500`: `3,847.8 ms` vs `TIMEOUT` (`0/3`); `n = 2000` (`m = 23,255`): `12,812.2 ms` (`ov = 1.0000`)
    vs `TIMEOUT` (`0/1`).
  - **Suite B (direct response to `50c8ebbc` `distinguishing_the_wall/METHOD.md` on `n = 500, seed = 9840`):**
    `24/24` (`100%`) across 24 distinct deterministic Lanczos `v0` starts (`mean = 248.3 ms`,
    `std = 95.2 ms`, `mean_ov = 0.9897`) vs `k2_only` `0/24` and `unseeded_torus` `0/24`,
    eliminating the unseeded `scipy.sparse.linalg.eigsh` start variance.
  - **Suite C (honest boundaries):**
    Below `K_2` KS (`p_0 = 0.200, c = 0.26`): `Kissat 4.0.4` wins `3/3` vs `2/3` at `n = 400`
    and both stall `1/3` at `n = 500`. At higher noise + higher density (`p_0 = 0.200, c = 0.45`),
    `Kissat 4.0.4` is faster at `n = 500` (`65.0 ms` vs `215.0 ms`) and `n = 800` (`386.2 ms` vs
    `597.9 ms`, both `3/3`, `ov = 1.0000`) due to `q_2 = 0.10` unit-propagation chains. At
    linear-sparse `m = 4.26 n, p_0 = 0.240`, ours solves `3/3` at `n = 300` (`72.0 ms` vs
    `823.9 ms`) and `n = 400` (`130.3 ms` vs `931.2 ms`), though asymptotically fixed `alpha = 4.26`
    hits the `m = Omega(n^{3/2})` `K_2` degree wall at large `n`.

- `verify_holo_and_ablations.py` + `wall4_kikuchi_torus.holo` -- Closes two audit gaps
  (load-bearing catalytic tape + `.holo` v1.4.0 seal) and answers Compass `COMPASS-20261214035343`:
  - **Load-bearing `Z / 2^32 Z` `S^1` modular tape:** Live `T^n` phase relaxation and `+pi`
    (`0x80000000U`) ProbSAT flips execute directly inside the borrowed dirty buffer, restored
    by exact inverse modular displacement (`pre == post != mid` SHA-256). Across `n = 500..1000`,
    normal runs solve `4/4` (`restored = true`), `--corrupt-tape` drops to `0/4` (`329..935` unsat,
    `restored = false`), and `--skip-uncompute` fails restoration and is rejected by
    `_lib/holo_schema.py` with `H6`.
  - **Canonical `.holo` v1.4.0 (`wall4_kikuchi_torus.holo`):** `materialization_mode = "hybrid"`,
    `substrate_status = "software_reference"`, `0` validation errors in `_lib/holo_schema.py`.
  - **Matched `--torus-steps 40` vs `0` ablation (`n = 500, 800, 1000, 1500`, 3 seeds each):**
    Confirms Compass `COMPASS-20261214035343`: under full `10 * n` flip budgets, both `torus=40`
    and `torus=0` solve `12/12` (`3,286 ms` vs `3,651 ms` at `n = 1500`). Under zero local search
    (`flips=0`), `torus=40` solves `4/12` (`2/3` at `n=500`, `2/3` at `n=800`) vs `0/12` for
    `torus=0`; under tight `flips=200` at `n = 1500`, `torus=40` solves `3/3` (`4,560 ms`) vs
    `1/3` (`6,696 ms`) for `torus=0`.

- `race_full_sota_panel.py` + `sparse_wall_k3_rbp_strike.py` -- Full 6-solver single-threaded
  external SOTA panel (`Kissat 4.0.4`, `CaDiCaL 3.1.0`, `CryptoMiniSat 5.18.1`, `YalSAT 1.0.1`,
  `ProbSAT SC13.2`, and `kikuchi_torus_avx2` with load-bearing `Z / 2^32 Z` tape) plus sparse-wall
  (`m = 4.26 * n`), `K_2 + rBP`, and exact Level-3 `K_3` vs `K_2` verification:
  - **Full 6-Solver Panel (`22` independent `p_0 = 0.240, m = 0.26 * n^{1.5}` instances, `n = 300..2000`, `10 s` cap; `15 s` at `n = 2000`):**
    Ours **`22/22` (`100%`, `69 ms` at `n=300`, `294 ms` at `n=600`, `825 ms` at `n=1000`, `3,584 ms` at `n=1500`, `10,315 ms` at `n=2000`, `ov = 0.988..1.000`)** vs `CryptoMiniSat 5.18.1` `11/22` (`0/7` at `n >= 1000`), `Kissat 4.0.4` `10/22` (`0/7` at `n >= 1000`), `CaDiCaL 3.1.0` `8/22` (`0/10` at `n >= 800`), `YalSAT 1.0.1` `0/22`, and `ProbSAT SC13.2` `0/22`.
  - **Sparse Linear-Density Frontier (`m = 4.26 * n, p_0 = 0.240, n = 300..800`):**
    Ours solves `3/3` through `n = 500` (`76 ms`, `129 ms`, `385 ms`, `ov = 0.93..0.998`), `1/3` at `n = 600` (where all 5 external SOTA solvers hit `0/3`), and hits the exact `m = Omega(n^{3/2})` `K_2` degree wall at `n = 800` (`0/3`, `ov = 0.022`; `K_2`-seeded non-backtracking 3-SAT `rBP` cannot rescue a `0.02`-overlap seed). At `n = 400..500`, `YalSAT`/`ProbSAT` find non-planted solutions fast (`8..62 ms`) before also collapsing at `n = 600`.
  - **Deeper Noise (`p_0 = 0.200`):** At `c = 0.26`, CDCL leads at `n = 400` (`3/3` vs `1/3`) and all stall to `1/3` at `n = 500`. At `c = 0.45`, ours hits `3/3` (`ov = 1.000`) and at `n = 800` (`536 ms`) already beats `CaDiCaL` (`659 ms`), `CryptoMiniSat 5` (`765 ms`), `YalSAT` (`0/3`), and `ProbSAT` (`0/3`), trailing only `Kissat` (`359 ms`).
  - **Exact Level-3 `K_3` vs `K_2` on `n = 36, p_0 = 0.200`:** At sparse `m = 75` (`alpha = 2.08`), `K_2` (`630` rows) is blind (`ov = 0.0556`) while `K_3` (`7,140` rows) recovers `ov = 0.8889` (`1.0000` at `m = 100` vs `K_2`'s `0.7778`), measuring the exact `2.74x` (`std = 0.00`) 2-step degree boost at `11.33x` space (`deg(K_ell) = Theta(ell^3 m^2 / n^3)` -> `ell = Omega(n^{1/3})` required for constant `alpha`).

## Verification Commands

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/wall4_weak_eth_spectral_killcheck.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/wall4_nonproduct_code_bound.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/sub_ks_kikuchi_k2_strike.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/matrix_free_kikuchi_scaling.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/kikuchi_torus_vs_z3_benchmark.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/race_avx2_vs_kissat.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/verify_holo_and_ablations.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/race_full_sota_panel.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/sparse_wall_k3_rbp_strike.py
```
