# Stage N11 & Stage N12 Consolidated Frontier Report: Catalytic Register Barriers, World Records & Master-Key Ledger

- **Branch:** `neon/catalytic-phase-frontier` (parent commit `796a888b`, rebased on `main` `7e333829`)
- **Date:** 2026-12-04
- **Audit Status:** Both Stage N11 (`#91`, patched `#95`-`#97`) and Stage N12 (`#105`, patched `#109`-`#111`) passed full read-only adversarial review by `strategist` and independent standalone re-verification (`FAIL = 0` across all 6 Stage N11+N12 tracks; 100% pure 7-bit ASCII across all non-`.lean` files; all Lean 4.35.0 proofs audited and verified via strictly sequential leaf-only `leanchecker --verbose` under `systemd-run` cgroup `MemoryMax` guards).

---

## 1. Executive Master-Key Ledger (Stages N10 + N11 + N12)

### A. Provably Sealed Walls (Stop Pushing Here)
1. **Door B -- Uniform `O(poly(m, k))` Algebraic Matrix-Operator Catalysis for `IMM` / `X^k`: SEALED.**
   - **Zero-Mathlib Lean 4.35.0 Theorem Suite (`n11_door_b_noncommutative` + `n12_door_b_star_algebra`):**
     - Free non-commutative `{+, *, scalar}` passive clean programs: `N_max <= t - 1` (sharp via `FiniteDiff`); even non-passive clean pure-power programs `O <- O + c_0 + c X^N` cap at `N_max <= t - 1`; unclean non-passive cap at `deg f <= t` (`CatalyticNC/Barrier.lean`, 11/11 decls audited, 8/8 leaf `leanchecker` PASS).
     - Triangular (`NoVar i`) bilinear multiplicative accesses `R_i += sum p*X*q` + register-weighted multiplicative passive output (`B = R0 bIdx`): `N <= t_add + 2*t_mul - 1 <= 2t - 1` (sharp at `t = 1`; `MulBarrier.lean`). Explicitly excludes in-place group-action accesses `R_i <- R_i * (I + X)` and birational inversions `R_i^{-1}`.
     - Multi-trace passive outputs `P(tr(W_1(R)), ...)` (with trace-free `NCPoly` working shears): `natCastK N * coeff(f, N) = 0` for all `N >= max(2, t)` via cyclic shift `X = eps * P_N` and `InCircCut` (`TraceBarrier.lean`).
     - **`*-Algebra` (`R^T`) + `diag(R)` + Hadamard (`A o B`)** including `lam*X + mu*X^T` accesses: STILL capped at `N <= t - 1` unconditionally (passive and non-passive pure power `c_0 * 1 + c * X^N`) via `X = eps * J_N` and symmetric block-diagonal cut `InSymCut cut = M_{cut+1} (+) M_{N-cut}` (`StarBarrier.lean`).
     - **Immediate corollary:** Clifford algebra `Cl_n(K)` is already sealed as an associative `*-algebra` embedding faithfully into `M_{2^n}(K)`.
   - **Empirical 3-Tier Conjugation Dichotomy (`m = 5..10`):**
     - Tier 1 (`*-alg / diag / Hadamard`): Lean-proved sealed.
     - Tier 2 (conjugation-only `S R S^{-1}`): hits single-diagonal Jordan shifts (`m = 5..10`, 11/11 exact-`Q` checks), but fails on dense catalytic initialization and empirically sealed (`feasible = False`) on 2-off-diagonal and dense `M_5, M_6`.
     - Tier 3 (`const S + diag`): hits arbitrary dense `M_5..M_8` cleanly at `t = 4`, but collapses back to coordinatewise commuting catalysis (`m^4 + O(m^2)` scalars and `m^k` exponential cyclic-offset path tuples; no asymptotic gain over Vinciguerra `T_sym`).

2. **Door A -- Oblivious Algebraic Ring/Field/Group-Action Catalysis for Worst-Case Arbitrary `TreeEval`: SEALED Down to the 25-Year-Old Matching-Vector / 3-Query LDC Conjecture.**
   - **Field Wall (`n11_door_a_treeeval_cal`):** Over `F_2` and finite fields `F_q`, additive field catalysis hits `t = Theta(b)` calls; 287 `Kissat 4.0.4` SAT probes + standalone C99 2-watched-literal DRAT checker (`drat_checker.c`: all 6 Kissat proofs verified step-by-step across `517,323` steps, `FAIL = 0`).
   - **Nonlinear Composite-Ring MV Compression (`n12_door_a_z6_matching_vectors`): `KILL`.**
     - Zero beats (`h_nl(s) < h_lin(s)` at `O(1)` calls) across `Z_6, Z_4, Z_{10}, Z_{12}, M_2(F_2), F_2[S_3], S_3, D_4`.
     - 17 audited Lean 4.35.0 declarations (5/5 leaf `leanchecker` PASS) including end-to-end 0-axiom `z6_S134_even_and_odd_sparsity` (proving `t_min(Z_6 S={1,3,4}) >= 4` directly from `evalDeg5` + `Prim6Root`), `Z_6^h -> F_7` Average-Preservation (constants only), CRT Marginal Collapse (`Z_6 -> F_2 x F_3`), and abstract spectral extraction for `nonlinear_phase_fourier_collapse` (with distinct per-step `phi_{j,a}` and full `S_6 x S_6` 14,400-pair audit in Python showing `AFFINE = 36/36` vs `NONLINEAR = 18/36`).
   - **Worst-Case Arbitrary `TreeEval` via Nested FM & Non-Abelian Group Actions (`n12_door_a_nested_fm_catalysis`): `NO_WORST_CASE_BEAT`.**
     - Exact 8-pause full-state-space audits (`|W| = 1,218`, `9,744` vars) prove Dirty-Tape Rigidity (`extra = 0` for all `n_in >= 4`).
     - Linear-Exponent Rigidity + bipartite even/odd parameter counting yield **modulus-invariant and depth-invariant** total-bit lower bounds `L * (B^2 / (4 b_2) + (s + 1) B) >= 2^s` for ANY depth `D >= 2`, unconditionally beaten by HPR26 `Z_6` linear Matching Vectors (`2^{O(sqrt(s log s))}`) already at `s = 16` (`AllD_prime >= 787b`, `AllD_anyfield >= 678b > Z6_MV <= 663b`) and by `> 2.28x` at `s = 20` (`AllD_prime >= 3,339b`, `AllD_anyfield >= 2,836b >> Z6_MV <= 1,459b`).

---

### B. Genuinely New, Verified & Publishable Results Across Stages N11 + N12

1. **Stage N11-A + N12-B -- Unconditional Non-Commutative, Multiplicative, Multi-Trace & `*-Algebra` Catalytic Register Barriers:**
   - Self-contained zero-Mathlib Lean 4.35.0 library: `CatalyticNC` (11 audited decls, 8/8 leaf `leanchecker`) + `CatalyticN12` (8,567 lines across 11 files, 23 non-vacuous audited theorems, 10/10 leaf `leanchecker`, peak RSS `0.434 GiB`).
   - Bypasses Cayley-Hamilton via `Mat (TruncPoly K (N+1))` superdiagonal, cyclic (`InCircCut`), and symmetric (`InSymCut`) cut subalgebras.

2. **Stage N11-B -- Commutative `Theta(m^4)` Catalytic Register World Records & Structural Theorems (`n11_door_b_universal_comm`):**
   - Hard `k_1`-Ceiling Theorem (`k_1 > t - 1` collapses to `k_1 = t - 1`) and Gauge-Quotient Reduction (`d_eff = t*k_1 - C(k_1+2, 2) <= t(t-3)/2`, ruling out `eps -> 0` at fixed `t`).
   - 3 new zero-Mathlib Lean 4.35.0 + sequential leaf `leanchecker` (`88/88` declaration-bearing modules, `[propext, Quot.sound]`, SymPy + 5,200 trials `FAIL = 0`) world records:
     - `prog6reg_m4_sl3_par2_t6_x15`: `r=6, t=6, N=15, eps=0.661642 < 2/3, S(m) = m^4 + 6m^2, D = 2^34*3^13*5^3*11` (strictly dominates N10 `t8_x23` on BOTH `eps` and `S(m)` for all `m >= 2`).
     - `prog6reg_m4_sl2_par3_t6_x15`: `r=6, t=6, N=15, eps=0.661642, S(m) = (3/2)m^4 + (11/2)m^2, D = 2^31*3^9` (bad primes ONLY `{2, 3}`, valid all `p >= 5`).
     - `prog6reg_m4_par4_t7_x21`: `r=6, t=7, N=21, eps=0.639151 < 0.64, S(m) = 2m^4 + 5m^2, D = 2^36*3^11*5^7*11*13` (`1,406x` fewer scalars than matching-`eps` Vinciguerra `r=5` Thm. 5.2 polynomial `(1/24)m^8 + (5/12)m^6 + (35/24)m^4 + (49/12)m^2` at `m = 16`).
   - Plus exact `Z/Q` witnesses `t=6 -> x^17` (`0.632412`), `t=5 -> x^10` (`D = 12800`), and 3-prime hit `t=8 -> x^27` (`eps = log_3(2) = 0.630930`).

3. **Stage N11-C + N12-A -- Small-`b` Universal `F_2` Catalysis, Composite-Ring MV Anatomy & Nilpotent `Z_{2^k}` Carry Catalysis:**
   - Universal `b=2, r=6, t=(4,4)` `G1_QUAD_SANDWICH` spanning all 16/16 monomials (`65,536` tables, beats Cook-Mertz `F_7` `15b / (5,5)`), plus Characteristic-Free Disjoint-Block Interpolation Theorem (`r = d*s + 1, t = d + 1`) (`n11_door_a_treeeval_cal`).
   - Strict passive Model I (`G0_AFFINE`, zero quadratic shears!) Nilpotent `Z_{2^k}` carry compression (`n12_door_a_z6_matching_vectors`):
     - `Z_4^2` (`5` total bits, `G0_AFFINE`) computes 2-block `AND_{2,2}` at `(4, 4)` (`512/512` states, `FAIL = 0`, beating N11-C `F_2` `6b` + quad shears and Cook-Mertz `F_7` `15b / (5,5)`).
     - `Z_8^2` (`7` total bits, `G0_AFFINE`) computes 2-block `AND_{3,3}` at `(7, 7)` (`8,192/8,192` states, `FAIL = 0`).
     - 1-block `AND_2..AND_6` carry ladder verified across `7,840` states with incremental delta restoration `r_final == r0`.

4. **Stage N12-C -- Nested FM `O(1)`-Call `AND_{b,b}` / `TC^0` Collapse (`n12_door_a_nested_fm_catalysis`):**
   - Breaks N11-C's `t = Theta(b)` additive-field call wall via 2-layer Nested FM along `m_0 | (p_1 - 1)` and `p_1 | (p_2 - 1)`: computes `AND_{b,b}`, `MAJ_{2b}`, `EXACT_k`, and any bounded-weight `TC^0` linear threshold gate in **`(8, 8)` passive / `(4, 4)` core block calls** (independent of `b`!) using `2b + p = O(b)` registers and `O(b log b)` bits.
   - Zero-Mathlib Lean 4.35.0 certificate (`NestedFM/*`, 17 theorems audited strictly to `{propext, Quot.sound}` with 0 `Classical.choice`, 6/6 leaf `leanchecker` PASS) proves abstract `b`-parametric `fm2_and_bb_collapse` and `fm2_tc0_subset_collapse`, `t1_clean_impossible`, 0-axiom `t2_passive_homomorphism_barrier`, and concrete prime instances (`Z_6 -> F_7 -> F_29`, `b = 1..4`).
   - Python-verified self-composable characteristic-2 variant (`Z_2 -> Z_{2^k - 1} -> F_{2^k} -> Z_2`, literal 1-bit XOR output, `b = 1..5`; at `b = 5`: `82b`, `(8, 8)` calls beating Cook-Mertz `(11, 11)` and N11-C `F_2` `(10, 10)`). Recursive composition to height-`h` binary `TC^0` trees takes `O(h + b^2 log b)` space (`16^h` time) for general `b`-bit nodes (`O(h + b log b)` for shared-linear-form nodes; `O(h log b)` stack for `2b`-ary 1-bit trees; noting `TC^0 subseteq NC^1 subseteq L` and `TC^1 subseteq CL` are classical).
   - Small-`b` Depth-1 bilinear `Z_2 -> F_3` `(4, 4)` spin-off spans all `b = 2` (`9` regs, `13.09b`) and `b = 3` (`18` regs, `26.77b`) tables (output in `F_3`, beating Cook-Mertz `F_7/F_11` at `b = 2, 3`).

---

## 2. Verification Receipts (Independent Re-Runs, All `FAIL = 0`)

| Track | Directory | Standalone Verifier Result | Lean 4.35.0 / SAT Proof Receipt | Pure ASCII (Non-`.lean`) |
|---|---|---|---|---|
| **N11-A** | `n11_door_b_noncommutative/` | `verify_n11_nc.py`: `PASS=13, FAIL=0` | `CatalyticNC`: 11/11 decls audited, 8/8 leaf `leanchecker` PASS | 0 violations |
| **N11-B** | `n11_door_b_universal_comm/` | SymPy + 5,200 trials: `FAIL=0` | `CatalyticN11`: 88/88 leaf `leanchecker` PASS (`Separations` patched) | 0 violations |
| **N11-C** | `n11_door_a_treeeval_cal/` | `verify_n11_f2cal.py`: `FAIL=0` | `drat_checker.c`: 6/6 Kissat DRAT proofs (`517,323` steps, `FAIL=0`) | 12/12 PASS |
| **N12-A** | `n12_door_a_z6_matching_vectors/` | `verify_n12_z6_mv.py`: `PASS=23, FAIL=0` | `CatalyticZ6`: 17/17 decls audited, 5/5 leaf `leanchecker` PASS | 26/26 PASS |
| **N12-B** | `n12_door_b_star_algebra/` | `verify_n12_star_doorb.py`: `PASS=37, FAIL=0` | `CatalyticN12`: 23/23 non-vacuous decls audited, 10/10 leaf `leanchecker` PASS (`0.434 GiB` peak RSS) | 15/15 PASS |
| **N12-C** | `n12_door_a_nested_fm_catalysis/` | `verify_n12_nested_fm.py`: `PASS=24, FAIL=0` | `NestedFM`: 17/17 decls audited (`[propext, Quot.sound]`), 6/6 leaf `leanchecker` PASS | 12/12 PASS |

- **Global Repo Uncommitted Pure-ASCII Audit:** `108/108` untracked/modified non-`.lean` files scanned across the repository (`THREE_WALLS_INDEX.md`, `8_external_frontiers/61..63`, `n11_*`, `n12_*`): **`0` non-ASCII violations**.
- **Memory Safety Enforcement:** Every heavy `lake`, `lean`, `leanchecker`, and solver run executed under native kernel cgroup guard `systemd-run --user --scope -p MemoryMax=16G..20G -p MemorySwapMax=0`, with strict ban on bare top-level package prefixes in `leanchecker`.

---

## 3. Dec 2026 Literature Cross-Check & Clean Stage N13 Strategic Forks

Live Dec 2026 TCS literature cross-check (`strategist` `#105` + direct primary-source scan of `github.com/openai/math/blob/main/CONTENTS.md`):
- **Orozco, Sheffield, and Williams (`arXiv:2610.24377`, Oct 2026):** Already broke Grigoriev's `Omega(n^3)` for Matrix Multiplication (`n^{omega + o(1)}`), Sorting, and DFT in `O(log n)` clean + `poly(n)` catalytic space in multi-pass XOR output, and proved the 1-pass vs. 2-pass Borodin-Cook separation.
- **Buhrman et al. (TQC 2025):** Already established `QCL = QCL_P`, `TC^1 subseteq QCL`, and `CL subseteq QCL subseteq DQC1`.
- **Alekseev, Filmus, Mertz, Smal, and Vinciguerra (MFCS 2025):** Established `SAC^2 subseteq CSPACE(O(log^2 n / log log n), 2^{O(log^{1+eps} n)})`.
- **`github.com/openai/math` (381 families through Dec 4, 2026):** Zero entries covering `catalytic`, `TreeEval`, `logspace`, or `Matching Vector`. Directly relevant adjacent families available for primary-source study: **Family 137** (*Simulating One-Tape Time in `O(T^{2/5} polylog T)` Space*), **Family 135** (`IMM` homogeneous depth-5 lower bounds), **Family 378** (*Disproof of ETH*), and **Family 379** (*Euclidean geometry in the asymptotic spectrum of tensors*: `VP != VNP` and `omega = 9/4`).

### Three Clean Stage N13 Forks (User Decision Point)
1. **Fork 1 (Commit & Publish/Release):** Commit the verified Stage N11+N12 suite and package the zero-Mathlib Lean 4.35.0 catalytic barrier + compression suite (especially `N11-A + N12-B`'s 8,567-line NC/`*`-algebra barrier) for TCS / ITP / arXiv release.
2. **Fork 2 (Theory-First Catalytic Moonshot):** Inspect `arXiv:2610.24377` and `openai/math` Family 137 (`T^{2/5}` space) first, then attack one of the two unsealed post-Oct-2026 classical problems:
   - **(2a)** Single-output decision `CTIME` (can `CL` break `T * S = Omega(n^{2-o(1)})` for Element Distinctness without multi-pass output, or do entropy bounds seal 1-bit decision `CTIME`?), or
   - **(2b)** Non-oblivious / adaptive catalytic register programs (the single shared assumption across all N10-N12 oblivious barriers), targeting `SAC^2` / `NC^2`.
3. **Fork 3 (New Frontier Arena):** Apply the lab's Lean 4.35.0 + SAT + algebraic solver stack to a fresh complexity or cryptography target outside oblivious catalytic register programs.
