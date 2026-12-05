# Stage N11-A -- Free Non-Commutative Catalytic Matrix Powering (Door B Primary Track)

- **Owned Directory:** `n11_door_b_noncommutative/`
- **Verdict:** **CASE B -- UNCONDITIONAL FREE-ALGEBRA NO-GO (`D_nc^pass(t) = t - 1` for all `t >= 2`, and even non-passive pure powering `N_max(t) = t - 1`)**, formally proved in **ZERO-Mathlib Lean 4.35.0** over arbitrary associative non-commutative `K`-algebras (NO `mul_comm`!), verified with `AxiomAudit.lean` and sequential per-module `leanchecker`.
- **Door B Consequence:** Pure free-algebra shortcuts in `K<X, R_1, ..., R_m, O>` (scalar coefficients only, no matrix-unit constants `E_ij`) are **unconditionally impossible** -- regardless of register count `m`, polynomial degree, grading/non-grading, non-triangularity, base-ring characteristic, or even dropping passivity (for pure powers `c_0 + c * X^N`). Therefore, Door B (`X^k in RP^pass_{M_m(K)}(n^{O(1)}, O(1))`) **MUST** use matrix-unit constants `E_ij` in `M_m(K)` via the multivariate entry-wise route. Apples-to-apples at matching exponent (`eps <= 0.663`), Stage N10's `Theta(m^4)` weight-`<= 2` lift (`t = 8, k = 23, eps = 0.663194`) uses `99,456` scalars at `m = 16` vs `186,044,096` for Vinciguerra Thm. 5.2 at `r = 5` (`t = 4, k = 9, eps = 0.630930`), a **`1,871x`** scalar-register reduction -- NOT an apples-to-apples `10^{14}x` win -- while univariate `mu_N` symmetrization incurs `C(m^2 + 22, 23) = 2.478e+33` monomials (vs `1.496e+16` for Vinciguerra `r = 5`), confirming that direct polynomial-instruction multivariate programs are required.

---

## 1. Exact Model, Access-Count Convention, and Phase 1 Mandatory Controls (Hard Gate)

### 1.1 Exact Free-Algebra Model (Matching Donahue / Vinciguerra Def. 2.2)
Let `K` be any commutative unital scalar ring (e.g. `Z`, `Q`, `F_p`, arbitrary characteristic) and let `A = K<X, R_1, ..., R_m, O>` be the free non-commutative associative `K`-algebra on input `X`, work registers `R_1, ..., R_m`, and output register `O` (scalar coefficients in `K`; NO matrix-unit constants `E_ij`).
- **Basic instruction (0 accesses):** `R_i <- R_i + p(R_{!= i})`, where `p in K<R_{!= i}>` is an input-independent non-commutative polynomial avoiding `R_i`.
- **Input access (count = `t`):** `R_i <- R_i + lam * X` (or `O <- O + lam * X`), `lam in K`. Access count `t` matches Vinciguerra Def. 2.2 (`preliminaries.tex:53-82`) and Stage N10 (`verify_t1.py:49-98`) identically: `t` total input accesses, yielding `t + 1` call-free segments `k = 0, 1, ..., t`, where restoration at `X = 0` and clean work-register restoration identify segment `t`'s weight-1 shift `b_t = 0` with segment `0`'s `b_0 = 0`.
- **Passive output instruction (0 accesses):** `O <- O + F(R_1, ..., R_m)`, reading work registers only (never feeding `O` back into `R`). In Escape Hatch (i) (Theorem 2 & 3), we also drop passivity completely and allow `O` to be read/written reversibly by all work registers.
- **Exact correctness:** Polynomial identity in `K<X, R_1, ..., R_m, O>`: all work registers return identically to `(R_1, ..., R_m)`, and `O_final - O_init = f(X)` (e.g. `c * X^N` with `c != 0`, every word involving any `R_i` or `X^d` for `d != N` canceling identically).

### 1.2 Phase 1 Mandatory Controls -- ALL PASS (Hard Gate)
All four mandatory controls (plus commutative cross-checks validating our exact universal-register normal form and augmented-rank solver) passed before any frontier claim (`phase1_controls.py`, 3.29s):

1. **Positive Control 1 (NC Finite Differences, `k1 = 1, k2 = 0`):**
   For `t = 2, 3, 4, 5, 6`, exact `Q` augmented-rank solver (`rank[A | e] == rank A`) finds `N = t - 1` FEASIBLE and `N = t` INFEASIBLE (`rk = t / (t + 1)`). Independent symbolic replay in `Q<X, u, O>` verifies exact work-register restoration (`u_final == u`), exact access count `t`, exact output `X^{t-1}`, and randomized non-commuting matrix checks over `Z` and 3 large primes for `m = 2, 3, 4` (360 trials per `t`) pass 100%.
2. **Positive Control 2 (Explicit Non-Commutativity & Commutator Shift Expansion):**
   Verified `u * X != X * u`, `(u + X)^2` has 4 distinct non-commutative words (`u^2, uX, Xu, X^2`), and `ab([u, X]) = 0`. At `(t = 4, k1 = 2)` on path `[(0,0), (1,0), (0,1), (2,3)]`, the weight-2 shift space strictly expands:
   - `dim W_comm(b) = 4 * C(3, 2) - C(4, 2) = 12 - 6 = 6`
   - `dim W_nc(b)   = 4 * 2^2 - (2 + 1)^2 = 16 - 9 = 7`
   Analytically, `W_nc(b)` splits as an exact direct sum `W_nc(b) = W_sym(b) (+) W_skew(b)`, where `W_skew(b)` is spanned by pure commutator shifts `sum_j A^{(j)}_{ab} [y_{j,a}, y_{j,b}] == 0` (which automatically have zero `X^2` coefficient and vanish identically under abelianization).
3. **Negative Control (`t <= 2 => N_max = 1`, plus `t = 3 => N_max = 2`):**
   - `t = 2, k1 = 1, 2, 3` (with `dim W_nc = 0, 1, 4`): `N = 1` FEASIBLE, `N = 2` INFEASIBLE (`rk = 2/3, 8/9, 18/19`).
   - `t = 3, k1 = 1` (`dim W_nc = 0`) and `k1 = 2` (`dim W_nc = 3`): `N = 2` FEASIBLE, `N = 3` INFEASIBLE (`rk = 3/4, 39/40`).
4. **Abelianization Invariant & Commutative Cross-Checks:**
   Every NC witness abelianizes under `a * b -> b * a` to a valid commutative witness of the exact same `(t, k1, k2, N)`. Running the exact same solver in `comm = True` mode reproduces all commutative milestones:
   - `(t = 4, k1 = 1, w <= 2)` over `Q`: `N = 5` FEASIBLE (exact symbolic replay OK), `N = 6` INFEASIBLE (`rk = 12/13`).
   - `(t = 4, k1 = 1, w <= 3)` over `F_p`: `N = 7` FEASIBLE (Vinciguerra `r = 4`!), `N = 8` INFEASIBLE (`rk = 52/53`).
   - `(t = 6, k1 = 1, w <= 2)` over `F_p`: `N = 13` FEASIBLE (Stage N10!), `N = 14` INFEASIBLE (`rk = 486/487`).

---

## 2. Phase 2 & 2B: Graded NC Universal-Register Exact Linear Tests (`0 / 88` Hits Beating `t - 1`)

We tested the exact universal-register linear system (all weight-`N` non-commutative words, zero degree cap, exact augmented rank `rank[A | e] == rank A` over `Q` and 3 large primes `1000000007, 1000000009, 1000000021`, recomputing `dim W_nc(b)` dynamically at each path across arithmetic, Strang-like repeated-vertex, symmetric integer, and generic rational paths):

### 2.1 Graded NC Weight `<= 2` Summary (64 exact cases in `phase2_graded_nc.py`)

| `(t, k1)` | Path Types Tested | `dim W_nc(b)` | Matrix Size at `N = t` | Exact Augmented Rank `rk(A) / rk([A\|e])` at `N = t` | `N = t - 1` (Ctrl) | `N >= t` Verdict |
|---|---|---:|---:|---:|---|---|
| `(4, 1)` | `arith`, `strang_0101`, `010m1`, `0121`, `0132`, `2 x rand_Q` | `1` (`2` on Strang) | `29 x 20` (`44 x 44`) | `16/17` (`22/23` Strang, `13/14` sym) [exact Q] | HIT on generic, NO on repeated | **0 HITS (NO)** |
| `(5, 1)` | `arith`, `strang_01012`, `01210_alt`, `010m10_nz`, `2 x rand_Q` | `2` | `120 x 105` | `90/91` (`77/78`, `88/89`) [exact Q] | HIT on generic | **0 HITS (NO)** |
| `(6, 1)` | `arith`, `strang_010101`, `012012`, `012m2m1`, `2 x rand_Q` | `3` (`4` on Strang) | `547 x 582` (`832 x 1086`) | `384/385` (`386/387` Strang) [3 primes] | HIT on generic | **0 HITS (NO)** |
| `(4, 2)` | `square`, `strang2d`, `tri_plus`, `collinear_2d`, `2 x rand_Q` | `7` (`8` collinear) | `319 x 596` (`361 x 704`) | `310/311` (`291/292`, `327/328`) [Q + 3p] | HIT on generic | **0 HITS (NO)** |
| `(4, 3)` | `basis_3d`, `cube_walk_4`, `strang3d_4`, `rand_Q_0` | `20` | `1616 x 4084` | `1608/1609` (`1580/1581` Strang) [3 primes] | N/A | **0 HITS (NO)** |
| `(5, 2)` | `pentagon_int`, `strang2d_5`, `rand_Q_0` | `11` | `2520 x 5550` | `2510/2511` (`2494/2495` Strang) [3 primes] | N/A | **0 HITS (NO)** |

Notice how striking `(t = 4, k1 = 3, N = 4)` and `(t = 5, k1 = 2, N = 5)` are: even with `20` universal weight-2 registers (`4084` columns for `1616` rows, leaving only `8` missing dimensions out of `1616`!) and `11` universal weight-2 registers (`5550` columns for `2520` rows, leaving only `10` missing dimensions out of `2520`!), `X^t` is STILL strictly outside the column space!

### 2.2 Graded NC Weight `<= 3` Summary (`phase2b_weight3_nc.py`)

| Setting | `(t, k1)` | Path | `d2 = dim W2` | `d3 = dim W3` | `N = t - 1` | `N = t` | `N = t + 1` |
|---|---|---|---:|---:|---|---|---|
| COMM ctrl | `(4, 1)` | `arith_0123` | `1` | `2` | `N=5`: HIT | `N=7`: **HIT** (`44/44`) | `N=8`: NO (`52/53`) |
| NC (exact Q) | `(4, 1)` | `arith_0123`, `gen_0137`, `rand_Q` | `1` | `0` | `N=3`: HIT (`12/12`) | `N=4`: **NO** (`16/17`) | `N=5`: **NO** (`32/33`) |
| NC (exact Q) | `(4, 1)` | `strang_0101` | `2` | `6` | `N=3`: NO (`20/21`) | `N=4`: **NO** (`58/59`) | `N=5`: **NO** (`134/135`) |
| NC (3 primes) | `(5, 1)` | `arith_01234`, `gen_013713`, `rand_Q` | `2` | `9` | `N=4`: HIT (`80/80`) | `N=5`: **NO** (`215/216`) | `N=6`: **NO** (`805/806`) |
| NC (3 primes) | `(5, 1)` | `strang_01012` | `2` | `10` | `N=4`: NO (`79/80`) | `N=5`: **NO** (`213/214`) | `N=6`: **NO** (`783/784`) |

### 2.3 Key Diagnostic: `v = 0` (Zero-Initialized) vs Catalytic (`v != 0` Arbitrary)
Evaluating the linear system with higher-weight catalytic registers forced to zero (`v = 0, z = 0`) revealed the exact algebraic mechanism of the barrier:
- At `t = 4` (`t4_k3_basis N=4`): even `v = 0` is INFEASIBLE (`rk = 254/255`), killed by the single rank-1 permutation tensor functional `pi = (1, 0, 3, 2)` (and its reverse `(2, 3, 0, 1)`).
- At `t = 5` (`t5_k2_pentagon N=5`, `t5_k1_arith w<=3 N=5`) and `t = 6` (`t6_k1_arith N=6`): **setting `v = 0` makes `X^t` FEASIBLE (`rk = 243/243`, `31/31`, `55/55`)!**
- Thus for `t >= 5`, the obstruction is **genuinely catalytic**: it is the combination of **non-commutativity** AND **arbitrary nonzero initial catalytic register contents `v != 0`** that forces `N_nc <= t - 1`!

---

## 3. Universal Free-Algebra Non-Commutative Barrier Theorems (Proved in Lean 4.35.0)

Analyzing the left nullspaces from Section 2 uncovered a completely general, elementary, characteristic-free proof that extends far beyond weight `<= 2` and weight `<= 3` -- it collapses **ALL** free-algebra non-commutative register programs (ungraded, unbounded registers, unbounded degree, arbitrary constant shifts, non-triangular shears, arbitrary commutative base ring `K`, and even non-passive `O`-feedback!):

### Main Theorems (All Formally Proved in `lean_proofs/CatalyticNC/Barrier.lean` & `FiniteDiff.lean`)

1. **Theorem 1 (`Barrier.passive_nc_barrier`, `passive_nc_barrier_universal`):**
   Let `K` be ANY commutative unital ring, let `m >= 0`, and let `prog : List (PassInstr K m)` be ANY clean passive non-commutative register program making `t = passAccessCount prog` input accesses. If `prog` cleanly computes `O <- O + f(X)` over `Mat K (N + 1)` (in particular, as a polynomial identity in `K<X, R_1, ..., R_m, O>`), then for EVERY `N >= 2` with `N >= t`:
   `coeff(f, N) = 0`.
   Hence `deg f <= t - 1` for all `t >= 2`, `deg f <= 1` for `t = 1`, and `deg f <= 0` for `t = 0`.

2. **Theorem 2 (`Barrier.nonpassive_nc_pure_power_barrier`, `nonpassive_nc_pure_power_barrier_universal`):**
   EVEN IF PASSIVITY IS DROPPED COMPLETELY (`O` freely read and written by all work registers via `GenInstr K m`), if `prog` cleanly restores all `r != outIdx` and sets `R outIdx <- R outIdx + c_0 * 1 + c * X^N` over `Mat K (N + 1)` with `N >= 2` and `N >= t`, then:
   `c = 0`.
   *Scope note:* Theorem 2 formally proves pure powers `c_0 * 1 + c * X^N` (because `hrest_lt` requires `outIdx` to restore on superdiagonals `1..N - 1`). For general non-passive `f(X)` with nonzero lower-order terms `c_1 X + ... + c_{N-1} X^{N-1}`, Theorem 3 below proves `deg f <= t`, while `deg f = t` remains formally open in Lean.

3. **Theorem 3 (`Barrier.general_nc_unclean_barrier`):**
   EVEN WITHOUT PASSIVITY AND WITHOUT RESTORATION OF ANY WORK REGISTER, if `prog : List (GenInstr K m)` with `t = genAccessCount prog` accesses computes `R outIdx <- R outIdx + f(X)` over `Mat K (N + 1)`, then for EVERY `N >= t + 1`:
   `coeff(f, N) = 0` (so `deg f <= t`).

4. **Matching Tight Upper Bound (`FiniteDiff.fdProg_correct`, `fdProg_accessCount`):**
   For EVERY commutative unital ring `K`, EVERY associative (non-commutative, NO `mul_comm`!) `K`-algebra `A`, and EVERY `k >= 1` (`t = k + 1 >= 2`), the explicit 1-work-register clean passive program `fdProg K k` makes `t = k + 1` input accesses, restores its work register `u` identically, and outputs `O + (k! : K) * X^k`. Thus whenever `(t - 1)!` is invertible in `K`:
   `D_nc^pass(t) = t - 1` (EXACT for all `t >= 2`).

### Proof Mechanism: Superdiagonal Cut-Subalgebra Induction in `M_{N+1}(K)`
Because `M_{N+1}(K)` is a unital associative `K`-algebra, any free-algebra identity in `K<X, R_1, ..., R_m, O>` MUST hold when evaluated at the Jordan shift `X = sum_{i=0}^{N-1} E_{i, i+1}` (which satisfies `(X^N)_{0, N} = 1`, `(X^k)_{0, N} = 0` for `k != N`) and ANY initial matrices `R_init in M_{N+1}(K)^m`.

1. **Unital Cut Subalgebras:** For any cut index `c in {0, ..., N - 1}`, the set
   `S(c) = { M in M_{N+1}(K) : M_{i, j} = 0 whenever i <= c < j }`
   (block lower-triangular matrices with zero upper-right block `{0..c} x {c+1..N}`) is a **unital `K`-subalgebra** of `M_{N+1}(K)`, and every `M in S(c)` has corner entry `M_{0, N} = 0`.
2. **Cut Schedule:** For `t <= N` accesses, assign segment `k in {0, ..., t - 1}` cut `C_k = k`, and assign final segment `t` the wrapped cut `C_t = 0` (for Theorem 3 with `t + 1 <= N`, assign unwrapped cuts `C_k = k` for all `k = 0..t` without wrapping!).
3. **Superdiagonal Linearization:** For strictly upper-triangular `R_init` (diagonal `0`) and `X = jordanShift K N` (diagonal `0`), every register at every step `s` is upper-triangular with scalar diagonal `mu^{(s)} * I` (independent of `X` and `R_init`). On superdiagonal `d >= 1` (`j = i + d`), any non-commutative polynomial shear `R_i <- R_i + p(R_{!= i})` decomposes EXACTLY as:
   `p(R)_{i, i+d} = p(trunc_d(R))_{i, i+d} + sum_r (d_r p)(mu^{(s)}) * (R_r)_{i, i+d}`
   where the linear map `E_s = I + sum_{r != i} (d_r p)(mu^{(s)}) E_{i, r}` is an elementary transvection with exact inverse `E_s^{-1} = 2I - E_s` over EVERY ring `K` (zero divisions needed!).
4. **Inductive Catalytic Choice of `R_init` (`d = 1, 2, ..., d_max`):**
   Assume `trunc_d(R^{(s)}) in S(C_k)` throughout every segment `k`. Then during every instruction in segment `k`, the nonlinear forcing term `p(trunc_d(R^{(s)}))` lies in `S(C_k)`, so its `(a, a + d)` entry is ZERO whenever `a <= C_k < a + d`! Thus the pulled-back vector `Z(s) = C_s^{-1} R^{(s)}_{a, a+d}` is **constant** across the entire contiguous interval of segments `{a, a + 1, ..., min(a + d - 1, t - 1)}` crossed by `(a, a + d)`!
   - For `1 <= a < t`: setting `(R_init)_{a, a+d} := -Z(seg_start a)_{a, a+d}` zeroes `(R^{(s)})_{a, a+d}` simultaneously across ALL segments crossed by `(a, a + d)`.
   - For `a = 0`: `Z(0)_{0, d} = 0` stays `0` forward across segments `0..min(d-1, t-1)`, and by catalytic restoration on superdiagonal `d` (`Z(end)_{0, d} = 0`), stays `0` backward across segment `t` (`C_t = 0`).
5. **Conclusion:**
   - In Theorem 1 (`d_max = N + 1`), every work register lies in `S(C_k)` during segment `k`, so every passive output `F(R^{(s)})` lies in `S(C_k)` and contributes `0` to `(0, N)`; and every `accessOut` adds `lam * X` with `X_{0, N} = 0` (`N >= 2`). Hence `coeff(f, N) = 0`.
   - In Theorem 2 (`d_max = N`), since `c_0 * 1 + c * X^N` vanishes on all superdiagonals `1 <= d < N`, ALL `m` registers (including `O`!) restore on superdiagonals `1..N - 1`. At `d = N`, entry `(0, N)` crosses EVERY cut `C_0, ..., C_t`, so `Z(end)_{0, N} = Z(0)_{0, N} = 0`, forcing `c = 0`.
   - In Theorem 3 (`d_max = N`, unwrapped `C_k = k` for `k = 0..t`), no restoration is needed at all; `Z(end)_{0, N} = Z(0)_{0, N} = 0` directly forces `coeff(f, N) = 0`.

**Why Commutative Rings Escape:** A commutative polynomial ring `K[X, R, O]` does NOT admit a ring homomorphism into `M_{N+1}(K)` mapping `(X, R_i)` to non-commuting weighted Jordan shifts (`u * X != X * u`), which is precisely why Vinciguerra's `x^{2r-1}` (`t = 4`) and Stage N10's `x^{13}` (`t = 6`) / `x^{23}` (`t = 8`) exist over commutative rings!

---

## 4. Phase 3 On-Variety Ungraded Passive NC Checks at `t = 4`

To verify our unconditional theorem empirically beyond graded programs (strictly enforcing exact catalytic restoration `R_final == R_init` identically in `Q<X, R>`, ZERO off-variety linearization!), we tested three genuinely ungraded / inhomogeneous / non-triangular exact 4-access families (`phase3_ungraded_and_escapes.py`):

| Family | Structure (Exact Restoration in `Q<X, R>`) | Out Deg | Target `N` | 3-Prime Exact Rank `rk(A)/rk([A\|e])` | Cut-Cert in `M_{N+1}(Q)` | Verdict |
|---|---|---:|---:|---:|---|---|
| `U1` (mixed access) | `u <- u + b_k X`, `v <- v + beta_k X + Q_k(u,X)` (weight 1 + 2 mixed in `v`) | `<= 3` | `3` (ctrl) | `51/51` (x3) | ctrl | **HIT (control)** |
| `U1` (`b0123`) | Same mixed-access ungraded loop | `<= 4` | `4` | `111/112` (x3) | `M_5(Q)` PASS | **NO** |
| `U1` (`b0137`) | Generic rational/int mixed-access loop | `<= 4` | `4` | `111/112` (x3) | `M_5(Q)` PASS | **NO** |
| `U1` (`b0123`) | Same, higher ungraded output degree | `<= 5` | `4` | `239/240` (x3) | `M_5(Q)` PASS | **NO** |
| `U1` (`b0123`) | Same, higher target degree | `<= 5` | `5` | `239/240` (x3) | `M_6(Q)` PASS | **NO** |
| `U2` (inhom. comm.) | 3 regs `(u,v,w)`: `A(X)B(X)A(-X)B(-X)=I`, `P(u)=3+2u+u^2+u^3`, `Q(v)=-1+v+v^2-2v^3` | `<= 3` | `2, 3` (ctrl) | `136/136` (x3) | ctrl | **HIT (control)** |
| `U2` (inhom. comm.) | Same exact symbolic restoration in `Q<X,u,v,w>` | `<= 3` | `4` | `136/137` (x3) | `M_5(Q), M_6(Q)` PASS | **NO** |
| `U3` (non-tri. Henon) | Non-triangular Henon-conjugated `U2` (`u += 1+v^2`, `v += 2+u^2`, `mu != 0`) | all | `4, 5` | proved via cert | `M_5(Q), M_6(Q)` PASS | **NO (proved)** |

---

## 5. Structural Escape Hatches for Door B

### 5.1 Escape Hatch (i): Non-Passive NC & CL Passivity Audit
1. **Is passivity removable for `CL`?**
   Inspecting `preliminaries.tex:36-48` and `94-103`:
   - **Buhrman et al. (2014) Lemma 15** (`preliminaries.tex:36-48`) simulates ANY clean (NOT necessarily passive) register program of time `T` and `s` registers over a finite ring `R` in `O(log T + log n + log |R|)` clean space and `O(s log |R|)` catalytic space.
   - **Alekseev et al. (2025) Lemma 8** (`preliminaries.tex:94-103`) requires passivity specifically to *recycle* registers across composition (`max{r, s + 1}` instead of `r + s`). For `CL`, the catalytic tape has generous `n^{O(1)}` size, so additive register growth `O(d * s)` across polylog recursion depth `d` IS absorbable in `CL` (unlike TreeEval / Door A, where `O(s)` registers are tight).
2. **Does dropping passivity break `N_nc = t - 1` in the free algebra?**
   **NO (for pure powers)!** Our formally proved **Theorem 2 (`Barrier.nonpassive_nc_pure_power_barrier`)** proves unconditionally that even completely non-passive clean register programs over `K<X, R_1, ..., R_m, O>` (with `O` read and written freely by all work registers!) STILL satisfy `c = 0` for pure powers `O <- O + c_0 + c * X^N` whenever `N >= max(2, t)`. For general non-passive `f(X)` with nonzero lower-order terms `c_1 X + ... + c_{N-1} X^{N-1}` (and even without work-register restoration), **Theorem 3 (`general_nc_unclean_barrier`)** proves `deg f <= t` (with `deg f = t` remaining formally open in Lean). We also constructively verified the `M_5(Q)` cut-subalgebra certificate on a fully coupled non-passive 3-register `(u, v, O)` 4-access program (`NP_coupled_u_v_O_t4_N4`).

### 5.2 Escape Hatch (ii): Matrix-Unit Constants `E_ij` in `M_m(K)` (Door B Remains OPEN via Multivariate Route!)
Our free-algebra no-go theorem relies on scalar coefficients in `K` (which ensure `K<X, R, O> -> M_{N+1}(K)` is a `K`-algebra homomorphism). Programs over `M_m(K)` that use **matrix-unit constants `E_ij`** can project out individual scalar entries `a_{ij}` via `E_{1i} X E_{j1}` and simulate multivariate commutative scalar programs on the `b = m^2` entries of `X`. Thus, **our free-algebra no-go does NOT close Door B** -- it proves that Door B **must** take the entry-wise / multivariate route!

Below we separate the **apples-to-apples matching-`eps`** comparison from the **raw single-block `T_sym`** reference, and report explicit `mu_N` symmetrization monomial/instruction counts `mu_N(m, k) = C(m^2 + k - 1, k)` throughout (`b = m^2`):
- **Stage N10 `w <= 2` lift** (`(k, t)` with `k_1` weight-1 and `k_2` weight-2 registers):
  `S_n10(m) = 2 b + k_1 b + k_2 C(b + 1, 2) = Theta(m^4)`, achieving exponent `eps_N10 = log_k(t)`.
- **Apples-to-apples matching-`eps` Vinciguerra Thm. 5.2** (minimal `r_match >= 3` with `k_Vm = 2 r_match - 1` and `eps_Vm = log_{k_Vm}(4) <= eps_N10`):
  `S_vinc_match(m) = 2 b + C(b + r_match - 1, r_match - 1) - 1`.
  For `r_match = 5` (`k_Vm = 9, t = 4, eps_Vm = 0.630930`), the exact scalar-register formula is:
  `S_vinc_match(m) = (1/24) m^8 + (5/12) m^6 + (35/24) m^4 + (49/12) m^2` (`= 186,044,096` scalars at `m = 16`).
- **Univariate symmetrization monomial count:** `mu_N(m, k) = C(m^2 + k - 1, k)`.

#### Table 5.2A -- Apples-to-Apples Matching-`eps` Comparison (with Explicit `mu_N` Counts)

| `m` | `k_N10` | `t_N10` | `eps_N10` | `r_match` (`k_Vm`) | `eps_Vm` | `S_n10` | `S_vinc_match` | Ratio `Vm / N10` | `mu_N(N10)` | `mu_N(Vm)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `5` | `4` | `0.861353` | `3` (`5`) | `0.861353` | `22` | `22` | `1.00x` | `56` | `56` |
| `4` | `5` | `4` | `0.861353` | `3` (`5`) | `0.861353` | `184` | `184` | `1.00x` | `1.550e+04` | `1.550e+04` |
| `16` | `5` | `4` | `0.861353` | `3` (`5`) | `0.861353` | `33,664` | `33,664` | `1.00x` | `9.525e+09` | `9.525e+09` |
| `2` | `11` | `6` | `0.747222` | `4` (`7`) | `0.712414` | `26` | `42` | `1.62x` | `364` | `120` |
| `4` | `11` | `6` | `0.747222` | `4` (`7`) | `0.712414` | `200` | `1,000` | `5.00x` | `7.726e+06` | `1.705e+05` |
| `16` | `11` | `6` | `0.747222` | `4` (`7`) | `0.712414` | `33,920` | `2,862,720` | `84.40x` | `9.584e+18` | `1.551e+13` |
| `2` | `13` | `6` | `0.698555` | `5` (`9`) | `0.630930` | `30` | `77` | `2.57x` | `560` | `220` |
| `4` | `13` | `6` | `0.698555` | `5` (`9`) | `0.630930` | `216` | `4,876` | `22.57x` | `3.744e+07` | `1.308e+06` |
| `16` | `13` | `6` | `0.698555` | `5` (`9`) | `0.630930` | `34,176` | `186,044,096` | `5,443.71x` | `4.396e+21` | `1.496e+16` |
| `2` | `23` | `8` | `0.663194` | `5` (`9`) | `0.630930` | `42` | `77` | `1.83x` | `2,600` | `220` |
| `3` | `23` | `8` | `0.663194` | `5` (`9`) | `0.630930` | `162` | `732` | `4.52x` | `7.889e+06` | `2.431e+04` |
| `4` | `23` | `8` | `0.663194` | `5` (`9`) | `0.630930` | `456` | `4,876` | `10.69x` | `1.547e+10` | `1.308e+06` |
| `8` | `23` | `8` | `0.663194` | `5` (`9`) | `0.630930` | `6,432` | `814,512` | `126.63x` | `4.727e+20` | `8.511e+10` |
| `16` | `23` | `8` | `0.663194` | `5` (`9`) | `0.630930` | `99,456` | `186,044,096` | `1,870.62x` | `2.478e+33` | `1.496e+16` |

*(Full 20-row table covering `m in {2, 3, 4, 8, 16}` for all four configs is recorded in `evidence_n11_nc.json`.)*

#### Table 5.2B -- Raw Single-Block `T_sym` Reference (NOT Matching-`eps`!)
For reference only, comparing at the **same single-block degree `k`** against `T_sym(m, k) = C(m^2 + floor(k/2), floor(k/2))` (the dominant register block of Vinciguerra Thm. 5.2 at `r = (k + 1)/2`) is **NOT** an apples-to-apples exponent comparison because Vinciguerra at `r = (k + 1)/2` uses only `t = 4` accesses and therefore achieves a strictly smaller exponent `eps_vinc_same_k = log_k(4)`:

| `m` | Same Block Degree `k` | N10 `(t, eps_N10)` | Vinciguerra `(t=4, r=(k+1)/2, eps_vinc_same_k)` | `S_n10` | Raw `T_sym(m, k)` |
|---:|---:|---|---|---:|---:|
| `16` | `5` | `t=4, eps=0.861353` | `t=4, r=3, eps=0.861353` | `33,664` | `33,153` |
| `16` | `11` | `t=6, eps=0.747222` | `t=4, r=6, eps=0.578130` | `33,920` | `9,711,475,137` |
| `16` | `13` | `t=6, eps=0.698555` | `t=4, r=7, eps=0.540476` | `34,176` | `424,067,747,649` |
| `16` | `23` | `t=8, eps=0.663194` | `t=4, r=12, eps=0.442129` | `99,456` | `9,995,636,845,604,684,001` |

**Door B Bottleneck Diagnosis:** Apples-to-apples at matching exponent (`eps <= 0.663`), Stage N10's weight-`<= 2` lift (`k = 23, t = 8, eps = 0.663194`) reduces scalar register count from `Theta(m^8)` (`186,044,096` scalars for Vinciguerra `r = 5, eps = 0.630930`) to `Theta(m^4)` (`99,456` scalars) -- a genuine **`1,871x`** register savings at `m = 16` (`5,444x` for `k = 13, t = 6` vs `r = 5`). However, Table 5.2A simultaneously exposes the decisive instruction-count trade-off: lifting univariate programs via Vinciguerra's symmetrized map `mu_N` requires `C(m^2 + k - 1, k)` monomials -- which at `m = 16, k = 23` is **`2.478e+33`** (17 orders of magnitude LARGER than Vinciguerra `r = 5`'s `1.496e+16` at `k = 9`!), and blows up super-polynomially whenever `k` grows (`k = 2^{Omega(log log n)}`), violating the `O(log T)` clean-space bound of Buhrman et al. Lemma 15. Thus, improving `NC(log n log log n) <= CL` via Door B requires **direct** multivariate scalar register programs for the entries of `X^k` (using matrix-unit constants `E_ij`) with `O(1)` simultaneous calls, `n^{O(1)}` registers, AND `n^{O(1)}` instruction count (no exponential `mu_N` symmetrization!).

---

## 6. Zero-Mathlib Lean 4.35.0 Kernel Certification

All 8 `.lean` modules (`CatalyticNC.Ring`, `CatalyticNC.Mat`, `CatalyticNC.NCProgram`, `CatalyticNC.Barrier`, `CatalyticNC.FiniteDiff`, `CatalyticNC.NonVacuity`, `CatalyticNC`, `AxiomAudit`) built with **zero errors, zero warnings, zero Mathlib, zero `sorry`, zero `native_decide`, and zero `mul_comm` in `NRing` / `KAlg`**.

### 6.1 Reproducible Build & Audit Commands
```bash
export ELAN_HOME="/run/media/reneshizzle/860_1/Reneshizzle/Apps/elan"
export PATH="$ELAN_HOME/bin:$PATH"
cd lean_proofs
lake build CatalyticNC AxiomAudit
lake env lean AxiomAudit.lean
for mod in \
  CatalyticNC.Ring CatalyticNC.Mat CatalyticNC.NCProgram \
  CatalyticNC.Barrier CatalyticNC.FiniteDiff CatalyticNC.NonVacuity \
  CatalyticNC AxiomAudit; do
  lake env leanchecker --verbose "$mod" || exit 1
done
```

### 6.2 Verbatim `AxiomAudit.lean` & Sequential `leanchecker` Receipt
```text
Build completed successfully (11 jobs).
=== AXIOM AUDIT ===
'CatalyticNC.Barrier.passive_nc_barrier' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticNC.Barrier.passive_nc_barrier_universal' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier_universal' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
'CatalyticNC.Barrier.general_nc_unclean_barrier' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticNC.FiniteDiff.fdProg_accessCount' depends on axioms: [propext, Quot.sound]
'CatalyticNC.FiniteDiff.fdProg_correct' depends on axioms: [propext, Quot.sound]
'CatalyticNC.NonVacuity.mat2_noncommutative' depends on axioms: [propext, Quot.sound]
'CatalyticNC.NonVacuity.nonvac_fd_t4_mat2' depends on axioms: [propext, Quot.sound]
'CatalyticNC.NonVacuity.nonvac_passive_t4_no_x4' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticNC.NonVacuity.nonvac_nonpassive_t4_no_x4' depends on axioms: [propext, Classical.choice, Quot.sound]
=== SEQUENTIAL PER-MODULE LEANCHECKER ===
--- checking CatalyticNC.Ring ---
replaying CatalyticNC.Ring
--- checking CatalyticNC.Mat ---
replaying CatalyticNC.Mat
--- checking CatalyticNC.NCProgram ---
replaying CatalyticNC.NCProgram
--- checking CatalyticNC.Barrier ---
replaying CatalyticNC.Barrier
--- checking CatalyticNC.FiniteDiff ---
replaying CatalyticNC.FiniteDiff
--- checking CatalyticNC.NonVacuity ---
replaying CatalyticNC.NonVacuity
--- checking CatalyticNC ---
replaying CatalyticNC
replaying CatalyticNC.Ring
replaying CatalyticNC.NonVacuity
replaying CatalyticNC.NCProgram
replaying CatalyticNC.Mat
replaying CatalyticNC.FiniteDiff
replaying CatalyticNC.Barrier
--- checking AxiomAudit ---
replaying AxiomAudit
ALL LEAN CHECKS PASSED!
```

---

## 7. Standalone Zero-Cheat Verifier (`verify_n11_nc.py`) Receipt

```text
============================================================================
Stage N11-A Standalone Zero-Cheat Verifier (`verify_n11_nc.py`)
============================================================================
  [PASS] Control 1 (t=2 -> X^1): exact Q<X,u,O> replay + ab + Z/F_p non-commuting M_2..M_4 (360 trials)
  [PASS] Control 1 (t=3 -> X^2): exact Q<X,u,O> replay + ab + Z/F_p non-commuting M_2..M_4 (360 trials)
  [PASS] Control 1 (t=4 -> X^3): exact Q<X,u,O> replay + ab + Z/F_p non-commuting M_2..M_4 (360 trials)
  [PASS] Control 1 (t=5 -> X^4): exact Q<X,u,O> replay + ab + Z/F_p non-commuting M_2..M_4 (360 trials)
  [PASS] Control 1 (t=6 -> X^5): exact Q<X,u,O> replay + ab + Z/F_p non-commuting M_2..M_4 (360 trials)
  [PASS] Control 2a: u*X != X*u in independent free-algebra evaluator and ab([u,X]) = 0
  [PASS] Control 2b: commutator shift expansion dim W_nc(t=4,k1=2)=7 > 6=dim W_comm
  [PASS] Control 3: t=2 (k1=1,2,3) -> N=1 OK, N=2 NO; t=3 (k1=2, dimW=3) -> N=3 NO
  [PASS] Phase 2/2B boundaries: COMM (4,1,w2)->N=5 & (4,1,w3)->N=7 HIT; NC (4,1/2,w2/w3)->N=4 & (5,1,w3)->N=5 NO
  [PASS] Phase 3 Cut-Subalgebra Matrix Certificates in M_5(Q)/M_6(Q) for U2, U3 (Henon), Non-Passive (u,v,O)
  [PASS] evidence_n11_nc.json valid: 64 w<=2 NC cases (0 hits >= t), 24 w<=3 cases (0 NC hits >= t), 20 Door B rows (matching-eps + mu_N verified)
  [PASS] Lean hygiene audit: 8 .lean files scanned, 0 forbidden tokens, NO mul_comm in NRing/KAlg
  [PASS] Pure ASCII audit: 10 files (.md/.py/.json/.txt/.c/.h) verified 100% pure ASCII (bad=[])
============================================================================
SUMMARY: PASS=13/13, FAIL=0 (0.73s)
============================================================================
```
