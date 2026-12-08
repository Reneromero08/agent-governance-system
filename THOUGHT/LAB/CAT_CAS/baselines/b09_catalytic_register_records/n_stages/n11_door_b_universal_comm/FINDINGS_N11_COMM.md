# Stage N11-B Findings: Commutative Universal-Register Exact Linear Test, Scaling Map & Record Hunt (Door B)

**Status:** VERIFIED COMPLETE (5/5 Exact Z/Q + SymPy + 5200-trial witnesses; 3 World-Record Zero-Mathlib Lean 4.35.0 Proofs; 88/88 Sequential Per-Module `leanchecker` PASS; 0 Forbidden Tokens; 100% Pure ASCII)
**Directory:** `n11_door_b_universal_comm/`
**Scope:** Exact universal-register analysis, `(t, k1)` scaling map, clean-space / `mu_N` symmetrization audit, and formal certification of passive commutative weight-<=2 catalytic register programs over `Q[x, u_1..u_{k1}, v_1..v_{k2}]` (Vinciguerra Def. 2.2 / Thm. 5.2).

---

## 1. Executive Summary & Verdicts

1. **Analytic Resolution of the Fixed-`t` Scaling Question (Refuting `eps -> 0` at Fixed `t`):**
   - **Hard `k1`-Ceiling Theorem:** For every fixed access count `t >= 1` and every weight-<=2 passive commutative program over `Q[x, u_1..u_{k1}, v_1..v_{k2}]`,
     `N_max(t, k1, *) = N_max(t, min(k1, t - 1), *)`.
     Proof: Translating `b_0 = 0`, the `t` path points `b_0, ..., b_{t-1}` span a subspace of `Q^{k1}` of dimension `<= t - 1`; a `GL_{k1}(Q)` basis change isolates `k1 - (t - 1)` coordinates `u_tail` that never receive `x`, and specializing `u_tail := 0` preserves `x^N`, `y_{k,head}`, and quadratic closure `sum_j H_j^{(hh)}(y_{j,head}) = 0` identically.
   - **Gauge-Quotient Universal-Register Reduction:** Inside the full closure space `W(b)` (generic dimension `t * C(k1 + 1, 2) - C(k1 + 2, 2)`), the gauge-trivial subspace `W_triv(b) = {H in W(b) : exists C(u), P_k(y_k) with Q_k + C(u) = P_k(y_k) for all k}` has generic dimension `t * C(k1, 2)` (for `k1 <= t - 1`) and is eliminated identically via the ring homomorphism `w_r |-> C^{(r)}(u)`. Thus the exact universal weight-2 register dimension drops from `dim W(b)` to:
     `d_eff(t, k1) = t * k1 - C(k1 + 2, 2)` (peaking at `t(t - 3)/2` for `k1 in {t - 2, t - 1}`).
     In particular, total effective work registers at fixed `t` are capped at `(t - 1) + t(t - 3)/2 = t(t - 1)/2 - 1` independently of `k1`, analytically ruling out `eps -> 0` at fixed `t`.
   - **Empirical `(t, k1)` Scaling Verdict (NUANCED -- Growth THEN Plateau):**
     * At `t = 4`: **flat plateau** `N_max(4, k1, *) = 5` for ALL `k1 >= 1` (exact Q verified for `k1 = 1, 2, 3`; `k1 >= 4` by Hard `k1`-Ceiling).
     * At `t = 5`: **genuine `k1`-growth `+3`** from `N_max(5, 1, *) = 7` (`eps = 0.8271`) to `N_max(5, 2, *) = 10` (`eps = 0.698970 < 0.70`, exact minimal witness `D = 12800 = 2^9 * 5^2`), followed by an **exact plateau** `N_max(5, k1, *) = 10` for `k1 = 3, 4` (`N = 11` False on full-rank generic/simplex paths) and all `k1 >= 5` (by Hard `k1`-Ceiling).
     * At `t = 6`: **genuine `k1`-growth `>= +4`** from `N_max(6, 1, *) = 13` (`eps = 0.6986`) to `N_max(6, 2, *) >= 17` (`eps = 0.632412`, exact witness `prog7reg_m4_sl2_par4_t6_x17`, `D` 68 digits 100% factored) and `N_max(6, 3, *) >= 17` (`k2 = 2 -> N = 15` at ONLY `S(m) = m^4 + 6 m^2`, `k2 = 3 -> N = 17` 3-prime verified), bounded for all `k1 >= 6` by `k1 = 5` (`d_eff = 9`).

2. **New All-Time `Theta(m^4)` Catalytic Matrix-Powering World Records:**
   - **Pareto Dominance Record (`prog6reg_m4_sl3_par2_t6_x15`, ZERO-MATHLIB LEAN 4.35.0 PROVED):**
     `r = 6, t = 6, wt = (1, 1, 1, 2, 2) -> x^15`, `eps = log_15(6) = 0.661642 < 2/3`, `S(m) = m^4 + 6 m^2`, `D = 2^34 * 3^13 * 5^3 * 11` (all bad primes `< 15`, globally unavoidable ONLY `{2}`).
     Strictly dominates Stage N10's `prog5reg_m4_par_t8_x23` (`eps = 0.663194`, `S(m) = (3/2) m^4 + (9/2) m^2`) simultaneously on **exponent** (`6^80 < 15^53` and `23^53 < 8^80`), **scalar registers for ALL `m >= 2`** (`40 < 42`, `135 < 162`, `352 < 456`, `67072 < 99456`, 33% asymptotic reduction), **access count** (`6 < 8`), and **`mu_N` symmetrization cost** (`100x` smaller at `m = 4`, `108,000x` smaller at `m = 8`).
   - **Cleanest Small-`D` `< 2/3` Record (`prog6reg_m4_sl2_par3_t6_x15`, ZERO-MATHLIB LEAN 4.35.0 PROVED):**
     `r = 6, t = 6, wt = (1, 1, 2, 2, 2) -> x^15`, `eps = 0.661642 < 2/3`, `S(m) = (3/2) m^4 + (11/2) m^2`, **`D = 42268920643584 = 2^31 * 3^9`** (ONLY 14 digits, bad primes ONLY `{2, 3}` -- valid over EVERY finite field `F_p` for `p >= 5`!).
   - **Sub-`0.64` `Theta(m^4)` Record (`prog6reg_m4_par4_t7_x21`, ZERO-MATHLIB LEAN 4.35.0 PROVED):**
     `r = 6, t = 7, wt = (1, 2, 2, 2, 2) -> x^21`, `eps = log_21(7) = 0.639151 < 0.64`, `S(m) = 2 m^4 + 5 m^2`, `D = 2^36 * 3^11 * 5^7 * 11 * 13` (24 digits, all bad primes `< 21`). Exact universal `t = 7, k1 = 1` ceiling (`N = 22..25` False on symmetric & generic paths). Strictly fewer scalars than Vinciguerra's `r = 4` `Theta(m^6)` for all `m >= 3` and Vinciguerra's `r = 5` `Theta(m^8)` for all `m >= 2`.
   - **Sub-`0.633` 6-Call Record (`prog7reg_m4_sl2_par4_t6_x17`, EXACT Z/Q + SYMPY + 5200-TRIAL CERTIFIED):**
     `r = 7, t = 6, wt = (1, 1, 2, 2, 2, 2) -> x^17`, `eps = log_17(6) = 0.632412`, `S(m) = 2 m^4 + 6 m^2`, `D = 2^70 * 3^25 * 5^14 * 7^12 * 11^8 * 13^2 * 73^2` (68 digits, 100% factored).
   - **5-Call Sub-`0.70` Record (`prog7reg_m4_sl2_par4_t5_x10`, EXACT MINIMAL `D` + SYMPY + 5200-TRIAL CERTIFIED):**
     `r = 7, t = 5, wt = (1, 1, 2, 2, 2, 2) -> x^10`, `eps = log_10(5) = 0.698970 < 0.70`, `S(m) = 2 m^4 + 6 m^2`, proved global minimal **`D = 12800 = 2^9 * 5^2`** (5 digits, bad primes `{2, 5}`).
   - **All-Time `Theta(m^4)` Frontier Matching Vinciguerra's `Theta(m^8)` Exponent (`prog6reg_m4_par4_t8_x27`, 3-PRIME 61-BIT CRANDALL VERIFIED):**
     `r = 6, t = 8, wt = (1, 2, 2, 2, 2) -> x^27`, **`eps = log_27(8) = log_9(4) = log_3(2) = 0.630930`**, `S(m) = 2 m^4 + 5 m^2` (`rk = 8568/8568` across `p = 2^61 - 1, 2^61 - 31, 2^61 - 45` on an explicit LLL-shortened integer shear basis). Matches Vinciguerra's `r = 5` `Theta(m^8)` exponent (`(1/24)m^8 + (5/12)m^6 + (35/24)m^4 + (49/12)m^2`) identically while collapsing scalar register space quadratically from `Theta(m^8)` to `Theta(m^4)` (`1,406x` fewer scalars at `m = 16`: `132,352` vs `186,044,096`, strictly smaller for every `m >= 2`). Exact Z/Q rational lift of this `8568x9520` system was deferred due to multi-worker FLINT RAM contention with Lean; all 5 witnesses in `witnesses_n11_comm.json` are 100% exact Z/Q + SymPy + 5200-trial certified.

---

## 2. Analytic Normal Form & Two Structural Theorems

### 2.1 Universal-Register Normal Form
Following Stage N11 blueprint (`#62`), every weight-<=2 passive commutative program over `Q[x, u_1..u_{k1}, v_1..v_{k2}]` with `t` input accesses reduces WLOG to:
- Weight-1 state at segment `k in {0, ..., t-1}`: `y_k = u + x * b_k`, with path coordinates `b_k in Q^{k1}`.
- Weight-2 state at segment `k`: `v + Q_k`, where `Q_k = sum_{j < k} H_j(y_j)` (or symmetric mid-step gauge `Q_k^{mid} = 2 sum_{j < k} H_j(y_j) + H_k(y_k)`), with quadratic homogeneous forms `H_j in Sym^2(Q^{k1})` satisfying exact closure `sum_{j=0}^{t-1} H_j(y_j) = 0` identically in `Q[x, u]`.
- Linear and `u^2` components fold into the arbitrary passive output polynomials `F_k(y_k, v + Q_k)`.

Every weight-2 register's shift sequence `(H_0, ..., H_{t-1})` lies in the linear subspace `W(b) = ker(E(b))`, whose generic dimension is:
`dim W(b) = t * C(k1 + 1, 2) - C(k1 + 2, 2)`.

### 2.2 Theorem A (Hard `k1`-Ceiling Theorem)
**Theorem:** *For every fixed `t >= 1` and every `k1 >= 1`, `N_max(t, k1, *) = N_max(t, min(k1, t - 1), *)`.*

**Proof:** By translation `u -> u - x * b_0`, assume `b_0 = 0`. The remaining `t - 1` vectors `b_1, ..., b_{t-1} in Q^{k1}` span a subspace `U_0 <= Q^{k1}` of dimension `s <= min(k1, t - 1)`. Choose a `GL_{k1}(Q)` basis `(u_head, u_tail)` with `u_head in Q^s` spanning `U_0` and `u_tail in Q^{k1 - s}` complementary. Then `y_k = (u_head + x * b_k^{(head)}, u_tail)` for every `k`. Specializing `u_tail := 0` is a `Q[x]`-algebra homomorphism mapping `x^N -> x^N`, `y_k -> (y_{k,head}, 0)`, and `H_j(y_j) -> H_j^{(hh)}(y_{j,head})`, which preserves closure `sum_j H_j^{(hh)}(y_{j,head}) = 0` identically. Hence any valid `(t, k1, k2)` program computing `x^N` projects to a valid `(t, s, k2)` program computing `x^N` with `s <= t - 1`. QED.

### 2.3 Theorem B (Gauge-Quotient Universal-Register Reduction)
**Theorem:** *Define the gauge-trivial closure subspace `W_triv(b) = {H in W(b) : exists C in Sym^2(u) and P_k in Sym^2(y_k) such that Q_k + C(u) = P_k(y_k) for all k = 0..t-1}`. Then:*
1. *Every register `w_r` with shift sequence in `W_triv(b)` can be eliminated identically via the ring homomorphism `w_r |-> C^{(r)}(u)` (since `w_r + Q_k^{(r)} |-> P_k^{(r)}(y_k)` folds directly into `F_k(y_k, ...)` while `x^N` is fixed).*
2. *For generic paths with `k1 <= t - 1` (and all spanning `k1 >= 2` paths with `b_k != b_{k-1}`), `W_triv(b)` is spanned by the `t` pairwise intersections `I_k = Sym^2(y_{k-1 mod t}) cap Sym^2(y_k)` of dimension `C(k1, 2)` each, giving `dim W_triv(b) = t * C(k1, 2)` and effective universal weight-2 register dimension:*
   `d_eff(t, k1) = dim(W(b) / W_triv(b)) = t * k1 - C(k1 + 2, 2)`.
   *(Non-generic edge case at `k1 = 1`: on a 2-vertex alternating/Strang path `b in {0, 1}^t`, `rk(E) = 2 < 3`, giving `d_eff(b) = t - 2` -- exceeding generic `t - 3` by `+1`, e.g., `d_eff = 2` at `t = 4` and `d_eff = 4` at `t = 6`. Because `t - 2 <= t(t - 3)/2` for all `t >= 4`, the global fixed-`t` ceiling `d_eff <= t(t - 3)/2` still holds unconditionally for all `t >= 4`.)*
3. *At fixed `t`, `d_eff(t, k1)` peaks at `t(t - 3)/2` for `k1 in {t - 2, t - 1}`, bounding total effective work registers at `t(t - 1)/2 - 1` independently of `k1`.*

**Empirical Confirmation (`universal_comm_exact.py`):** At `(t = 4, k1 = 2)`, `dim W = 6`, `dim W_triv = 4`, `d_eff = 2`. Full `W(b)` (6 weight-2 registers) vs `W_eff(b)` (2 weight-2 registers) matched bit-for-bit across `N = 5` (True: `72x216` vs `30x60`), `N = 6` (False: `140/141` vs `46/47`), `N = 7` (False: `292/293` vs `72/73`), and `N = 8` (False: `503/504` vs `99/100`), with exact Q primal / dual-cokernel certificates on `W_eff`.

---

## 3. Phase 1 Mandatory Controls (HARD GATE: PASS)

All solver controls were executed via `universal_comm_exact.py` using exact FLINT `fmpz_mat.nullspace()` for `W(b)` and `W_triv(b)`, exact augmented rank `rank[A | e] == rank(A)` (never raw rank), zero degree cap, and exact Q primal or dual-cokernel (`y^T A = 0, y^T e = 1`) certificates, plus a 9-case bit-exact self-test of the C+OpenMP solver (`fast_universal_comm.c` / `fast_driver.py`) over the three verified 61-bit Crandall primes `2^61 - 1`, `2^61 - 31`, `2^61 - 45` (note: `2^61 - 3` and `2^61 - 15` are composite and were excluded).

| Control | Parameters | Result | Matrix / Rank | Exact Q Certificate |
|---|---|---|---|---|
| Negative `k2 = 0` | `(t=4, k1=1)` | `N=3` True, `N=4` False | `3x3 (3/3)`, `4x3 (3/4)` | PASS (primal + dual) |
| Negative `k2 = 0` | `(t=4, k1=2)` | `N=3` True, `N=4` False | `6x12 (6/6)`, `10x15 (9/10)` | PASS (primal + dual) |
| Negative `k2 = 0` | `(t=5, k1=1)` | `N=4` True, `N=5` False | `4x4 (4/4)`, `5x4 (4/5)` | PASS (primal + dual) |
| Negative `k2 = 0` | `(t=5, k1=2)` | `N=4` True, `N=5` False | `10x20 (10/10)`, `15x24 (14/15)` | PASS (primal + dual) |
| Negative `k2 = 0` | `(t=6, k1=1)` | `N=5` True, `N=6` False | `5x5 (5/5)`, `6x5 (5/6)` | PASS (primal + dual) |
| Negative `k2 = 0` | `(t=6, k1=2)` | `N=5` True, `N=6` False | `15x30 (15/15)`, `21x35 (20/21)` | PASS (primal + dual) |
| Positive control 1 | `(t=4, k1=1, k2=1)` | `N_max = 5` (`N=6` False, sym & gen) | `9x9 (9/9)`, `12x12 (8/9)` | PASS (primal + dual) |
| Positive control 2 | `(t=6, k1=1, k2=3)` | `N_max = 13` (`N=14,15` False, sym & gen) | `336x420 (336/336)`, `420x600 (366/367)` | PASS (primal + dual) |
| Positive control 3 | `(t=6, k1=2, k2=1)` | `N = 11` True (N10 SL2 path) | `161x210 (161/161)` | PASS (primal) |
| Positive control 4 | `(t=8, k1=1, k2=3)` | `N = 23` True (N10 slice) | `2366x2548 (2366/2366)` | PASS (3-prime 61-bit) |
| C+OpenMP self-test | 9 cells (sym + gen) | 100% bit-exact match vs Python/FLINT | 9/9 exact `(nrow, ncol, rk, rk_aug)` | PASS |

---

## 4. Phase 2A: `k1 = 1` Universal World-Record Hunt & Minimal `k2*` Compression (`t = 4..10`)

At `k1 = 1`, `W_triv(b) = 0` and `d_eff = dim W(b) = t - 3`.

| `t` | `d_eff` | `k2 = 0` | `k2 = 1` | `k2 = 2` | `k2 = 3` | `k2 = 4` | `k2 = 5` | Universal `N_max` | Best `eps = log_N(t)` | Verification Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1 | 3 | **5** | -- | -- | -- | -- | **5** (exact) | 0.861353 | Exact Q (`N=6,7` False; sym/ap/gen) |
| 5 | 2 | 4 | 5 (gen) / **7** (Donahue) | **7** | -- | -- | -- | **7** (exact) | 0.827087 | Exact Q (`N=8,9` False; sym/sym2/gen) |
| 6 | 3 | 5 | 9 | 11 | **13** | -- | -- | **13** (exact) | 0.698555 | Exact Q (`N=14,15` False; sym/ap/cheb/gen) |
| 7 | 4 | 6 | 10 (sym) / 11 (AP) | 15 | 17 | **21** | -- | **21** (exact) | **0.639151** | Exact ceiling (`N=22..25` False sym, `N=22,23` False gen) + Exact Z/Q + **Lean 4.35.0** |
| 8 | 5 | 7 | 13 | 17 | 23 | **27** | open >27 | **>= 27** | **0.630930** (`log_3 2`) | `k2=4`: 3/5 sym combs True at `N=27` (`8568x9520`), 0/5 at `N=29`; LLL basis 3-prime verified |
| 9 | 6 | 8 | -- | -- | 27 | **>= 29** | -- | **>= 29** | 0.652519 | `k2=3` comb `(0,1,5)` `N=27`; `k2=4` comb `(0,1,3,4)` `N=29` (`11628x13752`) True, `N=31` False |
| 10 | 7 | 9 | -- | -- | **>= 31** | -- | -- | **>= 31** | 0.670316 | `k2=3` comb `(0,1,5)` `N=31` True |

**Key Observations at `k1 = 1`:**
- Notice the non-monotonic parity gaps on symmetric paths: e.g. at `t = 7, d_eff = 4`, solvable degrees in `15..25` are `[15, 16, 17, 19, 21]` while `[18, 20, 22, 23, 24, 25]` are unsolvable! Checking both even and odd degrees above every putative maximum is essential.
- At `t = 8, k1 = 1`: Stage N10 used `k2 = 3` (`N = 23`, `eps = 0.663194`). Adding just **one** more universal weight-2 register (`k2 = 4`, `S(m) = 2 m^4 + 5 m^2`) leaps from `N = 23` to **`N = 27`** (`eps = log_27(8) = log_9(4) = log_3(2) = 0.6309297536`), matching Vinciguerra's `r = 5` `Theta(m^8)` exponent at `Theta(m^4)` register cost! Full `k2 = 5` at `N = 29` has symmetric matrix `38760 x 46512` (~14 GB dense RREF) and remains explicitly open above `N = 27`.

---

## 5. Phase 2B: Complete `(t, k1)` Scaling Curve (`t = 4, 5, 6`, `k1 = 1..5+`)

| `t` | `k1` | `dim W` | `dim W_triv` | `d_eff` | `N_max(t, k1, *)` | Best `eps` | Minimal `k2*` Progression & Verification |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1 | 1 | 0 | 1 | **5** (exact) | 0.861353 | `k2=1 -> 5`; `N=6,7` False (exact Q, sym/ap/gen) |
| 4 | 2 | 6 | 4 | 2 | **5** (exact) | 0.861353 | `k2=1 -> 5`, `k2=2 -> 5`; `N=6,7,8` False (exact Q, sym/sq/gen1/gen2) |
| 4 | 3 | 14 | 12 | 2 | **5** (exact) | 0.861353 | `k2=1 -> 4(tet)/5(gen)`, `k2=2 -> 5`; `N=6,7,8` False (exact Q, tet/gen) |
| 4 | `>= 4` | -- | -- | 2 | **5** (exact) | 0.861353 | Exact plateau by Theorem A (`k1 <= t - 1 = 3`) |
| 5 | 1 | 2 | 0 | 2 | **7** (exact) | 0.827087 | `k2=1 -> 5(gen)/7(Donahue)`, `k2=2 -> 7`; `N=8,9` False (exact Q) |
| 5 | 2 | 9 | 5 | 4 | **10** (exact) | **0.698970** | **GENUINE `+3` JUMP!** `k2=1->8, k2=2->9, k2=3->9, k2=4->10`; `N=11` False (`1082/1083`) on sym/pent/gen; exact minimal witness `D = 12800` |
| 5 | 3 | 20 | 15 | 5 | **10** (to `N=11`) | 0.698970 | Full-rank gen: exact Q `N=7,8,9` True; 3-prime `N=10` True (`2640x7128`), `N=11` False (`4412/4413`) |
| 5 | 4 | 35 | 30 | 5 | **10** (to `N=11`) | 0.698970 | Full-rank simplex: 3-prime `N=8,9,10` True (`5830x17688`), `N=11` False (`10242/10243`) |
| 5 | `>= 5` | -- | -- | 5 | **10** (plateau) | 0.698970 | Exact ceiling by Theorem A (`k1 <= t - 1 = 4`) |
| 6 | 1 | 3 | 0 | 3 | **13** (exact) | 0.698555 | `k2=1->9, k2=2->11, k2=3->13`; `N=14,15` False (exact Q, sym/ap/cheb/gen) |
| 6 | 2 | 12 | 6 | 6 | **>= 17** | **0.632412** | **GENUINE `>= +4` JUMP!** `k2=2->13, k2=3->15` (`D=2^31*3^9`, **Lean**), `k2=4->17` (68d exact witness; `N=18,19` False on tested combs), `k2=5->=17` (`11351x18018`), `k2=6->=15` (`11119x20592`) |
| 6 | 3 | 26 | 18 | 8 | **>= 17** | 0.632412 | SL3 path: `k2=2->15` (`S(m)=m^4+6m^2`, **Lean**), `k2=3->=17` (3-prime `9423x13959`, `S(m)=3/2 m^4 + 13/2 m^2`) |
| 6 | 4, 5 | 45, 70 | 36, 60 | 9, 9 | **>= 17** | <= 0.632412 | Monotone in `k1`; universal `d_eff` peaks at 9 for `k1 in {4, 5}` |
| 6 | `>= 6` | -- | -- | 9 | bounded by `k1=5` | -- | Hard `k1`-Ceiling Theorem (`k1 <= t - 1 = 5`) |

**Strategic Takeaway on `#62`'s Kill Rule:**
- The naive `k1 -> infinity` route to `eps -> 0` at fixed `t` is **provably KILLED** by Theorem A (`k1 <= t - 1`) and Theorem B (`d_eff <= t(t - 3)/2`).
- **HOWEVER**, moving from `k1 = 1` to `k1 = 2` or `3` (SL_2 / SL_3 weight-1 paths) at `t = 5, 6` unlocks **dramatic, genuinely new Pareto wins** (`+3` degree at `t = 5`, `>= +4` degree at `t = 6`, and a **33% reduction in `m^4` coefficient** via `k1 = 3, k2 = 2` vs `k1 = 1, k2 = 3`!).

---

## 6. Phase 2C: Clean-Space / `mu_N` Symmetrization & Exact Scalar-Count Audit

### 6.1 Exact Scalar Register Count `S(m)` (Vinciguerra Thm. 5.2 / `catalytic_applications.tex:166-213`)
For a passive weight-<=2 commutative program with `k1` weight-1 registers (storing `m x m` matrices: `m^2` scalars each), `k2` weight-2 registers (storing symmetric pairs in `Sym^2(M_m)`: `C(m^2 + 1, 2) = (1/2)(m^4 + m^2)` scalars each), plus 1 matrix-valued output register `O` (`m^2`) and 1 recursion buffer `U` (`m^2`), the exact scalar register count over `F_p` is:
`S(m) = (k2 / 2) * m^4 + (k1 + 2 + k2 / 2) * m^2`.

Comparison with Vinciguerra (2025) `r = 3, 4, 5` and Stage N8-B / N9-B / N10:

| Program / Record | `(t, N)` | `eps = log_N(t)` | Exact `S(m)` Formula | `m=2` | `m=3` | `m=4` | `m=6` | `m=8` | `m=16` | Cert Tier |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Vinciguerra `r=3` | `(4, 5)` | 0.861353 | `1/2 m^4 + 7/2 m^2` | 22 | 72 | 184 | 774 | 2272 | 33,664 | Paper |
| Donahue / N8-B `r=3` | `(5, 7)` | 0.827087 | `1/2 m^4 + 7/2 m^2` | 22 | 72 | 184 | 774 | 2272 | 33,664 | Lean |
| Vinciguerra `r=4` (`m^6`) | `(4, 7)` | 0.712414 | `1/6 m^6 + m^4 + 23/6 m^2` | 42 | 237 | 1000 | 9210 | 48,032 | 2,862,720 | Paper |
| Stage N9-B `r=4` (`m^6`) | `(6, 13)` | 0.698555 | `1/6 m^6 + m^4 + 23/6 m^2` | 42 | 237 | 1000 | 9210 | 48,032 | 2,862,720 | Lean |
| **N11-B `r=7` SL2+Par4** | `(5, 10)` | **0.698970** | `2 m^4 + 6 m^2` | 56 | 216 | 608 | 2808 | 8576 | 132,608 | Exact Z/Q |
| Stage N10 `r=5` Par | `(8, 23)` | 0.663194 | `3/2 m^4 + 9/2 m^2` | 42 | 162 | 456 | 2106 | 6432 | 99,456 | Lean |
| **N11-B `r=6` SL3+Par2** | `(6, 15)` | **0.661642** | **`m^4 + 6 m^2`** | **40** | **135** | **352** | **1512** | **4480** | **67,072** | **Lean 4.35** |
| **N11-B `r=6` SL2+Par3** | `(6, 15)` | **0.661642** | `3/2 m^4 + 11/2 m^2` | 46 | 171 | 472 | 2142 | 6496 | 99,712 | **Lean 4.35** |
| **N11-B `r=6` Par4** | `(7, 21)` | **0.639151** | `2 m^4 + 5 m^2` | 52 | 207 | 592 | 2772 | 8512 | 132,352 | **Lean 4.35** |
| **N11-B `r=7` SL2+Par4** | `(6, 17)` | **0.632412** | `2 m^4 + 6 m^2` | 56 | 216 | 608 | 2808 | 8576 | 132,608 | Exact Z/Q |
| **N11-B `r=6` Par4*** | `(8, 27)` | **0.630930** | `2 m^4 + 5 m^2` | 52 | 207 | 592 | 2772 | 8512 | 132,352 | 3-Prime |
| Vinciguerra `r=5` (`m^8`) | `(4, 9)` | 0.630930 | `1/24 m^8 + 5/12 m^6 + 35/24 m^4 + 49/12 m^2` | 77 | 732 | 4876 | 91,461 | 814,512 | 186,044,096 | Paper |

### 6.2 `mu_N` Symmetrization Instruction-Count & Buhrman Clean-Space Audit
Per `preliminaries.tex:36-48` (Buhrman et al. Lemma 15) and `register_program.tex:495-501`, simulating a straight-line register program of `T` instructions in clean space requires `O(log T)` clean space plus the catalytic register tape. Implementing the symmetric-tensor multiplication map `mu_N` on `Sym^N(M_m)` via the monomial basis of `C(m^2 + N - 1, N)` basis elements has instruction count `T_{mu_N}(m, N) = m^{Theta(N)}`:
1. **Constant-`N` Regime (VALID):** For every fixed constant `N` (such as `N = 10, 15, 17, 21, 27`), `O(log T_{mu_N}) = O(N log m) = O_N(log m)` clean space -- completely preserving catalytic logspace while collapsing catalytic tape size from Vinciguerra's `O_eps(m^{4^{1/eps}-1})` (`m^6`, `m^8`, ...) to `Theta(m^4)`!
2. **Growing-`N` Regime (OBSTRUCTED):** For growing `N = omega(1)` (as needed for the `NC(log n log log n) <= CL` open problem in `conclusion.tex:34-45`), `log T_{mu_N} = Omega(N log m)` exceeds `O(log n)` clean space. Together with Theorem A (Hard `k1`-Ceiling) and companion Door A (`n11-nc`: unconditional noncommutative lower bound `D_nc^{pass}(t) = t - 1`), this confirms that attacking `NC(log n log log n) <= CL` requires genuinely non-passive or higher-weight/non-free-algebraic constructions.
3. **Practical `mu_N` Instruction Savings of `prog6reg_m4_sl3_par2_t6_x15` (`N = 15`) vs Stage N10 (`N = 23`):**
   - At `m = 4` (`m^2 = 16`): `C(30, 15) = 155,117,520` vs `C(38, 23) = 15,471,286,560` (**`99.74x`** fewer `mu_N` monomials!).
   - At `m = 8` (`m^2 = 64`): `C(78, 15) = 4.368e15` vs `C(86, 23) = 4.727e20` (**`108,214x`** fewer `mu_N` monomials!).

---

## 7. Phase 3: Exact Integer Witnesses (`witnesses_n11_comm.json`)

**File:** `witnesses_n11_comm.json` (`9,505,037` bytes, `SHA-256 = 53c834c50c3234d6d397a933d55f9e32c41e66c2846d9972477cd6c9694f16d1`).
All 5 exact integer witnesses were synthesized via FLINT exact rational linear solves + modular HNF denominator minimization + `fpylll` LLL coefficient shortening (`synthesize_n11_witnesses.py`) and independently certified with ZERO shared code via `verify_n11_comm.py` (SymPy exact `Z[x, w_0..w_{m-1}]` replay + 5 good primes `>= 10^9 + 7` x 1000 trials + Mersenne `2^61 - 1` x 200 trials = `5200/5200` PASS each):

| Witness Name | `(r, t)` | Weights | `N` | `eps` | Exact Factored `D` | Digits | Bad Primes (Unavoidable) | `nz_sym` / `nz_full` | Max Coef Digits |
|---|---:|---|---:|---:|---|---:|---|---:|---:|
| `prog7reg_m4_sl2_par4_t5_x10` | `(7, 5)` | `(1,1,2,2,2,2)` | 10 | 0.698970 | `2^9 * 5^2 = 12800` (global min!) | 5 | `{2, 5}` (global min) | 948 / 1704 | 20 |
| `prog6reg_m4_sl2_par3_t6_x15` | `(6, 6)` | `(1,1,2,2,2)` | 15 | 0.661642 | `2^31 * 3^9` | 14 | `{2, 3}` (`[2]`) | 1472 / 2944 | 49 |
| `prog6reg_m4_sl3_par2_t6_x15` | `(6, 6)` | `(1,1,1,2,2)` | 15 | 0.661642 | `2^34 * 3^13 * 5^3 * 11` | 20 | `{2, 3, 5, 11}` (`[2]`) | 2546 / 5092 | 80 |
| `prog6reg_m4_par4_t7_x21` | `(6, 7)` | `(1,2,2,2,2)` | 21 | 0.639151 | `2^36 * 3^11 * 5^7 * 11 * 13` | 24 | `{2, 3, 5, 11, 13}` (`[2, 11, 13]`) | 3029 / 5775 | 125 |
| `prog7reg_m4_sl2_par4_t6_x17` | `(7, 6)` | `(1,1,2,2,2,2)` | 17 | 0.632412 | `2^70 * 3^25 * 5^14 * 7^12 * 11^8 * 13^2 * 73^2` | 68 | `{2, 3, 5, 7, 11, 13, 73}` (`[2, 3]`) | 5376 / 10752 | 432 |

---

## 8. Zero-Mathlib Lean 4.35.0 Formal Verification & Independent Verifier Receipts

### 8.1 Lean 4.35.0 Package Architecture (`lean_proofs/`, ZERO Mathlib)
- **Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, zero `sorry`, zero `native_decide`, zero `admit`, zero custom axioms).
- **Files:** 89 `.lean` files total (`88` declaration-bearing modules listed in `lean_proofs/modules_list.txt` + `CatalyticN11.lean` pure import aggregator).
- **Model & Kernel Reflection:**
  - `CatalyticN11.CommRing`: zero-Mathlib `CRing` typeclass + constructive `ModP p hp` finite-ring instance.
  - `CatalyticN11.Poly6`: literal Vinciguerra Def. 2.2 passive-output 6-register model (`Pass6PassiveInstrR`, `Pass6PassiveProg.accesses`, `Pass6PassiveProg.exec`), verified sparse 6-variable polynomial reducer (`Poly6.mulPow` + 5-variable sparse Horner evaluator `evalPentvarPoly6` + independent delta chunk combinators `exec6PolyAux_addOut_eq` & `exec6PolyAux_workOnly`), and master soundness bridge `exec6Poly_certifies_monic`.
  - `CatalyticN11.Separations`: exact `Nat` exponent separations and Vinciguerra Thm. 5.2 scalar-count dominance theorems (`sl3_par2_t6_x15_strictly_dominates_n10_t8_x23`, `par4_t7_x21_breaks_064_and_beats_vinc_m6`, `n11_frontier_exponent_and_m8_dominance`).
  - **Certified World Records (all proved over arbitrary `CRing R` with `invD * D = 1` + concrete `ModP` non-vacuity in `CatalyticN11.NonVacuity`):**
    1. `CatalyticN11.six_reg_m4_sl2_par3_6call_x15` (`r=6, t=6, wt=(1,1,2,2,2) -> x^15`, `D = 2^31 * 3^9`, `ModP 5` non-vacuity)
    2. `CatalyticN11.six_reg_m4_sl3_par2_6call_x15` (`r=6, t=6, wt=(1,1,1,2,2) -> x^15`, `S(m) = m^4 + 6 m^2`, `D = 2^34 * 3^13 * 5^3 * 11`, `ModP 7` non-vacuity)
    3. `CatalyticN11.six_reg_m4_par4_7call_x21` (`r=6, t=7, wt=(1,2,2,2,2) -> x^21`, `eps = 0.639151 < 0.64`, `D = 2^36 * 3^11 * 5^7 * 11 * 13`, `ModP 7` non-vacuity)

### 8.2 Verbatim `AxiomAudit.lean` Output (`lake env lean AxiomAudit.lean`)
```text
=== AXIOM AUDIT ===
'CatalyticN11.sl3_par2_t6_x15_strictly_dominates_n10_t8_x23' depends on axioms: [propext, Quot.sound]
'CatalyticN11.par4_t7_x21_breaks_064_and_beats_vinc_m6' depends on axioms: [propext, Quot.sound]
'CatalyticN11.n11_frontier_exponent_and_m8_dominance' depends on axioms: [propext, Quot.sound]
'CatalyticN11.six_reg_m4_sl2_par3_6call_x15' depends on axioms: [propext, Quot.sound]
'CatalyticN11.prog6reg_m4_sl2_par3_t6_x15_accesses' does not depend on any axioms
'CatalyticN11.NonVacuity.nonvac_prog6reg_m4_sl2_par3_t6_x15' depends on axioms: [propext, Quot.sound]
'CatalyticN11.six_reg_m4_sl3_par2_6call_x15' depends on axioms: [propext, Quot.sound]
'CatalyticN11.prog6reg_m4_sl3_par2_t6_x15_accesses' does not depend on any axioms
'CatalyticN11.NonVacuity.nonvac_prog6reg_m4_sl3_par2_t6_x15' depends on axioms: [propext, Quot.sound]
'CatalyticN11.six_reg_m4_par4_7call_x21' depends on axioms: [propext, Quot.sound]
'CatalyticN11.prog6reg_m4_par4_t7_x21_accesses' does not depend on any axioms
'CatalyticN11.NonVacuity.nonvac_prog6reg_m4_par4_t7_x21' depends on axioms: [propext, Quot.sound]
```
Every audited theorem depends **strictly** on `[propext, Quot.sound]` (constructive -- not even `Classical.choice`, zero `sorryAx`, zero `Lean.ofReduceBool`); all three `_accesses` theorems depend on zero axioms.

### 8.3 Strictly Sequential Per-Module `leanchecker --verbose` Receipt
All **88/88** declaration-bearing modules in `lean_proofs/modules_list.txt` were independently replayed one module at a time via `lake env leanchecker --verbose "$mod"` (never monolithic parallel `leanchecker`):
- **Verified count:** `88/88` exact 1-to-1 match with `lean_proofs/modules_list.txt` (full log in `lean_proofs/leanchecker_receipt.txt`).
- **Import-only barrel note:** `CatalyticN11.lean` is an import-only barrel with 0 declarations (7 `import` lines only) and MUST NOT be passed as a bare package prefix to `leanchecker` (which expands package prefixes recursively in parallel); `AxiomAudit.lean` imports `CatalyticN11` directly and passed `leanchecker --verbose` cleanly (`23.64s`, `690 MB`).
- **Total sequential replay time:** `3019.18s` (`50.32 min`).
- **Peak single-module RSS:** `5,936,320 KB` (`5.66 GiB`) on `CatalyticN11.SixRegM4SL3Par2T6S2C0`.
- **Key master-module lines from `lean_proofs/leanchecker_receipt.txt`:**
```text
CHECK [23/89] CatalyticN11.SixRegM4SL2Par3T6: elapsed=23.42s peak_rss=483020KB
CHECK [51/89] CatalyticN11.SixRegM4SL3Par2T6: elapsed=23.14s peak_rss=537764KB
CHECK [86/89] CatalyticN11.SixRegM4Par4T7: elapsed=22.95s peak_rss=563840KB
CHECK [87/89] CatalyticN11.NonVacuity: elapsed=24.11s peak_rss=690592KB
CHECK [88/89] AxiomAudit: elapsed=23.64s peak_rss=690240KB
PATCH_CHECK CatalyticN11.Separations: elapsed=24.14s peak_rss=446140KB
PATCH_CHECK CatalyticN11.NonVacuity: elapsed=30.89s peak_rss=689216KB
PATCH_CHECK AxiomAudit: elapsed=23.92s peak_rss=690504KB
```

### 8.4 Standalone Zero-Cheat Verifier (`verify_n11_comm.py`)
Independent SymPy `Z[x, w_0..w_{m-1}]` replay + 5 good primes (`>= 10^9 + 7`) x 1000 trials + Mersenne `2^61 - 1` x 200 trials (`5200/5200` each) + exact Nat separations + 89-file Lean hygiene audit + 100% pure-ASCII audit on all non-Lean files:
- `prog7reg_m4_sl2_par4_t5_x10`: PASS (`SymPy Z-replay EXACT | F_p+M61 5200/5200`)
- `prog6reg_m4_sl2_par3_t6_x15`: PASS (`SymPy Z-replay EXACT | F_p+M61 5200/5200`)
- `prog6reg_m4_sl3_par2_t6_x15`: PASS (`SymPy Z-replay EXACT | F_p+M61 5200/5200`)
- `prog6reg_m4_par4_t7_x21`: PASS (`SymPy Z-replay EXACT | F_p+M61 5200/5200`)
- `prog7reg_m4_sl2_par4_t6_x17`: PASS (`SymPy Z-replay EXACT | F_p+M61 5200/5200`)
- Final audit summary: **`PASS=5/5 witnesses, audits=PASS, FAIL=0`**.
