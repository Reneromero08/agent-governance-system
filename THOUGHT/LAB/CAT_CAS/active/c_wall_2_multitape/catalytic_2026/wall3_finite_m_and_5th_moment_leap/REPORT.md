# C-Wall 3 Strike: Unconditional Finite-m Closure t*(m; F_2) >= 16 (m >= 30), 5th-Moment Farkas Lift (Ceiling 16 -> 22) & Unconditional t*(5; F_2) >= 10

MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic exact-rational proof certification, KCF enumeration, 5th-moment LP, and m=5 tightening audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib exact-rational Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_finite_m_and_5th_moment_leap.py` passes all independent exact-`Fraction` checks under `-B -W error`). **C-Wall 3 remains `OPEN`**, with three major unconditional and LP milestones:

1. **Pillar 1 -- Exact Finite-`m` Triple-Correlation Theorem (`t*(m; F_2) >= 16` Unconditionally Closed for ALL Finite `m >= 30`):**
   - **Negative Collapse Theorem at Finite `m`:** Proved that `q_m(D_1, D_2)` does **not** depend solely on `(r_1, r_2, r_3, R, C, m)` at finite `m`: at `m = 3` and `(2, 2, 2, 3, 3)`, `L_1 + L_1^T` gives `q_3 = 24/168 = 1/7` whereas `diag(1,1,0), diag(0,1,1)` gives `q_3 = 20/168 = 5/42` (both share `q_inf = 5/32`), governed by the finite-`m` `GL_m` injectivity rank weight `w_m(R, C; k) = (rho_{m-R} rho_{m-C}) / (rho_m rho_{m-R-C+k}) * 1[k >= R + C - m]`.
   - **Exact Finite-`m` Pair Law:** Derived and verified (`0` mismatches across `210` pairs, `m = 1..20`): `q_m(r) = sum_{d=0}^r (-1)^d 2^{binom(d,2) - d r} binom(r, d)_2 (rho_{m-d} / rho_m)` with `0 < rho_r - q_m(r) < 1 / (2^m - 1)`.
   - **Unconditional Closure for All Finite `m >= 30`:** Combining the rank-1 perturbation lemma (`m >= 14 => a(X) >= 3` for `t = 14`), Bound A (`q_m <= (rho_{m-min(R,C)} / rho_m) q_inf`), and Bound B (Averaged-`P` Last-`s`-Rows Decoupling) against exact `tau_14(m) = (798 - 105 / c_m) / 2184`:
     - Analytic tail (`m >= 34`): certified in exact `Fraction` with Bound A (`R <= m - 6`) margin `+0.0025358122` and Bound B (`R >= m - 5, s = 5`) margin `+0.0018021173`.
     - Exhaustive exact-rational bridge (`m in [30, 33]`): `0` uncovered tuples across `13,768` (`m = 30`), `15,249` (`m = 31`), `16,834` (`m = 32`), and `18,525` (`m = 33`) tuples (min strict margin `+0.0010473133` at `m = 30`).
     - C99 cross-check (`m = 4..8`): `0` violations of `q_m <= q_inf` across `600` `m = 4` pencils (`max = -0.007121`) and all `424` `m = 5` KCF pencils (`max = -0.005201`); all `16` `m = 5..8` MC pencils (400k trials each) clear `tau_14(m)` by `+0.002356..+0.010806`.
2. **Pillar 2 -- 5th-Moment Farkas Lift (`Q_5^{opt,20}` Raises Hull Ceiling from `16` to `22`):**
   - Standard `Q_5^{std}(a) = (a-3)(a-5)(a-7)(a-9)(a-11)` is violated at `t = 18` (`+1144.97`) by rank-1 common-`u` `aff_dim = 3` tuples (`q_2 = 1/2, q_3 = 1/4, q_4 = 3/20, q_5 = 1/8`).
   - Found closed-form LP-optimal `Q_5^{opt,20}(a) = (a-3)(a-5)(a-7)(a-13)(3a-41) >= 0` (all odd `a >= 3`), strictly negative at `t = 16, 18, 20` on `indep` (`-36.61` at `t = 20`), `r1_aff3_2plane` (`-1366.72`), and `r1_aff4` (`-22354.40`).
   - Full 21-family asymptotic 5-tuple convex-hull LP (`pillar2_5th_moment_corr.c`): **INFEASIBLE** at `t = 16` (`min_art = 6.615e-3`), `t = 18` (`2.550e-3`), and `t = 20` (`1.935e-4`); at `t = 22`, `indep` is infeasible while `r1_aff3_2plane` makes the hull feasible.
3. **Pillar 3 -- Unconditional Proof of `t*(5; F_2) >= 10` (Zero Gap):**
   - Using `Q_3^{(1)}(a) = (a-1)(a-3)(a-5) >= 0` on all odd `a >= 1` with exact `c_5 = 9765/32768`, `t = 8` forces `avg_P00^(5) - avg_P000^(5) <= 28345/458752 ~= 0.0617871966`.
   - 100% exhaustive exact enumeration over all `424` `5 x 5` KCF pencils certifies `0/424` violations (global extremizer `J_1(0)^3 + J_1(1)^2`, `diff_P = 4057/65536 ~= 0.0619049072`), yielding exact strict margin `Delta_P = 27/229376 ~= +0.0001177107` and unconditionally tightening **`t*(5; F_2) in {10, 12, 14}`**.
   - Structured `m = 5` audits (`pillar3_m5_tighten.c`): companion algebras `F_2[C]` (`min_exact_wt = 32`), rank-`<= 2` (`e0_in_span = 0`), order-5 shift-orbits (`0` `t = 10` hits), and 180k-eval SA minor-annihilator searches at `t = 10, 12` (`min_syndrome_hamming = 76, 72`, `0` witnesses).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_finite_m_and_5th_moment_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, independently certifies all exact-`Fraction` bounds, and verifies Pillars 1-3, 7-bit ASCII, M1 headers, and JSON summary).
