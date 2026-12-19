# C-Wall 3 Strike: Disproof of Global q_m <= q_inf at m=2, Unconditional Closure t*(m; F_2) >= 16 for All Finite m >= 19, Exact Quadric Covering b_min(m) = m & 5th-Moment Adversarial Audit

MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic exact-rational proof certification, KCF monotonicity audit, bivariate moment LP, and adversarial 5th-moment stress audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib exact-rational Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_qm_monotone_and_m5_closure_leap.py` passes all independent exact-`Fraction` checks under `-B -W error`). **C-Wall 3 remains `OPEN`**, with three sharp structural results:

1. **Pillar 1 -- Disproof of Global `q_m <= q_inf` at `m = 2` & Unconditional Closure for All Finite `m >= 19` (`pillar1_qm_monotonicity.c`):**
   - **Exact `m = 2` Counterexample:** The irreducible `F_4` companion pencil `(I_2, C(x^2 + x + 1))` gives `f(0) = 1, f(1) = 0, f(2) = 1/6 > f(1)` and `q_2(I_2, B_2) = 1/6 > 1/8 = q_inf(2,2,2,2,2)` (gap `+1/24`). Across all KCF pencils at `m = 2` (`9`), `m = 3` (`42`), and `m = 4` (`145`), `C(x^2 + x + 1)` is the unique source of `f(k)` non-monotonicity, while `m >= 3` has `0` violations of `q_m <= q_inf` across `m = 3..7`.
   - **Double-Stratified Dimension-Decoupling Lemma:** Certified in exact `fractions.Fraction`, Bound A covers all `R <= m - 6` for all `m >= 19` (margin `+0.00253407` at `m = 19`), and the combined stratified Bound B + Bound A closes all `79,701` valid `(r_1, r_2, r_3, R, C)` tuples with `R >= m - 5` across `m in [19, 29]` (`0` uncovered; min strict margin `+0.00014507` at `m = 19`, rising to `+0.00597950` at `m = 29`). Combined with the prior `m >= 30` theorem, this unconditionally proves **`t*(m; F_2) >= 16` for all finite `m >= 19`**.
2. **Pillar 2 -- Exact Quadric-Covering Theorem `b_min(m) = m` & Degree-3 Bivariate `(a, b)` Polytope Barrier at `m = 5` (`pillar2_m5_bivariate_quadric.c`):**
   - Proved `b_min(m) = m` for all `m >= 1` (`x_j = y_j = e_j` covers all `2^{m-1}(2^m - 1)` points of `Q_m`, while any `b <= m - 1` rank-1 matrices leave at least `2^{m-1}` points uncovered).
   - Using a `374`-state `F_2^5` subspace automaton over all `2^25 = 33,554,432` matrices, computed all 7 exact rank-`(5, 4)` pair/triple moments across all `424` `5 x 5` KCF pencils. Adding `a = 1 => b >= 5` widens the `t = 8` Farkas margin by `+43.8%` (`1.1771e-4 -> 1.6925e-4`), while `t = 10, 12, 14` remain feasible, establishing a rigorous degree-3 bivariate `(a, b)` moment barrier at `m = 5`.
3. **Pillar 3 -- Bit-Sliced Adversarial 5th-Moment Stress Test (`pillar3_q5_adversarial_audit.c`):**
   - Across `10` structured adversarial 5-tuple families (`1.024e6` samples each) + `8` multi-restart CRN Simulated Annealing adversaries (`2.048e6` fresh samples each) for `m in {5, 6, 7, 8}`: `0` violations of asymptotic-calibrated `E[Q_5^{opt,20}] < 0` at `t = 20` and `0` violations of `E[Q_5^{shift}] < 0` at `t = 18` (`m = 8` worst `-59.61` vs. independent ceiling `-36.61`, and `-197.70` vs. `-172.54`).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_qm_monotone_and_m5_closure_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, independently certifies all exact-`Fraction` bounds, and verifies Pillars 1-3, 7-bit ASCII, M1 headers, and JSON summary).
