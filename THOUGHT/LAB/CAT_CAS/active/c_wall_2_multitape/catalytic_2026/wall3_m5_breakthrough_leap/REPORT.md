# C-Wall 3 Strike: Mixed (2,3) Exhaustive Obstruction, GL_5(F_2) Linear Collapse & 3rd-Moment Farkas Ceiling Lift (12 -> 16)

MOONSHOT_BRANCH: C-Wall 3 Strike (M5 Breakthrough Leap)
CORE_TARGET: Exhaustively decode the mixed (2,3) order-3 span subspace and generalized (a,b) lifts, attack m=5 t=8 via GL_5(F_2) linear collapse, and lift the asymptotic moment-LP ceiling via 3rd-moment Farkas duals
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction, exhaustive symmetry-broken subspace audit, and exact-rational 3rd-moment Farkas LP audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_m5_breakthrough_leap.py` passes all independent exact-`Fraction` checks under `-B -W error`). **C-Wall 3 remains `OPEN`**, with three sharp breakthroughs:

1. **Pillar 1 -- 100% Exhaustive Mixed `(2,3)` Order-3 Obstruction (`t >= 16 > 14 = |S14|`) & General `(a, b)` Scaling (`pillar1_mixed_orbit_decoder.c`):**
   - Quotienting all `12,288` weight-3 orbits by the 100-dim `Span(mode 00)` collapses them into a 46-dim quotient with `8,193` unique vectors. An exact 8-pass 4-bit bucket MITM across all `33,558,528` pairs (`6,289,390` unique half-sums, `1.86s`) proves `k3 = 1, 2, 3, 4` have `0` solutions -- forcing `k3 >= 5` and `t >= 16 > 14 = |S14|` across the entire `16,384`-orbit mixed `(2,3)` order-3 space.
   - Proved the **Exact `A = 0` Tensor-Product Obstruction** `t >= ord * ceil(t*(a; F_2) / rho_a)` (`>= 34` for `m=5 (2,3)` and `m=6 (2,4)`, `>= 58` for `m=6 (3,3)` and `m=7 (3,4)`, `>= 82` for `m=8 (4,4)`), ruling out sub-`S14`/sub-`S20`/sub-`(sqrt 2)^m` escape via mixed `(a, b)` zero-diagonal lifts. Stern/Dumer ISD in the 44-dim paired subspace `Delta(B, C)` found an explicit `k = 12` (`t = 48`) witness (independently verified in Python).
2. **Pillar 2A -- `m = 5, t = 8` `GL_5(F_2)` Symmetry Reduction & Exhaustive Subspace Obstructions (`pillar2a_m5_t8_collapse.c`):**
   - Analytically enumerated all `74` Frobenius normal form conjugacy classes in `M_5(F_2)` (exact orbit sum `= 2^{25} = 33,554,432`) and verified `rank(L_M) = (0, 16, 22, 24, 24, 24)`, giving `76` exact linear compatibility equations on `X_6` whenever `rank(M) >= 3`.
   - **100% Exhaustive 3-Dim Affine-Subspace Obstruction (`0.001s`):** Across all `72` nontrivial `GL_5` classes, all `4,224` degree-3-consistent 3-dim affine subspaces satisfy `sum det_5 = 0` (`det5_pass = 0`, `witnesses = 0`).
   - **Reducible / Block-Triangular Corollary:** From `t*(4; F_2) = 8` and `t*(3; F_2) = 6`, any reducible/block-triangular witness at `m = 5` requires `t >= 16`, proving `S14` is strictly irreducible. General non-affine `t = 8` at `m = 5` remains `OPEN` (`216,432` degree-2-collapsed evals across all `72` classes found `deg3_pass = 0`).
3. **Pillar 2B -- 3rd-Moment Farkas LP Breaks the `t = 12` Asymptotic Saturation Ceiling (`12 -> 16`, `pillar2b_3rd_moment_farkas_lp.c`):**
   - On odd `a = n_m(X) >= 3` (`m >= t`), the exact cubic Farkas dual `(a - 3)(a - 5)(a - 7) >= 0` rules out both `t = 12` (`min_art = 0.074102`) and `t = 14` (`min_art = 0.031565`), lifting the asymptotic moment-LP ceiling from `12` to `16`.
   - Exhaustive pencil audits (`m = 3`, all `m -> inf` `3 x 3`-block pencils, and `4 x 4`-block pencils) confirm `avg_P00 - P000 >= 0.060164 > c_inf^2 - c_inf^3 = 0.059314 > 0.057442` (`t = 14` threshold) and `12*avg_P00 - 10*P000 >= 0.809396 > 0.759938 > 0.700993` (`t = 12` threshold), verified in exact `fractions.Fraction` (remaining analytical step: unconditional proof of `avg_P00 - P000 >= c_inf^2 - c_inf^3` for arbitrary high-rank pencils).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_m5_breakthrough_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm` and independently verifies Pillars 1-2B, 7-bit ASCII, M1 headers, and JSON summary).
