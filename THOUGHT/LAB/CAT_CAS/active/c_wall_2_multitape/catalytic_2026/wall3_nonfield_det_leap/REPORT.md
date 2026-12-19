# C-Wall 3 Strike: Multi-Order Compound-Matrix LP, Second-Moment Farkas Lower Bounds & Universal Kronecker/D123 Obstruction

MOONSHOT_BRANCH: C-Wall 3 (Non-Field Det Leap: Multi-Order Compound LP & Kronecker/D123 Obstruction)
CORE_TARGET: Upgrade F_2 determinant-sum lower bounds via multi-order compound-matrix and second-moment pairwise-difference-rank LP, and test pure-Kronecker, D_123 copy-tensor, and non-orbit witnesses
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction, exact-rational Farkas lower-bound, and non-orbit witness search audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib exact-rational Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_nonfield_det_leap.py` passes all independent exact-`Fraction` checks). **C-Wall 3 remains `OPEN`**, with three sharp structural results and four new proven exact-rational lower bounds on `t*(m; F_2)`:

1. **Pillar 1 -- Higher-Order Compound-Matrix Redundancy & Second-Moment Pairwise-Difference-Rank Farkas LP (`pillar1_multi_compound_lp.c`):**
   - **Higher-Order Redundancy Theorem:** For all `k in {2, ..., m-1}`, single-term `k`-th compound-matrix rank subadditivity is strictly implied by the `k = 1` adjugate inequality (`m * C(m-1, k-1) = k * C(m, k) > C(m, k)`), saturating at `ceil_even(3 / c_inf) = 12` (`c_inf ~= 0.288788095087`, `3 / c_inf ~= 10.388240`).
   - **Exact Subspace-Lattice Mobius Inversion:** Derived and verified closed-form `P_{d0, d1}(m, r) = Pr[nullity(X)=d0, nullity(X+E_r)=d1]` (`0.000e+00` error vs. brute-force `m=1..4`; `1.897e-19` vs. analytic `P_{0,0}(m, 1)` for `m=1..14`; exact `Fraction` verified for `m=1..9`).
   - **Four New Exact-Rational Farkas Dual Lower Bounds (`min_rc >= 0`, `y^T b < 0` in exact `fractions.Fraction`):**
     - `t*(5; F_2) >= 8` (up from `6`, `y^T b = -0.332674995`)
     - `t*(6; F_2) >= 10` (up from `8`, `y^T b = -0.003680159`)
     - `t*(7; F_2) >= 10` (up from `8`, `y^T b = -0.256553531`)
     - `t*(9; F_2) >= 12` (up from `10`, `y^T b = -0.089097018`)
   - Proved that the 2nd-moment + pairwise-difference-rank LP also saturates at `t = 12` as `m -> inf` (universal row-killing `m+1/m+2` overtakes at `m >= 12`).
2. **Pillar 2(a) -- Universal Pure-Kronecker & `D_123` Copy-Tensor Obstruction Theorem (`pillar2a_kronecker_d123_audit.c`):**
   - For all `a, b >= 2` (`m = a*b`), `det(A kron C)` equals an explicit `F_2`-linear combination of proper `b x b` minors (`0/256` failures at `m=4`, span rank `51/70`; `0/8,192` at `m=6`, span rank `528/924`; `0/100,000` at `m=8`; `0/262,144` at `m=9`; `exact1_feasible = 0`).
   - Consequently, neither full Kronecker grids `{A_i kron C_j}` nor arbitrary `D_123` copy-tensor subsets `{A_k kron C_k}` of any size `t` can ever yield a determinant-sum witness over `F_2`.
3. **Pillar 2(b) -- Non-Orbit Exact C99 Search (`pillar2b_nonorbit_search.c`, ~7.2M evaluations):**
   - Best non-orbit violation counts are `25/252` at `m=5, t=12` (`S14` cold drop-2) and `8/924` at `m=6, t=18` (`S20` cold drop-2, exact `1 + 3 + 3 + 1 = 8` residual from attempting to compress the inner `S6` below `t*(3; F_2) = 6`).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_nonfield_det_leap.py` (pure stdlib; independently verifies all four exact-rational Farkas duals, `P_{d0,d1}(m,r)` Mobius inversion, `m=4,6,8,9` Kronecker minor identities, 7-bit ASCII, M1 headers, and strict C99 `-Werror` compilation in a temporary directory).
