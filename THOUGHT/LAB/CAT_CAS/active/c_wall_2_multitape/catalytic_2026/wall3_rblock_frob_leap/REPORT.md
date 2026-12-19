# C-Wall 3 Strike: r-Block Frobenius-Schur Binary-Carry Obstruction & Tower-Field Optimality

MOONSHOT_BRANCH: C-Wall 3 (r-Block Frobenius-Schur Lifting & Sub-Exponential Probe)
CORE_TARGET: Test r >= 3 block Frobenius-Schur lifting over F_{2^k}, characterize the binary-carry obstruction, and audit tower-field and non-commutative escapes
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction and tower-field witness audit only

## 1. Executive Summary

Single-orbit `r >= 3` Frobenius-Schur lifting over `M_r(F_2)` hits an exact **Binary-Carry / Digit-Collision Obstruction** at `k = 4` (`m = 12`), while multi-variable tower-field lifting over `(F_{2^k}^*)^{r-1}` bypasses carries for all `r, k` with exact asymptotic base `2^{(r-1)/r}` -- uniquely minimized at `r = 2` (`sqrt(2) = 1.41421356`). Consequently, the `r = 2` Frobenius-Schur law (`S20, S30, S38, S62, S76`) remains the standing asymptotic champion, and **C-Wall 3 remains `OPEN`**.

1. **Binary-Carry / Digit-Collision Obstruction Theorem (`r >= 3`):**
   - For `r = 2` (`a = (1, 0), b = (1, 0)`), weights lie in `{0, 1, 2}` and `sum w_s 2^s = 0 mod (2^k - 1)` has only three solutions (`0^k, 1^k, 2^k`, verified exhaustively for `k = 2..8`), keeping `w = 0` completely uncoupled from `w in {1, 2}`.
   - For `r >= 3`, weight `w = 3 = 1 + 2` introduces carries (`3*2^0 + 0*2^1 + sum_{s=2}^{k-1} 2^s = 2^k - 1` for `k >= 3`, plus alternating `3*2^{2j}` for even `k >= 4`) that couple `det(C)` to every `w = 3` minor.
   - **Exhaustive C99 Audit (`r3_k4_and_orbit_audit.c` & `rblock_general_audit.c`):** At `k = 4` (`m = 12, N = 15`), **`0 / 7,643`** exponent tuples are feasible (`0/3,780` symmetric, `0/504` asymmetric, `0/3,359` all-nonzero): no subset `C subseteq M_3(F_2)` of any size `1 <= |C| <= 512` survives. At `k = 2` (`m = 6`), feasible sets require `t >= 28 > S20 = 20`; at `k = 3` (`m = 9`), `t >= 322 >> S62 = 62`.
2. **Escape-Hatch Audit at `m = 6` (`r3_m6_mitm_search.c`):**
   - Unipotent Jordan-3 (`rank 80/600`), `Aff_1(F_4)` (`rank 20/600`), and non-commutative `GL_2(F_2)` (`rank 78/600`) lifts all fail to span `1`, `1 + det(B_{33})`, or `1 + det(I + B_{33})`.
   - Duplicate-free C99 SA over `M_3(F_4)` `F_4*`-orbits at `t in {16, 18}` found `0` exact witnesses (`min_dist >= 8/136`).
3. **Tower-Field `(F_{2^k}^*)^{r-1}` Carry-Free Escape & Optimality of `r = 2` (`tower_r3_verify.c`):**
   - Independent variables `(y_1, ..., y_{r-1})` bypass binary carries for all `r, k`, yielding `t_{tower,r}(rk) <= 2(2^{(r-1)k} - 1) + t*(k)` with exact asymptotic base `2^{(r-1)/r}` (`1.4142` at `r = 2`, `1.5874` at `r = 3`, `1.6818` at `r = 4`).
   - Exhaustively verified new `r = 3` tower-field witnesses:
     - `Tower3_k2` (`m = 6, t = 32`): `32/32` distinct, `0/924` minors (C99 & Python), `0/1,000,000` random `B`.
     - `Tower3_k3` (`m = 9, t = 132`): `132/132` distinct, `0/48,620` minors (C99), `0/1,000,000` random `B`.

## 2. Reproducibility

- `python3 -B -W error verify_wall3_rblock_frob_leap.py` (pure stdlib, verifies carry theory, `Tower3_k2` and `Tower3_k3`, 7-bit ASCII, M1 headers, and compiles all 4 C99 sources under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`).
