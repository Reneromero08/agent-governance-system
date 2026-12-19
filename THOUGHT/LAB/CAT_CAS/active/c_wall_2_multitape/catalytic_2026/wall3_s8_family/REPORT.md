# C-Wall 3 Strike: S_8-Family Degree-2 Anatomy, Schur-Complement Obstructions & Exhaustive MITM

MOONSHOT_BRANCH: C-Wall 3 (Determinant-Sum s=m Bounds / S_8-Family Lifting)
CORE_TARGET: Test whether S_8's common-kernel degree-2 anatomy yields t*(5) <= 12 or m=6 t <= 22 breaking O(1.6818^m)
BRANCH_STATUS: OPEN

## 1. Executive Summary

Using canonical `S_8`'s (`m = 4, t = 8`) degree-2 Boolean matrix polynomial anatomy, we attacked `m = 5, t in {10, 12}` and `m = 6, t <= 22` via Schur-complement coordinates and exact C99 MITM. **The asymptotic upper bound `O(8^{m/4}) = O(1.6818^m)` remains unbroken** (`t*(5) <= 14` stands; C-Wall 3 remains `OPEN`).

1. **Theorem A (Exact Schur-Complement Factorization of `S_8`):**
   - At `b_0 = 1`, `C_1(b_1, b_2) = W_1 + V_1 U_1` is strictly affine with `det(C_1) === 1`, and `W_0, W_1` share the exact quadratic part `Q(V_1 U_1)` (`verify_all_findings.py`). Raw ANF SA failed at `m = 4` (`0/20`), whereas Schur-complement coordinates solved `m = 4` in `3s` (`2/20`, `schur_m4_test.c`).
2. **Theorem B (Block-Diagonal Obstruction at `m = 6, t = 16`):**
   - Any block-diagonal degree-2 lift `S_8(b_0, b_1, b_2) (+) B_2(b_0, b_3)` forces `[b_3]B_2(0, b_3)_{ij} = 0` on the four `k = 5` minors, contradicting `sum det_6 = 1`.
   - `schur_m6_pi102.c` (`pi = (1, 0, 2)`) saturated this floor with a **`922/924` exact** degree-2 near-witness (`k0 = k1 = k2 = k3 = k4 = 0`, `det_6 = 1`, only `k5 = 2` violations: `skip (2, 5)` and `skip (3, 2)`, verified in `verify_all_findings.py`). Warm-starting unconstrained deg-`<= 2/3` SA (`m6_warm_from_v2.c`, `80` restarts) did not break below `viol = 2/886`.
3. **Theorem C (Even-Orbit Parity Obstruction):**
   - Since `det(PXQ) = det(X)` over `F_2`, no union of even-size linear `GL_m(F_2)`-orbits (including linear `Z_6` at `m = 5, t = 12` or linear `Z_4 / Z_2^2`) can satisfy `sum det === 1 (mod 2)`.
4. **100% Exhaustive MITM Eliminations:**
   - `m = 5, t = 10`: Linear `Z_5` (`4 + 1`) over all `2^25` matrices in `M_5(F_2)` (`m5_general_d_z6_mitm.c`) -- **NONE**.
   - `m = 5, t = 12`: Affine `Z_6` (`5` types x `12` fixed `C`, `m5_affine_z6_mitm.c`) and `Z_3 + D` (`4` types x `10` non-fixed `D`) over all `2^25` matrices -- **NONE**.
   - `m = 6, t = 18`: `Z_3 x Z_3` (`4 + 2`, `br2 = 0`, shared `U, V`) across **`8.4 x 10^{12}` sets** (`m6_z3z3_mitm.c`) -- **NONE**.

## 2. Sharpened Open Gaps

- `m = 6` exact `S_14`-analog with a `3 x 2` zero bottom-right block (making `det_6` linear in the difference block) or `Z_7(3 + 3)` with `br3 = 0` (banning the `diag(S_14, 1)` attractor), plus general 4-orbit `Z_3` at `m = 5, t = 12`.

## 3. Reproducibility

- `python3 -B -W error verify_all_findings.py` (pure stdlib, verifies Theorems A and B and the `922/924` near-witness).
- All 7 C99 sources compile clean with `gcc -std=c99 -O3 -Wall -Wextra -Werror <src>.c -o <bin> -lm` (no binaries committed).
