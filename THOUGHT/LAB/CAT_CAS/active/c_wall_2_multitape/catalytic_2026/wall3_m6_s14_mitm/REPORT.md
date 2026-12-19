# C-Wall 3 Strike: m=6 Zero-Block Anatomy, Unconditional br3=0 Bound & 1.524e15-Set MITM

MOONSHOT_BRANCH: C-Wall 3 (Determinant-Sum s=m Bounds / m=6 S_14-Analog MITM)
CORE_TARGET: Analyze 924-minor reductions for br3=0, br3x2=0, br2=0 and execute exact C99 MITM targeting t*(6) <= 22
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction audit only

## 1. Executive Summary

All searched `m = 6` zero-bottom-right-block symmetry families targeting `t*(6) <= 22` (which would break the `O(8^{m/4}) = O(1.6818^m)` asymptotic base) are **UNSAT** across **`1.524 x 10^{15}`** candidate sets (`0` exact `0/924` witnesses). **C-Wall 3 remains `OPEN`**, sharpened by two newly proved algebraic obstructions and an exact `922/924` floor on `C2a`.

1. **Exact 924-Minor Partitions (`anatomy_zero_blocks.py`, `verify_wall3_m6_s14_mitm.py`):**
   - `br3 = 0` (`3x3`, `27` free bits): `262` `IdZero`, `662` `Active`, `361` `Factored`, `det_6(A) = det_3(X) * det_3(Y)`.
   - `br3x2 = 0` (`3x2`, `30` free bits): `112` `IdZero`, `812` `Active`, `306` `Factored`, linear in col 3.
   - `br2 = 0` (`2x2`, `32` free bits): `37` `IdZero`, `887` `Active`, `196` `Factored`.
2. **Theorem 1 (Unconditional `br3 = 0` Lower Bound: `t >= 20`):**
   - With zero symmetry assumed, restricting `B` to `br3 = 0` gives `det_6(A + B) = det_3(X + B_X) * det_3(Y + B_Y)`. Each of the `512` choices of `B_Y in M_3(F_2)` induces an `m = 3` Determinant-Sum witness of size `>= t*(3) = 6` (`|GL_3(F_2)| = 168`), forcing `168 * t >= 512 * 6 = 3072 => t >= 128/7 ~ 18.2857 => t >= 20` (even `t`), eliminating `t = 14, 16, 18` unconditionally.
3. **Theorem 2 (`Z_15(4+2)` `k = 4` Factored-Minor Obstruction on `br2 = 0`):**
   - Across all `12` exponents `b not in {0, 5, 10}`, **`0/105`** canonical rank-2 `(X, Y)` pairs survive the `36` factored `k = 4` minors.
4. **Exact C99 MITM Eliminations (banning `diag(S_14, 1)`):**
   - **Strike A (`strike_a_br3_mitm.c`):** `Z_7(3+3)` on `br3 = 0`, all 12 canonical actions, `t = 22 = 7+7+7+1` (`1.452e15` sets, `99.45s`) -- **UNSAT**; 2-orbit + fixed (`t = 20, 22`) forces `>= 32` fixed pts (`t >= 46`).
   - **Strike B1/B2 (`strike_b_br3x2_mitm.c`, `strike_b2_and_c2_mitm.c`):** `Z_7` on `br3x2 = 0`, 18-bit `F_8` (`26.25e12` sets, `t = 14..22`) -- **UNSAT**; 24-bit half-full (`11.49e12` pairs, `t = 14`) -- **UNSAT** (min viol `45/924`).
   - **Strike C1 (`strike_c_z15_br2.c`):** `Z_15(4+2)` on ALL `2^32` `br2 = 0` matrices (`b in {0, 5, 10}`, all `t < 30`, `12,779,520` canonical orbits, `123.38s`) -- **100% Exhaustive UNSAT**.
   - **Strike C2a/C2b (`strike_b2_and_c2_mitm.c`):** `Z_7(3+3_fix)` on `br2 = 0` coupled border (`179.5e9` pairs, `t = 14`) -- **UNSAT** with exact **`922/924` floor** (`det_6 = 1`, all `k = 1, 2, 5` minors = `0`; sole 2 violations from `sum det_3(W) = 7*0 + 7*1 = 1 mod 2`); `Z_5(4+2)` (`34.30e12` sets, `t = 10, 12, 16, 18`) -- **UNSAT**.

## 2. Reproducibility

- `python3 -B -W error verify_wall3_m6_s14_mitm.py` (pure stdlib, verifies Theorems 1 & 2, exact 924-minor partitions, 7-bit ASCII, M1 headers, and compiles all 4 C99 MITM sources under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`).
