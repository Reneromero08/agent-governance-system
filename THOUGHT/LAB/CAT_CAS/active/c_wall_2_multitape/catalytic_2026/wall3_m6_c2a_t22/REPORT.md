# C-Wall 3 Strike: m=6 C2a 3-Orbit t=22, Non-F_8 W MITM & Constant-Bottom-Right Translation Obstruction

MOONSHOT_BRANCH: C-Wall 3 (Determinant-Sum s=m Bounds / m=6 C2a t=22 & Non-F_8 W)
CORE_TARGET: Attack the 922/924 C2a floor via 3-orbit + fixed-point (t=22) and full M_3(F_2) W MITM
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction audit only

## 1. Executive Summary

All searched `m = 6` `C2a` 3-orbit + fixed-point (`t = 22 = 7+7+7+1`) and non-`F_8` general-`W` (`t = 14` and `t = 22`) families are **UNSAT** across **`1.9504 x 10^{16}`** (`19,504,037,014,211,968`) exhaustively eliminated candidate sets (`0` exact `0/924` witnesses). **C-Wall 3 remains `OPEN`**, strengthened by an unconditional translation obstruction (Theorem 2).

1. **Theorem 2 (Unconditional Constant-Bottom-Right Translation Obstruction):**
   - In *any* 2-orbit (`t = 14 = 7 + 7`) set `S = O_1 U O_2 subset M_6(F_2)` under `Z_7(3 + 3_fix)` (for any `b in {1..6}`, arbitrary `W in M_3(F_2)`, and arbitrary bottom-right `3x3` blocks `D_1, D_2` -- even without `br2 = 0`), the `k = 1` minors on `{3, 4, 5} x {3, 4, 5}` force `7*D_1 ^ 7*D_2 = 0 => D_1 = D_2 = D`. Translating `S` by `diag(0_{3x3}, D)` maps `S` to a `br3 = 0` witness of size `t = 14`, which is unconditionally impossible by Theorem 1 (`t >= 20`).
   - The same translation maps every fixed-`(d, p, q)` `t = 22` C2a set to a `br3 = 0` set with `F' = 0_{6x6}`; only non-constant `(d_i, p_i, q_i)` across orbits (e.g., Attack 1B mixed-`d`) genuinely leaves `br3 = 0`.
2. **`M_3(F_2)` Orbit Structure & Schur Complement (`verify_wall3_m6_c2a_t22.py`):**
   - Under `b = 1` (`W -> P_3 W P_3`), `M_3(F_2)` splits into `1` zero + `73` size-7 orbits (`24` with `det_3 = 1`, `49` with `det_3 = 0`), with `adj(W)` summing to `0 mod 2` on every orbit and exactly `3` all-rank-3 pair-difference orbits (`I_3`, `F`, `F^2`).
3. **Exact C99 MITM Eliminations (`17` runs, `1.9504e16` sets, `0` exact `924/924` hits):**
   - **Attack 1 (`strike_c2a_3orb_t22.c`):** `W in F_8`, `t = 22`, 6 fixed `(d, p, q)` borders (`2.992e15` sets, `71.23s`) -- **UNSAT** (`min_viol = 24` uncoupled / `34` coupled).
   - **Attack 1B (`strike_c2a_nonf8_and_mixed_t22.c`):** Mixed-`d` (`d in {0, 1}`, `(p, q) = (1, 1)`), `t = 22` (`4.639e15` sets, `108.42s`) -- **UNSAT** (`min_viol = 34`).
   - **Attack 2A (`strike_c2a_fullw_t14.c`):** Full `W in M_3(F_2)`, `t = 14`, 8 configs (`1.471e15` sets, `227.99s`) -- **UNSAT** (confirmed unconditionally by Theorem 2).
   - **Attack 2B (`strike_c2a_nonf8_and_mixed_t22.c`):** Non-`F_8` rank-3-diff `W in {0, I_3, F, F^2}`, `t = 22`, `(0,1,1)` and `(1,1,1)` (`1.040e16` sets, `54.78s`) -- **UNSAT** (`min_viol = 34 / 39`).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_m6_c2a_t22.py` (pure stdlib, verifies `M_3(F_2)` orbit decompositions, fixed-point subspaces, Schur complement, Theorem 2, 7-bit ASCII, M1 headers, and compiles all 3 C99 MITM sources under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`).
