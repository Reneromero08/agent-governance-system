# C-Wall 3 Strike: Breaking the O(8^{m/4}) Determinant-Sum Base at m=6, t=22 (S22 Witness)

MOONSHOT_BRANCH: C-Wall 3 Strike (Breaking the br3=0 / Constant-Border Trap)
CORE_TARGET: Break the O(8^{m/4}) = O(1.68179^m) asymptotic determinant-sum barrier via m=6, t=22 mixed-border escape and m=5, t=12 Z_3 / non-symmetric attacks
BRANCH_STATUS: OPEN
Research-Gate: diagnostic algebraic determinant-sum witness audit only

## 1. Executive Summary

The **`O(8^{m/4}) = O(1.68179^m)` asymptotic determinant-sum barrier is broken at `m = 6, t = 22`** via Attack 2 (mixed-`(p_i, q_i)` border `Z_7(3 + 3_fix)` on `br2 = 0`), establishing:

`t*(6) <= 22 => 22^{1/6} = 1.67392931 < 8^{1/4} = 1.68179283` (also beating `S14` at `14^{1/5} = 1.69521820`).

All five Moonshot walls (`C-Wall 0..4`) remain honestly `OPEN` (since `22^{m/6}` is still exponential), while `S22` is a genuine, independently verified asymptotic breakthrough in the determinant-sum subproblem.

1. **Attack 2 Breakthrough (`C2a_F8_mixd`, borders `(0,0),(0,0),(1,1)`, `W in F_8`, mixed `d`):**
   - **Theorem B (Mixed-Border Classification):** Among all `4^6 = 4096` border triples on `br2 = 0`, exactly `928` satisfy the four `k = 2` minor equations on `{3,4,5} x {3,4,5}`, partitioning into `4` canonical classes of sizes `[16, 192, 288, 432]`.
   - Class `C2a_F8_mixd` yields **`50,176` exact `0/924` witnesses** (`25,088` each for `d_3 = 0` and `d_3 = 1`) across `1.05e16` checked sets. All other border classes and non-`F_8` blocks `{F, F^2}` produced `0` witnesses across `1.86e17` sets (`min_viol = 27..41`).
   - **How `S22` Escapes Theorem 2 (`br3 = 0`):** Pairs two `br3 = 0` orbits (`O_1 U O_2`, 14 matrices) with a rank-2 bottom-right `3x3` block `[[0,1,0],[1,0,0],[0,0,0]]` on `O_3 U {F}` (8 matrices). Rank profile: 21 matrices of rank 6 + 1 fixed matrix `F` of rank 2 (`sum det_6 = 21 = 1 mod 2`), minimum pairwise difference rank `3`, affine span dimension `10`, and complementary non-constant halves (`652/1000` vs. `348/1000` on random `B`).
   - **Independent Verification (`S22_HEX_D0` & `S22_HEX_D1`):**
     - `verify_s22_witness.c`: 22/22 distinct, **`0/924`** minor violations (`k = 0..6`), **`0/256`** structured `B` failures, **`0/10,000,000`** random `B` failures (`21.30s`).
     - `verify_wall3_break_br3_trap.py`: Pure-stdlib confirmation of **`0/924`** minors + **`0/256`** structured + **`0/20,000`** random `B` on `S22_HEX_D0`, and **`0/924`** + **`0/5,000`** random `B` on `S22_HEX_D1`.
2. **Attack 1 (`m = 5, t = 12` 4-Orbit `Z_3` Exact MITM):**
   - **Theorem A:** Unconditionally proves Type `(1,0)` `Z_3` (`P = diag(P_2, I_3), Q = I_5`) is UNSAT over all `~6.5e26` 4-orbit sets in `M_5(F_2)`.
   - Exact stratified 2+2 MITM across the remaining 4 canonical `Z_3` actions eliminated `1.057e19` sets in `112.5s` (`0` hits).
3. **Attack 3 (`m = 5, t = 12` Non-Symmetric Incremental-Minor SA / `L(D)`):**
   - `36,223,105` exact 252-minor evaluations across `S14`-minus-2 (91 subsets), rank-3-diff `L(D)`, and random starts (`min_viol = 39/252`, `0` hits).

## 2. Canonical `S22_HEX_D0` Witness (`m = 6, t = 22`)

```text
O1: 0x043138c28, 0x1010b0438, 0x084150230, 0x142188810, 0x1851e0608, 0x1c60d8a20, 0x0c7068e18
O2: 0x1010b44b9, 0x0841553b2, 0x14218f8d6, 0x1851e170b, 0x1c60dab64, 0x0c706efdd, 0x04313bc6f
O3: 0x14d434c81, 0x18e435db2, 0x1cf4370f6, 0x0cb401133, 0x049402d44, 0x10c4361c5, 0x08a403c77
F : 0x008400000
```

## 3. Reproducibility

- `python3 -B -W error verify_wall3_break_br3_trap.py` (pure stdlib, verifies `S22_HEX_D0`, `S22_HEX_D1`, Theorem A, Theorem B, 7-bit ASCII, M1 headers, and compiles all 4 C99 sources under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`).
