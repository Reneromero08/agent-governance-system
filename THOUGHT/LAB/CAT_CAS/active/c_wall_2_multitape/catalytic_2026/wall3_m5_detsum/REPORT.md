# C-Wall 3 Strike: m = 5 Determinant-Sum Crossover -- Exact Witness S_14 (t*(5) <= 14)

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / m = 5 Determinant-Sum crossover)
CORE_TARGET: Determine t*(5) at the 2m^3 = 250 < C(10,5) = 252 crossover and extract canonical S_8 anatomy
BRANCH_STATUS: OPEN

## 1. Executive Summary

At `m = 5`, `2m^3 = 250 < C(10, 5) = 252` for the first time. Using a `Z_7` Meet-in-the-Middle symmetry solver (`m5_sym_mitm.c`, `7.61s`), we improved the upper bound from `t*(5) <= 16` to **`t*(5) <= 14`** with an exhaustively verified witness `S_14`:

```text
S_14 = {
  0x0110133, 0x022700a, 0x041b360, 0x033797e, 0x063c7ee, 0x072ca5d, 0x050b694,
  0x0111df0, 0x02274ad, 0x041a321, 0x033611a, 0x063d308, 0x072c278, 0x050ba16
}
```

1. **Exhaustive Verification:**
   - `verify_s14_exhaustive.c` (`-std=c99 -O3 -Wall -Wextra -Werror`, `22.17s`): `14/14` distinct matrices, **`0 / 252`** minor violations, **`0 / 33,554,432`** bad matrices across all `B in M_5(F_2)`.
   - `verify_s14.py` (pure stdlib `-B -W error`): **`0 / 252`** minor violations and **`0 / 5,041`** failures on random/adversarial `B`.
2. **Algebraic Structure of `S_14`:** Two `Z_7`-orbits `{P_7^k A P_7^k} u {P_7^k B P_7^k}` (`P_7 = C(x^3+x+1) (+) I_2`, 7 rank-4 + 7 rank-5 matrices), zero bottom-right `2x2` block, every pair difference has rank 3 supported in the top-left `3x3` block (`A ^ B = 0x0001cc3`), affine span dim `9`, pairwise rank profile `{3: 7, 4: 42, 5: 42}`.
3. **Canonical Degree-2 Anatomy of `S_8` (`s8_poly_formula.py`):** The rank-3 difference graph of `S_8` (`m=4, t=8`) is `C_4 u C_4`, partitioning into two common-kernel perfect matchings; in canonical basis, `S_8` is an exact degree-2 Boolean matrix polynomial `A(b_0, b_1, b_2)` on `F_2^3` (top-left `2x2` block `b_0 I_2`; row 0 & col 1 depend only on `(b_0, b_1)`; row 1 & col 0 depend only on `(b_0, b_2)`).
4. **Tightened Bounds & Eliminations:** `t*(5) in {8, 10, 12, 14}` with `t*(5) <= 14`. All 10 `Z_5` actions and `Z_7`-plus-fixed patterns (`m5_z7_t10_t12.c`) were exhaustively eliminated for `t = 10, 12`. Because `14^{1/5} ~= 1.6952 > 8^{1/4} ~= 1.6818`, improving the all-`m` asymptotic base requires `t = 12` (`1.6438^m`) or `t = 10` (`1.5849^m`).

## 2. Reproducibility

- `python3 -B -W error verify_s14.py` and `python3 -B -W error s8_poly_formula.py`.
- `gcc -std=c99 -O3 -Wall -Wextra -Werror verify_s14_exhaustive.c -o verify_s14_exhaustive && ./verify_s14_exhaustive` (no binaries committed).
