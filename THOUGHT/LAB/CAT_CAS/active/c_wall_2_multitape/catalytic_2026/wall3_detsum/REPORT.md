# C-Wall 3 Strike: Standalone s = m Determinant-Sum Lower Bound (t*(m))

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / standalone s = m Determinant-Sum problem)
CORE_TARGET: Prove t*(m) = 2^{Omega(m)} or pinpoint exact algebraic obstructions and tighten m = 4
BRANCH_STATUS: OPEN

## 1. Executive Summary

We investigated `t*(m)`, the minimum cardinality `|S|` of a subset `S subset F_2^{m x m}` satisfying

```text
sum_{A in S} det(A + B) === 1 (mod 2)   for all B in F_2^{m x m}.
```

Key proved theorems and exact computations:

1. **Theorem 1 (Exact F_2-Rank & Exterior-Algebra / Plucker Equivalence):** The determinant-convolution operator `M_m[B, A] = det(A + B) mod 2` has exact rank `rank_{F_2}(M_m) = sum_{k=0}^m C(m, k)^2 = C(2m, m)` (verified `m = 1, 2, 3`: `2, 6, 20`). Equivalently, `S` is a witness iff `sum_{A in S} w(A) = f_1 ^ ... ^ f_m` in `Lambda^m(F_2^{2m})`, so `t*(m)` is the minimum coset weight of the dual affine Grassmann code `C_aff(m, 2m)^perp`.
2. **Theorem 2 (Single-Dual Averaging / Real-Fourier Obstruction):** Exhaustive enumeration of all `2^19 = 524,288` dual polynomials in `M_3` (`min_weight_m3.c`) proves that the `512` decomposable `B`-type duals `det(A + B)` have the strictly smallest support (`168 / 512 = 0.328125`); every non-decomposable dual has weight `>= 232 / 512 = 0.453125`. Single-dual averaging/Fourier norms therefore stall at `1 / rho_m ~= 3.46`.
3. **Theorem 3 (Field-Extension / Characteristic-2 Barrier):** Over `F_bar2` (realized in `F_{2^k}` with `2^k >= m + 1`), unweighted sums already achieve `t*_{F_bar2}(m) <= m + 1` for all odd `m` (using `S = {lambda_r I_m}` where `lambda_r` are the roots of `x^{m+1} + x + 1`, verified in `verify_theorems.py` for `m = 3` over `F_16` and `m = 5` over `F_64`) and `<= 2m` for all even `m`. Consequently, no multilinear/exterior-algebra rank, slice-rank, subrank, or Zariski-closure method valid over `F_bar2` can prove `t*(m) = omega(m)`; any super-linear lower bound must genuinely exploit the ground-field equations `a_{ij}^2 = a_{ij}` over `F_2`.
4. **Tightened `m = 4` Bounds (`8 <= t*(4) <= 12`):**
   - **Exhaustively proved `t*(4) >= 8` (`check_m4_t6.c`):** Using the `L(D)` `2x2`-minor linear reduction across all `8,126,092` symmetry-reduced triples, `t = 6` has `0` solutions (beating the trivial `m + 2 = 6` lower bound).
   - **Exhaustively proved no 3D linear subspace (`|V| = 8`) works (`check_subspace_m4_exact.c`):** All `3,648` adjugate-canceling 3D subspaces satisfy `sum_{A in V} det(A) = 0`.
   - Found a fresh non-block-diagonal `t = 12` witness (full affine dim `10`, verified over all `65,536` matrices `B` in `verify_theorems.py`); `810` deep SA + exact `L(D)` 2-matrix polish restarts on `t = 10` reached Hamming error `1/69` fourteen times with `0` solutions (strong empirical evidence for `t*(4) = 12`, with exhaustive UNSAT at `t = 8, 10` still open).
5. **Block-Embedding Collapse at `s = 2m`:** For `L(B) = diag(B, 0_m)`, `A = [[0, I_m], [I_m, 0]]` satisfies `det(A + diag(B, 0_m)) = 1` identically for all `B` (`t*(m, 2m) = 1`, verified `m = 1..4`).

## 2. Reproducibility

- `python3 -B -W error verify_theorems.py` (pure stdlib, verifies Theorem 3, `s = 2m` collapse, and the `m = 4, t = 12` witness across all `65,536` matrices).
- C99 exact solvers (compile with `gcc -std=c99 -O3 -Wall -Wextra -Werror ... -lm`, no binaries committed): `min_weight_m3.c`, `check_m4_t6.c`, `check_subspace_m4_exact.c`, `search_m4_v2.c`, `search_m4_exact_polish.c`, `search_m4_t10_deep.c`.
