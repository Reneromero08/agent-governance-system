# C-Wall 3 Strike: Cook-Mertz F_q Batch-Interpolation Bottleneck on TreeEval

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / Cook-Mertz F_q batch-interpolation bottleneck)
CORE_TARGET: Test whether multivariate Reed-Muller, CRT Z_6, or non-commutative group batching beats Cook-Mertz B = 2m + 1 or O(m + d log m) on TreeEval
BRANCH_STATUS: OPEN

## 1. Executive Summary

We tested three algebraic batching alternatives against Cook-Mertz univariate `F_q` interpolation on binary-tree `TreeEval` (depth `d`, word size `m`, arbitrary internal gates `f_u : {0,1}^{2m} -> {0,1}^m`), backed by executable C99 (`cm_batch_bench.c`) and pure-stdlib Python (`analyze_barriers.py`) simulators with FIPS 180-4 SHA-256 dirty-tape restoration and deterministic negative controls.

**Verdict:** No alternative algebraic batching scheme beats Cook-Mertz's `N = 2m + 1` interpolation-point barrier (or its `O(m + d log m)` space frontier) on arbitrary-gate `TreeEval`.

1. **Theorem 1 (Universal Multivariate Zero-Evaluation Lower Bound):** Any evaluation set `E subset (F_q^x)^r` interpolating degree-`D` polynomials (`D = 2m`) at `0` satisfies `|E| >= D + 1 >= 2m + 1` across every univariate, multivariate Reed-Muller, and CRT ring scheme.
2. **Theorem 2 (Small-Field Multivariate Torus Blowup):** For `q < D + 2` with saturated block degrees `d_j = q - 2`, `|E*| = (q - 1)^{ceil(D / (q - 2))}` (`4^m` over `F_3`, `3^m` over `F_4`; exact search at `F_5^2, D = 4` gives `|E*| = 7` vs `F_7`'s `5`).
3. **Theorem 3 (CRT / Composite-Ring Zero-Divisor Bottleneck):** Over squarefree `Z_n`, `N_{Z_n} >= N_{F_{p_min}}`, so `Z_6` fails on arbitrary `f_u` (`N_{Z_6} >= 2^{2m}`) while large-prime CRT (`Z_77 = Z_7 x Z_11`) merely matches `F_q` in branching at equal or larger register space.
4. **Theorem 4 (Cook-Mertz 3-Register Packing & Stack-Elimination Frontier):** With in-place scalar conjugation eliminating the scalar from the recursion stack, `S(d, m; k, q) = 3k ceil(log2 q) + d(ceil(log2(N + 1)) + 2)`. At `(d = 8, m = 16)`, CM `(k = 4, b = 4, F_128)` achieves `S = 156` bits and `B_total = 244`, beating the prior `F_2` Upper-Triangular Sweep (`S = 255, B = 246`) in both space and branching.
5. **Theorem 5 (Non-Commutative Group-Algebra Barrier):** `A_5^m`, `SL_2(F_5)^m`, `H_3(F_2)^m`, and Gray-code `Z_6(S_0)` beat Cook-Mertz only on fixed degree-2 gates (`AND_m`: `B_total = 4` vs CM `8`). On arbitrary degree-`2m` gates, nilpotent `H_3(F_2)` fails at degree `>= 3`, and non-solvable groups lack linear black-box oracle recombination, blowing up to `Omega(m^2)` per monomial (`B = 4,096` vs CM `N = 65` at `m = 32`) and `Omega(2^{2m})` per lookup gate.

## 2. Reproducibility

- `python3 -B -W error analyze_barriers.py` (exact small-field `|E*|`, Cook-Mertz packing frontier, and barrier tables).
- `gcc -std=c99 -O3 -Wall -Wextra -Werror cm_batch_bench.c -o cm_batch_bench && ./cm_batch_bench` (executable TreeEval benchmark with FIPS 180-4 SHA-256 restoration & negative controls; no binaries committed).
