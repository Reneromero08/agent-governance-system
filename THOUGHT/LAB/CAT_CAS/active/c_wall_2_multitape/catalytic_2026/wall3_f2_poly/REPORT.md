# C-Wall 3 Strike: F_2-Specific Polynomial & Walsh-Hadamard Attack on t*(m) -- Exact Closure t*(4) = 8

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / F_2-specific Determinant-Sum t*(m))
CORE_TARGET: Break the F_bar2 barrier via F_2-specific Fourier/polynomial methods and close exact t*(4)
BRANCH_STATUS: OPEN

## 1. Executive Summary

Attacking the standalone `s = m` Determinant-Sum problem (`sum_{A in S} det(A + B) === 1 mod 2` for all `B in F_2^{m x m}`) via `F_2`-specific Walsh-Hadamard analysis, Galois descent, and an exact C99 `L(D)` linear-pairing solver yielded:

1. **Exact Closure `t*(4) = 8` (Theorem 3):** In `1.45s` (`81,445` triples, `162,289,060` `k_1+k_2`-valid 8-tuples), `m4_ld_search.c` discovered an explicit 8-matrix witness (plus a 10-matrix witness in `0.07s`), closing `t*(4) = 8` together with our prior exhaustive `t = 6` UNSAT proof:
   `S_8 = {0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b}`.
   Independently verified on all `65,536` matrices `B` in `verify_m4_t8.py` with `0` failures (`g(B) in {1, 3, 5, 7}` with counts `23216 / 36848 / 5392 / 80`, full affine dim `6`, completely non-commutative, zero pairwise differences of rank `1` or `2`).
2. **Improved All-`m` Upper Bound:** Block-diagonal submultiplicativity gives `t*(m) <= 8^{floor(m/4)} * t*(m mod 4) = O(8^{m/4}) = O(1.6818^m)` (down from `O(1.8171^m)`; e.g. `t*(5) <= 16`, `t*(6) <= 32`, `t*(8) <= 64`, `t*(12) <= 512`).
3. **Exact Walsh-Hadamard Spectrum of `det_m` (Theorem 1):** For all `m >= 1` and `r = rank(C)`, `det_m_hat(C) = (-1)^r * 2^{-C(m+1, 2)} * prod_{k=1}^{m-r} (2^k - 1)` (exhaustively verified via FWHT for `m = 1..4`).
4. **Why Real-Fourier / Moments / Mod-4 / Chevalley-Warning Stall:** The uniform measure `mu(A) = 1 / (2^{m^2} * rho_m)` satisfies `(mu * det_m)(B) = 1` identically with `||mu||_1 = 1/rho_m -> 3.4627`, capping every non-integral moment/Delsarte-LP bound at `|S| >= 4`; Parseval decays as `2^{-m}`; mod-4/`Z` lifts take both `1, 3 (mod 4)` on optimal witnesses.
5. **Exact Galois-Vandermonde Obstruction to `F_{2^k} -> F_2` Descent (Theorem 2):** Inside any semisimple commutative subalgebra `A ~= prod_j F_{2^{d_j}} subset M_m(F_2)`, Galois conjugacy un-collapses eigenvalues into an invertible `2^m x 2^m` Vandermonde system forcing `S = A` (`|S| = 2^m`); inside nilpotent `F_2[J]`, no subset works. Every `t < 2^m` witness over `F_2` must therefore be genuinely non-commutative.
6. **True Crossover at `m = 5`:** `t*(m) = 2m` held through `m = 4` because `2m^3 >= C(2m, m)` (`128 > 70`). `m = 5` is the first dimension where `2m^3 = 250 < C(10, 5) = 252`.

## 2. Reproducibility

- `python3 -B -W error verify_m4_t8.py` (exhaustive 65,536-matrix verification of `S_8`).
- `python3 -B -W error walsh_det_spectrum.py`, `f2_fourier_delsarte_lp.py`, `f2_poly_annihilator_and_descent.py`.
- `gcc -std=c99 -O3 -Wall -Wextra -Werror m4_ld_search.c -o m4_ld_search` (no binaries committed).
