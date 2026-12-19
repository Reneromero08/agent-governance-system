# C-Wall 3 Strike: Four Mechanisms Against the O((sqrt 2)^m) Determinant-Sum Barrier

MOONSHOT_BRANCH: C-Wall 3 (Sub-Sqrt2 Determinant-Sum Mechanisms & F_2 Lower Bounds)
CORE_TARGET: Test Norm-Torus subgroups, full M_3(F_{2^k}) carry cancellation, Pfaffian/unbalanced splits, and F_2-specific lower bounds against O(2^{m/2})
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction, alternating witness, and F_2 lower-bound audit only

## 1. Executive Summary

All four mechanisms against the standing `O((sqrt 2)^m) = O(1.41421^m)` Frobenius-Schur barrier (`S20, S30, S38, S62, S76`) were tested in exact C99 + pure-stdlib Python (`7/7` C99 files compile cleanly under `-std=c99 -O3 -Wall -Wextra -Werror -lm`). None broke `sqrt(2)` -- **C-Wall 3 remains `OPEN`** -- because each mechanism uncovered a sharp structural theorem, alongside a new `100%`-alternating `S8` witness (`Alt4_S8`) and an exact `F_2`-specific adjugate-rank lower bound separating `t*(3; F_2) = 6 > 4 = t*(3; F_4)`.

1. **Mechanism 1 -- Norm-Torus Quotient Obstruction Theorem (`mech1_norm_torus_audit.c`, `mech1_k4_n5_sparse_probe.c`):**
   - Over proper subgroups `H subset F_{2^k}*` of order `N`, `M_2(F_2)` is `0/346` (`k=4, N=5`), `0/43` (`k=4, N=3`), and `0/18` (`k=6, N in {9,21,7}`) UNSAT (`r=3` `M_3(F_2)` is `0/10` UNSAT).
   - General `M_2(F_{2^k})` attains `100%` full rank, but each invertible `C in C_set` creates a single-coset notch on `F_{2^k}*/H` of size `q = (2^k - 1)/N`. Because the invertible count is odd, they must cover all `q` cosets, forcing `|C_set| * N >= q * N = 2^k - 1 = Omega(2^{m/2})` and erasing the `O(2^{m/4})` speedup (confirmed exhaustively across all `13,104` size-5 `H_5`-orbits in `M_2(F_{16})`).
2. **Mechanism 2 -- Full `M_3(F_{2^k})` Cubic/Quartic Root-Parity Obstruction (`mech2_m3_f2k_carry_audit.c`, `mech2_cubic_root_parity_audit.c`):**
   - General `M_3(F_{2^k})` shatters the `k=4` linear-feasibility wall (`100%` full rank across `k=2, 3, 4`). However, while `r=2` quadratics over `F_{2^k}` have odd root count with probability `O(2^{-k})` (`10,000/10,000` rank-1 pair cancellation), `r=3` cubics/quartics have odd root count with constant probability `Theta(1)` (`0.5771` cubic, `0.4063` quartic at `k=4`), causing rank-1 perturbations to fail on `44.5%..48.0%` of random `B`.
3. **Mechanism 3 -- Pfaffian Degree-Halving, `Alt4_S8` Witness & Unbalanced Splits (`mech3_pfaffian_unbalanced_audit.c`, `mech3_alt_and_unbalanced_search.c`):**
   - Restricted to alternating `B in Alt_m(F_2)`, `t*_alt(4) = 4` (`0/64`) and `t*_alt(6) <= 6 << 20`.
   - For general `B`, exhaustive search in `Alt_4(F_2)` discovered a **`100%`-alternating `S8` witness** `Alt4_S8` (`masks = [0, 15, 19, 29, 33, 44, 54, 58]`, verified `0/70` minors and `0/65,536` over all `B in M_4(F_2)`), generalizing to `2^{m-1}`. At `m=6`, `det([[0, X], [X^T, S_2]]) = det(X)^2` is independent of `S_2` (`88/924` violations), and unbalanced `(a, b)` with `a > b` forces `rank(C_{11}) >= a - b`.
4. **Mechanism 4 -- Adjugate-Rank Distribution LP Theorem (`mech4_f2_lower_bound_audit.c`):**
   - From `sum adj(A_i + B) = 0 mod 2`, averaging over uniform `B in M_m(F_2)` yields `t*(m; F_2) >= 2 * ceil(3m / (2*(2*p_{m-1} + m*p_m))) -> 12`. At `m=3`, raw bound `4.2198 > 4` proves **`t*(3; F_2) >= 6`** (exact), giving a one-line proof of `t*(3; F_2) = 6 > 4 = t*(3; F_4)`. Combined with universal covering/parity (`2*ceil((m+1)/2)`), lower bounds are `2, 4, 6, 6, 6, 8, 8, 10` for `m=1..8`, with exact algebraic immunity `AI(det_m) = m` (`m=1, 2, 3`).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_break_sqrt2_leap.py` (pure stdlib, independently verifies `Alt4_S8`, Mechanism 1-4 theorems, 7-bit ASCII, M1 headers, and JSON summary).
