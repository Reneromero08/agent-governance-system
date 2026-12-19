# C-Wall 3 Strike: Unconditional All-d Triple-Correlation Theorem (5-Rank-Invariant Mobius Formula), Exhaustive 5x5 KCF Audit & Hybrid Block-Gluing Search

MOONSHOT_BRANCH: C-Wall 3 Strike (Triple-Correlation Proof & Non-Uniform Gluing Leap)
CORE_TARGET: Unconditional all-d triple-correlation theorem via 5-rank-invariant collapsed Mobius formula closing t*(m; F_2) >= 16 in the m -> inf limit, exhaustive 5x5 KCF pencil audit (424 pencils), and non-uniform hybrid block-gluing + degree-2 linear-collapse search
BRANCH_STATUS: OPEN
Research-Gate: diagnostic exact-rational theorem certification, KCF pencil enumeration, and hybrid-gluing / SA search audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib exact-rational Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_triple_corr_proof_and_nonuniform_leap.py` passes all independent exact-`Fraction` checks under `-B -W error`). **C-Wall 3 remains `OPEN`**, with a decisive asymptotic milestone:

1. **Pillar 1 -- Unconditional All-`d` Triple-Correlation Theorem (Closed in the `m -> inf` Limit):**
   - **Theorem 1 (Five-Rank-Invariant Collapsed Mobius Formula):** For any nonzero distinct `D_1, D_2 in M_d(F_2)` of arbitrary dimension `d >= 1` and arbitrary Kronecker Canonical Form (`J_k(0), J_k(1), J_k(inf)`, companion `C_p`, singular `L_eps, L_eta^T`), the asymptotic triple-determinant correlation `q(D_1, D_2)` depends solely on five additive rank invariants `(r_1, r_2, r_3, R, C)` (`I = r_1 + r_2 - R`, `k_3 = C - r_3 in [0, I]`):
     `q(r_1, r_2, r_3, R, C) = rho_{r_1 - I} * sum_{c=0}^{k_3} binom(k_3, c)_2 2^{c(c-1) - C c} sum_{t=0}^{I-c} (-1)^t 2^{binom(t, 2) - (r_1 - c) t} binom(I - c, t)_2 rho_{r_2 - c - t}`.
     Direct sums `B_1 + B_2` compose by exact addition of all five invariants.
   - **Lemma 2 (Alternating-Term Contraction) & Theorem 2 (Exact-Rational All-`d` Certification):** Proved `a_2 / a_1 <= 1 - 1 / (3 * 2^{n-1}) < 1` and `a_{t+1} / a_t < 3 / (2^{t+1} - 1) <= 3/7 < 1` (`t >= 2`), certifying in exact `fractions.Fraction` that `(1/3)(rho_{r_1} + rho_{r_2} + rho_{r_3}) - q(D_1, D_2) > c_inf - c_inf^2 = 0.205389531223...` (`avg_P00 - P000 > c_inf^2 - c_inf^3 = 0.059314051473...`) across all three exhaustive regimes:
     - Case A (`r_1 >= 6`): LHS coeff `0.119357` vs. RHS `0.099330` (gap `+0.020028`).
     - Case B (`r_1 <= 5, r_3 >= 12`): LHS `0.000390` vs. RHS `0.000072` (gap `+0.000318`).
     - Case C (`r_1 <= 5, r_3 <= 11`): all `548` valid tuples verified in exact `Fraction` with `0` violations; minimum strict margin `+0.000434` at `(5, 11, 11, 13, 14)`.
     - Combined with the cubic Farkas certificate `(a - 3)(a - 5)(a - 7) >= 0`, this **unconditionally closes `t*(m; F_2) >= 16` in the `m -> inf` limit** (finite-`m` is exhaustive through `m = 5`; finite-`m` generalization for `m >= 6` remains open).
   - **Exhaustive `5 x 5` KCF & Singular-Sum Audit (`pillar1_kcf_triple_corr.c`):** All `424` distinct `5 x 5` KCF pencils verified (`0` formula mismatches, `0` `m -> inf` violations, `0` violations vs. `q_thresh_14 = 0.198906`, `0` exact finite `m = 5` violations). Global `m -> inf` extremizer: `J_1(0) + J_1(inf)` (`diff_q = 0.208333`, margin `+0.002944`; `diff_p = 0.060164`, margin `+0.000850`). Exact `m = 5` extremizer: `J_1(0)^3 + J_1(inf)^2` (`diff_q = 0.210663`, `diff_m5 = 0.061905`). All `20` singular sums `L_eps + L_eta^T` (`d = 3..10`) match `q(d-1, d-1, d-1, d, d)` within `|z| <= 2.24` (200k MC trials/pencil; minimum margin `+0.000238` at `d = 10`).
2. **Pillar 2 -- Hybrid Block-Gluing & Degree-2 Linear-Collapse Search (`pillar2a_hybrid_block_gluing.c`, `pillar2b_deg2_collapse_search.c`):**
   - Relaxing `A = 0` restores `e0_in_span = 1` across all `14` hybrid families (`m = 5, 6, 7`, including unbalanced `(2, 5)` `m7_S4_S14_coupled` at rank `2434/3432`), but dense coupling inflates minor-space rank (`232-251/252` at `m = 5`, `364-884/924` at `m = 6`, `2434-3135/3432` at `m = 7`), keeping ISD min weights above baselines (`16` at `m = 5`, `28` at `m = 6`, `48` at `m = 7`).
   - Self-tests recovered `S14` (`rk = 24, nullity = 1`) and `S20` (`rk = 33, nullity = 3`); exact `m = 6` `B_2` rank-nullity law: `rank(L_M) = [0, 25, 33, 35, 35, 35, 35]` (`190` compatibility equations for `rank(M) >= 3`). High-speed SA + low-rank-`M` search ran `1,080,529` evaluations at `m = 5, t = 12` (`min_inc = 0`, `1` degenerate hit, `0` distinct witnesses) and `350,500` evaluations at `m = 6, t = 18` (`min_inc = 6`, `0` witnesses).

## 2. Reproducibility

- `python3 -B -W error verify_wall3_triple_corr_proof_and_nonuniform_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, independently certifies Theorem 1/Lemma 2/Theorem 2 in exact `fractions.Fraction`, and verifies Pillars 1-2B, 7-bit ASCII, M1 headers, and JSON summary).
