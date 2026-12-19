# C-Wall 3 Strike: Exact Proof of t*(4; F_2) = 8, Dual Weight Enumerator / Delsarte Barrier & MDL/Block-Schur Audit

MOONSHOT_BRANCH: C-Wall 3 Strike (Sub-sqrt(2) Escape & Exact t*(4) Breakthrough Leap)
CORE_TARGET: Settle t*(4; F_2) = 8 via symmetry-broken exhaustive elimination, compute exact MacWilliams dual weight enumerators and coding-theoretic barriers on C_m = Ann(det_m), and test Matrix Determinant Lemma and asymmetric block-Schur lifts
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction, exhaustive symmetry-broken finite-dimension proof, and hard-invariant witness search audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`4/4` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_subsqrt2_escape_leap.py` passes all independent checks under `-B -W error`). While **C-Wall 3 remains `OPEN`**, this strike delivers an **exact zero-gap settlement of `t*(4; F_2) = 8`** alongside sharp coding-theoretic and low-rank perturbation theorems:

1. **Pillar 1B -- Exact Exhaustive Proof of `t*(4; F_2) = 8` (`pillar1b_m4_t6_exhaustive.c`):**
   - Translating a singular element to `0`, left-multiplying by the inverse of an invertible element to get `I_4`, and conjugating by `GL_4(F_2)` reduces `X_2` to the `32` conjugacy-class representatives of `M_4(F_2) \ {0, I_4}` (verified BFS orbit sum `= 65,534`). Using `X_5 = I_4 + X_2 + X_3 + X_4`, all 36 degree-2 (`2 x 2` minor) constraints collapse into an exact `F_2`-linear system in `X_4`.
   - **Positive control (`m = 3, t = 6`):** 12 conjugacy classes (orbit sum `= 510`), `6,096` pairs checked, `1,920` canonical witnesses found (sample `{0x000, 0x111, 0x001, 0x0aa, 0x0e5, 0x15f}` independently verified over all 512 matrices in `M_3(F_2)`).
   - **Exhaustive `m = 4` closure (`0.235s`):** Checked `t = 4` (`0` hits) and all `2,097,024` `(X_2, X_3)` pairs for `t = 6`: only `870` pairs were degree-2 consistent, yielding `1,068` distinct 6-tuples (`max_null_dim = 3`), and every single one satisfied `sum det_4(A) = 0` (`deg4_pass = 0`, `witnesses = 0`). Combined with `S8`, this proves **`t*(4; F_2) = 8`**.
   - Updated exact sequence: `t*(1) = 2, t*(2) = 4, t*(3) = 6, t*(4) = 8`; open ranges: `t*(5) in [8, 14]`, `t*(6) in [10, 20]`.
2. **Pillar 1A -- Exact Dual Weight Enumerators, MacWilliams Coset Counts & Delsarte Barrier (`pillar1a_coding_delsarte.c`):**
   - Exhaustive Gray-code traversal of `C_m^perp = V_m = Span{det_m(A + .)}` for `m = 1, 2, 3` confirms `d_perp(m) = |GL_m(F_2)|` (`1, 6, 168`, attained uniquely by the `2^{m^2}` translates; `A^perp_168 = 512`, external distance `s'(3) = 14`) and exact arbitrary-precision MacWilliams coset counts: `B_2(1) = 1`, `B_4(2) = 80`, `B_0(3) = ... = B_5(3) = 0`, `B_6(3) = 19,267,584`, `B_8(3) = 199,091,814,400`.
   - Because `d(C_m) = 4` for all `m >= 2` and the Hamming covering-radius lower bound `rho(C_m) = Omega(4^m / m^{5/2})` already reaches `rho(C_6) >= 29 > t*(6) <= 20`, the determinant witness coset is exponentially lighter than generic cosets of `C_m`, blocking unweighted Delsarte/Plotkin/Griesmer/covering-radius bounds from breaking `Omega(m)`.
3. **Pillar 2 -- Matrix Determinant Lemma, Asymmetric Block-Schur & Hard-Invariant Search (`pillar2a_mdl_lowrank_audit.c`, `pillar2b_hard_invariant_search.c`):**
   - Pure `k = 1` rank-1 border lifts lock asymptotics to base `2 > sqrt(2)`; at `m = 4` (`k = 2`), all `904` rank-`<= 1` perturbations around `diag(S_4, I_2)` fail to span `e_0` (`rank = 38/70`, `e0_in_span = 0`), proving `k >= 2` lifts require off-diagonal rank `>= 2`.
   - Non-degenerate `(2,3)` order-7 (`126/252`), `(2,4)` order-5 (`262/924`), and `(2,2,2)` order-3 (`225/924`) orbits give `e0_in_span = 0`, whereas **mixed `(2,3)` order-3 orbits with zeroed diagonal blocks at `m = 5` achieve `e0_in_span = 1` (`146/252`)** -- a viable non-Frobenius-Schur span subspace.
   - Hard-invariant (`sum det_m(A) = 1`) search escaping the `Ann(det_m)` trap solves the `m = 3, t = 6` positive control in `1,730` evals (`best_viol = 0`), reaching `58/251` (`m = 5, t = 12`) and `94/923` (`m = 6, t = 18`) with `0` hits.

## 2. Reproducibility

- `python3 -B -W error verify_wall3_subsqrt2_escape_leap.py` (pure stdlib; compiles all 4 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm` and independently verifies Pillars 1A-2B, 7-bit ASCII, M1 headers, and JSON summary).
