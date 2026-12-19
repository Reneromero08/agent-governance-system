# C-Wall 3 Strike: F_2[M_m(F_2)] Augmentation-Ideal Filtration, Annihilator Anatomy & Differential-Guided Search

MOONSHOT_BRANCH: C-Wall 3 Strike (Group Algebra F_2[M_m(F_2)] Leap)
CORE_TARGET: Compute exact augmentation-ideal filtration depth d(S), shift-orbit F_2-rank, Walsh-Hadamard/Gowers spectrum, and differential-guided witness search for t*(m; F_2)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative algebraic obstruction, group-algebra filtration anatomy, and differential witness search audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall3_group_algebra_leap.py` passes all independent checks under `-B -W error`). **C-Wall 3 remains `OPEN`**, with three sharp group-algebra theorems explaining why the `Omega(m)` vs. `O((sqrt 2)^m)` chasm persists:

1. **Pillar 1 -- Core vs. Full-Witness Augmentation-Ideal Filtration Dichotomy (`pillar1_filtration_anatomy.c`):**
   - Computed exact filtration depth `d(S) = max{d : u_S in I^d}` and full degree spectrum of `L_S(d)` across all 10 known champions (`S2, S4, S6, S8, Alt4_S8, S14, S20, S22, S30, S38`) plus Frobenius-Schur cores `O_1 U O_2` (`Core_k2, Core_k3, Core_k4`), cross-checked against direct `2^{m^2}` Mobius transforms for `m <= 4` (`0` discrepancy).
   - **Full witnesses stay `d(S) = O(1)`:** `d(S) = 2` for every even `m = 2k >= 2` (`S4, S8, Alt4_S8, S20, S38`) and `d(S) in {2, 3}` for odd `m` (`S6, S14, S30`), because degree-2 terms annihilate `det_m` via non-rook pairs plus matched `2 x 2` rook pairs `d_{i1 j1} d_{i2 j2} + d_{i1 j2} d_{i2 j1} in Ann(det_m) cap I^2`. Thus raw Reed-Muller `|S| >= 2^{d(S)}` alone cannot yield a growing lower bound.
   - **Why Frobenius-Schur hits `(sqrt 2)^m`:** By contrast, the Frobenius-Schur core `O_1 U O_2` has exact linearly growing depth `d(Core_k) = k = m/2` (`d = 2, 3, 4` for `k = 2, 3, 4`), forcing `|Core_k| >= 2^{m/2} = (sqrt 2)^m` directly by Reed-Muller. Compressing `S22` to `S20` replaces the depth-3 tail `O_3 U {F}` with the depth-2 tail `diag(S_6, S)`, dropping both `t` (`22 -> 20`) and `d(S)` (`3 -> 2`).
2. **Pillar 2 -- Exact Shift-Orbit Rank, Annihilator Dimension, Walsh-Hadamard Spectrum & Gowers Saturation (`pillar2_annihilator_bounds.c`):**
   - Proved and verified `dim_{F_2} Span{det_m(A + .)} = sum_{k=0}^m C(m, k)^2 = C(2m, m)` and `dim_{F_2} Ann(det_m) = 2^{m^2} - C(2m, m)` (ranks `2, 6, 20, 70`; `dim Ann = 0, 10, 492, 65466` for `m = 1..4`).
   - Verified closed-form Walsh-Hadamard spectrum `det_m_hat(W) = (-1)^r * 2^{C(m, 2)} * prod_{j=1}^{m-r} (2^j - 1)` exhaustively for `m = 1..4`. Because `f_m = (-1)^{det_m}` has `Theta(1)` DC bias `1 - 2 p_m -> 0.422424`, both `||f_m||_{U^2}` (`0.5000, 0.3672, 0.3876`) and `||f_m||_{U^3}` (`1.0000, 0.6060, 0.4220`) stay bounded away from `0`, saturating pure Fourier/Gowers bounds at `O(1)`.
   - Enforcing `d(S) >= 2` forces `t = 4` to be an affine 2-plane (instant exhaustive proof of `t*(3; F_2) = 6`: `0/43,435` hit, min `256/512` failures) and `t = 6` to have `dim Aff(S) = 4`; `98,785` rigid `t = 6` tuples and `199,984` affine 3-cubes (`t = 8, d >= 3`) at `m = 4` gave `0` hits, while an analytic proof of `t*(4; F_2) = 8` remains `OPEN`.
3. **Pillar 3 -- Differential-Guided Witness Search & Annihilator-Trap Diagnosis (`pillar3_differential_search.c`, `16,939,741` evals):**
   - `verified_hits = 0` below `S14` (`m=5`) or `S20` (`m=6`). Low-affine-dimension runs at `m = 5` (`t = 10, 12`) hit `best_viol = 1/252` (`by_k = [0, 0, 0, 0, 0, 1]`): exact weight-10 and weight-12 elements of `Ann(det_5)` summing to `0` identically, missing only the constant `1`.

## 2. Reproducibility

- `python3 -B -W error verify_wall3_group_algebra_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory with `-std=c99 -O3 -Wall -Wextra -Werror -lm` and independently verifies Pillars 1-3, 7-bit ASCII, M1 headers, and JSON summary).
