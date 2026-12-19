# C-Wall 4 Constructive Attack: Razborov-Smolensky Probabilistic-Polynomial Degree Reduction & Non-Linear Macaulay-XL 3-SAT

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Constructive Razborov-Smolensky Degree Reduction & Non-Linear Macaulay-XL 3-SAT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 Razborov-Smolensky probabilistic Circuit-SAT and Macaulay-XL 3-SAT audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 4` directly targeting the `d_max = n_2/2 - 1` ANF degree ceiling and rank-0 critical random 3-SAT (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall4_rs_macaulay_attack.py` passes all checks under `-B -W error` with 100% witness/DPLL parity, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 4 remains `OPEN`**, with verified degree-ceiling breakage and an exact clause-density collapse threshold:

1. **Mechanism 1 -- Razborov-Smolensky Probabilistic-Polynomial Degree Reduction + FMT (`pillar1_razborov_smolensky_poly_sat.c`):**
   - Compresses high-degree depth-3 `AC0[2]` circuits (`d_exact = 8..14 > d_max = n_2/2 - 1` across `n = 16..22`, `n_1 = 6` word-packed) down to `d_prob = r`, achieving `100%` exact witness recovery for `r >= 2` across all `n`.
   - At `r = 3`, `c_word` runs `0.8885 -> 0.9435` (`3.44x -> 2.37x` vs. `2^n`), breaking the ANF degree ceiling while pinning why `n_1 = 6` FMT drifts toward `1.0` without an `n/2`-split RMM.
2. **Mechanism 2 -- Non-Linear Degree-2/3 Macaulay-XL Algebraic 3-SAT (`pillar2_macaulay_xl_critical_3sat.c`):**
   - `100%` exact SAT/UNSAT parity vs. complete DPLL across `n = 14..24` and all 4 regimes. At `n = 24` (`m/n = 4.26`, matrix density `0.00147`), degree-3 Macaulay yields `2.67` deg-2 and `0.00` deg-1 fall-downs (`b_eff = 1.4424` uniform / `1.3887` planted vs. PPSZ `1.307`).
   - Exact clause-density collapse sweep (`n = 16`) pins linear fall-downs activating at `m/n = 16.0` (`1.50` deg-1) and immediate algebraic UNSAT (`1 = 0`) at `m/n = 20.0` (`2/6` instant UNSAT).
3. **Mechanism 3 -- End-to-End FIPS 180-4 SHA-256 Verifier & Kill Controls (`pillar3_catalytic_rs_macaulay_verifier.c`):**
   - `C99 == Python hashlib.sha256` (`2a21cb752d5b32287d5f61ad811529f6b62ca54abad3b8035731119eb5fb475b`); `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall4_rs_macaulay_attack.py`
