# C-Wall 4 Constructive Attack: Balanced n/2-Split Razborov-Smolensky + Strassen/Four-Russians RMM Circuit-SAT & OV Batch 3-SAT

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Constructive Balanced n/2-Split Razborov-Smolensky + Strassen RMM Circuit-SAT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 balanced n/2-split Strassen RMM Circuit-SAT and OV batch 3-SAT audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 4` targeting the `n_1 = 6` FMT drift obstruction (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall4_balanced_rmm_rs_attack.py` passes all checks under `-B -W error` with 100% witness/DPLL parity, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 4 remains `OPEN`**, with steady balanced-RMM reductions and the exact `2^n` output-table materialization bottleneck pinned:

1. **Mechanism 1 -- Balanced `n/2`-Split Razborov-Smolensky + Strassen/Four-Russians RMM Circuit-SAT (`pillar1_balanced_rmm_rs_circuit_sat.c`):**
   - `20/20` (`100%`) exact SAT/UNSAT parity vs. brute force (`n = 14..22`, high-degree `d_exact = 8..14`).
   - At `r = 2` (`M = 4`), `c_strassen(n)` runs `0.7374` (`n = 14`, `12.79x`) to `0.8295` (`n = 22`, `13.47x` vs. `2^n`, vs. `c_naive_mm = 1.09..1.14`); at `r = 3` (`M = 8`), `0.8087 -> 0.8819` (`6.06x`), holding a steady multiplicative reduction across `n` while pinning the `2^{n/2} x (2^{n/2}/64)` output-table materialization bottleneck.
2. **Mechanism 2 -- Balanced `n/2`-Split OV / Four-Russians Batch 3-SAT (`pillar2_rmm_ov_batch_3sat.c`):**
   - `15/15` (`100%`) exact parity vs. complete DPLL (`n = 16..24`). On critical 3-SAT (`m/n = 4.26`), `b_eff(n)` drops from `1.5152` (`n = 16`, `84.89x` vs. `2^n`) to `1.4728` (`n = 24`, `1,547.43x` vs. `2^n`, `M_cross = 74`); planted 3-SAT hits `766.82x` and sparse 3-CNF hits `570.21x` vs. `2^n` at `n = 24`, remaining above PPSZ (`1.307^n`) due to `M_cross = Omega(n)`.
3. **Mechanism 3 -- End-to-End FIPS 180-4 SHA-256 Verifier & Kill Controls (`pillar3_catalytic_rmm_sat_verifier.c`):**
   - `C99 == Python hashlib.sha256` (`python_sha256_match: true`), 100% witness & tape restoration; `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall4_balanced_rmm_rs_attack.py`
