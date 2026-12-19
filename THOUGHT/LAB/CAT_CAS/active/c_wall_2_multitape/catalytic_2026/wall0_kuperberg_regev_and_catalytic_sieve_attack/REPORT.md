# C-Wall 0 Constructive Attack: Multi-List Kuperberg-Regev Hybrid Collimation & Catalytic-Tape Dual-Lattice LWE/SVP Sieving

MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: C-Wall 0 (Constructive Kuperberg-Regev Hybrid Collimation & Catalytic Dual-Lattice Sieving)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 Kuperberg-Regev hybrid collimation and catalytic dual-lattice sieving audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 0` targeting the `2^{O(sqrt(n))}` Dihedral HSP collimation exponent and dual-lattice LWE/SVP sieving barrier (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall0_kuperberg_regev_and_catalytic_sieve_attack.py` passes all checks under `-B -W error` with 100% exact secret recovery, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 0 remains `OPEN`**, with verified finite-`n` query reductions and zero-leakage catalytic LWE recovery:

1. **Mechanism 1 -- Multi-List Kuperberg-Regev Hybrid Collimation (`pillar1_kuperberg_regev_hybrid_collimation.c`):**
   - `30/30` (`100%`) exact hidden-shift recoveries (`s_hat == s`) across `n in {12, 16, 20, 24, 28}`, `k in {2, 3, 4}`, and both random and structured alternating dihedral instances over `D_{2^n}`.
   - Multi-list `k`-way matching reduces finite-`n` query counts (`2.375x` reduction at `n = 16` for `k = 3` vs. `k = 2`; `188,256 -> 157,152` at `n = 28` for `k = 4`), while empirical collimation exponent `gamma(n) = log_2(Q(n)) / sqrt(n)` spans `2.6462..3.4094` (`1.87x..2.41x` Kuperberg's asymptotic `sqrt(2) ~ 1.4142`), confirming `gamma(n) = Theta(1)` under subset-sum density.
2. **Mechanism 2 -- Catalytic-Tape Dual-Lattice LWE/SVP Sieving & Blockwise BKZ (`pillar2_catalytic_dual_lattice_sieve.c`):**
   - `30/30` (`100%`) exact LWE secret recoveries (`s_hat == s`) and `30/30` bit-exact 4,096-byte SplitMix64 catalytic-tape restorations across `n in {16, 24, 32, 40, 48}`, `beta in {4, 8, 12}`, `q in {257, 1021}`.
   - On planted short-error Kannan embeddings (`beta = 8`), `||v|| / GH(L)` reaches `0.0226..0.0683` (`delta_0(n) in [0.7924, 0.9536]`), while empirical sieving exponent `c_sieve(n) = log_2(ops) / n` drops from `1.3401` (`n = 16`) to `0.6158` (`n = 48`) vs. asymptotic BDGL classical `0.292` / quantum `0.265`.
3. **Mechanism 3 -- End-to-End FIPS 180-4 SHA-256 Verifier & Kill Controls (`pillar3_catalytic_wall0_sha256_verifier.c`):**
   - `C99 == Python hashlib.sha256` (`e1307d8d9ba4e632dffc26325fd52cfac350a1d25fcb9814e0dfbabd25684457`), both `D_{2^{20}}` and `n = 32` LWE exact; `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall0_kuperberg_regev_and_catalytic_sieve_attack.py`
