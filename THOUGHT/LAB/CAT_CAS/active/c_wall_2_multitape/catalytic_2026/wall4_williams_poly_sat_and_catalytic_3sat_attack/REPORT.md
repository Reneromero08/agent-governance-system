# C-Wall 4 Constructive Attack: Williams Polynomial-Method Circuit-SAT & Catalytic-Memory Algebraic 3-SAT

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Constructive Williams Polynomial-Method Circuit-SAT & Catalytic Algebraic 3-SAT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 Williams polynomial-method Circuit-SAT and catalytic algebraic 3-SAT audit only

## 1. Executive Summary

We executed a constructive three-mechanism C99 + pure-stdlib Python attack on `C-Wall 4` targeting the Weak ETH `2^{delta n}` barrier (`3/3` C99 engines compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall4_attack.py` passes all checks under `-B -W error` with 100% exact SAT/UNSAT witness parity, FIPS 180-4 SHA-256 tape restoration, and both kill controls). **C-Wall 4 remains `OPEN`** universally, with constructive breaches on low-degree circuits and structured/planted 3-SAT and two sharply pinned obstructions:

1. **Mechanism 1 -- Williams Polynomial-Method Batch-Evaluation Circuit-SAT (`pillar1_williams_poly_circuit_sat.c`):**
   - `76/76` (`100%`) exact SAT/UNSAT parity vs. brute-force truth tables (`n = 14..22`).
   - `AC0[2]` / `GF(2)` Parity-AND (`d = 3`, 64-bit word-packed FMT): `c_word = 0.4332`, `c_scalar = 0.6797` at `n = 22` (`5,671.81x` reduction vs. `2^n`).
   - `Sym+` Threshold-of-AND (`d = 3`, `Z_p` FMT): `c(22) = 0.8832` (`5.94x` vs. `2^n`); sparse 3-CNF (variable-split + bit-packed RMM): `c_word(22) = 0.7429` (`50.44x` vs. `2^n`).
   - Exact degree threshold: worst-case UNSAT FMT breaches `2^n` up to `d_max(18) = 6` (`c_scalar = 0.9812`) and `d_max(20) = 7` (`c_scalar = 0.9842`), saturating at `d_max(n) = n_2 / 2 - 1`.
2. **Mechanism 2 -- Catalytic-Memory Algebraic Split-and-List 3-SAT (`pillar2_catalytic_algebraic_3sat.c`):**
   - `90/90` (`100%`) exact parity vs. complete DPLL + `90/90` SHA-256 restorations (`n = 16..32`). At `n = 32` vs. PPSZ (`1.307^n`, `c = 0.3863`) and Schoning (`1.333^n`, `c = 0.4150`):
     - `structured_xor_hybrid_3sat` (avg `GF(2)` rank `19.0`): `b_eff = 1.2700`, `c = 0.3448` (`7.87x` over DPLL; beats both).
     - `planted_3sat_critical` (`m/n = 4.26`): `b_eff = 1.2807`, `c = 0.3569` (`1.43x` over DPLL; beats both).
     - `random_3sat_critical` (`m/n = 4.26`, `GF(2)` rank `0.0`): `b_eff = 1.3063`, `c = 0.3854` (`1.00x` vs. DPLL).
3. **Mechanism 3 -- End-to-End FIPS 180-4 SHA-256 Verifier & Kill Controls (`pillar3_catalytic_sat_sha256_verifier.c`):**
   - `C99 == Python hashlib.sha256` (`6b833c39...`), `10/10` Circuit-SAT + `10/10` 3-SAT exact; `--kill-corrupt-tape` exited `rc = 2`, `--kill-skip-uncompute` exited `rc = 3`.

## 2. Reproducibility

- `python3 -B -W error run_wall4_attack.py`
