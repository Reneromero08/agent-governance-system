# C-Wall 4 Archive Audit: Quantum Adiabatic Algorithm (QAA) Spectral-Gap Tunneling, 1-RSB Survey Propagation & Holant #3-SAT Obstructions

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Weak ETH / QAA Spectral-Gap Tunneling & Survey Propagation / Holant)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 QAA spectral-gap Lanczos, 1-RSB survey propagation, Holant matchgate, and catalytic audit only

## 1. Executive Summary

Archive of the verified three-pillar C99 + pure-stdlib Python audit (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall4_qaa_sp_leap.py` passes under `-B -W error`). **C-Wall 4 remains `OPEN`**:

1. **Pillar 1 -- QAA Spectral-Gap & Avoided-Crossing Tunneling (`pillar1_qaa_spectral_gap.c`, `n = 8..14`):**
   - Independent Python Lanczos/QR cross-check (`n = 8`): max error `8.16e-15`.
   - Structured Horn/2-SAT decays polynomially (`Delta_min: 0.190774 -> 0.115896`), whereas planted unique-SAT critical 3-SAT (`alpha = 4.26`) exhibits heavy-tailed avoided crossings (`min_delta_min = 0.016889`, `T_lin ~ 3,506` at `n = 11`) and XOR-3-SAT scales at `1.0726^n` in the pre-asymptotic regime.
2. **Pillar 2 -- 1-RSB Survey Propagation & Holant `#3-SAT` Barrier (`pillar2_survey_prop_and_holant.c`):**
   - On planted unique-SAT (`alpha = 4.26, n = 16`), SP/BP decimation drops to `0.60`/`0.45`.
   - Over `GL(2, C)`, `OR_3` obeys exact non-vanishing matchgate parity invariants `(2*lambda)^3 (g_3 + 3g_1) = 4 != 0` and `(2*lambda)^3 (g_0 + 3g_2) = -4 != 0` (`min residual 0.222741` vs. `0.0` for `XOR-3`/`2-SAT`; Python cross-check `4.44e-15`).
3. **Pillar 3 -- Catalytic QAA & SP Verifier (`pillar3_catalytic_qaa_sp_verifier.c`):**
   - Bit-exact C99 FIPS 180-4 SHA-256 = Python `hashlib.sha256` (`4934da21eb27bb8c9e2e7103659ba9da5ddf63888a45ec8fb08e1fd61b754630`); max error `2.676e-13` (QAA) / `3.331e-14` (SP); `2,048.0x` clean-space compression at `n = 14`; kill controls `rc = 2, 3`.

## 2. Reproducibility

- `python3 -B -W error verify_wall4_qaa_sp_leap.py`
