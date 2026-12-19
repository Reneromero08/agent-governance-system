# C-Wall 0 Moonshot Leap: Windowed Multi-D QFT Quantum Lattice Decoding, Entangled k-Register DHSP-to-LWE Sieving & Catalytic QFT Evaluator

MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: C-Wall 0 (Dihedral HSP / Quantum Lattice Decoding & Multi-D QFT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 multi-D QFT lattice decoding, entangled DHSP PGM/Holevo, and catalytic QFT audit only

## 1. Executive Summary

We executed a three-pillar C99 + pure-stdlib Python moonshot leap on `C-Wall 0` (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall0_dqs_lwe_and_regev_qft_leap.py` passes all independent checks under `-B -W error` with exact Python `cmath` DFT, `16x16` density-matrix PGM, and FIPS 180-4 SHA-256 `hashlib` cross-checks plus both kill controls). **C-Wall 0 remains `OPEN`**, with three sharp quantitative findings:

1. **Pillar 1 -- Windowed / Non-Gaussian Multi-D QFT Lattice Decoding (`pillar1_quantum_lwe_decoding.c`):**
   - Verified `348` exact evaluations (`d = 2..5, q in {7, 11, 13}, sigma/q in [0.05, 0.50]`, 4 envelopes); Python `cmath` naive DFT cross-check max error `3.053e-16`; max Parseval residual `1.769e-12`; `0` violations of the Maassen-Uffink entropic uncertainty bound `H(primal) + H(dual) >= d log_2 q`.
   - In the hard decoding regime (`sigma/q >= 0.30, d >= 4`): `discrete_gaussian` achieves mean `P_short = 0.7985`, max `V_fund = 0.1042`, SNR `2721.79`; `raised_cosine_hann` reaches `0.5782`, `0.0127`, SNR `5723.81`; `box_step` drops to `0.2738`, `0.0152`, SNR `1121.89`; `chen_periodic_phase` drops to `0.3372`, max `V_fund = 0.4842`, SNR `129.50` (`21x` SNR penalty and `+4.49` bits entropy excess relative to `discrete_gaussian`).
2. **Pillar 2 -- Non-Abelian DHSP-to-LWE & Entangled `k`-Register Coherent Sieving (`pillar2_dhsp_lwe_entangled_sieve.c`):**
   - Explicit `16x16` density-matrix Pretty Good Measurement (PGM), closed-form subset-sum PGM, and independent Python cross-check agree to `1.388e-16`.
   - Across all `30` `(n, k)` pairs (`n = 8..16, k = 2..12`), `P_PGM(y) <= min(2^{k-n}, 1)` and Holevo bound `chi(k, n) <= min(k, n)` hold with `0` violations; `Omega(1)` single-shot secret recovery strictly requires `k = Omega(n)` (`n = 12, k = 12 -> 0.5961`; `n = 16, k = 8 -> 3.897e-3`, `log_2(1/P) = 8.00 > sqrt(2n) = 5.66`).
3. **Pillar 3 -- Catalytic Multi-D QFT & Dihedral Phase Evaluator (`pillar3_catalytic_qft_dhsp.c`):**
   - On a `4,096`-byte SplitMix64 catalytic tape (`seed 0x202612170000cafe`), bit-exact C99 FIPS 180-4 SHA-256 equals Python `hashlib.sha256` (`35258444cb37c882b1765151b5f2be1646a85665ff08f2fa63c44dcfecab9bb4`); max amplitude error `6.628e-14`; clean-space compression reaches `32,286.35x` at `(d = 5, q = 13)` (`184 B` clean vs. `5,940,688 B` dense state); kill controls fail cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error audit_wall0_dqs_lwe_and_regev_qft_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
