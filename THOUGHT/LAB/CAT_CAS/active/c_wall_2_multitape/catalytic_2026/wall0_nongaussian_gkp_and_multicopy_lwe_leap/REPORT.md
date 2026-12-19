# C-Wall 0 Archive Audit: Non-Gaussian GKP / Modular Comb-State Lattice Decoding & Adaptive Multi-Copy Coherent Collimation

MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: C-Wall 0 (Non-Gaussian GKP Comb-State Decoding & Adaptive Multi-Copy LWE)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 non-Gaussian GKP lattice decoding, adaptive multi-copy collimation, and catalytic verifier audit only

## 1. Executive Summary

Archive of the verified three-pillar C99 + pure-stdlib Python audit (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `verify_wall0_nongaussian_gkp_and_multicopy_lwe_leap.py` passes under `-B -W error`). **C-Wall 0 remains `OPEN`**:

1. **Pillar 1 -- GKP Aliasing / Modular-Ambiguity Conservation (`pillar1_nongaussian_gkp_lattice.c`, 63 configs):**
   - Python `cmath` naive DFT cross-check max error `6.487e-16` (`d = 2, q = 7`) and `6.157e-16` (`d = 3, q = 7`); Maassen-Uffink holds across all 63 configs (`min excess +0.851503 bits`).
   - Narrowing GKP comb peak width sharpens dual comb peaks (`6283.88` vs. Gaussian `799.37` at `d = 4, q = 13`) strictly at the cost of `m^d`-fold dual aliasing (`P_alias` up to `0.757038`), collapsing `P_short` from `0.9707` to `0.0315`. Cubic/quartic phases strictly degrade `P_short` on `100%` of grids.
2. **Pillar 2 -- Multi-Copy Coherent Sample-Complexity Conservation (`pillar2_adaptive_multicopy_lwe.c`, 39 configs):**
   - Python `cmath` cross-check max error `9.437e-16`. Holevo per copy obeys `chi_k / k <= chi_1 < 1` bit/copy and joint PGM obeys `P_rec^{(k)} <= 2^k / M` everywhere (max ratio `0.999512`).
   - Exact coherent sum-register collimation lifts LSB visibility to `1.0` strictly at survival cost `P_surv = P(sum = c) / 2^{k-1}` (`N_eff = 12,288` copies at `n = 10, k = 3`).
3. **Pillar 3 -- Catalytic GKP / Multi-Copy Verifier (`pillar3_catalytic_gkp_multicopy.c`):**
   - Bit-exact C99 FIPS 180-4 SHA-256 = Python `hashlib.sha256` (`f857e6e6a1b5ffa6447a368dc7263a3e054eb462093a3c9bad5ad531c0fb1c68`); max error `9.936e-15` (GKP) / `0.0` (multi-copy); clean-space compression `3,570.12x` (GKP) and `2,929.33x` (multi-copy); kill controls `rc = 2, 3`.

## 2. Reproducibility

- `python3 -B -W error verify_wall0_nongaussian_gkp_and_multicopy_lwe_leap.py`
