# C-Wall 0 Strike: Kuperberg/Regev Multi-Way Wagner Collation Conservation, BDGL Quantum Lattice Sieving & Regev-2023 d-D QFT, and Catalytic Sieve Evaluator

MOONSHOT_BRANCH: c_wall_0_regev_kuperberg_sieve_leap
CORE_TARGET: dihedral_hsp_kuperberg_regev_lattice_sieve_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic analysis and verification only - does not break DHSP or lattice LWE/SVP

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`, `0.065s`; `audit_wall0_regev_kuperberg_sieve_leap.py` passes all independent checks under `-B -W error` with FIPS 180-4 SHA-256 cross-checks against Python `hashlib.sha256` and both kill controls). **C-Wall 0 remains `OPEN`**:

1. **Pillar 1 -- Kuperberg-1, Regev Poly-Space & Multi-Way Wagner Collation:**
   - **LSB-Bit-Cancellation Conservation Theorem:** For any balanced `k`-list Wagner tree (`k = 2^h`), per-stage bit-cancellation gain `g_k = log_2 k` cancels identically with per-stage list shrinkage `log_2 k`, locking `c*(k) = sqrt(2 log_2(k) / g_k) = sqrt(2) ~= 1.414214` for `k in {2, 4, 8}` (and worse `c*(3) ~= 1.453714` for unbalanced `k = 3`).
   - Exact DP (`n = 16..256`, max C99-vs-Python error `4.99e-7`): at `n = 256`, Kuperberg-1 discard hits `c = 1.9375` (`c_inf = 2.0`), re-pairing hits `c = 1.7606` (`c_inf ~= 1.7804`), coherent `k in {2, 4, 8} -> sqrt(2)`; Regev poly-space uses `265` qubits (`O(n)`) at `log_2 T = 55.14` (`1.218 sqrt(n log_2 n)`). `16/16` live simulations (`n = 12..32`) isolated exact MSB `2^{n-1}` and recovered `s mod 2` with `100%` accuracy.
2. **Pillar 2 -- BDGL Quantum Lattice Sieving & Regev-2023 `d`-D QFT:**
   - Exact Wallis-recurrence spherical-cap `C_d(pi/3)` (`d = 16..64`, Python error `6.08e-12`) recovers exact classical BDGL exponent `(1/2) log_2(3/2) = 0.29248125` (`alpha* = 60.00 deg`) vs. Grover-accelerated `log_2(sqrt(13)/3) = 0.26525736` (`alpha* = arccos(sqrt(3)/4) ~= 64.34 deg`; saturation floor `0.20751875`, quantum exponent ratio `1.1026x`).
   - Exact `d`-D QFT (`d = 2..6`, `q = 7` for `d <= 5`, `q = 5` for `d = 6`, Python naive-DFT error `4.63e-12`): at small noise `sigma / q = 0.05`, dual-lattice visibility stays `P_dual >= 0.80` (`O(d)` samples / `O(d^{3/2})` gates); at smoothing noise `sigma / q = 0.50`, visibility collapses exponentially as `exp(-2 pi d (sigma/q)^2)` down to `1.61e-4` at `d = 6` (`2^{Omega(d)}` cost).
3. **Pillar 3 -- Catalytic-Space Kuperberg-Regev Tree Evaluator (FIPS 180-4 SHA-256):**
   - On a `4,096`-word opaque SplitMix64 tape (`0x20261217cafe0001`), pre/post C99 SHA-256 matches Python `hashlib.sha256` bit-for-bit (`5ead2c43...2a1b`).
   - Across `n = 12, 16, 20`, `100%` exact MSB-isolation vs. reference with `19.4x..41.8x` clean-space compression (`5-6` clean words vs. up to `251` borrowed) under `2^{Theta(sqrt(n))}` time conservation; both kill controls exit non-zero (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error audit_wall0_regev_kuperberg_sieve_leap.py` (pure stdlib; compiles `wall0_regev_kuperberg_sieve_leap.c` inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
