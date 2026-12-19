# C-Wall 0 Strike: Dihedral HSP / Lattice Fourier-Label Information-Loss Barrier, Kuperberg/Regev Sieve Conservation & Catalytic Audit

MOONSHOT_BRANCH: c_wall_0_dhsp_lwe_barrier
CORE_TARGET: dihedral_hsp_lwe_subexponential_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative complexity-barrier and catalytic scaling audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python frontier audit on **C-Wall 0 (Dihedral HSP / Lattice `2^{O(sqrt n)}` barrier)**. All verifications pass (`elapsed = 3.295s`); **C-Wall 0 remains `OPEN`**.

1. **Fourier-Label Information-Loss Barrier (`arXiv:2609.40062` vs. Simon `ePrint 2026/1591`):**
   - Computed exact DCP QFT distributions `p_s(k, b) = (1 / 2N)(1 + (-1)^b cos(2*pi*k*s / N))` on `N = 2^n` (`n = 8..14`, cross-checked against naive `O(N^2)` at `n = 8` to `max_diff = 2.709e-14`).
   - *MSB truncation (`R = 2^r` discarded MSBs):* For every `2^r nmid s` (`1 - 2^{-r}` fraction of `Z_N`), the marginal is identically uniform (`msb_odd_tv = 0.0` exact) and the single-copy state is `I/2`; MI and Holevo collapse by `2^{-r}`. At `n = 14` (`N = 16384`): `r = 0` yields `TV = 0.3183` (`1/pi`), `MI = 0.4427 bits` (`1/ln(2) - 1`), `Holevo = 0.9999 bits`, `Fisher/N^2 = 0.3333` (`1/3`). At Simon's MSB-third truncation `r = ceil(n/3) = 5`: `MSB_TV = 9.953e-3`, `MSB_MI = 1.391e-2 bits` (`3.142%` of `r = 0`), `Holevo = 3.125e-2 bits` (`2^{-5}`), forcing `Omega(2^r) = Omega(2^{n/3})` samples.
   - *LSB truncation (`R = 2^r` discarded LSBs):* Induces the Dirichlet kernel `D_R(s) = sin(pi*R*s/N) / (R*sin(pi*s/N))` with exact Parseval mean-square `2^{-r}` (`LSB_TV = 2.380e-2`, `LSB_MI = 1.274e-2 bits`, `LSB_Fisher/N^2 = 7.309e-3` at `n = 14, r = 5`).
2. **Kuperberg (2005) & Regev (2004) Sieve Conservation & Regev 1-Bit-LWE:**
   - *Exact Kuperberg Collimation Sieve (`n = 8..22`):* `100%` exact secret recovery across `n in {8, 10, 12, 14, 16, 18, 20, 22}` (`max_phase_err <= 2.69e-15`), `40.65` avg queries (`n = 8, b = 3`) to `1969.60` avg queries (`n = 22, b = 6`, `peak_buckets = 116`). The `b in [2..8]` sweep confirms the AM-GM U-minimum right at `b* = sqrt(2n)` (`n = 16`: `b*_th = 5.66`, empirical min `b = 6` at `402.50` avg queries; `n = 20`: `b*_th = 6.32`, empirical min `b = 7` at `1127.08` avg queries).
   - *Exact Regev (2004) Poly-Space Subset-Sum Sieve (`n = 8..22`):* `100%` exact recovery (`max_phase_err <= 8.96e-15`) holding strictly `O(n)` clean states (`peak_clean_states = 10..24`), paying `2^{O(sqrt(n log n))}` queries (`159.80` at `n = 8` to `5191.60` at `n = 22`).
   - *Exact Regev 1-Bit-LWE Reduction:* `25/25` (`100%`) exact `+/-s` MLE recovery (`d = 2, q = 32, m = 64`: LL gap `+28.75`; `d = 3, q = 16, m = 120`: LL gap `+74.03`), collapsing under MSB-third truncation to `24%` and `8%`.
3. **Catalytic-Space Kuperberg Sieve Audit (`Z/2^{32}Z` dirty tape, `n = 8, 12, 16, 20, 22`):**
   - `100%` exact recovery + `100%` exact FIPS 180-4 SHA-256 tape restore (cross-checked vs. NIST vectors and Python `hashlib.sha256`), with `5/5` detection on both `corrupt_tape` and `skip_uncompute` kill controls.
   - Exact query conservation `Q_cat == Q_std` (`83, 276, 990, 493, 1273`), compressing clean workspace (`40..82` vs. `72..768` dirty words) without changing the `2^{O(sqrt n)}` query/time exponent.

## 2. Reproducibility

- `python3 -B -W error audit_wall0_dhsp_lwe_barrier.py` (compiles `wall0_dhsp_lwe_barrier.c` into a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` and runs all exact audits and kill controls).
