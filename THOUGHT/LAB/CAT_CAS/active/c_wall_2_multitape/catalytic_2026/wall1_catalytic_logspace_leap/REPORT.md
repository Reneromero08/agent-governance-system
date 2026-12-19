# C-Wall 1 Strike: End-to-End Catalytic Logspace (NL <= CL) Directed STCONN Solver, De-Catalyzation Conservation & Krylov/MVV87 Audit

MOONSHOT_BRANCH: c_wall_1_catalytic_logspace_leap
CORE_TARGET: Non-spectral directed STCONN via BCKLS14 catalytic logspace (NL <= CL), de-catalyzation space-time conservation, and algebraic Parity-L / Krylov minimal-polynomial compression
BRANCH_STATUS: OPEN
Research-Gate: diagnostic empirical, algebraic, and C99 catalytic logspace simulation audit only; no claim of proving NL subset DSPACE(log^{2-eps} n) or beating Savitch's O(log^2 n) clean-space barrier

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall1_catalytic_logspace_leap.py` passes all checks under `-B -W error` with FIPS 180-4 SHA-256 cross-checks against Python `hashlib.sha256` and both kill controls). **C-Wall 1 remains `OPEN`**:

1. **Pillar 1 -- End-to-End C99 Catalytic Logspace (`NL <= CL`) STCONN Solver (FIPS 180-4 SHA-256 Verified):**
   - Implemented BCKLS14-style 8-step reversible transparent-register iterated matrix powering computing `(I + A)^n_{s,t} mod p` over 3 distinct 31-bit primes (`p_1 p_2 p_3 > 2^{92} > 5^{32}`) atop an opaque SplitMix64 catalytic tape.
   - Achieved `30/30` (`100%`) exact STCONN agreement vs. BFS and `30/30` exact 3-prime field agreement across all 6 digraph families (`n in {8, 12, 16, 24, 32}`, `1,072,334,304` `F_p` ring ops), overturning the `0/4` spectral/Saks-Zhou collapse on `hard_stconn_reset` (exact `(I + A)^n_{0, n-1} = n + 1` verified at every size).
   - NIST `"abc"` and canonical `n = 32` tape (`10,241` registers, digest `09bdb0bb...3716`) match Python `hashlib.sha256` bit-for-bit; both `--kill-corrupt-tape` (`rc = 2`) and `--kill-skip-uncompute` (`rc = 3`) fail cleanly.
2. **Pillar 2 -- De-Catalyzation Space-Time Conservation Law (`CL` vs. Savitch):**
   - `9/9` live block-tiled runs on `hard_stconn_reset` (`n = 8, 12, 16`) match exact `(I + A)^n_{0, n-1} mod p` with bit-exact SHA-256 restoration.
   - Verified the **De-Catalyzation Conservation Law** across all `42` `(n, regime)` configurations (`n = 8..64`, minimum gap `0.0000`): `S_{clean,stack} + (3/2) * L * log_2(R_cat / (2L)) >= 3 * L * log_2 n = Theta(log^2 n)` (`L = ceil(log_2 n)`). At `n = 64`, shrinking catalytic tape from `1.57M` bits (`S_clean = 80` bits, `log_2 T = 32.0`) to `polylog` (`b = 6`, `S_clean = 142.3` bits, `log_2 T = 42.5`) drives clean space back to `Omega(log^2 n)` and time to `n^{Omega((1 - alpha/2) log n)}` (matching Savitch `126` bits, `log_2 T = 42.0`).
3. **Pillar 3 -- Algebraic `Mod_2 L` (MVV87 Isolation) & Krylov / Berlekamp-Massey Barrier:**
   - Exact minimal-polynomial degrees reach `d_min_F2(A) = d_min_Fp(A) = n` (`64/64`) on `hard_stconn_reset` and `broken_biased_cycle` (`64/64` over `F_p` on random sparse digraphs; `bm_deg_fp == d_min_fp` across all 4 families at `n = 64`), blocking low-degree Krylov compression.
   - On `layered_dag_backedge`, unweighted shortest-path parity collapses to `0 mod 2` (`7/7` sizes); MVV87 randomized weighting restores `96.0%..100%` unique minimum-weight path isolation at cost `|E| ceil(log_2(2|E|)) = Theta(m log n)` bits (`2,286` bits at `n = 64`, `63.5x` Savitch's `log_2^2 n`).

## 2. Reproducibility

- `python3 -B -W error audit_wall1_catalytic_logspace_leap.py` (pure stdlib; compiles `wall1_catalytic_logspace_leap.c` inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
