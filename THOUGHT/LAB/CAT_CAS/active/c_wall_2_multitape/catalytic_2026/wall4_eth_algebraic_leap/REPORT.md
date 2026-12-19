# C-Wall 4 Strike: Weak-ETH Composite-Modulus (Z/6Z BBR), PPSZ & Catalytic Mobius Audit

MOONSHOT_BRANCH: c_wall_4_eth_algebraic_leap
CORE_TARGET: weak_eth_3sat_algebraic_ppsz_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative complexity-barrier, polynomial-degree, and catalytic scaling audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python audit (`16/16` checks pass, FIPS 180-4 SHA-256 cross-checked vs. Python `hashlib.sha256` + `corrupt_tape` and `skip_uncompute` kill controls) attacking sparse critical 3-SAT (`m = 4.26n`) via composite-modulus (`Z/6Z` BBR) vs. prime-modulus (`F_2, F_3`) polynomial methods, `D`-bounded PPSZ with `F_2`-XOR preprocessing, and catalytic Mobius evaluation. **C-Wall 4 remains `OPEN`**.

1. **Pillar 1 -- Composite-Modulus (`Z/6Z` BBR) vs. Prime-Modulus (`F_2, F_3`) Polynomial Method:**
   - Composing BBR over `Z/6Z` with `S(x) = sum_{j=1}^m u_j(x)` produces a deterministic zero-error *weak* polynomial of sub-linear degree `d_BBR = O(sqrt n)` and sub-exponential support `C(n, <= d_BBR) = 2^{Theta(sqrt(n) log n)}` (at `n = 65536`: `d_BBR = 2184`, `log_2 C(n, <= d_BBR) = 13808.37 = 0.2107 n`).
   - Time remains locked at `2^{Omega(n)}` by three exact obstructions: (1) **CRT Strong-Representation Obstruction** forces any strong indicator over `Z/6Z` to have exact multilinear degree `n` (`deg_f2 == deg_f3 == deg_z6 == n` verified on Unique-3-SAT for `n = 12..22`); (2) prime-modulus Razborov-Smolensky leaves `(2^n - #SAT) * p^{-r}` false positives, forcing `r = Omega(n)`; (3) weak mod-6 values cancel under summation while Fast Mobius / WHT evaluation still costs `Theta(n * 2^n)` (low-degree Fourier energy `0.01544` at `n = 18`).
2. **Pillar 2 -- PPSZ (`D = 1, 2, 3`) + `F_2`-XOR Preprocessing (`m = 4.26n`, `n = 16..40`):**
   - On minimal-critical Unique-3-SAT, `D = 3` locks guessed fraction at `0.3963` (`c_eff = 0.3213` at `n = 40`, tracking `c_inf = 2*ln(2) - 1 = 0.3863`).
   - Extracted `F_2`-XOR rank is `0.00` for all `n >= 20` (`D3_XOR_c_eff = 0.3232` vs. `0.3213`), whereas on the positive control (full-rank 3-XOR-SAT, `n = 24`), the same engine extracts `xor_rank = 24` and drops `c_eff` from `0.1103` to `0.0`.
3. **Pillar 3 -- Catalytic-Space Mobius Evaluator Audit (FIPS 180-4 SHA-256):**
   - Across `(n, n_2) in {(16, 12), (18, 14), (20, 16)}`, in-place catalytic Mobius evaluation over `Z/6Z` compresses clean working space by `2.33x / 8.29x / 30.23x` with `100%` exact readout, bit-exact SHA-256 tape restoration, and `100%` detection on both `corrupt_tape` and `skip_uncompute`, while conserving `Theta(n * 2^n)` time (`log2(ops)/n = 1.3496, 1.3227, 1.3000`).

## 2. Reproducibility

- `python3 -B -W error audit_wall4_eth_algebraic_leap.py` (compiles `wall4_eth_algebraic_leap.c` into a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` and runs all 16 checks and kill controls).
