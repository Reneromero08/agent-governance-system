# C-Wall 4 Strike: Weak ETH Sparse 3-SAT Kikuchi-vs-Algebraic Barrier & Catalytic Audit

MOONSHOT_BRANCH: C-Wall 4 (Weak ETH / Sparse 3-SAT Kikuchi-vs-Algebraic Barrier)
CORE_TARGET: Derive and verify the exact sparse vs semi-sparse Kikuchi conservation law, Family-378 Chebyshev barrier, treewidth/expansion lower bounds, and catalytic K_ell audit
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative complexity-barrier and catalytic scaling audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python frontier audit on **C-Wall 4 (Weak ETH: `2^{O(n^{1-eps})}` 3-SAT)**. All `13/13` audit checks pass; **C-Wall 4 remains `OPEN`** (no benchmarked model reaches `2^{O(n^{1-eps})}` on sparse 3-SAT at `m = 4.26n`).

1. **Exact Kikuchi Space-Time Conservation Law (`k = 3` and General `k`):**
   - *Bipartite Kikuchi `B_ell` (`V_ell x V_{ell-1}`):* `d_L = Theta(m * ell^2 / n^2)`, `d_R = Theta(m * ell / n)`, `d_L * d_R = Theta(ell^3 * m^2 / n^3)`; constant 2-step degree forces `ell = Omega(n / m^{2/3}) = Omega(n^{1/3})` at `m = alpha * n`, yet `d_L = Theta(alpha * n^{-1/3}) -> 0` still fails to refute.
   - *Cauchy-Schwarz 4-XOR Paired `K_ell^{CS}` (`V_ell x V_ell`):* `d_CS = Theta(ell^2 * m^2 / n^3)`; constant degree forces `ell = Omega(n^{3/2} / m) = Omega(n^{1/2})` at `m = alpha * n`.
   - *Spectral Refutation Threshold:* `d_CS = Omega(ell * log(n / ell))` yields `ell = tilde_Omega(n * (n / m)^{2/(k-2)})` for general `k` and `ell = tilde_Omega(n^3 / m^2)` for `k = 3`: semi-sparse `m = c * n^{1.5}` needs only `ell = O(log n)`, intermediate `m = n^{1.5 - delta}` is subexponential iff `delta < 1/2`, and sparse `m = alpha * n` (`delta = 1/2`) collapses abruptly to `ell = Omega(n) => 2^{Omega(n)}`.
   - Across `28` C99 Kikuchi runs (`K_2` at `n in {32, 48}`, `K_3` at `n in {16, 22}`), empirical degrees and planted Rayleigh quotients matched exact formulas to `0.00e+00` max error. At `ell = 2, n = 48`: sparse `m = 4.26n` gave `SNR_CS = 1.096, SNR_B = 1.072` (despite full `F_2` rank `48`) vs. semi-sparse `m = 4.0 * n^{1.5}` at `SNR_CS = 3.280, SNR_B = 1.789`.
2. **Family-378 Chebyshev Barrier & Random 3-SAT Treewidth/Expansion:**
   - Exact evaluation of `eps(Q, d) = 1 / T_d((Q + 1) / (Q - 1))` across `Q in {16, 36, 64, 100, 256}` confirms `d / sqrt(Q) >= 1.125` for `eps <= 0.2108` (tight hits at `Q = 64, d = 9` and `Q = 256, d = 18`), locking Family 378 at `2^{O(n / sqrt(log n))}`.
   - On random 3-SAT (`m = 4.26n`, `n = 32..256`), C99 measurements certify monotonically growing minor-min-degree treewidth lower bounds (`MMD+ = 16.10 -> 46.75`), bipartite girth `4.00`, and constant-rate unique-neighbor boundary expansion `|dS|/|S| in [2.63, 2.81]` (5% subsets) and `[2.26, 2.46]` (10% subsets).
3. **Catalytic-Space Sparse 3-SAT Audit (`FIPS 180-4 SHA-256`):**
   - C99 BCKLS14 catalytic `K_ell^{CS}` evaluator on `(Z/2^{32}Z)^N` (`m = 4.26n`, `(n, ell) in {(32, 2), (48, 2), (20, 3)}`) passed `3/3` exact modular agreement and bit-exact SHA-256 tape restoration (NIST `"abc"` exact), with `100%` detection on both `corrupt_tape` and `skip_uncompute` kill controls. Clean workspace compresses to `O(ell * log n)` (`6-7` words vs. `N in {496, 1128, 1140}` dirty words) at `2x` reversible op overhead, confirming catalytic space does not change the sparse `m = 4.26n` time exponent.

## 2. Reproducibility

- `python3 -B -W error audit_wall4_weak_eth_barrier.py` (compiles `wall4_weak_eth_barrier.c` into a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` and runs all 13 checks and kill controls).
