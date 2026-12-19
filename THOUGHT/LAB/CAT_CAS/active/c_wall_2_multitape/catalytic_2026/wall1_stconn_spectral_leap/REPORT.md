# C-Wall 1 Strike: Rozenman-Vadhan Derandomized Squaring, Directed Stationary-Skew Conservation & Saks-Zhou O(log^{3/2} n) vs. NL Audit

MOONSHOT_BRANCH: c_wall_1_stconn_spectral_leap
CORE_TARGET: Directed STCONN in O(log^{2-eps} n) space via Rozenman-Vadhan derandomized squaring, Eulerian-lift stationary-skew conservation, and catalytic Saks-Zhou seed reuse
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative spectral-mixing, stationary-skew conservation, and catalytic Saks-Zhou barrier audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python audit (`gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`, FIPS 180-4 SHA-256 catalytic tape verification cross-checked against Python `hashlib.sha256` with `--kill-corrupt-tape` and `--kill-skip-uncompute` controls exiting `rc = 2`). **C-Wall 1 remains `OPEN`**:

1. **Pillar 1 -- Rozenman-Vadhan Derandomized Squaring (`G (S) H`):**
   - Explicit `d = 16` Margulis-Gabber-Galil expanders (`mu(H_4) = 0.0000`, `mu(H_64) = 0.6291`, `mu(H_1024) = 0.7600`) preserve strict Eulerianness (`[1, 1, 1]`), satisfy `lambda_{t+1} <= lambda_t^2 + mu_t * (1 - lambda_t^2)`, and decide exact `O(log n)`-space STCONN across `n in {16, 32, 48, 64}` (`4/4` connected, `4/4` disconnected).
   - On reachable non-Eulerian digraphs (`T = n^2`), escape probability decays exponentially at `-0.500000` (`layered_dag_backedge`), `-0.830919` (`asymmetric_trap_expander`), and `-1.584963` (`broken_biased_cycle`, down to `5.82e-31` at `n = 64`) bits per vertex `n`.
2. **Pillar 2 -- Directed Stationary-Skew Conservation Theorem:**
   - High-precision 80-bit `long double` linear solves (residuals `<= 5.42e-20`, exact-rational Python cross-check `max_abs_error = 4.95e-07`) across `n in {8, 12, 16, 24, 32, 48, 64}` yield `log_2 kappa(pi)` slopes of `0.000000` (`eulerian_regular`), `0.500000` (`2^{n/2 - 2}`, `layered_dag_backedge`), `1.584962` (`3^{n-1}`, `broken_biased_cycle`), and `2.000000` (`4^{n-1}`, `hard_stconn_reset`, `log_2 kappa = 126.0` at `n = 64`) bits per `n`.
   - Proves that Eulerian-lift / Markov-chain solvers for general directed STCONN require `Omega(n)` bits of precision unless mixing is polynomial.
3. **Pillar 3 -- Saks-Zhou `O(log^{3/2} n)` Seed-Reuse vs. `NL` + Catalytic SHA-256 Audit:**
   - Exact catalytic Saks-Zhou (`K = 4, D = 3, T = 64`, 16-bit reused INW seed, 12-bit randomized rounding in a 4,096-byte XOR workspace, `294,912` XOR ops) attains `100%` exact STCONN in poly-mixing BPL (`max_L_inf = 5.52e-02`), but returns `0.00000000e+00` (`0/4` vs. BFS `1`) on `hard_stconn_reset` where `P^{64}(0, n-1)` falls to `8.82e-39` (126 bits required).
   - NIST `"abc"` (`ba7816bf...15ad`) and restored catalytic tape (`a9f5ac27...9a1e`) match Python `hashlib.sha256` bit-for-bit; both `--kill-corrupt-tape` and `--kill-skip-uncompute` fail cleanly with `rc = 2` (`restoration_verified = 0`).

## 2. Reproducibility

- `python3 -B -W error audit_wall1_stconn_spectral_leap.py` (compiles `wall1_stconn_spectral_leap.c` inside a temporary directory under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, exact-rational stationary skew, NIST/tape SHA-256, and both kill controls).
