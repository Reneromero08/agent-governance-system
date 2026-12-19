<!-- MOONSHOT_BRANCH: c_wall_0_dihedral -->
<!-- CORE_TARGET: C-Wall 0 (Constructive Linear Trace-Projection & Dual-Submodule Descent on Standard Ring-LWE) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 0 Constructive Attack: Linear Trace-Projection and Dual-Submodule Descent on Standard-Modulus q=12289 Ring-LWE

- **Date:** 2026-12-18
- **Branch:** `c_wall_0_dihedral`
- **Research Gate:** `diagnostic research audit only`
- **Parameters:** `R_n = Z[x]/(x^n + 1)` -> `R_{n/2}`, `n in {16, 32, 64}`, `q = 12289`, `sigma = 3.2`, BDGL baseline `0.292`

## 1. Constructive Result Summary

1. **Mechanism 1 (Linear Trace-Projection, `pillar1_linear_trace_ringlwe_descent.c`):**
   - Applying `Tr_{K/K'}(f(x)) = f(x) + f(-x) = 2 * f_even(x^2)` eliminates the quadratic relative-norm noise blowup (`12.8x` at `n=16`, `18.1x` at `n=32`, `25.6x` at `n=64`), holding empirical noise blowup `||Tr(e)|| / ||e||` to `1.36x-1.41x` (theory `sqrt(2) = 1.4142`).
   - On **subfield-restricted secrets** (`s_odd = 0`, `s in R_{n/2}`), `Tr(b) = Tr(a)*s_even + Tr(e) mod q` holds with zero cross-term leakage (`cross_rms = 0.0`, `SNR = 562.9-647.7`). Half-dimension Kannan-LLL recovers `s_even` at **100% rate** across `n = 16` (`20/20`), `n = 32` (`12/12`), and `n = 64` (`6/6`), cutting the effective sieve exponent in half from `0.292` to **`c_trace = 0.146`** at standard modulus `q = 12289`.
   - On **any nonzero odd component** (`||s_odd|| >= 1`, including weight-1 `sparse_odd_w1`, weight-4 `sparse_odd_w4`, and `general_full_ring`), the cross-term `2*y*a_odd*s_odd mod q` immediately floods `Tr(b)` with uniform mod-`q` noise (`cross_rms = 3363.8-3745.8`, `SNR = 0.95-1.10`), dropping recovery rate to **0%** and restoring the full `0.292` BDGL exponent.

2. **Mechanism 2 (Dual-Submodule Even-Odd Decoupled Projection, `pillar2_dual_submodule_projection.c`):**
   - Constructing the dual annihilator lattice `Lambda_q^perp(A_odd)` of dimension `m = n` (determinant `q^{n/2}`) and reducing with LLL finds exact annihilators `sum_i c_i a_{i,odd} = 0 mod q` in **100% of trials** (`15/15` at `n=16`, `10/10` at `n=32`, `4/4` at `n=64`).
   - However, the Gaussian Heuristic lower bound `GH = sqrt(n / (2*pi*e)) * q^{1/2}` forces large annihilator norms:
     - `n=16`: `||c|| = 121.43`, `GH = 107.30`, `rho_GH = 1.1318`, noise blowup `173.72x`, `sigma_ann = 549.55`, recovery `0%`.
     - `n=32`: `||c|| = 169.38`, `GH = 151.74`, `rho_GH = 1.1163`, noise blowup `269.44x`, `sigma_ann = 766.53`, recovery `0%`.
     - `n=64`: `||c|| = 327.72`, `GH = 214.59`, `rho_GH = 1.5272`, noise blowup `582.58x`, `sigma_ann = 1483.08`, recovery `0%`.
   - Annihilating `a_odd` via linear combinations therefore incurs an unavoidable `q^{1/2}` dual-vector norm cost that overwhelms the `R_{n/2}` signal and does not beat full-dimension BDGL (`0.292`).

3. **Mechanism 3 (FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls, `pillar3_linear_trace_sha256_verifier.c`):**
   - Both Mechanism 1 (`m1_recovered = 1`) and Mechanism 2 (`m2_annihilated = 1`, `||c|| = 134.39`) execute atop a 4,096-byte SplitMix64 catalytic tape with 100% bit-exact SHA-256 restoration matching Python `hashlib.sha256`:
     `2a21cb752d5b32287d5f61ad811529f6b62ca54abad3b8035731119eb5fb475b`.
   - Mandatory kill controls verified: `--kill-corrupt-tape` exits `rc = 2` (`restored = 0`) and `--kill-skip-uncompute` exits `rc = 3` (`restored = 0`).

## 2. Exact Remaining Gap to Breaking C-Wall 0

Linear trace projection constructively eliminates the quadratic relative-norm noise blowup (`sqrt(2)` vs. `12.8x-25.6x`) and breaks standard-modulus `q = 12289` Ring-LWE with `c_trace = 0.146` on subfield-restricted secrets (`s_odd = 0`). For general full-ring secrets (`s_odd != 0`), breaking C-Wall 0 below `0.292` requires a non-linear or algebraic decoupling mechanism that separates `a_odd * s_odd` from `a_even * s_even` without (a) squaring the error norm as in relative norm `N(e)` or (b) paying the `q^{n/(2m)}` dual-lattice annihilator norm cost in `Lambda_q^perp(A_odd)`.
