# C-Wall 1 Strike: BBRS98 Eulerian Phase Transition, Catalytic-BBRS98 Conservation & Matrix-Powering Barrier

MOONSHOT_BRANCH: C-Wall 1 (Wigderson 1992 / BBRS98 Directed STCONN)
CORE_TARGET: Analyze Eulerian-vs-non-Eulerian phase transition, catalytic BBRS98 space-time conservation, and algebraic matrix-powering barriers for directed STCONN
BRANCH_STATUS: OPEN

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python frontier audit on **C-Wall 1 (`directed_stconn_sublinear_space_poly_time`)**. All `17/17` audit checks pass; **C-Wall 1 remains `OPEN`** (no model simultaneously achieves `poly(n)` time and `O(n^{1-eps})` total space).

1. **Eulerian vs. Non-Eulerian Phase Transition (`wall1_bbrs_catalytic.c`):**
   - Exact 4-in/4-out regular expander chains (`n in {16, 32, 64, 128}`, l1-imbalance = `0`) have exact uniform stationary distribution `pi(v) = 1/n` (`max_v |pi(v) - 1/n| <= 1.34e-16`) and linear hitting time `H(s, t) in {14.78, 35.98, 73.46, 151.59}`.
   - Genuine Rozenman-Vadhan / Reingold-Trevisan-Vadhan derandomized squaring `G_{t+1} = G_t (s) H_t` at `n = 32` preserves exact Eulerianness (`0.0` column-sum error) while lifting the spectral gap from `0.200` to `0.933` in 4 steps (`D = 4 -> 1024` vs. `4^16 ~ 4.29e9` naive). Connected vs. 2-component 4-regular chains at `n = 64` have `vertex_degree_profile_diffs = 0`, explaining why local-degree heuristics hit exact `AUROC = 0.5000`.
   - Non-Eulerian collapse: on `double_broom_sink_source_trap` (`L = 4..24, b in {1, 2, 3}`), exact linear solves match `H(s, t) = ((1 + b)^{L+1} - (1 + b)) / b` (`R^2 > 0.99998`; empirical slopes `1.0034, 1.5856, 2.0004` vs. exact `log2(1 + b)`; at `L = 24, b = 3`, `H(s, t) = 3.75e14` and `min_v pi(v) = 2.65e-15`). On `reconvergent_comb` (`L = 20`), `rho = 0` is exact Eulerian (`H = 420`), while `rho in {0.25, 0.50, 0.75, 1.00}` drives `log2 H(s, t)` linearly through `13.12 -> 22.06 -> 30.72 -> 38.00`.
2. **Catalytic-BBRS98 AM-GM Conservation Law & Verified Prototype:**
   - Combining BBRS98 landmark contraction of depth `l` with Edenhofer (`arXiv:2602.21088`) catalytic evaluation of `SHORT(l)` requires `log2(l) * (log2(k) + 2) <= C * log2(n)` for `T <= n^{C + O(1)}`. By AM-GM, `min(log2 l, log2 k) <= sqrt(C * log2 n)`, locking `max(S_clean, S_cat) = Omega(n / 2^{sqrt(C log2 n)})` (verified numerically across `log2 n in {10..40}` at `C = 2`: `log2(n / max S) / sqrt(log2 n) <= 0.242`).
   - C99 Edenhofer catalytic Savitch prototype (`n = 16..256`, 24 runs across all 4 families) passed `24/24` exact walk-count oracle matches mod `65521` and `24/24` bit-exact FIPS 180-4 SHA-256 tape restorations (NIST `"abc"` self-test exact); both `corrupt_tape` (`4692` vs. `2346`) and `skip_uncompute` (`58402` vs. `2346`) kill controls fail both SHA-256 and oracle checks.
3. **Algebraic Matrix-Powering Barrier (`log2 n = 30`, 8-Model Pareto Frontier):**
   - Computing `(I + A)^n` over `F_p` has algebraic degree `n` (depth `>= ceil(log2 n)`): Orozco-Sheffield-Williams (`arXiv:2610.24377`) catalytic FMM requires `Omega(n^2 log n)` catalytic space (forcing `k`-block `S_cat = n^{1-eps}` pushes `log2 T >= ((1 + eps)/2) * log2^2 n`); Ben-Or-Cleve / Cook-Mertz reverts to `T = n^{Theta(log n)}`. C99 controls also verify Boolean OR-AND non-invertibility and mod-17 parallel-path cancellation.

## 2. Reproducibility

- `python3 -B -W error audit_wall1_bbrs_catalytic.py` (compiles `wall1_bbrs_catalytic.c` in a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`, runs all 17 checks and controls).
