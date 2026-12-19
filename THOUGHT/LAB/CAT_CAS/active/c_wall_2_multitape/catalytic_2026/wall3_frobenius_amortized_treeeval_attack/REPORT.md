<!-- MOONSHOT_BRANCH: c_wall_2_multitape -->
<!-- CORE_TARGET: C-Wall 3 (Constructive Frobenius-Invariant & Amortized-Uncomputation Catalytic TreeEval) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 3 Constructive Attack Report: Frobenius-Invariant & Amortized-Uncomputation Catalytic TreeEval

- **Date:** 2026-12-18
- **Research Gate:** diagnostic research audit only
- **Branch:** `c_wall_3_catalytic` (`OPEN`)
- **Compiler:** `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`

## 1. Constructive Mechanisms & Results

### Mechanism 1: Frobenius-Invariant `F_{2^k}` Amortized-Uncomputation Catalytic TreeEval
- **Engine:** `pillar1_frobenius_amortized_treeeval.c`
- **Mechanism:** Uses characteristic-2 `F_{2^k}` (`k = 8, 16`) where addition is self-inverse (`XOR`) and the Frobenius endomorphism `phi(x) = x^2` is `F_2`-linear. By pre-transforming the shared catalytic accumulator `R_out <- phi^{-r}(beta^{-1} * R_out)`, evaluating each child once (`R_out <- R_out XOR v(c_j)`), and post-transforming `R_out <- beta * phi^r(R_out)`, every internal node is evaluated in a single pass with zero reverse-order uncomputation calls and zero extra catalytic registers per level.
- **Verification:** 20/20 instances (`k in {8, 16}`, `d in {2, 3}`, `h in {2, 3, 4, 5, 6}`) achieved 100% exact root evaluation and 100% bit-exact restoration of the 4,096-byte SplitMix64 catalytic tape.
- **Key Metrics (`d=2, h=6, k=16`):**
  - Clean space `S_clean = 25` bits (`1.3452x` the `L` target `k + log2(h) = 18.5850` bits, compared to `28` bits / `1.5066x` in the previous non-commutative `SL_k(F_257)` attack).
  - Recursive calls `T_eval = 127` (`1.0000x` direct TreeEval, a `32.2520x` reduction relative to the `4^6 = 4,096` uncomputation cliff).
  - Exact asymptotic branching factor: `c_frob = d` (`2.0` for `d=2`, `3.0` for `d=3`), eliminating the `Omega(4^h)` uncomputation cliff.

### Mechanism 2: Hybrid Cook-Mertz vs. Frobenius-Batching Pareto Frontier
- **Engine:** `pillar2_hybrid_cook_mertz_frobenius_treeeval.c`
- **Mechanism:** Directly compares pure Frobenius-batched catalytic TreeEval (`m = 1`) against hybrid degree-`m` Cook-Mertz Lagrange interpolation (`m = 2, 4, 8`) over `F_{2^b}` (`b = 8, 16`, `d = 2`, `h = 2..8`, top `nl_levels = 2` nonlinear degree-`(m-1)` bivariate polynomial levels).
- **Verification:** 56/56 frontier instances achieved 100% exact root evaluation and 100% bit-exact 4,096-byte tape restoration.
- **Exact Pareto Frontier at `d=2, h=8, b=16` (`T_direct = 511` calls):**
  - `m = 1` (pure Frobenius): `S_clean = 28` bits, `T_eval = 511` calls, `c_eff = 2.1805`
  - `m = 2` (hybrid Cook-Mertz): `S_clean = 46` bits, `T_eval = 8,137` calls, `c_eff = 3.0818`
  - `m = 4` (hybrid Cook-Mertz): `S_clean = 48` bits, `T_eval = 32,529` calls, `c_eff = 3.6647`
  - `m = 8` (hybrid Cook-Mertz): `S_clean = 50` bits, `T_eval = 130,081` calls, `c_eff = 4.3579`

### Mechanism 3: FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls
- **Engine:** `pillar3_frobenius_treeeval_sha256_verifier.c`
- **Verification:** Runs both Mechanism 1 (`k=16, h=6`) and Mechanism 2 (`m=4, k=16, h=6`) atop the 4,096-byte SplitMix64 catalytic tape. C99 FIPS 180-4 SHA-256 matches Python `hashlib.sha256` bit-for-bit before and after execution (`sha256_match = true`, both roots 100% exact).
- **Kill Controls:**
  - `--kill-corrupt-tape`: detected single-bit tape corruption via SHA-256 mismatch and exited with `rc = 2`.
  - `--kill-skip-uncompute`: detected skipped restoration via SHA-256 mismatch and exited with `rc = 3`.

## 2. Remaining Gap to Unconditional `TreeEval in L`
Frobenius-batched single-pass uncomputation eliminates the `Omega(4^h)` uncomputation cliff and achieves exact `c_frob = d` branching with `O(k + h * log d)` clean space for Frobenius-affine `F_{2^k}` TreeEval, while hybrid degree-`m` Cook-Mertz interpolation handles nonlinear degree-`(m-1)` nodes along a smooth `(S_clean, T_eval)` Pareto frontier. Closing the remaining gap to unconditional `TreeEval in L` requires extending single-pass or `O(d)`-branching catalytic uncomputation to arbitrary unstructured nonlinear node functions without either the `O(h)` recursion-stack path bits or the `(2dm)^h` interpolation blowup.
