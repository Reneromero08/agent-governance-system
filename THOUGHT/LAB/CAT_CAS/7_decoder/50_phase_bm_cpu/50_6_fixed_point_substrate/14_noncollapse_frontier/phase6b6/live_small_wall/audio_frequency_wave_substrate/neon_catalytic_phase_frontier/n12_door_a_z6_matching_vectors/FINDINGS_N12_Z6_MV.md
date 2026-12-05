# Stage N12-A Findings: Composite-Ring Z_6 Matching-Vector and Nonlinear-Shear TreeEval Catalysis (Door A Master-Key Probe)

## 1. Executive Summary & Honest Master-Key Verdict

Stage N12-A tested the Door A Master-Key hypothesis from Blueprint `#91`: whether abandoning fields (`Q`, `F_p`, `F_2`) for composite, nilpotent, or non-commutative rings (`Z_6`, `Z_4`, `Z_8`, `Z_10`, `Z_12`, `Z_15`, `M_2(F_2)`, `F_2[S_3]`, plus non-abelian multiplicative groups `S_3`, `D_4`, `A_4`) and introducing **nonlinear polynomial or CRT-coupling shears** (`R_i <- R_i + p(R_{!=i})`) strictly compresses the Matching-Vector register dimension `h_nl(s) < h_lin(s)` at fixed `O(1)` child calls (`t = 3, 4` 1-block; `(t_y, t_z) = (2, 2), (3, 3), (9, 9)` 2-block).

### Headline Verdict

- **Primary Master-Key Question (Nonlinear Composite-Ring MV Compression `h_nl(s) < h_lin(s)`):** **`KILL`**. Across ALL tested rings, shear families, and regimes (100% exhaustive `S_6 x S_6` on `Z_6`, all 35 nonzero `Z_6` polynomial shears + 25 CRT-coupling shears on `Z_6^2`, genuine mod-2 and mod-3 quadratic shears `W += c * X_1 * X_2 mod 6` on `Z_6^3`, nilpotent `Z_4^2`, and non-commutative `M_2(F_2)` / `F_2[S_3]`), nonlinear shears achieved **ZERO compressions (`0` beats of `h_lin`)** and consistently degraded MV capacity (`N_nl <= N_lin`). Five exact algebraic obstruction theorems (formally proved in **zero-Mathlib Lean 4.35.0** and sequentially verified with `leanchecker`) plus the **Dual Fourier-Mode-Mixing Kernel Collapse** mechanism completely explain why.
- **Phase 1 Field-Wall Break (Linear `G0_AFFINE` Matching-Vector Catalysis):** **`PASS`** (exhaustively verified, `FAIL = 0`). Using linear `G0_AFFINE` Matching-Vector shifts over `Z_6^h` (with `O(1)` = 6 bits of clean free-space ratio normalization `B * A^{-1} mod 7` as required by our Average-Preservation Obstruction), we explicitly constructed and exhaustively verified:
  - 1-block **`t = 3`** `AND_2, AND_3, AND_4` (up to `746,496` state-input pairs, `FAIL = 0`), literally breaking N11-C's `t = Theta(s)` field wall;
  - 1-block TRUE COMPOSITE **`t = 4`** (`S = {1, 3, 4}`, `h_lin = 2, 3, 4` for `s = 2, 3, 4`, strictly beating both `F_2` (`h = 16`) and `F_3` (`h = 6`) at `s = 4`);
  - 2-block **`(t_y, t_z) = (3, 3)`** Universal `b = 2` (all 16 monomials spanning all `65,536` `b = 2` TreeEval tables on one trajectory, `746,496` pairs, `FAIL = 0`; note: `S = {2, 4}` is a pure `Z_3` field construction embedded in `Z_6` with zero `Z_2` contribution) and `b = 3` `AND_33` (`(3, 3)` calls independent of degree `d = 6`!), plus TRUE COMPOSITE 2-block diagonal lifts over **`Z_12`** (`331,776` pairs, `FAIL = 0`) and **`Z_15`** (`810,000` pairs, `FAIL = 0`) at `(9, 9)`.
- **Genuine Secondary Positive Spin-Off (Nilpotent `Z_{2^k}` Carry Catalysis in Strict Passive Model I -- still `Theta(b)` calls):**
  - Abandoning XOR (`F_2`) for nilpotent carry addition (`Z_{2^k}`, `2^k = 0`) in strict passive `G0_AFFINE` (ZERO nonlinear shears, `O in F_2`, ZERO clean free space) compresses `AND_s` (`t = s + 1`) from `O(s)` work bits over `F_2` down to **`ceil(log_2(s + 2)) = O(log s)` work bits** (`AND_2`: `2.0` work bits on `Z_4` vs `4.0` on `F_2`; `AND_3`: `3.0` work bits on `Z_8` vs `6.0` on `F_2`; `AND_4..AND_6`: `4.0` work bits on `Z_16`!).
  - For 2-block `AND_22` (`b = 2`, degree 4), **`Z_4^2` (`h = 2`, `4.0` work bits, `r = 5.0` total bits, `G0_AFFINE`, ZERO shears)** achieves **`(t_y, t_z) = (4, 4)`** (exhaustively verified over all `512` states, `FAIL = 0`) -- strictly beating Stage N11-C's `F_2` record (`6` total bits with quadratic shears at `(4, 4)`) and Cook-Mertz `F_7` (`15` bits at `(5, 5)`).
  - For 2-block `AND_33` (`b = 3`, degree 6), **`Z_8^2` (`h = 2`, `6.0` work bits, `r = 7.0` total bits, `G0_AFFINE`, ZERO shears)** achieves **`(t_y, t_z) = (7, 7)`** (`8,192` states, `FAIL = 0`), matching Cook-Mertz `F_11` (`28` bits at `(7, 7)`) with **4x fewer bits**.
  - However, nilpotent `Z_{2^k}` still obeys `t = Theta(b)` unconditionally (Theorem 4), is not universal on 2 registers for asymmetric tables, and fails `AND_22` at `(3, 3)` even with `Z_4`-polynomial quadratic shears.

---

## 2. Exact Model Anatomy: Strict Passive `RP^pass_R` (Model I) vs. HPR26 Matching-Vector Catalysis (Model II)

A central conceptual discovery of Stage N12-A is why a naive passive register program `O <- O + F_k(R)` over `Z_6^h` **cannot** directly implement Henzinger-Pyne-Ragavan (2026) (`arXiv:2602.14320`), and what exact architectural ingredients make Matching-Vector catalysis break the `t = Theta(b)` field wall.

| Feature | Model I: Strict Passive `RP^pass_R` (N11-C / Vinciguerra Def. 2.2) | Model II: HPR26 / Efremenko Matching-Vector Catalysis |
|---|---|---|
| Work registers `R` | `R in G` (`Z_m^h`, `F_2^w`, `M_2(F_2)^h`, `S_3`, ...) | `R in Z_m^h` (arbitrary catalytic initial state `R_0`) |
| Input access per call | Linear/homomorphic `R <- R + A_k x` (`x in {0,1}^s` raw bits) | Nonlinear MV shift `R <- R + delta_j v_x mod m` (`v_x in Z_m^h`) |
| Output update `O` | Strictly passive additive `O <- O + F_k(R)` in `A`, **0** clean bits | Accumulate `A_acc = gamma^{<u_x, R_0>} in F_q^*`, `B_acc = P(x) * A_acc`, divide `P(x) = B_acc * A_acc^{-1}` using **`2 ceil(log_2 q) = O(1)` clean bits** (`6` bits for `F_7`), update `O <- O + P(x)` in `F_q`, `F_2`, or `Z_m` |
| Exact call scaling for `P(y, z)` | **`t_y, t_z = Theta(b)`** (proved unconditional for `G0_AFFINE` over ALL abelian `G` by Theorem 4) | **`t_y, t_z = O(1)`** independent of `b` (`(3, 3)` over `Z_6`, `(9, 9)` true composite diagonal over `Z_12`, `Z_15`) |
| Exact evaluation complexity per call | Truth-table / polynomial `F_k(R)` (`<= O(2^w)` or `O(poly(b))`) | Codeword evaluation `sum_{a in [N]} P(a) gamma^{<u_a, R>}` takes `O(N * h) = O(2^s * h)` ops (`poly(n)` in TreeEval where `n >= 2^H * 2^{2b}`!) |

### Three Structural Reasons Model II Needs Exactly These Ingredients (All Formally Proved in Lean 4.35.0)

1. **Why `Z_6^h -> F_7` cannot be purely passive additive (Theorem 2 -- Average-Preservation Obstruction):**
   If `O in F_7` is updated solely by `O <- O + F_k(R^{(k)}) mod 7` with arbitrary bijections `phi_{k, x}: Z_6^h -> Z_6^h`, summing over all `R_0 in Z_6^h` gives `6^h * P(x) = sum_k sum_R F_k(R) = const mod 7`. Since `6^h = (-1)^h != 0 mod 7` for ALL `h >= 0`, `P(x)` MUST be constant! That is why HPR26 outputs the character-modulated quantity `alpha * P(x)` (`alpha = gamma^{<u_x, R_0>} in F_7^*`, whose average over `R_0` is 0!) and divides out the single `O(1)`-bit scalar `alpha`.
2. **Why `Z_6^h -> F_2` / `Z_6` pure polynomial shears collapse completely (Theorem 3 -- CRT-Marginal Collapse):**
   By the Chinese Remainder Theorem, `Z_6[R_1, ..., R_h] ~= Z_2[R_1, ..., R_h] x Z_3[R_1, ..., R_h]`, so EVERY `Z_6`-polynomial shear of arbitrary degree splits into `(phi_2(r_2), phi_3(r_3))`. Summing `sum_k F_k(phi_2(r_2), phi_3(r_3)) = P(x) mod 2` over all `r_3 in Z_3^h` multiplies `P(x)` by `3^h = 1 mod 2` and absorbs `phi_3` into `G_k(r_2) = sum_{r_3} F_k(r_2, r_3) mod 2` -- **erasing the `Z_3^h` component identically**! Symmetrically, mod 3, summing over `r_2 in Z_2^h` multiplies `P(x)` by `2^h in {1, 2} mod 3` (invertible!), erasing `Z_2^h` identically!
3. **Why `Z_6` (`S = {1, 3, 4}`) has `t_min = 4` over `F_7` and why 2-block diagonal lifting needs odd primes `Z_15` or nilpotent-composite `Z_12` (Theorem 5a + Sumset Check):**
   - Over ANY integral domain `K` with a primitive 6th root of unity `gamma` (`g^2 - g + 1 = 0`, `1 != 0`, `2 != 0`, covering `F_7, F_13, Q(zeta_6), C`), splitting `D(X) = P_even(X) + P_odd(X)` at `X in {1, g^3 = -1, g, g^4 = -g}` proves directly from `evalDeg5` that every `D(X)` with `D(1) != 0` and `D(gamma^s) = 0` for `s in {1, 3, 4}` has at least 2 nonzero even-degree coefficients and at least 2 nonzero odd-degree coefficients, hence **`t_min = 4`** unconditionally (non-vacuity certified in Lean via `f7IDom`/`f7Prim6Root`, tight witness `D(X) = 1 + X + 3 X^2 + 3 X^3` over `F_7`, and `3 + X + 3 X^3 + X^4` even covers `{1, 3, 4, 5}`).
   - Over `F_7`, `t = 3` decoders exist ONLY for subsets `S` avoiding at least one composite residue class (`S = {1, 2, 4, 5}` pure `Z_3` with `D(X) = 5(1 + X^2 + X^4)`, or `S = {3, 4}` with `D(X) = 3 + 4X + X^2`, which has `h_lin` polynomial rather than Grolmusz-superpolynomial).
   - For 2-block diagonal lifting `v_{y, z} = (v_y, v_z)` (visiting `(R_y + d_j v_y, R_z + d_j v_z)` in `(t_y, t_z) = (t, t)` calls instead of `t^2` grid calls!), avoiding off-diagonal `0` collisions requires `0 notin S u (S + S)`. In `Z_6` (`2 | 6`), `3 in S` causes `3 + 3 = 0 mod 6` (same for `Z_10`: `5 + 5 = 0 mod 10`). In **`Z_15 = Z_3 x Z_5`** (both odd primes, matching HPR26 Theorem 3.1!) and **`Z_12 = Z_4 x Z_3`** (`1 + 1 = 2 != 0 mod 4`), `0 notin S u (S + S)` holds cleanly, giving exact `(9, 9)` true composite diagonal 2-block decoders!

---

## 3. Phase 1 Mandatory Controls (HARD GATE: ALL PASS)

All Phase 1 controls were executed and independently re-simulated exhaustively in `phase1_controls.py` and `verify_n12_z6_mv.py` (`FAIL = 0` across every single control).

### 3.1 Positive Control 1: Breaking the `t = Theta(b)` Field Wall over `Z_6`, `Z_12`, `Z_15` (`G0_AFFINE`)

| Control Name | Ring | `S` | Output | `h` (Work Bits) | Clean Bits | Calls `t` / `(t_y, t_z)` | Target(s) (Deg `d`) | State-Input Pairs Replayed | Fails | Result |
|---|---|---|---:|---:|---:|---|---|---:|---:|---|
| `Z6_t3_S34_AND2_h2` | `Z_6` | `{3,4}` | `F_7/F_2/Z_6` | `2` (`5.17b`) | `6` | `t = 3` | `AND_2` (`d = 2`) | `144` (all `6^2 x 4`) | `0` | **PASS** |
| `Z6_t3_S34_AND3_h4` | `Z_6` | `{3,4}` | `F_7/F_2/Z_6` | `4` (`10.34b`) | `6` | `t = 3` | `AND_3` (`d = 3`) | `10,368` (all `6^4 x 8`) | `0` | **PASS** |
| `Z6_t3_S1245_AND2_h2` | `Z_6` | `{1,2,4,5}` | `F_7/F_2/Z_6` | `2` (`5.17b`) | `6` | `t = 3` | `AND_2` (`d = 2`) | `144` (all `6^2 x 4`) | `0` | **PASS** |
| `Z6_t3_S1245_AND3_h4` | `Z_6` | `{1,2,4,5}` | `F_7/F_2/Z_6` | `4` (`10.34b`) | `6` | `t = 3` | `AND_3` (`d = 3`) | `10,368` (all `6^4 x 8`) | `0` | **PASS** |
| `Z6_t3_S1245_AND4_h6` | `Z_6` | `{1,2,4,5}` | `F_7/F_2/Z_6` | `6` (`15.51b`) | `6` | **`t = 3`** | **`AND_4` (`d = 4`)** | **`746,496`** (all `6^6 x 16`) | `0` | **PASS** |
| `Z6_t4_Grolmusz_AND2_h2` | `Z_6` | `{1,3,4}` | `F_7/F_2/Z_6` | `2` (`5.17b`) | `6` | `t = 4` | `AND_2` (`d = 2`) | `144` (all `6^2 x 4`) | `0` | **PASS** |
| `Z6_t4_Grolmusz_AND3_h3` | `Z_6` | `{1,3,4}` | `F_7/F_2/Z_6` | `3` (`7.75b`) | `6` | `t = 4` | `AND_3` (`d = 3`) | `1,728` (all `6^3 x 8`) | `0` | **PASS** |
| `Z6_t4_Grolmusz_AND4_h4` | `Z_6` | `{1,3,4}` | `F_7/F_2/Z_6` | **`4` (`10.34b`)** | `6` | **`t = 4`** | **`AND_4` (`d = 4`)** | **`20,736`** (all `6^4 x 16`) | `0` | **PASS** |
| `Z6_2block_b2_t33_Universal` | `Z_6` (pure `Z_3` field embedded in `Z_6`, zero `Z_2` contrib) | `{2,4}` | `F_7/F_2/Z_6` | `6` (`15.51b`; `9.51b` in `Z_3`) | `6` | **`(3, 3)`** | **ALL 16 monoms + `AND_22`, `T1`, `LT_2`, `DEG3_SYM`, `IP_2`** (`65,536` tables!) | **`746,496`** (all `6^6 x 16`) | `0` | **PASS** |
| `Z6_2block_b3_t33_AND33` | `Z_6` (pure `Z_3` field embedded in `Z_6`, zero `Z_2` contrib) | `{2,4}` | `F_7/F_2/Z_6` | `16` (`41.36b`; `25.36b` in `Z_3`) | `6` | **`(3, 3)`** | **`AND_33` (`d = 6`), `IP_3`, `B3_RAND`** | `128,000` (exact IP + `2000 R_0`) | `0` | **PASS** |
| `Z12_2block_b2_t99_Universal` | `Z_12` | `{1,4,9}`+sum | `F_13` | `4` (`14.34b`) | `8` | `(9, 9)` | **Universal `b = 2` (all 16 monoms)** | **`331,776`** (all `12^4 x 16`) | `0` | **PASS** |
| `Z15_2block_b2_t99_Universal` | `Z_15` | `{1,6,10}`+sum | `F_31` | `4` (`15.63b`) | `10` | `(9, 9)` | **Universal `b = 2` (all 16 monoms)** | **`810,000`** (all `15^4 x 16`) | `0` | **PASS** |

### 3.2 Negative Controls 1 & 2 (ALL PASS)

- **Negative Control 1a (`t = 1` / `t_y = 1` impossibility over ANY finite ring/group):** Proved unconditionally in Lean (`CatalyticZ6.t1_single_call_output_constant`, ZERO axioms!) and confirmed UNSAT by Kissat 4.0.4 across `Z_4` (`0.020s`), `Z_6` (`0.026s`), `Z_10` (`0.032s`), `S_3` (`0.029s`), and `D_4` (`0.010s`) in `G_ALL_BIJ`.
- **Negative Control 1b (Average-Preservation Obstruction `Z_6^h -> F_7` passive additive):** Proved in Lean (`CatalyticZ6.z6_pow_to_f7_constant`, all `h, t`) and confirmed by exact GF(7) elimination at `h = 1, 2` (`dim(P) = 1`, constants only).
- **Negative Control 2 (`F_2`, `F_3`, and pure `Z_6` `t = 3` `G0_AFFINE` degree-2 cap):** Proved in Lean (`CatalyticZ6.abelian_g0_t3_no_and3` and `CatalyticZ6.crt_marginal_collapse_z6_to_f2`), and confirmed `0/25` `AND_3` hits across `F_2^4`, `F_3^2`, `F_3^3`, and `Z_6^2 -> F_2` (plus Kissat UNSAT on `Z_6` `G_ALL_BIJ` `AND_2, AND_3, AND_4` at `t = 3`).
- **Negative Control 2b (Exact `F_7` Fourier sparsity for `Z_6 S = {1, 3, 4}`):** Exhaustive check of all `7^6 = 117,649` polynomials over `F_7` finds `min sparsity = 4` (`t = 3` impossible), formally proved in Lean (`CatalyticZ6.z6_S134_f7_exact_dft_sparsity_ge_4` and general domain `z6_S134_even_and_odd_sparsity`).

---

## 4. Phase 2: Exact Linear MV Baselines `h_lin(s)` (`s = 2..6`) & Nonlinear-Shear Audit (Model II)

### 4.1 Exact Linear MV Dimension Baseline Table `h_lin(s)` (Register Count `h` AND Total Bits `h * log_2(|R|)`)

Every `h` listed below is certified by an explicit verified MV family `(U, V)` archived in `evidence_n12_z6_mv.json` (and re-verified by `verify_n12_z6_mv.py`). Exactness (`h - 1` proved impossible) is explicitly distinguished from upper bounds (`<=`).

| `s` (`N = 2^s`) | `F_2` (`S={1}`) `h` (bits) | `F_3` / `Z_6 S={1,2,4,5}` (`t=3`) `h` (`Z_3` bits / `Z_6` bits) | `Z_6 S={3,4}` (`t=3`) `h` (bits) | **`Z_6 S={1,3,4}` (`t=4`, Grolmusz)** `h` (bits) | `Z_4 S={1,2,3}` (`t=4`) `h` (bits) | `Z_10 S={1,5,6}` (`t=4`) `h` (bits) | `Z_12 S={1,4,9}` (`t=4` / 2b `9`) `h` (bits) | `Z_15 S={1,6,10}` (`t=4` / 2b `9`) `h` (bits) |
|---:|---|---|---|---|---|---|---|---|
| `2` (`4`) | `4` (`4.00b`) exact | `2` (`3.17b` / `5.17b`) exact | `2` (`5.17b`) exact | **`2` (`5.17b`) exact** (`N_max=6`) | `2` (`4.00b`) exact | `2` (`6.64b`) | `2` (`7.17b`) | `2` (`7.81b`) |
| `3` (`8`) | `8` (`8.00b`) exact | `4` (`6.34b` / `10.34b`) exact | `<= 4` (`10.34b`, `h=2` UNSAT) | **`3` (`7.75b`) exact** (`h=2` UNSAT; reaches `N=12`!) | `3` (`6.00b`) exact | `<= 3` (`9.97b`) | `<= 3` (`10.75b`) | `<= 3` (`11.72b`) |
| `4` (`16`) | `16` (`16.00b`) exact | `6` (`9.51b` / `15.51b`) exact | `<= 6` (open `4..6`) | **`<= 4` (`10.34b`)** (Kissat 0.55s; beats `F_2` & `F_3`!) | `<= 4` (`8.00b`) | open (`<= 6`) | open (`<= 6`) | open (`<= 6`) |
| `5` (`32`) | `32` (`32.00b`) exact | `>= 8` (`>= 12.68b`, FW bound) | -- | **`<= 8` (`20.68b`)** (`6x6=36` BBR tensor: `r2=8, r3=3`) | `Omega(2^{5/3})` | -- | -- | -- |
| `6` (`64`) | `64` (`64.00b`) exact | `>= 11` (`>= 17.43b`, FW bound) | -- | **`<= 11` (`28.43b`)** (`6x12=72` BBR tensor: `r2=11, r3=8`) | `Omega(2^{6/3})` | -- | -- | -- |
| `8` (`256`) | `256` (`256.0b`) | `>= 23` (`>= 36.45b`, FW bound) | -- | **`<= 24` (`62.04b`)** (`16x16=256` BBR tensor) | `Omega(2^{8/3})` | -- | -- | -- |
| Asymptotic | `h = 2^s` | `h = Theta(2^{s/2})` | poly(`2^s`) | **`h = 2^{O(sqrt(s log s))}`** (superpolynomial!) | `h = Omega(2^{s/3})` (prime power!) | `2^{O(sqrt(s log s))}` | `2^{O(sqrt(s log s))}` | `2^{O(sqrt(s log s))}` |

Exact `h = 2` `Z_6` capacities certified by Kissat 4.0.4:
- `Z_6` `S = {1, 3, 4}`: `N = 6` SAT (`0.036s`), `N = 7` UNSAT (`1.212s`) -> **`N_max(h=2, {1,3,4}) = 6` exact**.
- `Z_6` `S = {1, 3, 4, 5}`: `N = 6` SAT (`0.035s`), `N = 7` UNSAT (`4.133s`) -> **`N_max(h=2, {1,3,4,5}) = 6` exact**.
- `Z_6` `S = {3, 4}`: `N = 4` SAT (`0.036s`), `N = 5` UNSAT (`0.253s`) -> **`N_max(h=2, {3,4}) = 4` exact**.
- `Z_6` `S = {1, 2, 3, 4, 5}` (`t = 6`): `N = 12` SAT (`0.055s`).

### 4.2 Nonlinear-Shear Compression Experiments in Model II (`h_nl` vs `h_lin` -- VERDICT: `KILL`)

We tested EVERY plausible nonlinear-shear escape route in Model II, allowing **completely arbitrary** per-step output/phase functions `phi_{j, a}: Z_m^h -> F_q` (already strictly stronger than fixed-character `gamma^{<u_a, R>}`). Scope note: the Lean theorem `CatalyticZ6.nonlinear_phase_fourier_collapse` certifies the abstract spectral extraction step for a single fixed per-index function `phi_a` (`phi_{j, a} = c_j * phi_a`) given already-diagonalized Fourier equations, whereas distinct per-step `phi_{j, a}` and concrete `Z_m^h` DFT diagonalization are empirically audited in Python across Parts A--C below:

| Experiment | Ring & Dim `h` (Bits) | Calls `t` | Gate / Shear Class Tested | Exact `G0_AFFINE` Baseline | Best Nonlinear Shear Result | Strict Beat `h_nl < h_lin`? |
|---|---|---:|---|---|---|---|
| **Part A (100% Exhaustive `S_6 x S_6`)** | `Z_6^1` (`h=1`, `2.58b`) | `3` | ALL `120 x 120 = 14,400` normalized `(U_1, U_2) in S_6^2` | `36/36` reset triples; `max_N = 4` (`4/4` strict) | Max `18/36` reset triples; `max_N = 4` (`4/4` strict) | **NO (`4 <= 4`)** |
| **Part A2 (Exact `t=3` Quad Shear)** | `F_3^2` (`3.17b`), `Z_4^2` (`4.00b`), `Z_6^2` (`5.17b`) | `3` | `U_1(x,y)=(x, y+2x^2)`, `U_2(x,y)=(x, y-x^2)` (`V=U_2 o U_1` nonlinear!) | `F_3^2`: `5/5`, `Z_4^2`: `5/5`, `Z_6^2`: `6/6` strict | `F_3^2`: `4/4`, `Z_4^2`: `4/4`, `Z_6^2`: `5/5` strict | **NO (strictly worse!)** |
| **Part B (4-State Sandwich, All Polys + CRT)** | `Z_6^2` (`h=2`, `5.17b`) | `4` | ALL `35` nonzero `Z_6` polys `c_2 x^2 + c_3 x^3` + `25` CRT-coupling shears `W += f(X)` | `d=(0,1,2,3)`: `8/8` strict; `d=(0,1,3,4)`: **`9/9` strict** | Nonzero `Z_6` polys: `<= 6` (`(3,3)` is `0 mod 6` identically!); CRT shears: `<= 6/6` strict | **NO (`6 < 9`)** |
| **Part B2 (Nilpotent `Z_4^2` 4-State Sandwich)** | `Z_4^2` (`h=2`, `4.00b`) | `4` | `x^2`, `2x^2`, indicator `x==3`, nonpoly carry | `G0_AFFINE`: **`6/6` strict** (`rk = 51/64`) | ALL nonlinear shears: `<= 5/5` strict (`rk = 51..53/64`) | **NO (`5 < 6`)** |
| **Part C (Genuine Mod-2 & Mod-3 Quad Shear!)** | `Z_6^3` (`h=3`, `7.75b`, `216` states) | `4` | `W += X_1 X_2` (both `Z_2 & Z_3`), `3 X_1 X_2` (Toffoli `Z_2`), `2 X_1 X_2` (quad `Z_3`), CRT-coupled | `d=(0,1,3,4)`: `rk(V8)=739/864`, **`ker=125`**, **`sep=8/8`** | `X_1 X_2`: `ker=98, sep=3/8`; `3 X_1 X_2`: `ker=96, sep=5/8`; `2 X_1 X_2`: `ker=91, sep=4/8`; CRT: `ker=87, sep=3/8` | **NO (kernel collapse!)** |
| **Non-Commutative Rings** | `M_2(F_2)` (`4.00b`), `F_2[S_3]` (`6.00b`) | `O(1)` | Full non-commutative matrix/group-ring zero-divisor MV (`U_a V_a = 0, U_a V_b != 0`) | `Z_6^2` (`5.17b`): `N=6..12`; `Z_4^3` (`6.00b`): `N=8` | `M_2(F_2)`: exact **`N_max = 3`**; `F_2[S_3] ~= F_2[x]/(x^2) x M_2(F_2)`: exact **`N_max = 5`** | **NO (`3, 5 < 8, 12`)** |

### Why Nonlinear Shears Fail in Model II: The Dual Kernel-Collapse Principle

1. **Nonlinear Output/Phase Functions Collapse (Theorem 5b -- Lean-certified spectral extraction for fixed `phi_a` + Python audit for distinct `phi_{j, a}`):** On any `G0_AFFINE` trajectory `R^{(j)} = R_0 + d_j v_x`, the Fourier characters `gamma^{<u, R>}` simultaneously diagonalize every translation operator `L_{v_x}` (standard `Z_m^h` DFT diagonalization, verified empirically in Python and not formalized in Lean). For any single fixed per-index nonlinear phase/output function `phi_a` (`phi_{j, a} = c_j * phi_a`), the Lean theorem `CatalyticZ6.nonlinear_phase_fourier_collapse` formally certifies the abstract spectral extraction step from the already-diagonalized Fourier equations: some frequency `u_a in supp(hat(phi_a))` satisfies `D(gamma^{<u_a, v_a>}) != 0` and `D(gamma^{<u_a, v_x>}) = 0` for all `x != a`, recovering a pure linear MV family of the EXACT same dimension `h`. Distinct per-step functions `phi_{j, a}` are empirically audited (yielding zero compressions) in Python across Parts A--C above.
2. **Nonlinear Work-Register Shears Shrink Simultaneous Kernels:** In Model I (`sum_k F_k = P`), adding quadratic shears raises operator rank, expanding the computable function span. In Model II (MV catalysis), separating `N` vectors requires each `phi_a` to lie in the **simultaneous kernel** `bigcap_{x != a} ker(M_{v_x})`. Linear shifts commute and share 1D Fourier eigenspaces, keeping `dim(ker)` large (`125/864` on `Z_6^3`). Inserting ANY nonlinear shear between calls introduces chirp/mode-mixing phases (`omega^{2 u_W c x_1 X}`) that break commutativity, merge irreducible blocks, raise `rank(M_v)`, and **collapse the simultaneous kernel** (`125 -> 87..98`, dropping separability from `8/8` down to `3/8..5/8`), while simultaneously shrinking the catalytic reset set (e.g. `36 -> 18` on `Z_6` `h = 1`).

---

## 5. Phase 2B: Model I Non-Field Ring Calibration & Nilpotent `Z_{2^k}` Space-Compression Spin-Off

We ran 45 exact full-semantics Kissat 4.0.4 SAT probes (`sat_ring_cal.py`) plus GF(2) exact linear-span sweeps across nilpotent rings (`Z_4`, `Z_8`, `Z_16`, `Z_4^2`, `Z_4^3`, `Z_8^2`), composite rings with CRT-coupling bijections (`Z_6`, `Z_10`, `Z_12`), non-commutative rings (`M_2(F_2)`, `F_2[S_3]`), and non-abelian multiplicative groups (`S_3`, `D_4`, `A_4`, escaping Theorem 4).

### 5.1 Model I Non-Field Ring & Non-Abelian Group SAT Frontier (`O in F_2`, `G_ALL_BIJ` & `G0_AFFINE`)

| Ring / Group | Size (`Bits`) | Target | Calls `t` / `(t_y, t_z)` | Gate Class | Status | Clauses / Source | Time / States |
|---|---:|---|---|---|---|---:|---|
| `Z_4` | `4` (`2.00b`) | `AND_2` | `t = 2` | `G_ALL_BIJ` | **UNSAT** | `1,316` cl | `0.010s` |
| **`Z_4`** | **`4` (`2.00b`)** | **`AND_2`** | **`t = 3`** | **`G0_AFFINE`** | **SAT** | `2,347` cl / analytic | `0.047s`, `0/32` (**2x < `F_2` 4b!**) |
| `Z_6` | `6` (`2.58b`) | `AND_2, AND_3, AND_4` | `t = 3` | `G_ALL_BIJ` | **UNSAT** | `7.1K-29.3K` cl | `3.59s-7.04s` (Sylow-2 `v_2(6)=1`) |
| `S_3` | `6` (`2.58b`) | `AND_2, AND_3, AND_4` | `t = 3` | `G_ALL_BIJ` | **UNSAT** | `7.1K-29.3K` cl | `3.02s-6.69s` (Sylow-2 `v_2(6)=1`) |
| `Z_8` / `D_4` | `8` (`3.00b`) | `AND_2` | `t = 3` | `G_ALL_BIJ` | **SAT** | `16,163` cl | `0.58s` / `0.17s`, `0/64` |
| `Z_4` | `4` (`2.00b`) | `AND_11` (`y*z`) | `(2, 2)` | `G0_AFFINE` | **SAT** | `1,983` cl | `0.032s`, `0/32` |
| `Z_6` & `S_3` | `6` (`2.58b`) | `AND_11` (`y*z`) | `(2, 2)` | `G_ALL_BIJ` | **UNSAT** | `10,050` cl | `0.81s` / `0.78s` |
| `Z_6` & `S_3` | `6` (`2.58b`) | `AND_22` | `(2, 2)` | `G_ALL_BIJ` | **UNSAT** | `38,546` cl | `1.94s` / `1.12s` |
| `D_4` (non-abelian!) | `8` (`3.00b`) | `AND_22` | `(2, 2)` | `G_ALL_BIJ` | **UNSAT** | `87,626` cl | `10.69s` |
| `Z_4^2` | `16` (`4.00b`) | `IP_2` | `(2, 2)` | `G0_AFFINE` | **SAT** | `362,391` cl | `0.441s`, `0/512` |
| `Z_4^2` | `16` (`4.00b`) | `AND_22` | `(3, 3)` | `G0_AFFINE` + `Z_4` quad shears | **UNSAT / NO** | Thm 4b (`G0`) + 5 shears | `0` hits (`max_dim <= 9/16`) |
| **`Z_4^2`** | **`16` (`4.00b`, `r=5b`)** | **`AND_22` (`d=4`)** | **`(4, 4)`** | **`G0_AFFINE`** | **SAT** | Exact GF(2) witness | **`FAIL = 0/512`** (beats N11-C `6b`!) |
| **`Z_8^2`** | **`64` (`6.00b`, `r=7b`)** | **`AND_33` (`d=6`)** | **`(7, 7)`** | **`G0_AFFINE`** | **SAT** | Exact GF(2) witness | **`FAIL = 0/8,192`** (4x < CM `28b`!) |

*(Note: `M_2(F_2)^1` has additive group `(M_2(F_2), +) ~= F_2^4`, so every additive-access `M_2(F_2)` program is strictly contained in `F_2^4` `G_ALL_BIJ`, inheriting N11-C's unconditional UNSAT lower bounds for `AND_3, AND_4` at `t = 3` and `AND_22` at `(2, 2)`. Probes `Z_8, Z_10, Z_12, Z_4^2, Z_16, A_4` at `t = 3` for `AND_3/AND_4` and `Z_8, Z_12, Z_4^2` at `(2, 2)` in `G_ALL_BIJ` hit the 15s Kissat timeout and are recorded honestly as `TO`, never claimed as UNSAT.)*

### 5.2 Direct Side-by-Side Comparison Against Stage N11-C (`F_2`) and Cook-Mertz (`F_q`)

| Benchmark (`b`, `d = 2b`) | Cook-Mertz `F_q` (Model I) | N11-C Calibrated `F_2` (Model I) | N12-A Nilpotent `Z_{2^k}` (Model I, ZERO shears) | N12-A Linear MV `Z_6` / `Z_12` / `Z_15` (Model II, `O(1)` clean bits) |
|---|---|---|---|---|
| `b = 2` `AND_22` (`d = 4`) | `F_7`: `15.0b` (`r=5`), `(5, 5)` | `F_2`: `6.0b` (`r=6`, quad shears), `(4, 4)` [Universal!] | **`Z_4^2`: `5.0b` (`4b` work + `1b` `O`), `(4, 4)`** (`AND_22` only!) | `Z_6 S={2,4}` (pure `Z_3` field embedded in `Z_6`, zero `Z_2` contrib): `15.51b` work (`9.51b` in `Z_3`) + `6b` clean, **`(3, 3)`** [Universal!]; true composite `Z_12`: `14.34b` + `8b` clean, `(9, 9)` [Universal!] |
| `b = 3` `AND_33` (`d = 6`) | `F_11`: `28.0b` (`r=7`), `(7, 7)` | `F_2`: `8.0b` (`r=8`, `G_ALL_BIJ`), `(6, 6)` | **`Z_8^2`: `7.0b` (`6b` work + `1b` `O`), `(7, 7)`** (`AND_33` only!) | `Z_6 S={2,4}` (pure `Z_3` field embedded in `Z_6`, zero `Z_2` contrib): `41.36b` work (`25.36b` in `Z_3`) + `6b` clean, **`(3, 3)`** [Universal!] |
| 1-block `AND_s` (`s = 2..6`) | `F_q`: `O(s log s)` bits, `t = s + 1` | `F_2`: `2s + 1` bits, `t = s + 1` | **`Z_{2^k}`: `ceil(log_2(s+2)) + 1` bits (`O(log s)`!), `t = s + 1`** | **`Z_6` (`S={1,3,4}`): `h = 2, 3, 4, <=8, <=11` (`5.17b..28.43b`), `t = 4` (`O(1)`!)** |
| General `b` TreeEval | `O(b log b)` bits, `(2b+1, 2b+1)` | `O(b)`-`O(b^2)` bits, `Theta(b)` calls | `O(log b)` bits for `AND_{b,b}`, still `Theta(b)` calls | **`2^{O(sqrt(b log b))}` bits, `O(1)` calls** (HPR26 regime; nonlinear shears do NOT compress `h`) |

---

## 6. Zero-Mathlib Lean 4.35.0 Formal Verification & `leanchecker` Receipts

All 5 core obstruction theorems (17 audited declarations total) are formally proved in **zero-Mathlib Lean 4.35.0** under `lean_proofs/CatalyticZ6/` with zero `sorry`, zero `admit`, zero `native_decide`, and zero custom axioms:

- `CatalyticZ6/GroupObs.lean`: `t1_single_call_shift_trivial`, `t1_single_call_output_constant`, `average_preservation_mod`, `z6_pow_to_f7_constant`.
- `CatalyticZ6/CRTMarginal.lean`: `crt_marginal_collapse_z6_to_f2`, `crt_marginal_collapse_z6_to_f3`, `crt_marginal_collapse_z6_to_z6`.
- `CatalyticZ6/AbelianBarrier.lean`: `abelian_g0_affine_degree_barrier`, `abelian_g0_t3_no_and3`, `abelian_2block_t33_barrier`.
- `CatalyticZ6/FourierSparsity.lean`: `prim6_g3_eq_neg_one`, `z6_S134_even_and_odd_sparsity` (proved end-to-end directly from `evalDeg5` and `Prim6Root` with zero axioms!), `f7IDom`, `f7Prim6Root` (non-vacuity witnesses), `z6_S134_f7_exact_dft_sparsity_ge_4`, `z6_S134_f7_tight_witness_t4`, `nonlinear_phase_fourier_collapse`.

### Formalization Scope & Informal Bridging Hypotheses

To maintain strict mathematical transparency, the following bridging steps connect the Lean theorem hypotheses to the physical register-program models and are established informally (or empirically in Python) rather than formalized inside Lean:

1. **`CRTMarginal.lean` (CRT Polynomial Split):** The Lean theorems take product-splitting bijections `(phi_2(r_2), phi_3(r_3))` on `Z_2^h x Z_3^h` directly as hypotheses; the classical ring isomorphism `Z_6[R_1, ..., R_h] ~= Z_2[R_1, ..., R_h] x Z_3[R_1, ..., R_h]` showing that every pure `Z_6`-polynomial shear factors across CRT components is an informal algebra bridge.
2. **`AbelianBarrier.lean` (`(3, 3)` Schedule Grouping):** `abelian_2block_t33_barrier` takes as hypotheses the 3-term `Y`-shift decomposition (`F_0 + F_1 + F_2`) in which one `Y`-shift has `Z`-degree `<= 2`; grouping the 6 calls of an arbitrary `(3, 3)` schedule by its 3 `Y`-positions and invoking pigeonhole (at least one `Y`-position receives `<= 2` `Z`-evaluations) is an informal schedule-combinatorics bridge.
3. **`FourierSparsity.lean` (`nonlinear_phase_fourier_collapse`):** Lean certifies the abstract integral-domain spectral extraction step for a single fixed per-index function `phi_a` (`phi_{j, a} = c_j * phi_a`) given already-diagonalized Fourier equations `eig(u, v_x) * phiHat(a, u) = 0`. Concrete `Z_m^h` DFT diagonalization and the strictly broader distinct per-step `phi_{j, a}` setting are empirically audited in Python. (By contrast, `z6_S134_even_and_odd_sparsity` is completely self-contained end-to-end from `evalDeg5` and `Prim6Root`, and certified non-vacuous via `f7IDom`/`f7Prim6Root`.)

### Verbatim `AxiomAudit.lean` Output (`lean_proofs/axiom_audit_output.txt`)

```text
'CatalyticZ6.t1_single_call_shift_trivial' does not depend on any axioms
'CatalyticZ6.t1_single_call_output_constant' does not depend on any axioms
'CatalyticZ6.average_preservation_mod' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.z6_pow_to_f7_constant' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.crt_marginal_collapse_z6_to_f2' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.crt_marginal_collapse_z6_to_f3' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.crt_marginal_collapse_z6_to_z6' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.abelian_g0_affine_degree_barrier' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticZ6.abelian_g0_t3_no_and3' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticZ6.abelian_2block_t33_barrier' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticZ6.prim6_g3_eq_neg_one' does not depend on any axioms
'CatalyticZ6.z6_S134_even_and_odd_sparsity' does not depend on any axioms
'CatalyticZ6.f7IDom' does not depend on any axioms
'CatalyticZ6.f7Prim6Root' does not depend on any axioms
'CatalyticZ6.z6_S134_f7_exact_dft_sparsity_ge_4' depends on axioms: [propext, Quot.sound]
'CatalyticZ6.z6_S134_f7_tight_witness_t4' does not depend on any axioms
'CatalyticZ6.nonlinear_phase_fourier_collapse' depends on axioms: [Classical.choice]
```

### Sequential Leaf-Only `leanchecker` Receipt (`lean_proofs/leanchecker_receipt.txt`)

All 5 leaf modules (`CatalyticZ6.GroupObs`, `CatalyticZ6.CRTMarginal`, `CatalyticZ6.AbelianBarrier`, `CatalyticZ6.FourierSparsity`, `AxiomAudit`) were verified sequentially, one at a time, wrapped in `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 lake env leanchecker --verbose <mod>`: **`5/5 PASS`**.

---

## 7. Independent Reproducibility

Run the completely standalone verifier:
```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 python3 verify_n12_z6_mv.py
```
This independently checks all 21 linear MV families, exhaustively replays every Phase 1 1-block (`t = 3, 4`) and 2-block (`(3, 3)` `Z_6`, `(9, 9)` `Z_12`/`Z_15`) MV program, exhaustively scans all `7^6 = 117,649` `F_7` polynomials for `Z_6 S = {1, 3, 4}`, re-runs the 100% exhaustive `S_6 x S_6` (`14,400` pairs) `h = 1` nonlinear-shear scan, exhaustively replays every Model I and nilpotent `Z_{2^k}` witness (`FAIL = 0`), audits Lean 4.35.0 source hygiene + `leanchecker_receipt.txt`, and audits strict pure ASCII across every text/code/data file in `n12_door_a_z6_matching_vectors/`.
