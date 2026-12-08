# Stage N11-C Findings: Modified 2-Block P(y, z) TreeEval Catalytic Calibration over F_2 and F_q (Door A)

## 1. Executive Summary & Door A Verdict

Stage N11-C calibrated the exact 2-block passive catalytic register complexity of Boolean TreeEval transition functions `P(y, z): F_2^b x F_2^b -> F_2` (`s = 2b` total input bits, `r = w + 1 <= 6` registers with `w` work registers and `1` strictly passive output register `O`), using Kissat 4.0.4 exact full-semantics SAT encodings, algebraic proofs, explicit constructions, and exhaustive state-space verification (`FAIL = 0` across all witnesses).

**Headline Results:**

1. **Phase 1 Mandatory Controls (HARD GATE): ALL PASS.**
   - **Positive Control 1 (Ben-Or-Cleve):** `P(y, z) = y_1 * z_1` (`b = 1`, `F_2`, `r = 3`, `w = 2`, `t_y = 2`, `t_z = 2`) found SAT across all three gate classes (`G0_AFFINE`, `G1_QUAD_SANDWICH`, `G_ALL_BIJ`) and both access modes (`lin`, `full`), exhaustively verified over all `2^(3+2) = 32` initial states (`FAIL = 0`).
   - **Positive Control 2 (Cook-Mertz over F_q, q > d + 1):** 15 exact passive catalytic interpolation programs over `F_5`, `F_7`, and `F_11` covering `y*z`, non-homogeneous degree-3 and degree-4 bivariate polynomials, `IP_2`, `AND_22`, and a degree-4 `b = 2` TreeEval lookup table were exhaustively verified (up to `11,529,602` states per `F_7` `b = 2` case; `FAIL = 0` on all 15).
   - **Negative Control:** `t_y = 1` (and `T = 1`) returned UNSAT across all 13 Kissat probes up to `r = 6` (`w = 5`) across `G0_AFFINE`, `G1_QUAD_SANDWICH`, and `G_ALL_BIJ` (even with direct linear input-to-output access enabled), matched by a 3-line unconditional bijection proof.

2. **Four New Structural Theorems Over F_2 (Proved & Exhaustively Verified):**
   - **Universal `b = 2` Theorem over `F_2` (beats Cook-Mertz over `F_7`!):** ALL `2^16 = 65,536` Boolean functions `P: F_2^2 x F_2^2 -> F_2` (all 16/16 monomials, degrees 0..4, including `AND_22`, `TREEEVAL_T1`, `LT_2`, `DEG3_SYM`, `EQ_2`) are cleanly, passively computable on **one single fixed work-register trajectory** with `w = 5` (`r = 6` bits total), `(t_y, t_z) = (4, 4)` strict `full`-rank simultaneous calls, using only quadratic shears (`G1_QUAD_SANDWICH`). This strictly beats Cook-Mertz over `F_7` (`r = 5` field elements = 15 bits, `t_y = t_z = 5`) in both call count (`4` vs `5`) and total bit width (`6` vs `15` bits). Because the work trajectory is output-independent, all `b = 2` output bits of a `b = 2` TreeEval node are computable simultaneously with `w = 5` work + `2` passive output bits (`7` bits total) and `(4, 4)` calls per child block.
   - **Strict Gate-Class Separation (`G1_QUAD_SANDWICH` vs `G0_AFFINE`):** For `G0_AFFINE` (arbitrary invertible affine work updates `AGL_w(F_2)`), we prove `deg_{F_2}(P) <= w` unconditionally and `T = t_y + t_z >= 2^w` whenever `w = deg(P)` (so `AND_22` is impossible at `w = 3` and requires `T >= 16` at `w = 4` in `G0_AFFINE`). Adding quadratic Toffoli shears (`G1_QUAD_SANDWICH`) breaks both walls: `AND_22` (degree 4) is computed at `w = 3` (`r = 4`) in `(t_y, t_z) = (6, 6)` full-rank calls via `F_4`-nested Toffoli shears, and at `w = 5` (`r = 6`) in `(4, 4)`.
   - **Characteristic-Free Disjoint-Block Catalytic Interpolation Theorem:** Over ANY commutative ring (including `F_2`), every degree-`d` multilinear polynomial `P(x_1, ..., x_s)` lies in `RP_{F_2}^pass(r = d*s + 1, t = d + 1)` using `G0_AFFINE` (zero nonlinear shears) and strict `full`-rank simultaneous block calls. Thus large field size `q > d + 1` is NOT necessary to achieve `t = d + 1` calls! Moreover, Kissat empirically compresses the register budget from `d*s` down to `2s`: single-block `AND_2` drops from `t = 4` (`w = 2, 3`, unconditionally UNSAT at `t = 3` in `G_ALL_BIJ`) to `t = 3` at `w = 4 = 2*2` (`G0_AFFINE full`); single-block `AND_3` drops from `t = 8` (`w = 3`) to `t = 6` (`w = 4`), `t = 5` (`w = 5`), and `t = 4` at `w = 6 = 2*3` (`G0_AFFINE full`). Nesting these yields degree-6 `AND_33` at `w = 4 (r = 5): (14, 14)`, `w = 5 (r = 6): (10, 10)`, `w = 6 (r = 7): (8, 8)`, and `w = 7 (r = 8): (6, 6)` -- again beating Cook-Mertz over `F_11` (`(7, 7)`, `28` bits)!
   - **Even Symplectic Rank Law for Cross-Block Bilinear `IP_b`:** For `IP_b(y, z) = sum_{i=1}^b y_i z_i`, achieving `(t_y, t_z) = (2, 2)` requires `w >= 2 * ceil(b / 2)` work registers (`w = 2` for `b = 1, 2`; `w = 4` for `b = 3`), because alternating bilinear forms over `F_2` have even rank. At `b = 3, w = 3 (r = 4)`, `(2, 2)` is proved unconditionally UNSAT even in `G_ALL_BIJ lin` (1.048s, Kissat DRAT-verified), while `(3, 3)` is SAT in `G0_AFFINE full` and `w = 4 (r = 5)` achieves `(2, 2)` in `G0_AFFINE full`.

3. **Door A Verdict (Precise Separation of Achievements vs. Remaining Gap):**
   - **What `F_2` CAN do:** Over `F_2` (1 bit per register, eliminating the `O(log b)` field-size overhead of `F_q`), passive catalytic programs can (a) match `t_y = t_z = 2b + 1` with `G0_AFFINE` (Disjoint-Block interpolation), (b) beat Cook-Mertz's call count slightly to `t_y = t_z = 2b` at `b = 1, 2, 3` (`(2, 2), (4, 4), (6, 6)`) via nested shears with `O(b)` bits (`r = 3, 6, 8`), and (c) achieve constant `(2, 2)` or `(3, 3)` calls for degree-2 functions.
   - **What `F_2` CANNOT do at `r <= 6, b <= 3` & Exact Door A Gap:** Every degree-`>= 3` target at `b = 2` and `b = 3` is proved UNSAT at `(t_y, t_z) = (2, 2)` across `G_ALL_BIJ` (`w <= 4`, `full`; `w = 3`, `lin`) and `G0_AFFINE` (`w <= 5`, `lin`), and at `(3, 2)` in `G_ALL_BIJ full` at `w = 3`. All general constructions discovered -- Cook-Mertz (`2b + 1`), Disjoint-Block `F_2` (`2b + 1`), and Nested-Shear `F_2` (`2b`) -- still scale **linearly** as `t_y, t_z = Theta(b)` calls per child block. Achieving TreeEval in `L` (or `CSPACE(O(log n), log^{O(1)} n)`) via Vinciguerra's Door A (`conclusion.tex:13-32`) requires breaking `t_y, t_z = Theta(b)` down to **`O(1)` calls per child block** simultaneously with `r = O(b)` (or `b^{O(1)}`) recyclable passive registers. No `O(1)`-call superlinear-degree mechanism (analogous to Vinciguerra's characteristic-0/large-`p` `x^{2r-1}` in 4 calls) appears in `F_2` at `r <= 6, b <= 3`.

---

## 2. Exact Model, Passivity, Gate-Class Hierarchy & Gauge-Fixing

### 2.1 2-Block Passive Catalytic Register Program Model over F_2

- **Inputs:** Two child blocks `y = (y_1, ..., y_b) in F_2^b` and `z = (z_1, ..., z_b) in F_2^b` (`s = 2b` bits total).
- **Registers:** `w` work registers `R = (R_1, ..., R_w) in F_2^w` and `1` strictly passive output register `O in F_2` (`r = w + 1` total registers; we calibrate `r <= 6`, i.e., `w in {1, 2, 3, 4, 5}`).
- **Passivity (load-bearing for Lemma 8):** `O` NEVER appears on the right-hand side of any work-register instruction. Between consecutive block calls, `O` is updated via `O <- O XOR F_k(R)` where `F_k: F_2^w -> F_2` is an **UNRESTRICTED** arbitrary Boolean polynomial of `R`. By catalytic reset `R^{(T)} = R^{(0)}`, any post-final-call `F_T(R^{(T)})` folds WLOG into `F_0(R^{(0)})`, giving exactly `T = t_y + t_z` arbitrary passive output functions `F_0, ..., F_{T-1}`.
- **Cleanliness / Catalytic Reset:** For EVERY initial assignment `(R_init, O_init, y, z) in F_2^{r + 2b}`, the program terminates with `R_final = R_init` and `O_final = O_init XOR P(y, z)`.
- **Call Schedule:** A sequence `sigma in {Y, Z}^T` containing `t_y` calls to `Y` and `t_z` calls to `Z`. The SAT encoder searches over ALL `C(T, t_y)` schedules simultaneously (breaking `Y <-> Z` symmetry via `sigma_0 = Y` only when `t_y = t_z` and `P(y, z) = P(z, y)`).

### 2.2 Explicit Access Modes and Monotone Gate-Class Hierarchy

Per blueprint #62, every SAT/UNSAT result is labeled with its EXACT work-register gate class and block access mode:

| Label | Exact Definition | Mathematical Scope |
|---|---|---|
| `access_mode = lin` | Block call `k`: `R <- R XOR A_k x_{sigma_k}` for ANY `A_k in F_2^{w x b}` | Allows bit masking and linear combinations within the child block; UNSAT in `lin` implies UNSAT in `full`. |
| `access_mode = full` | Same with `rank(A_k) = b` (requires `w >= b`) | Strict simultaneous child-block call where all `b` child bits enter `b` independent work-register directions. |
| `G0_AFFINE` | Work transitions `U_k in AGL_w(F_2)` (arbitrary CNOT + NOT sequences) | Equivalent by conjugation to pure translations `R^{(k)} = R_0 XOR U_k y XOR V_k z` with `U_T = V_T = 0`. For `w <= 2`, `AGL_w(F_2) = S_{2^w}` so `G0_AFFINE == G_ALL_BIJ`. |
| `G1_QUAD_SANDWICH` | Work transitions `U_k = M'_k o Shear_k o M_k` per inter-call segment `k = 0..T-2` (`M_k, M'_k in GL_w(F_2)`, `Shear_k` = 1 single-register pure degree-2 shear `v_0 <- v_0 XOR q_2(v_{1..w-1})`), with final inverse cleanup `U_end = (U_{T-2} o ... o U_0)^{-1}` (a product of `T - 1` shears) | Strictly contains `G0_AFFINE` (and affine+1-Toffoli); strictly contained in `G_ALL_BIJ` for `w >= 3`. |
| `G_ALL_BIJ` | Work transitions `U_k in S_{2^w}` (ARBITRARY bijection per segment, with final cleanup `U_end = (U_{T-2} o ... o U_0)^{-1}`) | **Complete unrestricted passive register program model over `F_2`**: since basic instructions `R_i <- R_i XOR p(R_{!=i})` generate all of `S_{2^w}` for every `w >= 1`, `G_ALL_BIJ` captures ALL finite instruction sequences of arbitrary length between calls. An UNSAT in `G_ALL_BIJ` is an **unconditional** lower bound for the stated `(b, w, t_y, t_z, access_mode)`. |

### 2.3 Exact Lossless RREF Gauge-Fixing

In `G_ALL_BIJ` and `G1_QUAD_SANDWICH`, conjugating each inter-call segment independently by arbitrary `L_0, ..., L_{T-1} in GL_w(F_2)` maps `A_k -> L_k A_k`, `U_k -> L_{k+1} o U_k o L_k^{-1}` (preserving membership in both `G_ALL_BIJ` and `G1_QUAD_SANDWICH`), and `F_{k+1}(x) -> F_{k+1}(L_k^{-1} x)`. By Gaussian elimination, every `A_k` can be gauge-fixed WLOG to its unique Reduced Row Echelon Form (RREF):
- In `full` mode (`w >= b`), EVERY `A_k` is fixed WLOG to `[I_b; 0]`, eliminating `|GL_w(F_2)|^T` symmetries (e.g., `168^5 = 1.34e11` at `w = 3, T = 5`; `20160^5 = 3.3e21` at `w = 4, T = 5`).
- In `lin` mode, EVERY `A_k` lies in the finite RREF set of size `2` (`b = 1`), `5` (`b = 2`), or `16` (`b = 3`), with all rows `i >= min(w, b)` identically zero.
- In `G0_AFFINE`, a single global `L in GL_w(F_2)` gauge-fixes `A_0` to RREF.
- Constant-shift normalization `U_k(0) = 0` and passive constant normalization `F_k(0) = 0` (`k >= 1`) are likewise 100% lossless.

---

## 3. Phase 1 Mandatory Controls (HARD GATE: PASS)

### 3.1 Positive Control 1: Ben-Or-Cleve (`P(y, z) = y_1 * z_1`, `b = 1`, `F_2`, `r = 3`, `t_y = 2`, `t_z = 2`)

| Gate Class | Access Mode | `b` | `w` (`r`) | `(t_y, t_z)` | Status | Vars | Clauses | Solve (s) | Schedule | Exhaustive Check (`2^5 = 32`) |
|---|---|---:|---:|---|---|---:|---:|---:|---|---|
| `G0_AFFINE` | `lin` | 1 | 2 (3) | `(2, 2)` | **SAT** | 247 | 973 | 0.0068 | `YZYZ` | `FAIL = 0/32` [PASS] |
| `G0_AFFINE` | `full` | 1 | 2 (3) | `(2, 2)` | **SAT** | 245 | 972 | 0.0061 | `YZYZ` | `FAIL = 0/32` [PASS] |
| `G1_QUAD_SANDWICH` | `lin` | 1 | 2 (3) | `(2, 2)` | **SAT** | 618 | 2574 | 0.0216 | `YZYZ` | `FAIL = 0/32` [PASS] |
| `G1_QUAD_SANDWICH` | `full` | 1 | 2 (3) | `(2, 2)` | **SAT** | 610 | 2558 | 0.0172 | `YZYZ` | `FAIL = 0/32` [PASS] |
| `G_ALL_BIJ` | `lin` | 1 | 2 (3) | `(2, 2)` | **SAT** | 576 | 2520 | 0.0194 | `YZYZ` | `FAIL = 0/32` [PASS] |
| `G_ALL_BIJ` | `full` | 1 | 2 (3) | `(2, 2)` | **SAT** | 568 | 2504 | 0.0100 | `YZYZ` | `FAIL = 0/32` [PASS] |

### 3.2 Positive Control 2: Exact Cook-Mertz over `F_q` (`q > d + 1`)

Using homogeneous decomposition `P(y, z) = sum_{m=0}^d P_m(y, z)`, Vandermonde inverse weights `lambda_{k,m}` on `beta_k = k` (`k = 0..d`), `w = 2b` work registers (`r = 2b + 1` with passive output `O`), and `t_y = t_z = d + 1` simultaneous block calls (`deltas = [1, ..., 1, -d] mod q`), plus the odd-characteristic `w = 1 (r = 2)` quadratic polarization `2^{-1}((R+y+z)^2 - (R+y)^2 - (R+z)^2 + R^2)` for `y*z`:

| Control Name | Field `F_q` | `b` | Degree `d` | `w` (`r`) | `(t_y, t_z)` | `(R_y, R_z, y, z)` Space | States Checked | Result |
|---|---|---:|---:|---:|---|---:|---:|---|
| `yz_w1_polar_F5` | `F_5` | 1 | 2 | 1 (2) | `(2, 2)` | `5^3` | 625 (all `O_0`) | `FAIL = 0` [PASS] |
| `yz_w1_polar_F7` | `F_7` | 1 | 2 | 1 (2) | `(2, 2)` | `7^3` | 2,401 (all `O_0`) | `FAIL = 0` [PASS] |
| `yz_w1_polar_F11` | `F_11` | 1 | 2 | 1 (2) | `(2, 2)` | `11^3` | 14,641 (all `O_0`) | `FAIL = 0` [PASS] |
| `yz_b1_d2_F5` | `F_5` | 1 | 2 | 2 (3) | `(3, 3)` | 625 | 3,125 (all `O_0`) | `FAIL = 0` [PASS] |
| `yz_b1_d2_F7` | `F_7` | 1 | 2 | 2 (3) | `(3, 3)` | 2,401 | 16,807 (all `O_0`) | `FAIL = 0` [PASS] |
| `yz_b1_d2_F11` | `F_11` | 1 | 2 | 2 (3) | `(3, 3)` | 14,641 | 161,051 (all `O_0`) | `FAIL = 0` [PASS] |
| `poly_b1_d3_F5` | `F_5` | 1 | 3 | 2 (3) | `(4, 4)` | 625 | 3,125 (all `O_0`) | `FAIL = 0` [PASS] |
| `poly_b1_d3_F7` | `F_7` | 1 | 3 | 2 (3) | `(4, 4)` | 2,401 | 16,807 (all `O_0`) | `FAIL = 0` [PASS] |
| `poly_b1_d3_F11` | `F_11` | 1 | 3 | 2 (3) | `(4, 4)` | 14,641 | 161,051 (all `O_0`) | `FAIL = 0` [PASS] |
| `poly_b1_d4_F7` | `F_7` | 1 | 4 | 2 (3) | `(5, 5)` | 2,401 | 16,807 (all `O_0`) | `FAIL = 0` [PASS] |
| `poly_b1_d4_F11` | `F_11` | 1 | 4 | 2 (3) | `(5, 5)` | 14,641 | 161,051 (all `O_0`) | `FAIL = 0` [PASS] |
| `IP2_b2_d2_F5` | `F_5` | 2 | 2 | 4 (5) | `(3, 3)` | 390,625 | 781,250 (`O_0 in {0,1}`) | `FAIL = 0` [PASS] |
| `IP2_b2_d2_F7` | `F_7` | 2 | 2 | 4 (5) | `(3, 3)` | 5,764,801 | 11,529,602 (`O_0 in {0,1}`) | `FAIL = 0` [PASS] |
| `AND22_b2_d4_F7` | `F_7` | 2 | 4 | 4 (5) | `(5, 5)` | 5,764,801 | 11,529,602 (`O_0 in {0,1}`) | `FAIL = 0` [PASS] |
| `TreeEval_b2_d4_F7` | `F_7` | 2 | 4 | 4 (5) | `(5, 5)` | 5,764,801 | 11,529,602 (`O_0 in {0,1}`) | `FAIL = 0` [PASS] |

Note on `O_0`: Because `O` is strictly passive (`O_final = O_0 + O_delta mod q` with `O_delta` independent of `O_0`), verifying `O_delta == P(y, z)` across the entire `q^{4b}` space of `(R_y, R_z, y, z)` implies correctness for all `O_0 in F_q`; in addition we explicitly check all `O_0 in F_q` for `q^{4b+1} <= 500,000` and `O_0 in {0, 1}` for the `5.76M`-state `F_7` `b = 2` cases.

### 3.3 Negative Control (`t_y = 1` or `T = 1` for `P(y, z) = y_1 * z_1`)

**Direct Unconditional Algebraic Proof (Theorem 1):**
Let any clean passive register program over any finite group/ring with arbitrary bijective work transitions make `t_y = 1` call to block `y` (adding `A y` to work registers `R`, and optionally `c . y` directly to passive `O`). Let `Phi_z: R -> R` be the composed bijection before the single `y`-call and `Psi_z: R -> R` be the composed bijection after it. Catalytic reset requires `Psi_z(Phi_z(R_0) + A y) = R_0` for all `(R_0, y, z)`. Setting `y = 0` forces `Psi_z = Phi_z^{-1}`, whence `Phi_z(R_0) + A y = Phi_z(R_0)` and `A y = 0` for all `y`, so `A = 0`. Because `O` is passive, the work registers never observe `y`, forcing `P(y, z) = c . y + Q(z)` (linearly separable in `y`). Hence ANY `P(y, z)` that is nonlinear in `y` or has a cross-term with `z` (including `y_1 * z_1`) unconditionally requires `t_y >= 2` AND `t_z >= 2` (in fact, even dropping passivity, evaluating at `z = 0` where `P(y, 0) = 0` forces the single `y`-shift on `(R, O)` to vanish identically!).

**SAT Confirmation (13/13 UNSAT, all PASS, Kissat 4.0.4):**
All 13 probes across `w = 2..5` (`r = 3..6`), `(t_y, t_z) in {(1,0), (1,1), (1,2)}`, `G0_AFFINE`, `G1_QUAD_SANDWICH`, and `G_ALL_BIJ` (both with and without `allow_direct_output_input`) returned **UNSAT** in `0.0017s - 0.0382s` (with DRAT proof emission independently confirmed in `verify_n11_f2cal.py`).

---

## 4. Exact Algebraic Theorems & Constructive Breakthroughs

### Theorem 2 (Unconditional `r <= 3` Degree-2 Wall & `G0_AFFINE` Exponential Call Wall)
1. **Unconditional `r <= 3` (`w <= 2`) Degree Wall:** Since `|AGL_1(F_2)| = 2 = |S_2|` and `|AGL_2(F_2)| = 24 = |S_4|`, every reversible work-register update on `w <= 2` bits is affine (`G_ALL_BIJ == G0_AFFINE`). Consequently, for ALL call counts `(t_y, t_z)` and ALL reversible register programs over `F_2`:
   - `w = 1 (r = 2) => deg_{F_2}(P) <= 1` (affine only; `y_1 * z_1` is impossible for any `(t_y, t_z)` -- whereas `F_q` with `q >= 3` computes `y*z` at `w = 1 (r = 2)` in `(2, 2)`!).
   - `w = 2 (r = 3) => deg_{F_2}(P) <= 2` (all degree-3 and degree-4 targets are unconditionally impossible for any `(t_y, t_z)`).
2. **`G0_AFFINE` Degree Wall & Exponential Call Wall at `w = d`:** In `G0_AFFINE` (pure translations `R^{(k)} = R_0 XOR D_k(y, z)`), substituting linear shifts into `F_k(R)` of degree `<= w` yields `deg_{F_2}(P) <= w` for all `T`. Moreover, when `w = d = deg_{F_2}(P)`, every degree-`d` term in `(R_0, y, z)` arises solely from the single top monomial `c_k R_1 ... R_w` (`c_k in {0, 1}`). Choosing `(y*, z*)` with `P_{deg w}(y*, z*) = 1` and setting `v_k = D_k(y*, z*)`, cancellation of all `R_0`-dependent degree-`w` terms forces `XOR_{k: c_k = 1} 1_{r = v_k XOR 1} == 1` identically on `F_2^w`. Since each term flips parity at a single point in `F_2^w`, the support must cover all `2^w` points, forcing:
   `T = t_y + t_z >= 2^w` whenever `w = deg_{F_2}(P)` in `G0_AFFINE`.
   (Examples: `w = 3, d = 3 => T >= 8`; `w = 4, d = 4 => T >= 16`!)

### Theorem 3 (Even Symplectic Rank Law for Bilinear Inner Products `IP_b`)
At `(t_y, t_z) = (2, 2)` in `G0_AFFINE`, the 4-corner difference of a passive function `F(R)` across shifts `(0, Ay, Ay XOR Bz, Bz)` is `B_Q(Ay, Bz)` where `B_Q` is the alternating (`B_Q(u, u) = 0`) bilinear polarization of the quadratic part `Q` of `F`. Over `F_2`, every `w x w` alternating matrix has **even rank** `<= 2 * floor(w / 2)`. Thus `IP_b` (bilinear rank `b`) requires `w >= 2 * ceil(b / 2)` for `(2, 2)` calls (`w = 2` for `b = 1, 2`; `w = 4` for `b = 3`). Our Kissat `G_ALL_BIJ lin` UNSAT proof at `b = 3, w = 3, (2, 2)` (1.048s, DRAT-verified) shows that even arbitrary nonlinear bijections in `S_8` cannot bypass this rank-2 obstruction at `(2, 2)`.

### Theorem 4 (Universal `b = 2` Passive Catalytic Theorem over `F_2`)
There exists a single fixed work-register trajectory over `F_2` with `w = 5` work registers (`r = 6` bits total for 1-bit output; `7` bits for simultaneous 2-bit TreeEval node output), schedule `YYZZYYZZ` (`t_y = 4, t_z = 4`, `T = 8`), strict `full`-rank (`rank = 2`) simultaneous block accesses on every call, and `G1_QUAD_SANDWICH` (quadratic shears onto `R_4` only), whose passive output linear span `F_0, ..., F_7: F_2^5 -> F_2` contains **all 16/16 monomials** of `F_2[y_1, y_2, z_1, z_2]`. Consequently, EVERY ONE of the `65,536` `b = 2` TreeEval functions lies in `RP_{F_2}^pass(r = 6, t_y = 4, t_z = 4)` (exhaustively verified over all `16 x 1024 = 16,384` states, `FAIL = 0`).

### Theorem 5 (Characteristic-Free Disjoint-Block Catalytic Interpolation)
Over ANY commutative ring `K` (including `F_2`), any degree-`d` monomial `x_{i_1} ... x_{i_d}` (multilinear over `F_2`; over general ring `K != F_2`, non-multilinear monomials simply allow repeated indices in the tuple `(i_1, ..., i_d)`), and by linearity any degree-`d` polynomial `P(x_1, ..., x_s)`, is cleanly, passively computable in `G0_AFFINE` (zero nonlinear shears) with `w = d * s` work registers `(R^{(1)}, ..., R^{(d)}) in (K^s)^d` and `t = d + 1` strict `full`-rank simultaneous block calls visiting states:
- State `0`: `(R^{(1)}, ..., R^{(d)})`
- State `k` (`k = 1..d`): `(R^{(1)}, ..., R^{(k)} + x, ..., R^{(d)})`
via the telescoping ordered-partition polynomials:
`P_k(R^{(1)}, ..., R^{(k)}) = sum_{S_1 u ... u S_k = [d], S_j != empty} (-1)^{k-1} prod_{j=1}^k prod_{m in S_j} R^{(j)}_{i_m}`
with `F_k = P_k` (`k = 1..d`) and `F_0 = -sum_{k=1}^d P_k`. Expanding `R^{(k)} + x` splits `S_k = T_k u U`: the `U = empty` part cancels `F_0`; the `T_k != empty, U != empty` part at step `k` cancels identically against the `T_{k+1} = empty` part at step `k + 1` for `k = 1..d-1`; at `k = d` no `(d+1)`-partition exists; and at `k = 1` the `T_1 = empty` term equals `x_{i_1} ... x_{i_d}`. Moreover, by inclusion-exclusion over subsets of `[k]`, each `P_k` evaluates as a sum of `2^k <= 2^d` factored products (`sum_{A subset [k], A != empty} (-1)^{|A| - 1} prod_{m=1}^d (sum_{j in A} R^{(j)}_{i_m})`), which for `d = 2b` has `2^{2b}` terms -- `poly(n)` in TreeEval where `n = 2^h * poly(2^b)`, giving `O(b) <= O(log n)` clean space (NOT `d!`).
- **2-Block Corollary:** Any 2-block `P(y, z): F_2^b x F_2^b -> F_2` of degree `d <= 2b` lies in `G0_AFFINE` `RP_{F_2}^pass(r = 2bd + 1, t_y = d + 1, t_z = d + 1)` purely over `F_2` (no `F_q` field needed!).
- **Empirical Register Compression (`w = 2s`):** Kissat proved that `w = d*s` is not tight: `AND_2` (`d = 2`) achieves `t = 3` at `w = 4 = 2*2` (`FAIL = 0/128`), and `AND_3` (`d = 3`) achieves `t = 4` at `w = 6 = 2*3` (`FAIL = 0/1024`, vs `d*s = 9`)!

---

## 5. Phase 2 Exact Calibrated Frontier Tables over `F_2` (`r <= 6, b <= 3`)

All SAT entries below were independently re-simulated exhaustively over ALL `2^{r + 2b}` states (`FAIL = 0`). Every UNSAT entry explicitly specifies its exact gate class and access mode; `TO` denotes Kissat timeout (20s-30s) and is NEVER treated as an UNSAT lower bound.

### 5.1 Targets Catalog (Exact ANF over `F_2`)

| Target | `b` (`s`) | ANF Deg `d` | `Y<->Z` Sym | Exact ANF over `F_2` |
|---|---:|---:|---|---|
| `AND_11` | 1 (2) | 2 | Yes | `y1*z1` |
| `IP_2` | 2 (4) | 2 | Yes | `y1*z1 ^ y2*z2` |
| `EQ_2` | 2 (4) | 2 | Yes | `1 ^ z1 ^ z2 ^ z1*z2 ^ y1 ^ y1*z2 ^ y2 ^ y2*z1 ^ y1*y2` |
| `DEG2_MIXED` | 2 (4) | 2 | Yes | `y1*y2 ^ y1*z1 ^ y2*z2 ^ z1*z2` |
| `DEG3_Y1Y2Z1` | 2 (4) | 3 | No | `y1*y2*z1` |
| `DEG3_SYM` | 2 (4) | 3 | Yes | `y1*y2*z1 ^ y1*z1*z2` |
| `LT_2` | 2 (4) | 3 | No | `z1 ^ z2 ^ z1*z2 ^ y1*z1 ^ y1*z1*z2 ^ y2*z1 ^ y2*z2 ^ y1*y2*z1` |
| `AND_22` | 2 (4) | 4 | Yes | `y1*y2*z1*z2` |
| `TREEEVAL_T1` | 2 (4) | 4 | No | `y1*z1 ^ y1*y2 ^ y1*y2*z1*z2` |
| `IP_3` | 3 (6) | 2 | Yes | `y1*z1 ^ y2*z2 ^ y3*z3` |
| `DEG2_B3_MIXED` | 3 (6) | 2 | Yes | `y1*y2 ^ z1*z2 ^ y1*z1 ^ y2*z2 ^ y3*z3` |
| `DEG3_B3_MONO` | 3 (6) | 3 | No | `y1*y2*z1` |
| `DEG3_B3_CROSS` | 3 (6) | 3 | Yes | `y1*y2*z3 ^ y3*z1*z2` |
| `DEG3_B3_IC` | 3 (6) | 3 | Yes | `y1*y2*y3 ^ z1*z2*z3 ^ y1*z1 ^ y2*z2 ^ y3*z3` |
| `AND_33` | 3 (6) | 6 | Yes | `y1*y2*y3*z1*z2*z3` |

### 5.2 `b = 1` (`s = 2`) Exact Frontier: `AND_11 = y1*z1`

| `w` (`r`) | Proved UNSAT (Exact Class) | Exact Minimum SAT `(t_y, t_z)` | Gate Class / Mode | Clauses | Solve (s) | States |
|---:|---|---|---|---|---:|---:|
| 1 (2) | ALL `(t_y, t_z)` (Thm 2; SAT confirmed `(2,2),(3,3),(4,4)` `G_ALL_BIJ lin`) | None (impossible) | `G_ALL_BIJ lin` | 1,288 | 0.013 | -- |
| 2 (3) | `(1, k)` all `k` (Thm 1; SAT `(1,3)` `G_ALL_BIJ lin` 0.021s) | **`(2, 2)`** | `G0_AFFINE full` (`G1`, `G_ALL_BIJ` also SAT) | 972 | 0.006 | `0/32` |

Comparison to `F_q` (`q >= 3`): Characteristic 2 raises `r_min(y_1 z_1)` from `2` (`w = 1`, `t = (2,2)` over `F_5, F_7, F_11`) to `3` (`w = 2`, `t = (2,2)` over `F_2`).

### 5.3 `b = 2` (`s = 4`) Exact Frontier Summary (`r <= 6`)

| Target (Deg) | `w` (`r`) | Proved UNSAT Lower Bounds (Exact Class & Mode) | Best Verified SAT `(t_y, t_z)` (Class, Mode, Source) |
|---|---:|---|---|
| `IP_2` (2) | 1 (2) | ALL `(t_y, t_z)` (`G_ALL_BIJ lin`, Thm 2; `(2,2)` 0.012s) | None |
| `IP_2` (2) | 2 (3) | `(1, 2)` (`G_ALL_BIJ lin`, 0.028s; Thm 1) | **`(2, 2)`** (`G0_AFFINE full`, Kissat 0.024s, `0/128`) |
| `EQ_2` (2) | 2 (3) | `(2,2),(3,2),(3,3),(4,3)` (`G0_AFFINE == G_ALL_BIJ lin`, <=0.75s) | **`(4, 4)`** (`G0_AFFINE full`, Kissat 0.050s, `0/128`) |
| `EQ_2` (2) | 3 (4) | `(2,2)` `G_ALL_BIJ lin` (0.086s); `(3,2)` `G_ALL_BIJ full` (2.65s); `(3,3)` `G0_AFFINE lin` (2.57s) | **`(4, 4)`** (`G0_AFFINE full`, Kissat 0.057s, `0/256`) |
| `EQ_2` (2) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (0.402s); `(3,2)` `G0_AFFINE lin` (0.374s) | **`(3, 3)`** (`G0_AFFINE full`, Kissat 0.060s, `0/512`) |
| `DEG2_MIXED` (2) | 2 (3) | `(2,2),(3,2),(3,3),(4,3)` (`G0_AFFINE == G_ALL_BIJ lin`, <=0.57s) | **`(4, 4)`** (`G0_AFFINE full`, Kissat 0.122s, `0/128`) |
| `DEG2_MIXED` (2) | 3 (4) | `(2,2)` `G_ALL_BIJ lin` (0.089s); `(3,2)` `G_ALL_BIJ full` (1.79s); `(3,3)` `G0_AFFINE lin` (2.77s) | **`(4, 4)`** (`G0_AFFINE full`, Kissat 0.043s, `0/256`) |
| `DEG2_MIXED` (2) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (0.445s); `(3,2)` `G0_AFFINE lin` (0.344s) | **`(3, 3)`** (`G0_AFFINE full`, Kissat 0.092s, `0/512`) |
| `DEG3_Y1Y2Z1` (3) | 2 (3) | ALL `(t_y, t_z)` (`G_ALL_BIJ lin`, Thm 2; `(3,2)` 1.40s) | None |
| `DEG3_Y1Y2Z1` (3) | 3 (4) | `T < 8` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ lin` (0.23s); `(3,2)` `G_ALL_BIJ full` (9.34s) | **`(6, 2)`** (`G1_QUAD_SANDWICH full`, `F_4`-nested, `0/256`) |
| `DEG3_Y1Y2Z1` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (3.63s); `(3,2)` `G0_AFFINE lin` (9.99s) | `(6, 2)` (inherits `w=3`) |
| `DEG3_Y1Y2Z1` (3) | 5 (6) | `(2,2)` `G0_AFFINE lin` (0.89s) | **`(4, 2)`** (`G1_QUAD_SANDWICH full`, `AND_2`-3call nested, `0/1024`) |
| `DEG3_SYM` (3) | 2 (3) | ALL `(t_y, t_z)` (`G_ALL_BIJ lin`, Thm 2; `(3,2)` 0.72s) | None |
| `DEG3_SYM` (3) | 3 (4) | `T < 8` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ lin` (0.10s); `(3,2)` `G_ALL_BIJ full` (3.89s) | open at `w=3`; `(4,4)` at `w=5` |
| `DEG3_SYM` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (0.46s); `(3,2)` `G0_AFFINE lin` (7.04s) | open at `w=4`; `(4,4)` at `w=5` |
| `DEG3_SYM` (3) | 5 (6) | `(2,2)` `G0_AFFINE lin` (0.54s) | **`(4, 4)`** (`G1_QUAD_SANDWICH full`, Universal Thm 4, `0/1024`) |
| `LT_2` (3) | 2 (3) | ALL `(t_y, t_z)` (`G_ALL_BIJ lin`, Thm 2; `(3,2)` 0.15s) | None |
| `LT_2` (3) | 3 (4) | `T < 8` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ lin` (0.12s); `(3,2)` `G_ALL_BIJ full` (2.08s) | open at `w=3`; `(4,4)` at `w=5` |
| `LT_2` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (0.88s); `(3,2)` & `(4,2)` `G0_AFFINE lin` (0.39s, 1.00s) | open at `w=4`; `(4,4)` at `w=5` |
| `LT_2` (3) | 5 (6) | `(2,2),(3,2),(4,2)` `G0_AFFINE lin` (0.22s, 2.24s, 6.58s) | **`(4, 4)`** (`G1_QUAD_SANDWICH full`, Universal Thm 4, `0/1024`) |
| `AND_22` (4) | 3 (4) | ALL `T` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ lin` (0.27s); `(3,2)` `G_ALL_BIJ full` (3.09s) | **`(6, 6)`** (`G1_QUAD_SANDWICH full`, `F_4`-nested, `0/256`) |
| `AND_22` (4) | 4 (5) | `T < 16` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ full` (0.35s) | `(6, 6)` (inherits `w=3`) |
| `AND_22` (4) | 5 (6) | `(2,2)` `G0_AFFINE lin` (0.59s); `(3,3)` `G1_QUAD_SANDWICH full` TO (1.43M cl) | **`(4, 4)`** (`G1_QUAD_SANDWICH full`, Universal Thm 4, `0/1024`) |
| `TREEEVAL_T1` (4) | 3 (4) | ALL `T` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ lin` (0.14s); `(3,2)` `G_ALL_BIJ full` (3.16s) | **`(6, 6)`** (`G1_QUAD_SANDWICH full`, `F_4`-nested span 11/16 incl. `T1`) |
| `TREEEVAL_T1` (4) | 4 (5) | `T < 16` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ full` (1.42s) | `(6, 6)` (inherits `w=3`) |
| `TREEEVAL_T1` (4) | 5 (6) | `(2,2)` `G0_AFFINE lin` (0.36s); `(3,3)` `G1_QUAD_SANDWICH full` TO (1.43M cl) | **`(4, 4)`** (`G1_QUAD_SANDWICH full`, Universal Thm 4, `0/1024`) |

### 5.4 `b = 3` (`s = 6`) Exact Frontier Summary (`r <= 6`, plus `r = 7, 8` `AND_33` Scaling)

| Target (Deg) | `w` (`r`) | Proved UNSAT Lower Bounds (Exact Class, Clauses, Time) | Best Verified SAT `(t_y, t_z)` (Class, Mode, Clauses/Source, States) |
|---|---:|---|---|
| `IP_3` (2) | 2 (3) | `(2,2)` (13.6K cl, 0.05s), `(3,2)` (18.1K cl, 0.41s) `G0_AFFINE == G_ALL_BIJ lin` | **`(3, 3)`** (`G0_AFFINE lin`, 22.7K cl, 0.21s, `0/512`) |
| `IP_3` (2) | 3 (4) | `(2,2)` `G_ALL_BIJ lin` (186.2K cl, 1.05s, DRAT); `(3,2)` `G0_AFFINE lin` (54.0K cl, 15.36s) | **`(3, 3)`** (`G0_AFFINE full`, 67.5K cl, 0.31s, `0/1024`) |
| `IP_3` (2) | 4 (5) | `(1, k)` (Thm 1) | **`(2, 2)`** (`G0_AFFINE full`, 127.1K cl, 0.12s, `0/2048`) |
| `IP_3` (2) | 5 (6) | `(1, k)` (Thm 1) | **`(2, 2)`** (`G0_AFFINE full`, 447.2K cl, 0.80s, `0/4096`) |
| `DEG2_B3_MIXED` (2) | 3 (4) | `(2,2)` `G_ALL_BIJ full` (185.2K cl, 0.16s); `(3,3)` `G0_AFFINE lin` (67.7K cl, 1.90s) | open `w=3`; `(3,3)` at `w=4` |
| `DEG2_B3_MIXED` (2) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (780.9K cl, 1.07s); `(3,2)` `G0_AFFINE lin` (170.3K cl, 1.32s) | **`(3, 3)`** (`G0_AFFINE full`, 212.9K cl, 4.88s, `0/2048`) |
| `DEG2_B3_MIXED` (2) | 5 (6) | `(2,2)` (447.5K cl, 2.59s), `(3,2)` (597.8K cl, 7.09s) `G0_AFFINE lin` | **`(3, 3)`** (`G0_AFFINE full`, 747.8K cl, 1.49s, `0/4096`) |
| `DEG3_B3_MONO` (3) | 3 (4) | `(2,2)` `G_ALL_BIJ full` (185.2K cl, 0.30s); `T < 8` `G0_AFFINE lin` (Thm 2) | `(6, 2)` (`G1_QUAD_SANDWICH lin`, from `b=2`) |
| `DEG3_B3_MONO` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (780.9K cl, 8.76s); `(3,2)` `G0_AFFINE lin` (170.3K cl, 12.41s) | `(6, 2)` (inherits `w=3`) |
| `DEG3_B3_MONO` (3) | 5 (6) | `(2,2)` `G0_AFFINE lin` (447.5K cl, 4.48s) | **`(4, 2)`** (`G1_QUAD_SANDWICH lin`, `AND_2`-nested, `0/4096`) |
| `DEG3_B3_CROSS` (3) | 3 (4) | `(2,2)` `G_ALL_BIJ full` (185.2K cl, 0.25s); `T < 8` `G0_AFFINE lin` (Thm 2) | open (`w <= 5`) |
| `DEG3_B3_CROSS` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (780.9K cl, 5.45s); `(2,2)` `G0_AFFINE lin` (127.3K cl, 0.37s) | open |
| `DEG3_B3_CROSS` (3) | 5 (6) | `(2,2)` `G0_AFFINE lin` (447.5K cl, 15.44s) | open |
| `DEG3_B3_IC` (3) | 3 (4) | `(2,2)` `G_ALL_BIJ full` (185.2K cl, 0.27s); `T < 8` `G0_AFFINE lin` (Thm 2) | open |
| `DEG3_B3_IC` (3) | 4 (5) | `(2,2)` `G_ALL_BIJ full` (780.9K cl, 1.92s); `(3,2)` `G0_AFFINE lin` (170.3K cl, 1.66s) | open |
| `DEG3_B3_IC` (3) | 5 (6) | `(2,2)` (447.5K cl, 3.03s), `(3,2)` (597.8K cl, 16.80s) `G0_AFFINE lin` | open |
| `AND_33` (6) | 3 (4) | ALL `T` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ full` (185.2K cl, 0.28s) | open at `w=3` |
| `AND_33` (6) | 4 (5) | ALL `T` `G0_AFFINE lin` (Thm 2); `(2,2)` `G_ALL_BIJ full` (780.9K cl, 3.53s) | **`(14, 14)`** (`G_ALL_BIJ full`, `F_8`-nested, `0/2048`) |
| `AND_33` (6) | 5 (6) | ALL `T` `G0_AFFINE lin` (Thm 2) | **`(10, 10)`** (`G_ALL_BIJ full`, `AND_3(w=4,t=6)`-nested, `0/4096`) |
| `AND_33` (6) | 6 (7)* | (*extension beyond `r<=6` for scaling) | **`(8, 8)`** (`G_ALL_BIJ full`, `AND_3(w=5,t=5)`-nested, `0/8192`) |
| `AND_33` (6) | 7 (8)* | (*extension beyond `r<=6` for scaling) | **`(6, 6)`** (`G_ALL_BIJ full`, `AND_3(w=6,t=4)`-nested, `0/16384`) |

---

## 6. Necessary-Condition Diagnostic Only: Single-Block `AND_s` (`s = 2, 3, 4`)

**CRITICAL INTERPRETATION WARNING (per #62):** Single-block `AND_s` accesses ALL `s` input bits simultaneously in one call. For `s = 2b`, any UNSAT lower bound `t_min(AND_{2b}, lin)` is a valid necessary lower bound on `T = t_y + t_z` for 2-block `AND_{b,b}`, whereas a single-block SAT construction is **NOT** a valid TreeEval program (a TreeEval parent cannot invoke left and right children in the same recursive call).

| Target | `w` (`r`) | Proved UNSAT (Exact Class & Mode) | Best Verified SAT `t` (Class, Mode, Solve Time) |
|---|---:|---|---|
| `AND_2` (`s=2`) | 2 (3) | `t = 2, 3` (`G0_AFFINE == G_ALL_BIJ lin`, 0.005s) | **`t = 4`** (`G0_AFFINE full`, 0.004s, `0/32`) |
| `AND_2` (`s=2`) | 3 (4) | `t = 2, 3` (`G_ALL_BIJ lin`, 0.033s, DRAT-verified!) | **`t = 4`** (`G0_AFFINE full`, 0.016s, `0/64`) |
| `AND_2` (`s=2`) | 4 (5) | `t = 2` (`G_ALL_BIJ lin`, 0.034s) | **`t = 3`** (`G0_AFFINE full`, 0.004s, `0/128`) |
| `AND_2` (`s=2`) | 5 (6) | `t = 2` (`G_ALL_BIJ lin`, 0.099s) | **`t = 3`** (`G0_AFFINE full`, 0.026s, `0/256`) |
| `AND_3` (`s=3`) | 3 (4) | `t = 2, 3` (`G_ALL_BIJ lin`, 0.118s); `t < 8` `G0_AFFINE lin` (Thm 2) | **`t = 8`** (`G0_AFFINE full`, `F_8` norm, `0/128`) |
| `AND_3` (`s=3`) | 4 (5) | `t = 2, 3` (`G_ALL_BIJ lin`, 0.456s); `t = 4, 5` TO | **`t = 6`** (`G0_AFFINE full`, 1.791s, `0/256`) |
| `AND_3` (`s=3`) | 5 (6) | `t = 2` `G_ALL_BIJ lin` (0.289s); `t = 3` `G0_AFFINE lin` (4.855s) | **`t = 5`** (`G0_AFFINE full`, 1.365s, `0/512`) |
| `AND_3` (`s=3`) | 6 (7)* | (*scaling probe beyond `r<=6`) | **`t = 4`** (`G0_AFFINE full`, 1.202s, `0/1024`) |
| `AND_4` (`s=4`) | 3 (4) | ALL `t` `G0_AFFINE`; `t = 2, 3` `G_ALL_BIJ lin` (0.270s); `t = 4` TO | `t <= 12` (from 2-block `AND_22` `w=3 (6,6)`) |
| `AND_4` (`s=4`) | 4 (5) | `t < 16` `G0_AFFINE` (Thm 2); `t = 2, 3` `G_ALL_BIJ lin` (1.740s); `t = 4` TO | `t <= 12` (inherits `w=3`) |
| `AND_4` (`s=4`) | 5 (6) | `t = 2, 3` `G_ALL_BIJ lin` (617.7K cl, 14.44s); `t = 4` TO | `t <= 8` (from 2-block `AND_22` `w=5 (4,4)`) |

**Empirical Diagnostic Sanity Check (Confirming Blueprint #62):**
- At `s = 2, w = 4 (r = 5)`: single-block `AND_2` achieves **`t = 3`**, whereas 2-block `AND_11` unconditionally requires **`T = t_y + t_z >= 4`**! Thus single-block `AND_2` gives a valid (slightly loose) lower bound `3 <= 4`, and proves empirically why single-block constructions CANNOT be used as TreeEval construction proxies.
- At `s = 4, w = 5 (r = 6)`: single-block `AND_4` proves **`t >= 4`** unconditionally across `G_ALL_BIJ lin` (617.7K clauses, 14.44s), matching `T = t_y + t_z >= 4` (our 2-block UNSAT proofs further push `AND_22` past `(2, 2)` at `w = 3, 4` and `(3, 2)` at `w = 3` `full`).
- Unexpected positive spin-off: Probing single-block `AND_2` and `AND_3` revealed the sharp `w = 2s => t = s + 1` transition in `G0_AFFINE`, which directly yielded our universal `b = 2, w = 5 (4, 4)` construction and our `b = 3` `AND_33` `(10, 10)` / `(6, 6)` constructions!

---

## 7. Door A Synthesis: `F_2` vs Cook-Mertz `F_q` vs TreeEval `L` Threshold

### 7.1 Side-by-Side Comparison (`b = 1, 2, 3` Maximal-Degree 2-Block `AND_{b,b}`, `d = 2b`)

| `b` (`s = 2b`, `d = 2b`) | Cook-Mertz `F_q` (`q > 2b+1`) | Disjoint-Block `F_2` (`G0_AFFINE full`) | Nested-Shear `F_2` (Verified `full`) | Door A Target (`TreeEval in L`) |
|---|---|---|---|---|
| `b = 1` (`d = 2`) | `F_5`: `r = 3` (9 bits), `t = (3, 3)` [polar: `r = 2` (6 bits), `(2, 2)`] | `r = 9` (9 bits), `t = (3, 3)` | `r = 3` (3 bits), **`t = (2, 2)`** (`G0_AFFINE`) | `r = O(b)` bits, `t = (O(1), O(1))` |
| `b = 2` (`d = 4`) | `F_7`: `r = 5` (15 bits), `t = (5, 5)` | `r = 17` (17 bits), `t = (5, 5)` | `r = 4` (4 bits): `(6, 6)`; **`r = 6` (6 bits): `(4, 4)`** (Universal all `65,536` `P`!) | `r = O(b)` bits, `t = (O(1), O(1))` |
| `b = 3` (`d = 6`) | `F_11`: `r = 7` (28 bits), `t = (7, 7)` | `r = 37` (37 bits), `t = (7, 7)` | `r = 5`: `(14, 14)`; `r = 6`: `(10, 10)`; **`r = 8` (8 bits): `(6, 6)`** | `r = O(b)` bits, `t = (O(1), O(1))` |
| General `b` (`d = 2b`) | `q ~ 2b`: `O(b log b)` bits, `(2b + 1, 2b + 1)` calls | `O(b^2)` bits, `(2b + 1, 2b + 1)` calls (zero shears!) | Conjectured `r = 2b + 2` bits, `(2b, 2b)` calls (via `AND_b` at `w = 2b, t = b + 1`) | **`O(b)` bits, `(O(1), O(1))` calls** (or `b^{O(1)}` bits for `CSPACE(O(log n), log^{O(1)} n)`) |

### 7.2 Where the Exact Gap to Door A Sits

In a binary TreeEval instance of height `h` and node bit-width `b` (input size `n = 2^h * poly(2^b)`), recursive evaluation with Lemma 8 passive register recycling requires:
- **Catalytic space:** `max{r, s_child + 1} = O(r)` bits (constant across all `h` levels!).
- **Clean recursion stack space:** `h * ceil(log_2(t_y + t_z))` bits across height `h` (plus `O(log(instruction_count))` clean space by Buhrman Lemma 15).

Our calibration cleanly separates the **two** obstructions separating Cook-Mertz's `O(log n * log log n)` bound from `L`:
1. **The `log q` Register-Bit Overhead (RESOLVED over `F_2`):** Over `F_2`, we DO NOT pay `log q = O(log b)` bits per register. Both Disjoint-Block `G0_AFFINE` (`O(b^2)` bits) and Nested-Shear `F_2` (`2b + 2` bits for `b = 1, 2, 3`) eliminate the `log q` field blowup completely while matching or slightly beating Cook-Mertz's `(2b + 1, 2b + 1)` call count!
2. **The `Theta(b)` Block-Call Overhead (OPEN -- THE EXACT DOOR A WALL):** Because stack space is `h * log_2(t_y + t_z)`, ANY construction with `t_y, t_z = Theta(b)` still incurs `O(h * log b)` clean stack bits (still `O(log n * log log n)` when `b = Theta(log n)` or `h = log n / log log n`), AND note that the passive output polynomials `F_k` in Disjoint-Block / truth-table interpolation can also have large circuit size unless uniform. Breaking `t_y, t_z = Theta(b)` down to **`t_y, t_z = O(1)`** for arbitrary degree-`2b` bivariate polynomials over `F_2` (with polynomial instruction count) is the exact unsolved bottleneck of Door A. At `r <= 6, b <= 3`, our exact full-semantics calibration rules out `(t_y, t_z) = (2, 2)` for every tested degree-`>= 3` function across `G_ALL_BIJ` (`w <= 4`, `full`; `w = 3`, `lin`) and `G0_AFFINE` (`w <= 5`, `lin`), and rules out `(3, 2)` at `w = 3` (`G_ALL_BIJ full`), finding zero sign of a characteristic-2 `O(1)`-call degree-amplification mechanism in the calibrated regime.

---

## 8. Independent Verification & Reproducibility

All raw probe records (287 SAT probes across Phase 1, Phase 2A, Phase 2B, and `AND_s` diagnostics, plus 15 Cook-Mertz `F_q` controls and 15 explicit verified witnesses = 317 total records) are archived in `evidence_n11_f2cal.json`.

Run the completely standalone verifier:
```bash
python3 verify_n11_f2cal.py
```
This independently:
1. Re-simulates EVERY 2-block `F_2` SAT and explicit witness over all `2^{r + 2b}` initial `(R, O, y, z)` states (checking bijection validity, passivity, schedule counts, access-matrix ranks, exact catalytic reset, and exact output).
2. Re-simulates EVERY single-block `AND_s` SAT witness over all `2^{r + s}` initial states.
3. Re-verifies ALL 15 Cook-Mertz `F_q` (`q = 5, 7, 11`) positive controls exhaustively.
4. Re-verifies the closed-form Disjoint-Block `F_2` Interpolation Theorem for `d = 2` (`w = 4, t = 3`) and `d = 3` (`w = 9, t = 4`).
5. Re-runs Kissat 4.0.4 with ASCII DRAT proof emission on 6 key UNSAT boundary instances and independently verifies EVERY RUP, RAT, and deletion step all the way to empty clause `0` using our standalone C99 DRAT/RUP checker `drat_checker.c` (plus 4 positive/negative checker self-tests confirming bogus proofs are rejected).
6. Audits strict pure ASCII across every `.md`, `.py`, `.json`, `.txt`, `.c`, `.h` file in this directory.
