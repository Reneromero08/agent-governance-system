# Stage N12-B: Door B Master-Key Closure (Lean 4.35.0) and *-Algebra / Structured Matrix-Operator Probe

## Executive Summary and Honest Door B Verdict

**Verdict: Door B uniform `O(poly(m, k))` polynomial/triangular matrix-operator catalysis is CAPPED across all Lean-proved scalar-algebra, triangular `NoVar i` bilinear multiplicative-access, passive multi-trace (trace-free working shears), `*-algebra`, `diag`, and Hadamard models, and empirically zero-hit at `m = 5, 6` for conjugation-only `S R S^{-1}` (not Lean-proved).** Outside this sealed scope lie in-place group-action accesses (`R_i <- R_i * (I + X)`), rational/birational inversions (`R_i^{-1}`), and coordinate/diagonal projection operators (`const S + diag` or entrywise circuits, which scale exponentially as `m^k` in degree `k`).

Stage N12-B closes every remaining polynomial/triangular free-algebra and uniform structured-operator escape hatch for non-commutative catalytic matrix powering (`O <- O + f(X)` over general `M_m(K)` with `m >= N + 1`) via **three unconditional zero-Mathlib Lean 4.35.0 barrier theorems** (23 non-vacuous kernel-audited theorems across 8,567 lines, ZERO `sorry`, ZERO `native_decide`, independently checked by strictly sequential leaf-only `leanchecker --verbose`), combined with **calibrated exact-`Q` and `F_p` on-variety probes** at `m = 5, 6, 7, 8, 10` revealing a sharp **3-tier operator dichotomy**:

1. **Tier 1 -- Unconditionally Sealed in Zero-Mathlib Lean 4.35.0 (independent of `m`):**
   - **Base NC Algebra (`Barrier.lean`, from N11-A):** `{+, *, scalar}` passive (`O <- O + f(X)`) and non-passive pure-power (`O <- O + c0 * 1 + c * X^N`) programs satisfy `N <= t - 1`.
   - **Theorem A (`MulBarrier.lean`) -- Triangular `NoVar i` Multiplicative / Controlled Access & Register-Weighted Multiplicative Output:** Allowing arbitrary triangular (`NoVar i`) bilinear controlled input accesses `R_i += sum p_k(R_{!=i}) * X * q_k(R_{!=i})` and register-weighted multiplicative output `O += R_b * (c * X^N)` still satisfies `N <= t_add + 2 * t_mul - 1 <= 2t - 1` unconditionally (both passive and non-passive pure power `c0 * 1 + c * X^N`), proved by exact 4-instruction catalytic compilation using one fresh register `T` restored from arbitrary `T0`. Certified sharp at `t = 1` (`X^1` achieved, `X^2` impossible). Scope boundary: `NoVar i` covers triangular bilinear shears and excludes in-place group-action accesses `R_i <- R_i * (I + X)` and birational inversions `R_i^{-1}`.
   - **Theorem B (`TraceBarrier.lean`) -- Cyclic-Cut Trace & Multi-Trace Barrier:** Even when passive scalar outputs allow arbitrary polynomials in traces `O_scalar += P(tr(W_1(R)), ..., tr(W_k(R)))` (with trace-free `NCPoly` working shears in `TracePassInstr`), every clean `t`-access program satisfies `natCastK N * coeff(f, N) = 0` for all `N >= max(2, t)` (so `coeff = 0` over `Q`, char `0`, or char `p > N`), proved via `X = eps * P_N` over `Mat (TruncPoly K (N+1)) N` and the cyclic cut subalgebra `InCircCut c`. Certified non-vacuous (`tr((eps * P_4)^4)` at `eps^4` equals `4`) and sharp via finite differences achieving `(k!) * tr(X^k)` in `k + 1` accesses.
   - **Theorem C (`StarBarrier.lean`) -- `*-Algebra` (`R^T`) + `diag(R)` + Hadamard (`A o B`):** Even allowing `R^T`, `diag(R)`, Hadamard product `A o B`, and `R_i += lam * X + mu * X^T` input accesses, every clean `t`-access passive program (`O <- O + f(X)`) AND every clean `t`-access non-passive pure-power program (`O <- O + c0 * 1 + c * X^N`) still satisfies `N <= t - 1` unconditionally, proved via `X = eps * J_N` over `Mat (TruncPoly K (N+1)) (N+1)`, the symmetric block-diagonal cut subalgebra `InSymCut cut = M_{cut+1} (+) M_{N-cut}`, and paired off-diagonal transvections `transv2`.

2. **Tier 2 -- Cyclic Conjugation Only (`{+, *, S R S^{-1}}`, NO constant shift matrix `S` -- Empirically Sealed on General `M_5, M_6`, Not Lean-Proved):**
   - **Breaks all single-diagonal / Jordan-block cut barriers:** On 1-diagonal weighted cyclic shifts `X = D(x) * P_m` (including Jordan blocks `X = J_m`) with 1-diagonal catalytic registers, `{+, *, S^s R S^{-s}}` ALONE (NO `diag`, NO `R^T`, NO Hadamard, NO constant `S`) achieves an explicit **exact-`Q` clean `t = 4` program using only 5 `O(1)` matrix registers** (independent of `m`!) for BOTH `X^4` (`m = 5, 6, 7`) and `X^5` (`m = 6, 7, 8, 10`), restoring all registers identically.
   - **Fails immediately on dense catalytic tapes and multi-diagonal / general matrices:** Evaluating that exact 5-register program on `X = J_6` with arbitrary dense initial registers `(U0, V0)` preserves restoration (`True`) but breaks the output (`O == X^5: False`). Moreover, in `m=1`-calibrated polarized `X^4` probes (which pass `m = 1` with `rk = 15/15`, `fresh = True`), `conj` with `shifts = [0, m-1]` hits `wshift` (`m = 5`: `rk = 1848/1848`, `FEAS = True`, `fresh = True`) and drops IMMEDIATELY to `FEAS = False` on 2-off-diagonal matrices `X = D(a) P_m + D(b) P_m^2` (`m = 5`: `rk = 2096/2097`) and on general dense `M_5` (`rk = 2096/2097`) and `M_6` (`rk = 2560/2561`), as well as across orbit-relaxed `conj_s2`, `conj_s3`, `had_conj_s2`, and ungraded/non-passive `conj` probes.

3. **Tier 3 -- Constant Shift Matrix `S` (`S * R`, `R * S`) + `diag(R)` (Coordinate/Diagonal Extraction):**
   - Adding constant `S` unlocks the cyclic-diagonal projectors `pi_{p, d}(A) = S^p diag(A S^{-d}) S^{-p}`, whose outputs are commuting diagonal matrices. Polarizing the exact-`Q` commutative `t = 4 -> X^5` identity (`b = [0, 1, 2, 4]`, `c = [3, -8, 6, -1]`) yields an explicit **exact-`Q` clean `t = 4` program on arbitrary dense `X` and arbitrary dense catalytic registers** for BOTH `X^4` (verified `m = 5, 6, 7, 8`) and `X^5` (verified `m = 5, 6`).
   - **Honest complexity assessment (does NOT beat the Door B scaling wall):** This construction uses `m^2 + 1` packed matrix registers (`m^4 + m^2` scalars, comparable to Vinciguerra's `T_sym` baseline of `m^4/2 + m^2/2` scalars) and `m^N` output cyclic-offset tuples (`O(m^6)` scalar ops for `X^5`, vs `O(m^{10})` naive `T_sym` monomials). For general degree `k` (`X^k` or `IMM_{m, k}`), separating non-commuting matrix products into commuting cyclic diagonals requires enumerating `m^k` cyclic-offset paths -- **exponential in `k`**, NOT `O(poly(m, k))`. Thus constant `S` + `diag` simply recovers entrywise/coordinate commuting catalysis inside `M_m(K)` rather than achieving uniform operator-level matrix catalysis.

Note on `IMM_{m, 4} = X_1 X_2 X_3 X_4`: Specializing `X_1 = X_2 = X_3 = X_4 = X` shows every unconditional `X^4` barrier at `t = 4` (Theorems A, B, C) immediately rules out clean `t = 4` computation of `IMM_{m, 4}` (and in fact computing `X_1 X_2 X_3 X_4` cleanly with 1 access per distinct `X_i` is already impossible even at `m = 1` because no single-access register shift in `X_i` can restore `X_i`).

---

## Part 1: Zero-Mathlib Lean 4.35.0 Formal Closure (Theorems A, B, C)

All formal proofs live under `lean_proofs/` using `leanprover/lean4:v4.35.0`, ZERO Mathlib dependencies, `autoImplicit = false`, `linter.unusedVariables = true`, and `linter.deprecated = true`. `lake build` succeeds with 0 errors and 0 warnings across 11 `.lean` files totaling **8,567 lines**.

### Module Inventory

| Module | Lines | Role |
|---|---:|---|
| `CatalyticN12/Ring.lean` | 313 | General non-commutative associative `NRing`, `CRing`, `KAlg` (NO `mul_comm` on `A`) |
| `CatalyticN12/Mat.lean` | 468 | Square matrices `Mat R n`, `KAlg` instance, matrix multiplication lemmas |
| `CatalyticN12/NCProgram.lean` | 395 | Free NC polynomials, passive/general catalytic register programs |
| `CatalyticN12/Barrier.lean` | 1,312 | Base N11-A upper-triangular cut barrier (`N <= t - 1`, passive & non-passive pure power) |
| `CatalyticN12/FiniteDiff.lean` | 740 | Constructive finite-difference sharpness witness (`t = k + 1` achieves `(k!) * X^k`) |
| `CatalyticN12/TruncPoly.lean` | 552 | Explicit `TruncPoly K n` (`K[eps]/(eps^n)` Cauchy product), `Mat.trace` linearity & cyclicity |
| `CatalyticN12/MulBarrier.lean` | 1,136 | **Theorem A**: triangular `NoVar i` multiplicative/controlled access & reg-mul output barrier (`N <= 2t - 1`) |
| `CatalyticN12/TraceBarrier.lean` | 1,664 | **Theorem B**: cyclic-cut trace & passive multi-trace polynomial barrier (`N * coeff = 0`) |
| `CatalyticN12/StarBarrier.lean` | 1,936 | **Theorem C**: `*-algebra` (`R^T`) + `diag(R)` + Hadamard (`A o B`) barrier (`N <= t - 1`) |
| `CatalyticN12.lean` | 10 | Root import bundle |
| `AxiomAudit.lean` | 41 | Formal `#print axioms` audit of all 23 non-vacuous main theorems |
| **Total** | **8,567** | **0 `sorry`, 0 `admit`, 0 `native_decide`, 0 custom `axiom`, 0 warnings** |

### Theorem A: Triangular `NoVar i` Multiplicative / Controlled Access & Register-Weighted Output (`MulBarrier.lean`)

- **Model & Scope:** `MulGenInstr K m` and `MulPassInstr K m` allow arbitrary finite triangular (`NoVar i`, `MulBarrier.lean:337-338,578-579`) bilinear controlled input accesses `R_i += sum_k p_k(R_{!=i}) * X * q_k(R_{!=i})` (`evalBilinear`), alongside ordinary polynomial shears `R_i += p(R_{!=i})`, ordinary additive accesses `R_i += c * X`, and passive output updates `O += F(R)`. Explicitly outside this `NoVar i` scope are in-place multiplicative group-action accesses (`R_i <- R_i * (I + X)`) and rational/birational inversions (`R_i^{-1}`).
- **Exact Catalytic Compilation (Key Insight):** Using one fresh catalytic work register `T = Fin.last m` with ARBITRARY initial content `T0`, a naive `T += X; R_i += B(T); T -= X` leaks `B(T0)`. The exact 4-instruction sequence:
  1. `R_i += -B(T)`
  2. `T += X`
  3. `R_i += B(T)`
  4. `T += -X`
  cancels `B(T0)` identically by bilinearity (`-B(T0) + B(T0 + X) = B(X)`), restores `T = T0` identically, and consumes exactly **2 additive accesses per multiplicative access** (`1` per ordinary additive access), giving total additive access count `compiledAccesses P = addCount P + 2 * mulCount P <= 2 * totalAccesses P`.
- **Certified Theorems:**
  - `mulAccess_passive_barrier_universal` / `mulAccess_passive_barrier_2t`: Every clean passive multiplicative-access program computing `O <- O + f(X)` satisfies `coeff f N = 0` for all `N >= max(2, compiledAccesses P)` (and in particular for all `N >= max(2, 2 * totalAccesses P)`, so `N <= 2t - 1`).
  - `mulAccess_passive_regMulOutput_barrier`: Non-vacuously rules out register-multiplied output `O <- O + R0 bIdx * (c * X^N)` via syntactic register-index shift `shiftPassProgOne` (`R_b |-> 1 + R_b`).
  - `mulAccess_nonpassive_pure_power_barrier_universal` / `mulAccess_nonpassive_pure_power_barrier_2t`: Same `N <= 2t - 1` barrier for non-passive multiplicative-access pure-power programs `O <- O + c0 * 1 + c * X^N`.
- **Non-Vacuity and Sharpness:**
  - `mulAccess_t1_achieves_x1`: Explicit `t = 1` multiplicative-access program computing `X^1`.
  - `mulAccess_t1_cannot_reach_x2`: Proves no clean `t = 1` multiplicative-access program can compute `X^2` (certifying `N <= 2t - 1` is **exact/sharp at `t = 1`**).
  - `mulAccess_t2_cannot_reach_x4`: Certifies `t = 2` cannot reach `X^4`.
  - Empirical sharpness check at `m = 5` (`probe_multiplicative_access_sharpness`): `t_user = 3` (1 work add + 1 mul output + 1 work sub, `t_compiled = 4`) achieves `X^2` (`rk = 4/4`) and fails `X^3` (`rk = 5/6`); `t_user = 4` (`2` add + `2` mulOut, `t_compiled = 6`) achieves `X^3` (`rk = 8/8`) and fails `X^4` (`rk = 10/11`) and `X^5` (`rk = 12/13`); `t_user = 6` (`3` add + `3` mulOut, `t_compiled = 9`) achieves `X^3, X^4, X^5`.

### Theorem B: Cyclic-Cut Trace & Multi-Trace Barrier (`TraceBarrier.lean`)

- **Model & Scope:** `TracePassInstr K m` (`TraceBarrier.lean:1308-1312`) permits arbitrary polynomials in traces `O_scalar += P(tr(W_1(R)), ..., tr(W_k(R)))` (`TracePoly K m`) in the passive scalar output `O_scalar`, while working register shears are trace-free `NCPoly` (`R_i += p(R_{!=i})`, `R_i += c * X`). Note: because `tr(p(R))` is `eps^0`-constant inside `InCircCut c`, the `IsConstPoly` + `InCircCut` proof method extends cleanly to scalar trace-feedback shears `R_i += tr(p(R_{!=i})) * q(R_{!=i})`, while the current Lean formalization covers trace-free working shears.
- **Proof Architecture:** Work in `Mat (TruncPoly K (N+1)) N` (`K[eps]/(eps^{N+1})` explicit Cauchy-product structure `TruncPoly`) with the cyclic shift input `X = eps * P_N` (so `(X^N)_{i,i} = eps^N` and `tr(X^N) = N * eps^N`). Restrict initial registers to `IsCircGraded` (`j != (i + d) % N -> M i j d = 0`) and `HasScalarConst`. For any cyclic cut `c : Fin N`, define `InCircCut c`: entry `(i, j)` at `eps^d` vanishes whenever the cyclic path from `i` to `j` of length `d` crosses edge `(c, (c + 1) % N)`.
  - Crucially, if `M` satisfies `IsCircGraded` and `InCircCut c`, then `M i i d = 0` for ALL `0 < d < N` (by `IsCircGraded`) AND `M i i N = 0` (by `InCircCut c`, since a length-`N` cycle crosses every cut!). Hence `tr(M)` is a **pure constant polynomial** (`IsConstPoly (Mat.trace M)`).
  - Because `IsConstPoly` is closed under `+`, `*`, and scalar multiplication, **every arbitrary polynomial in traces `P(tr(W_1(R)), ..., tr(W_k(R)))`** is also a pure constant polynomial and therefore has `eps^N` coefficient `0`!
  - By `exists_good_circ`, for `N >= max(2, t)` there exists a clean initial state `R0` such that at every interval between accesses, all registers lie in `InCircCut c_k` for some cut `c_k`. Thus the `eps^N` coefficient of `O_final - O_init` is `0`, whereas `tr(f(eps * P_N))` has `eps^N` coefficient `natCastK N * coeff f N`.
- **Certified Theorems:**
  - `trace_passive_barrier` / `trace_passive_barrier_universal`: `natCastK N * coeff f N = 0` for all `N >= max(2, t)` (giving `coeff f N = 0` over `Q`, char `0`, or char `p > N`, with zero characteristic-dividing-`N` vacuity).
  - Non-vacuity and sharpness: `nonvac_circShift_trace_nonzero` (`tr((eps * P_4)^4)` at `eps^4` equals `4` in `Int`), `traceFdProg_accessCount` / `traceFdProg_correct_mat` (explicit `t = k + 1` program achieving `(k!) * tr(X^k)`), `nonvac_trace_t4_no_trX4`.

### Theorem C: `*-Algebra` (`R^T`) + `diag(R)` + Hadamard (`A o B`) Barrier (`StarBarrier.lean`)

- **Why `eps`-Grading Solves the `X * X^T` Obstruction:** Over raw `Mat K (N+1)` with `X = J_N`, the upper-triangular invariant `IsUpper` breaks immediately because `X^T` is lower-triangular and `X * X^T` feeds degree-1 entries back onto the diagonal (degree 0). Working instead over `Mat (TruncPoly K (N+1)) (N+1)` with `X = eps * J_N` keeps `X * X^T = eps^2 * J_N J_N^T` strictly in degree `eps^2`, NEVER feeding back into `eps^0`!
- **Symmetric Block-Diagonal Cut Subalgebra `InSymCut cut`:** Define `InSymCut cut M` to mean `M a b d = 0` for all `d >= 1` whenever `(a <= cut < b)` OR `(b <= cut < a)` (the direct sum `M_{cut+1} (+) M_{N-cut}` at all positive `eps`-degrees), paired with `HasScalarConstDiag` at `eps^0`.
  - `InSymCut cut` is closed under ALL 9 operations: `0`, `1`, `+`, `-`, `*`, scalar multiplication `smul`, **`R^T` (transpose)**, **`diag(R)`**, and **`Hadamard` (`A o B`)**!
  - At degree `eps^1`, the off-diagonal pair `{(a, b), (b, a)}` (`a < b`) decouples completely from diagonal entries and all other pairs: `diag` and `Hadamard` have derivative `0` off-diagonal (since `eps^0` is scalar diagonal), `R^T` swaps the two pair components, and `*` acts linearly via the `eps^0` scalar constants. Thus every `StarExpr` shear induces an unconditionally invertible 2-component paired transvection `transv2` on `Fin m -> K x K`!
  - Even allowing input accesses of the combined form `R_i += lam * X + mu * X^T`, `exists_good_star` constructs an initial state keeping every inter-access interval inside some `InSymCut cut_k` (`0 <= cut_k < N`), forcing the `(0, N)` entry at `eps^N` of every output step to vanish identically while `(eps * J_N)^N` has `(0, N)` entry `1 * eps^N`!
- **Certified Theorems:**
  - `star_passive_barrier` / `star_passive_barrier_universal`: Every clean passive `{+, *, R^T, diag, Hadamard}` program (with `lam * X + mu * X^T` accesses) computing `O <- O + f(X)` satisfies `coeff f N = 0` for all `N >= max(2, t)`.
  - `star_nonpassive_pure_power_barrier` / `star_nonpassive_pure_power_barrier_universal`: Same `N <= t - 1` barrier for non-passive **pure-power** programs `O <- O + c0 * 1 + c * X^N` (scoped explicitly to pure powers `c0 * 1 + c * X^N` rather than arbitrary non-passive `f(X)`).
  - Non-vacuity: `nonvac_star_ops_nontrivial` (proving `matTrans`, `matDiag`, `matHad` are all genuinely non-degenerate on `Mat`), `nonvac_star_passive_t4_no_x4`, `nonvac_star_nonpassive_t4_no_x4`.

### Kernel Verification Receipts (`AxiomAudit` & Sequential Leaf-Only `leanchecker`)

- **AxiomAudit (`lean_proofs/axiom_audit_output.txt`):** All **23** non-vacuous audited theorems depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}` (ZERO `sorryAx`, ZERO `Lean.ofReduceBool`).
- **Sequential Leaf-Only `leanchecker --verbose` (`lean_proofs/leanchecker_receipt.txt`):** Run strictly one leaf submodule at a time (NO bare top-level package prefix `CatalyticN12`) under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`:

| Leaf Submodule | Exit Code | Max RSS (KB) | Max RSS (GiB) | Elapsed |
|---|---:|---:|---:|---:|
| `CatalyticN12.Ring` | 0 | 436,080 | 0.416 | 0:22.50 |
| `CatalyticN12.Mat` | 0 | 439,072 | 0.419 | 0:23.77 |
| `CatalyticN12.NCProgram` | 0 | 439,696 | 0.419 | 0:22.58 |
| `CatalyticN12.Barrier` | 0 | 443,652 | 0.423 | 0:24.26 |
| `CatalyticN12.FiniteDiff` | 0 | 443,404 | 0.423 | 0:22.63 |
| `CatalyticN12.TruncPoly` | 0 | 444,212 | 0.424 | 0:24.49 |
| `CatalyticN12.MulBarrier` | 0 | 443,664 | 0.423 | 0:23.44 |
| `CatalyticN12.TraceBarrier` | 0 | 454,688 | 0.434 | 0:25.04 |
| `CatalyticN12.StarBarrier` | 0 | 453,844 | 0.433 | 0:22.89 |
| `AxiomAudit` | 0 | 451,196 | 0.430 | 0:21.96 |

Peak RSS across all 10 leaf kernel checks: **454,688 KB (`0.434 GiB` << 6 GiB limit)**, **FAIL = 0**.

---

## Part 2: Exact On-Variety Probes for `*-Algebra` and Structured `O(poly(m))` Operators

### 2.1 Mandatory Controls (Hard Gate -- ALL PASS)

Every linear/on-variety engine was calibrated against positive and negative controls before interpreting frontier results. Notably, during calibration we discovered that **unpolarized homogeneous weight-2 `X^4` fails even at `m = 1` (commutative)** (`rk = 8/9` on both `[0,1,2,3]` and `[0,1,2,4]`), whereas BOTH **homogeneous weight-2 `X^5`** (`PosCtrl2`) AND **polarized `X^4` with clean `W += c_k b_k U`** (`PosCtrl3`, restoring identically since `sum c_k b_k (U + b_k X) = 0`) PASS at `m = 1`! All decisive `conj` and structured-op probes were therefore run on `m = 1`-calibrated targets (`PosCtrl2` / `PosCtrl3`).

| Control | Dimension `m` | Target / Setup | Rank (`A` / `A\|b`) | Feasible | Fresh Verified | Status |
|---|---:|---|---:|---:|---:|---|
| PosCtrl1 | 5, 6 | NC finite differences, `t = 4 -> X^3` | `4/4` | True | True | **PASS** |
| PosCtrl2 | 1 | `*-algebra` commutative collapse, `t = 4 -> X^5` | `12/12` | True | True | **PASS** |
| PosCtrl3 | 1 | Calibrated polarized `X^4` (`W += c_k b_k U`), `free` & `star` | `15/15` | True | True | **PASS** |
| NegCtrl1 | 5, 6 | `{T, diag, had}`, `t = 2 -> X^1` vs `X^2` | `6/6` vs `30/31` | `X^1`: True, `X^2`: False | True / False | **PASS** |
| NegCtrl2 | 5, 6 | Free NC (`R^T`-free), `t = 4 -> X^4` (and `X^5`) | `16/17` (`32/33`) | False | False | **PASS** |

### 2.2 Probes (i) & (ii): `*-Algebra`, `diag(R)`, Hadamard (`A o B`) at `m = 5, 6` (0 Hits; Sealed by Theorem C)

All probes enforce exact catalytic restoration `R_final == R_init` identically over `M_m(F_p)` (`P = 1000003`) strictly at `m >= N + 1` (`m = 5, 6`, immune to Cayley-Hamilton collapse):

| Probe Family (`t = 4`) | `m = 5` Rank | `m = 6` Rank | Feasible | Notes |
|---|---:|---:|---:|---|
| `star` (`{+, *, R^T}`) graded `X^4` | `448/449` | `448/449` | False | Sealed by Theorem C |
| `star_XT` (`R_i += lam*X + mu*X^T`) graded `X^4` | `256/257` | `256/257` | False | Sealed by Theorem C |
| `diag` (`{+, *, diag}`) graded `X^4` | `846/847` | `846/847` | False | Sealed by Theorem C |
| `had` (`{+, *, A o B}`) graded `X^4` | `148/149` | `148/149` | False | Sealed by Theorem C |
| `free` / `had` homogeneous `X^5` (matches PosCtrl2) | `32/33`, `700/701` | `32/33`, `700/701` | False | Sealed by Barrier / Theorem C |
| Calibrated polarized `X^4`: `free`, `star`, `had` (matches PosCtrl3) | `56/57`, `1328/1329`, `243/244` | `56/57`, `1328/1329`, `243/244` | False | Sealed by Barrier / Theorem C |
| Weight-`<= 3` clean registers (`free_w3`, `star_w3`, 32 nontrivial `w`) | `0/0`, `1008/1009` | `0/0`, `1008/1009` | False | Sealed by Theorem C |
| Ungraded inhomogeneous + non-passive feedback (`star`, `star_diag_had`) | `253/254`, `145/146`; `640/641`, `212/213` | identical | False | Sealed by Theorem C |

### 2.3 Probe (iii-a): Cyclic Conjugation `S R S^{-1}` Only (NO Constant `S`) -- The Sharp Single-Diagonal vs Multi-Diagonal Dichotomy

The block-diagonal cut `S_sym(c)` is closed under `{+, *, R^T, diag, Hadamard}` and broken ONLY by `S R S^{-1}` (e.g., `E_{0, 2} in S_sym(2)`, but `S E_{0, 2} S^{-1} = E_{4, 1} notin S_sym(2)`). Probing `S R S^{-1}` WITHOUT constant `S` reveals a razor-sharp structural boundary:

1. **Exact-`Q` Positive Construction on 1-Diagonal Weighted Cyclic Shifts `X = D(x) * P_m` (including Jordan Blocks `X = J_m`):**
   - Using ONLY `{+, *, S^s R S^{-s}}` and **5 `O(1)` matrix registers** (`U, V[0], V[1], V[2], W` for `X^4`; `U, V[0..3]` for `X^5`, where `V[d] += c_k * U * (S^d U S^{-d})`), polarizing `sol5` with shifted block products `conj(V[q-p-1], p - cur)` computes:
     * `X^4` at `t = 4` identically over exact `Q` for `m = 5, 6, 7` (1-diagonal `wshift`, `restored = True`, `O == X^4: True`);
     * `X^5` at `t = 4` identically over exact `Q` for BOTH random `wshift` AND Jordan blocks `J_m` across `m = 6, 7, 8, 10` (`restored = True`, `O == X^5: True`).
   - **Implication for barrier proofs:** No single-diagonal or Jordan-block cut invariant (`X = eps * J_m` or `X = eps * D(x) * P_m` with 1-diagonal registers) can seal `{+, *, S R S^{-1}}`!
   - **Immediate breakdown on arbitrary dense catalytic initial state:** Running the exact same 5-register program on `X = J_6` with arbitrary dense initial registers `(U0, V0)` preserves restoration (`True`) but FAILS output (`O == X^5: False`), because cross-diagonal terms in dense `U0` do not align under fixed shift offsets `p - cur`.

2. **Zero Hits on 2-Off-Diagonal (`X = D(a) P_m + D(b) P_m^2`) and General Dense `M_5, M_6`:**
   - In the `m = 1`-calibrated polarized `X^4` test with symmetric shifts `shifts = [0, m-1]` (including `S^{-1} R S`!) and all `d_v = m` registers `V[0..m-1]`:
     * `m = 5` `wshift` (1 diagonal): `rk = 1848/1848`, **`FEAS = True`, `fresh = True`** (recovers the exact-`Q` 5-register hit!).
     * `m = 5` `two_offdiag` (`X = D(a) P_5 + D(b) P_5^2`, just 2 diagonals): `rk = 2096/2097`, **`FEAS = False`**!
     * `m = 5` general dense `M_5`: `rk = 2096/2097`, **`FEAS = False`**!
     * `m = 6` general dense `M_6`: `rk = 2560/2561`, **`FEAS = False`**!
   - Additional orbit-relaxed `conj` probes (`conj_s2`: `284/285`, `conj_s3`: `1476/1477`, `had_conj_s2`: `1276/1277`) and ungraded/non-passive `conj` probes (`640/641`, `214/215`) at `m = 5, 6` all return **`FEAS = False`**.
   - **Mechanism:** Cyclic conjugation `S R S^{-1}` preserves the `Z/mZ` diagonal offset `d = (j - i) mod m` and can never shift an off-diagonal band `d != 0` onto the main diagonal `d = 0`. Once `X` has two or more nonzero diagonals, matrix multiplication `U * (S^s U S^{-s})` irrevocably mixes cyclic offsets without constant `S` to project them apart.

### 2.4 Probe (iii-b): Constant Shift Matrix `S` (`S * R`, `R * S`) + `diag(R)` -- Exact-`Q` General-Matrix Hit & Honest Comparison vs Vinciguerra `T_sym`

Once constant shift multiplication (`S * R`, `R * S`) is combined with `diag(R)` (both `O(m)`-instruction operations in `RP^pass_{M_m(K)}`), every cyclic diagonal of any dense matrix `A` is extracted cleanly as a **commuting diagonal matrix**:
```
pi_{p, d}(A) = S^p * diag(A * S^{-d}) * S^{-p}
```
Using the exact-`Q` univariate `t = 4 -> X^5` solution on `b = [0, 1, 2, 4]`, `c = [3, -8, 6, -1]`:
- `k = 0`: `(83/128) u^5 + (35/64) v u^3 + (15/128) v^2 u`
- `k = 1`: `(-23/3) u^5 + (5/2) v u^3 + (-5/16) v^2 u`
- `k = 2`: `(11/4) u^5 + (5/4) v u^3 + (15/64) v^2 u`
- `k = 3`: `(1/96) u^5 + (-5/128) v^2 u`

and polarizing across all `m^N` cyclic-offset paths `(d_0, ..., d_{N-1})` (setting the 5th factor to `1` for `X^4`, zero extra accesses) gives a clean passive `t = 4` program verified **identically in exact `Q`** on arbitrary dense `X` and arbitrary dense catalytic initial registers:

| Target | `m` | Accesses `t` | Packed Matrix Regs | Total Scalars | Output Tuples (`m^N`) | Restored Identically | Exact `Q` Verified |
|---|---:|---:|---:|---:|---:|---:|---:|
| `X^4` | 5 | 4 | 27 (`m^2 + 2`) | 675 (`m^4 + 2m^2`) | 625 | True | **PASS** |
| `X^4` | 6 | 4 | 38 (`m^2 + 2`) | 1,368 (`m^4 + 2m^2`) | 1,296 | True | **PASS** |
| `X^4` | 7 | 4 | 51 (`m^2 + 2`) | 2,499 (`m^4 + 2m^2`) | 2,401 | True | **PASS** |
| `X^4` | 8 | 4 | 66 (`m^2 + 2`) | 4,224 (`m^4 + 2m^2`) | 4,096 | True | **PASS** |
| `X^5` | 5 | 4 | 26 (`m^2 + 1`) | 650 (`m^4 + m^2`) | 3,125 | True | **PASS** |
| `X^5` | 6 | 4 | 37 (`m^2 + 1`) | 1,332 (`m^4 + m^2`) | 7,776 | True | **PASS** |

**Honest Apples-to-Apples Comparison vs Vinciguerra `T_sym`:**
- **Space (`t = 4 -> X^5`):** Constant-`S` + `diag` uses `m^4 + m^2` scalars (`m^2 + 1` packed matrix registers), within a factor of 2 of Vinciguerra's symmetric-pair `T_sym` baseline (`m^4/2 + m^2/2` scalars).
- **Output Work (`t = 4 -> X^5`):** Constant-`S` + `diag` sums `m^5` cyclic-offset diagonal paths (`O(m^6)` scalar ops, much leaner than `C(m^2+4, 5) ~ m^{10}/120` blind symmetric monomials, matching entrywise matrix-path polarization).
- **Asymptotic Wall (`X^k` for growing `k`):** Enumerating cyclic-offset paths scales as `m^k` (exponential in `k`), NOT `O(poly(m, k))`. Constant `S` + `diag` therefore acts as an entrywise coordinate projector rather than a uniform `O(poly(m, k))` matrix-operator escape.

---

## Reproducibility and Verification Artifacts

All deliverables reside strictly inside `n12_door_b_star_algebra/`:
- `FINDINGS_N12_STAR_DOORB.md`: This report (100% pure ASCII).
- `evidence_n12_star_doorb.json`: Machine-readable record of all 23 non-vacuous Lean theorem audits, 10 leaf `leanchecker` receipts, mandatory controls, calibrated `F_p` probes, and exact-`Q` verifications (100% pure ASCII).
- `verify_n12_star_doorb.py`: Standalone verification & hygiene audit script checking required files, 100% pure ASCII on all non-`.lean` files, zero-Mathlib Lean hygiene, AxiomAudit & `leanchecker` receipts, JSON consistency, and independent live exact-`Q` algebraic re-verification of Controls, Theorems A/B/C invariants, Tier 2 `conj`-only dichotomy, and Tier 3 `const-S + diag` dense `X^4`.
- `lean_proofs/`: Complete zero-Mathlib Lean 4.35.0 project with `AxiomAudit.lean`, `axiom_audit_output.txt`, and `leanchecker_receipt.txt`.
- Supporting probe scripts: `phase1_controls_and_probes.py`, `phase2_decisive_probes.py`, `phase2_fast_frontier.py`, `phase2_complete_fast.py`, `phase3_calibrated_conj_and_evidence.py`.
