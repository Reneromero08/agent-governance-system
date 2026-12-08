# Stage N16 Findings: Wall 2 Part 2 -- Catalytic Product Amplification, Part 1 TC^0 Collapse, A_5 Butterfly Sponge, Cube-Balance Audit, and QCSPACE/BQSPACE Obstructions

## 1. Executive Summary

Stage N16 provides a zero-Mathlib Lean 4.35.0 formal certificate (`Wall2Part2`, 81 public theorems, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`, standard Lean axioms only, sequentially verified by `leanchecker --verbose` on every leaf module) paired with an exact Python verification suite (`verify_n16_wall2_part2.py`, runtime < 1s, 100% pure 7-bit ASCII across all non-`.lean` artifacts).

Core verified results:

1. **Shared-Catalyst h-Level Block-Telescoping & Product Amplification Law:** Sharing ONE dirty catalyst `tau` across an arbitrary depth-`h` DAG computes the exact ground-truth output bit and restores `tau` bit-for-bit (`evalDAG_sound_and_restore`, `evalDAG_exact_output`, `evalDAG_restore_exact`), witnessed non-vacuously on a depth-3 DAG whose internal gates mutate `tau` before each recursive child query (`witnessDAG_root_exact`, `catBinGate_pre_mutates`). Balancing `(T / B) * B^{a/d} = B^{c/d}` yields ordinary space `T^{c / (d - a + c)} < T^{1/2}` with legal block scale `B <= T` if and only if BOTH `2*a < d` AND `a + c < d` (`catalytic_amplification_iff`). On the Williams/Cook-Mertz hyperbola `a + c = d` (`c >= a`), the exponent is locked identically at `1/2` (`williams_hyperbola_invariance`), whereas `(a=1/4, c=5/8)` amplifies `5/8 > 1/2` down to `5/11 < 1/2` (`witness_quarter_five_eighths`) and `(a=0, c=9/10)` amplifies down to `9/19 < 1/2` (`witness_zero_nine_tenths`).
2. **Part 1 `M_adv` Exact TC^0 Parallel-Prefix Collapse:** For all widths `W`, initial states `S_0`, and block sequences `xs`, the sequential Pass-1 recurrence `S_{t+1} = (S_t + X_t) mod 2^W` equals `(S_0 + sum_{j <= t} X_j) mod 2^W` (`pass1Seq_eq_mod_sum`, `pass1SeqTrace_eq_parallel`, `pass1SeqTrace_getElem_eq`), verified bit-for-bit across `W=8, M_k=16, 4 sweeps` and 125 randomized multi-scale tests.
3. **Part 2 `M_adv*(c)` A_5 2-Pass Butterfly Sponge:** Generators `g_0 = (0 1 2 3 4)` (order 5) and `g_1 = (0 1 2)` (order 3) generate all 60 even permutations of `A_5` (`g0_isA5_and_order_5`, `g1_isA5_and_order_3`, `a5_generated_by_g0_g1`). The output predicate `pi(p) = decide (p(2) > p(4))` is strictly 30/30 balanced on `A_5` via the fixed-point-free even involution `p -> p * (2 4)(0 1)` (`pi_balanced_30_30_via_involution`). The 2-pass sponge `Phi_{S_5}`, cyclic shift `rotl`, Latin-square row map, and full coupled 2-tape `(S, X)` transition are provably bijective for ALL lengths `W : Nat` (`phiS5_bijective`, `rotl_bijective`, `coupledStepInv_coupledStep`, `coupledStep_coupledStepInv`, `latin_square_row_bijective`).
4. **Exact 3-Way Cube-Balance Audit (Line 139 Fix):** Under `T_ph = r * M * W`, the three evaluators `S_1 = M * W`, `S_2 = r * W`, and `S_3 = r * M * log_2 W` (bare `r * M`) obey `min(M*W, r*W, r*M)^3 <= T_ph^2` (`cube_balance_three_way`), with equality uniquely at `r = M = W` (`cube_balance_unique_optimum`). Both Line 139 allocations in `Algebraic Folding for Space Simulation.md` collapse to `O~(sqrt(T))` (`line139_primary_collapse`, `line139_balanced_fallback_collapse`), while the cube-balance fix `r = M = W = T_ph^{1/3}` lifts all three evaluators to `Omega(T_ph^{2/3})` (`cube_balance_sharpness`).
5. **Pure-State Universal Quantum Catalysis Triviality & BQSPACE/QCSPACE Obstructions:** Any linear map `U` satisfying `U(e_0 tensor e_j) = y_j tensor e_j` and `U(e_0 tensor (e_j + e_k)) = y_{jk} tensor (e_j + e_k)` MUST satisfy `y_j = y_k` for all `j, k` and factor as `U(e_0 tensor w) = y tensor w` (`pure_state_catalysis_constant_output`, `pure_state_catalysis_factors`).

---

## 2. Lean 4.35.0 Formal Certificate Inventory

Project root: `lean_proofs/` (`autoImplicit = false`, zero Mathlib, zero `native_decide`).

| Module | Public Theorems | Key Certified Results |
|---|---:|---|
| `Wall2Part2.CatalyticAmplification` | 25 | `evalDAG_sound_and_restore`, `evalDAG_exact_output`, `evalDAG_restore_exact`, `catBinGate_pre_mutates`, `witnessDAG_root_exact`, `catalytic_product_amplification_law`, `catalytic_amplification_iff`, `direct_regime_beats_half`, `legal_block_cannot_beat_half_when_a_ge_half`, `witness_a6_c2_blocked`, `williams_hyperbola_invariance`, `witness_quarter_five_eighths`, `witness_zero_nine_tenths`, `pure_state_catalysis_constant_output`, `pure_state_catalysis_factors`, `phaseKickbackMap_linear`, `phaseKickbackMap_basis_catalysis` |
| `Wall2Part2.Part1CollapseAndA5Sponge` | 56 | `pass1Seq_eq_mod_sum`, `pass1SeqTrace_eq_parallel`, `pass1SeqTrace_getElem_eq`, `g0_isA5_and_order_5`, `g1_isA5_and_order_3`, `tauA5_isA5_and_order_2`, `a5_generated_by_g0_g1`, `invTau_involutive`, `invTau_fixed_point_free`, `pi_invTau`, `involution_exact_balance`, `pi_balanced_30_30_via_involution`, `phiS5Inv_phiS5`, `phiS5_phiS5Inv`, `phiS5_bijective`, `rotr_rotl`, `rotl_rotr`, `rotl_bijective`, `coupledStepInv_coupledStep`, `coupledStep_coupledStepInv`, `latin_square_row_bijective`, `cube_balance_three_way`, `line139_primary_collapse`, `line139_balanced_fallback_collapse`, `cube_balance_sharpness`, `cube_balance_unique_optimum` |
| `AxiomAudit` | 81/81 audited | Only `[propext, Classical.choice, Quot.sound]` or no axioms; zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler` (`lean_proofs/axiom_audit_output.txt`). |

Sequential leaf `leanchecker --verbose` receipts (`lean_proofs/leanchecker_receipt.txt`):
- `Wall2Part2.CatalyticAmplification`: `EXIT_CODE=0`
- `Wall2Part2.Part1CollapseAndA5Sponge`: `EXIT_CODE=0`
- `AxiomAudit`: `EXIT_CODE=0`

---

## 3. Exact Verification Highlights (`evidence_n16_wall2_part2.json`)

### 3.1 Part 1 `M_adv` TC^0 Collapse
- Benchmark `W = 8, M_k = 16, 4 sweeps`: sequential and `O(1)`-depth `TC^0` parallel-prefix evaluators match bit-for-bit (`S_final = 79`, full tape array identical).
- Randomized multi-scale suite across `W in {4, 8, 12, 16, 32}`, `M_k in {1, 4, 8, 16, 32}`, 1-5 sweeps (125 cases): 125/125 exact bit-for-bit matches.

### 3.2 Part 2 `M_adv*(c)` A_5 Butterfly Sponge & GF(2^W) Mattson-Solomon Audit
- `A_5` generation: exact order `60`, `ord(g_0) = 5`, `ord(g_1) = 3`, zero adjacent inverse cancellations, max BFS word length `8`, `pi` balance `30/30`, involution `p -> p * (2 4)(0 1)` verified fixed-point-free and `pi`-flipping across all 60 elements.
- Exhaustive bijectivity: `Phi_{S_5}` verified bijective on all `2^W` inputs for `W = 1..6`, and coupled `(S, X)` step exhaustively verified bijective on all `4^W` pairs for `W = 1..5`.
- Randomized stress tests: `W = 16` and `W = 64` (2000 random trials each): 100% roundtrip pass for both `Phi_{S_5}` and coupled `(S, X)`.
- Exact `F_2`-rank of Latin-square indicator `M[S, X] = 1[Phi_{S_5}(S xor X) == target]`: full rank `8/8` (`W=3`), `16/16` (`W=4`), `32/32` (`W=5`), `64/64` (`W=6`) for both `target = 0` and `target = 2^W - 1`.
- **Exact Univariate `GF(2^W)` Mattson-Solomon Degree Check (`W = 3, 4, 5`):**
  - `2^W - 2` does **NOT** hold uniformly across `W = 3, 4, 5`! It varies by `W`:
    - `W = 3` (`x^3 + x + 1`): max bijection degree is `2^3 - 2 = 6`, yet `Phi_{S_5}(S xor X)` attains degree **`5`** for all 8 values of `X` (`X=0`: degree `5/6`, 6 nonzero terms; range across `X`: 4-6 nonzero terms). This confirms the research doc's note (`5/7-6/7 at W=3`).
    - `W = 4` (`x^4 + x + 1`): attains the strict bijection maximum **`14 = 2^4 - 2`** for all 16 values of `X` (`X=0`: 13 nonzero terms; range 12-15).
    - `W = 5` (`x^5 + x^2 + 1`): attains the strict bijection maximum **`30 = 2^5 - 2`** for all 32 values of `X` (`X=0`: 30 nonzero terms; range 28-31).
  - Across all three widths, the `x^{2^W - 1}` coefficient is identically zero, as required for every bijection on `GF(2^W)`.

### 3.3 Exact 3-Way Cube-Balance Landscape (`T = 2^40`, `T_ph = T / 80 = 1.374e10`)
At `T = 2^40 = 1.100e12` (`sqrt(T) = 1.049e6`, `sqrt(T_ph) = 1.172e5`, `T_ph^{2/3} = 5.738e6`, Williams STOC 2025 baseline = `3.73e7` bits):

| Allocation Regime | `(r, M, W)` | `S_1 = M*W` | `S_2 = r*W` | `S_3 = r*M*log_2 W` (bare `r*M`) | `min(S_1, S_2, S_3)` | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Line 139 Primary** (`r = log_2 T = 40`, worst `W = 2^16`) | `(40, 5.24e3, 6.55e4)` | `3.44e8` | `2.62e6` | `3.36e6` (`2.10e5`) | `2.62e6` (bare `<= 7.41e5 < sqrt(T)`) | **COLLAPSES** to `O~(sqrt(T))` at every `(M, W)` |
| **Line 139 Balanced Fallback** (`W = sqrt(T_ph)`, `r = M = T_ph^{1/4}`) | `(342.4, 342.4, 1.17e5)` | `4.01e7` | `4.01e7` | `1.97e6` (`1.17e5 = sqrt(T_ph)`) | `1.97e6` (`1.88 * sqrt(T)`) | **COLLAPSES** via `S_3` (Borodin DFS hits `O~(sqrt(T))`) |
| **Cube-Balance Fix** (`r = M = W = T_ph^{1/3}`) | `(2395.4, 2395.4, 2395.4)` | `5.74e6` | `5.74e6` | `6.44e7` (`5.74e6`) | `5.74e6` (`5.47 * sqrt(T)`) | **OPTIMAL** `Theta(T_ph^{2/3})` (exceeds `sqrt(T)` by `5.47x` at `2^40`; exceeds Williams's `5x`-constant line for `T >= 2^48`) |

Across a 7,021-point 2D grid sweep of `(r, M, W)` with `r*M*W = T_ph`, 100% of points obey `min(M*W, r*W, r*M) <= T_ph^{2/3}`, with the bare maximum achieved uniquely at `r = M = W = 2395.4` (`5.738e6`).

### 3.4 Shared-Catalyst Recursive DAG Simulator
- Depth-3 Lean witness DAG (`6` nodes): 128/128 dirty catalysts `(c, m)` yield exact output bit `1` and bit-exact catalyst restoration (`1280` verified mid-computation catalyst mutations).
- Depth-5 64-bit catalyst DAG (`20` nodes, every internal node wired strictly to level `L - 1`): 50/50 random 64-bit dirty catalysts yield exact root bit and bit-exact restoration across all 5 levels (`3100` mid-computation catalyst mutations).

---

## 4. Concise BQSPACE / QCSPACE Obstruction Summary

Can quantum space (`BQSPACE`) or quantum catalytic space (`QCSPACE`) break Williams's classical `DTIME(T) <= DSPACE(O(sqrt(T log T)))` barrier by reaching `T^{1/2 - eps}`? Four independent structural obstructions block every naive quantum route:

1. **The Open Watrous Window `[T^{1/4}, T^{1/2})`:**
   Watrous (STOC 1999 / JCSS 2003) proved `BQSPACE(S) <= DSPACE(O(S^2))` (via `NC^2` / `DET` simulation of linear-algebraic transition amplitudes over `2^S`-dimensional state spaces). Consequently, showing `DTIME(T) <= BQSPACE(o(T^{1/4}))` would immediately collapse `DTIME(T)` into `DSPACE(o(sqrt(T)))`, breaking Williams's classical `sqrt(T)` wall. Conversely, the entire intermediate window `BQSPACE(T^gamma)` for `gamma in [1/4, 1/2)` remains formally open against Watrous's `S^2` upper bound -- yet no known quantum space-compression technique improves upon classical TreeEval inside `[T^{1/4}, T^{1/2})`.

2. **Pure-State Universal Quantum Catalysis Triviality (`U = V tensor I`):**
   A natural attempt to port catalytic product amplification into `BQSPACE` asks for a unitary `U` that accepts ANY pure quantum catalyst state `|psi>` in a `2^C`-dimensional register and restores `|psi>` unentangled (`U(|x, 0> tensor |psi>) = (V_psi |x, 0>) tensor |psi>`), even permitting arbitrary catalyst-dependent output or global phase `V_psi`. As formally certified in Lean (`pure_state_catalysis_constant_output`, `pure_state_catalysis_factors`), linearity on basis pairs `|e_j>`, `|e_k>`, and their superposition `|e_j> + |e_k>` forces `y_j = y_k` for ALL `j, k`, locking `U` restricted to `e_0 tensor W` identically to `y tensor I_W`. Thus a universal pure-state quantum catalyst cannot influence the output or even impart a catalyst-dependent phase -- it is completely useless.

3. **Computational-Basis `QCSPACE` Phase Decoherence (`e^{i theta_tau}`):**
   Relaxing universality to **computational-basis catalysis** (`QCSPACE`, where restoration is required only for basis states `|tau>`, as witnessed non-vacuously by `phaseKickbackMap_basis_catalysis` with `y_0 != y_1`) restores non-trivial catalytic computation (indeed `CSPACE <= QCSPACE`). However, a quantum catalytic subroutine operating on basis catalyst `|tau>` may generally restore `|tau>` only up to a catalyst-dependent phase `e^{i theta_tau} |out> |tau>` (or residual amplitude error `eps`). Inside a recursive `h`-level block-telescoping tree (`h = T/B`), if the outer routine queries children in superposition over catalyst states (or uses quantum amplitude estimation / coherent uncomputation), distinct computational-basis paths accumulate unaligned phases `e^{i theta_tau}` that decohere interference unless explicitly uncomputed via clean ancilla registers. Exact uncomputation restores clean interference only by preserving basis-state catalytic invariants (reducing back to classical reversible catalysis unless phase-free coherent subroutines exist, which still face the classical `a + c < 1` threshold).

4. **Superposition over Cook-Mertz Points & Holevo/Precision Bounds:**
   - *Cook-Mertz TreeEval in Superposition:* Cook-Mertz evaluates a height-`h`, fan-in-`d` tree by iterating over `m = O(d b)` field evaluation points at each level, storing an `O(log(d b))`-bit loop index per level (`O(h log b)` total stack bits). Placing the `m` evaluation points of each level into a quantum superposition does **not** eliminate the index registers: coherent quantum control over `h` nested levels still requires `Omega(h log b)` qubits to index the superposition branches (at best offering quadratic Grover/walk **time** speedups, zero asymptotic **space** compression).
   - *Amplitude Encoding Obstruction:* Attempting to pack `B` classical tape bits into `O(log B)` qubits via normalized quantum amplitudes fails on both ends: extracting classical transition bits is bounded by **Holevo's theorem** (at most `O(log B)` accessible bits per measurement), while maintaining `B` independent bits inside amplitudes requires `2^{-Omega(B)}` gate/amplitude precision -- which costs `Omega(B)` bits of classical control/gate description (and `O(log B)` space machines cannot even address `Omega(B)` precision gates without blowing up `BQSPACE` or violating uniform finite gate sets).

---

## 5. Hygiene Verification Summary

Automated byte and token scans executed by `verify_n16_wall2_part2.py`:
- **Pure 7-Bit ASCII Gate (`b < 128`):** 100% PASS (`0` non-ASCII bytes across all non-`.lean` files in `n16_wall2_part2_catalytic_amplification/`).
- **Lean Purity Gate:** 100% PASS (`0` occurrences of `sorry`, `admit`, `native_decide`, or custom `axiom` declarations across all `.lean` source files).
