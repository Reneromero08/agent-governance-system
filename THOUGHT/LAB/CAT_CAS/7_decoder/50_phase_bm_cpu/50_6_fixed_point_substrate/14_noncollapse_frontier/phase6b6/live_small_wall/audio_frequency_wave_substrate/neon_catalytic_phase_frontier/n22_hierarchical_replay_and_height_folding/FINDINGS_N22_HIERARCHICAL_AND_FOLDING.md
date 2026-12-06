# Stage N22 Findings: Hierarchical Factored Replay, GF(2) Linear-Code Residual Replay, Two-Sided Active D_scr Reset, and Master alpha + beta = 1 DAG-Eval Frontier

## Executive Summary

Stage N22 delivers a zero-Mathlib Lean 4.35.0 formal verification suite (76 public theorems across two leaf modules, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms, all 3 leaf modules passing `leanchecker --verbose` with `EXIT_CODE=0`) paired with a stdlib-only Python 3 executable verification suite (`verify_n22_hierarchical_and_folding.py`, runtime < 1s) covering four core results:

1. **Generalized D-Level Multi-Level Replay & Heavy-Light Cubic Wall (Sealed):**
   Adding arbitrary multi-level super-epoch hierarchies (`D >= 1`) or heavy-light splitting at revisit threshold `theta = 2` does NOT break the `beta = 3/4` cubic barrier (`R^2 * w_v^2 <= S^3`, and `R^2 * b_2^2 <= 2 * S^3` for `theta = 2`). Bounding intra-epoch cold-revisit depth by `d_rev` obeys `(E * d_rev) * R * w_v <= S^2`, which is identically Stage N19 rescaled with `E' = E * d_rev`.
2. **GENUINE NEW UNCONDITIONAL `beta = 1, alpha = 1, c_max >= 2` THEOREM -- GF(2) Linear-Code / Subspace Residual Replay (`B = G c XOR delta`, `d_min > 2 u`):**
   Strictly generalizes Stage N20 Theorem 1B from `poly(T)` cyclic shift orbits to exponentially many (`2^{b^rho}`) codewords of a uniformly computable `GF(2)` linear code `G : GF(2)^k -> GF(2)^b` with minimum distance `d_min > 2 u`. By the exact Hamming triangle inequality, `d_min > 2 u` guarantees automatic witness uniqueness `(c, delta)` in `O(b)` time with ZERO lex-min search over `2^k` codewords, achieving `DSPACE(O~(T^{2 / (5 - 2 * rho)})) < T^{1/2}` if and only if `rho < 1/2`. Verified constructively with the `[7, 4, 3]` Hamming code (16 codewords, 128/128 uniquely decoded 7-bit blocks, real zero-memoization `GF(2^4)` Lemma 5 execution on a `c_max = 2` TM mutating all 7/7 bits with 100% bit-exact SHA-256 pool restoration) and sharp `[4, 2, 2]` `d_min = 2` negative control (`1 + 1 = 0` char-2 cancellation).
3. **Two-Sided Active Exterior `D_scr` Reset Theorem (Trap + Positive Stabilization):**
   - *Trap:* Active trace-preserving reset `Phi_{reset, D_scr}(rho) = |0^{d_scr}><0^{d_scr}| tensor Tr_{D_scr}(rho)` CANNOT replace coherent uncomputation on `Good`: swapping `d_scr` qubits of `C` into `D_scr` followed by active reset multiplies `||rho||_infty` by exact `2^{d_scr}` (concrete `d_scr = 2, c = 3` witness: `0.125 -> 0.500`, exact 4x blowup, `abs_err = 0.0`). Even an unentangled maximally mixed `D_scr` pays exact factor `2^{d_scr}`.
   - *Positive Stabilization:* Once `rho^{ideal}` IS coherently uncomputed (`D_scr = |0^{d_scr}>` on `Good`), inserting active `Phi_{reset, D_scr}` before every child oracle call is an **exact no-op on `rho^{ideal}`** (`||Phi(rho^{ideal}) - rho^{ideal}||_1 = 0.0`, preserving `||rho^{ideal}||_infty = 2^{-c}` with ZERO `2^{d_scr}` bleed), physically erases `Bad`-branch `D_scr != 0` leakage on `rho^{actual}` (`Pr[D_scr != 0] -> 0.0`), is CPTP-contractive, and preserves Stage N20/N21's exact telescoping bound `||rho_N - rho_N^{ideal}||_1 <= N * err_step`.
4. **Non-Parking Algebraic Height-Folding Obstructions & Master `alpha + beta = 1` `DAG-Eval(h, b)` Frontier:**
   Formalizes the iterated nonlinear degree blowup (`>= d_0^m >= 2^m`), Barrington depth blowup (`4^m`, `4^10 = 1048576 > 10^6`, `4^m > m^3` for `m >= 4`), Savitch cutwidth obstruction (`W_cut * b_0 >= B / log B`), and proves the exact master iff theorem: for `Space = O~(h^alpha * b^beta + b)` (and its symmetric `+ h` dual) with `h = T / b`, optimal space beats `T^{1/2}` **if and only if `alpha + beta < 1`**.

---

## Strict Scope Honesty

- **Unstructured `2^b` Worst-Case Blocks:** Stage N20 Theorem 1C's finite pigeonhole cardinality wall (`A + M * w < M * b => 2^(A + M * w) < 2^(M * b)`) STILL bounds unstructured worst-case `2^b` noise. Stage N22's `GF(2)` linear-code residual replay achieves unconditional `DSPACE(O~(T^{2 / (5 - 2 * rho)})) < T^{1/2}` (`beta = 1, alpha = 1, c_max >= 2`) for computations whose tape blocks lie within unique-decoding radius `u < d_min / 2` of a uniformly computable `GF(2)` linear code with `k + u log b = O(b^rho)` (`rho < 1/2`); it does NOT claim unconditional sub-`sqrt(T)` simulation of unrestricted worst-case multitape TMs.
- **Unrestricted Wall 2 Target:** After sealing parking (Stage N21), `D`-level factored replay (Stages N18 and N22), active-reset bleed (Stages N21 and N22), and unstructured compression (Stage N20), the single sharpest unsealed target for unrestricted `DTIME(T) <= DSPACE / BPSPACE / BQSPACE(T^{1/2 - eps})` is beating the **`alpha + beta = 1` hyperbola** for `DAG-Eval(h, b)` without parking (e.g., sublinear-height `TreeEval` at `(alpha < 1, beta = 0)` or hybrid `(alpha + beta < 1)`). Stage N22 characterizes this exact target and proves concrete sub-`sqrt(T)` exponents under it, without claiming that an unrestricted `alpha + beta < 1` `DAG-Eval` algorithm has been constructed.
- **Honest `d_rev` Attribution:** The `d_rev`-bounded intra-epoch revisit bound `(E * d_rev) * R * w_v <= S^2` is explicitly documented as Stage N19 with effective epoch count `E' = E * d_rev`, not a separate new asymptotic barrier.

---

## Formal Lean 4.35.0 Verification Summary

Build environment: `leanprover/lean4:v4.35.0`, zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`.

| Leaf Module | Public Theorems | Errors / Warnings | Forbidden Tokens | `leanchecker --verbose` |
|---|---:|---:|---:|---|
| `Wall2N22.HierarchicalReplay` | 46 | 0 / 0 | 0 | `EXIT_CODE=0` |
| `Wall2N22.HeightFoldingAndReset` | 30 | 0 / 0 | 0 | `EXIT_CODE=0` |
| `AxiomAudit` | 76 audited | 0 / 0 | 0 | `EXIT_CODE=0` |

### Key Formalized Theorems

**Module 1: `lean_proofs/Wall2N22/HierarchicalReplay.lean` (46 public theorems)**
- `multilevel_factored_replay_cubic_wall`: `E * L >= R`, `m_eff * g_eff >= L * w_v`, `L * w_v <= S`, `E * m_eff <= S`, `E * g_eff <= S` => `R^2 * w_v^2 <= S^3`.
- `multilevel_depth_D_invariance`: Uniform depth-`D` (`D >= 1`) invariance wrapper + tight equality witness `4^2 * 2^2 = 4^3` + exponent corollary `multilevel_cubic_wall_beta_three_quarters`.
- `heavy_light_theta2_cubic_wall`: `2 * H_hot >= L`, `H_hot * b_2 <= S`, `E * L >= R`, `E * m_eff <= S`, `E * g_eff <= S`, `m_eff * g_eff >= L * b_2` => `R^2 * b_2^2 <= 2 * S^3`.
- `heavy_light_theta_ge3_leaves_revisits`: `theta >= 3 => theta - 1 >= 2`.
- `drev_phase_equals_n19_rescaled`: `(E * d_rev) * R * w_v <= S^2`.
- `hammingWeight_bvXor_le` & `hammingWeight_eq_zero_iff`: Exact Hamming triangle inequality `wt(x XOR y) <= wt(x) + wt(y)` and zero characterization `wt(x) = 0 <-> x = 0`.
- `linear_code_unique_decoding_radius`: `2 * u < C.d_min /\ wt(d1) <= u /\ wt(d2) <= u /\ G c1 XOR d1 = G c2 XOR d2 => c1 = c2 /\ d1 = d2`.
- `linear_code_replay_iff_true_trace` & `char2_linear_code_sum_unique_witness`: Lockstep full-block witness iff and exact char-2 XOR sum extraction without cancellation.
- `hamming74_unique_decoding_u1`, `hamming74_fin16_linear`, `hamming74_fin16_min_dist`, `hamming74_perfect_covering_128`: Constructive `[7, 4, 3]` Hamming certificate covering all 128 7-bit blocks via `O(b)` syndrome decoding.
- `linear_code_dmin2_collision_cancels`: Concrete `[4, 2, 2]` (`d_min = 2`) negative control where `B = 1000` has 2 valid radius-1 witnesses cancelling `true ^^ true = false` (`1 + 1 = 0`).
- `linear_code_replay_sub_sqrt_iff`: `4 * q < 5 * q - 2 * p <-> 2 * p < q` (exact cleared-integer form of `2 / (5 - 2 * rho) < 1/2 <-> 2 * rho < 1`) with 0-axiom witnesses `rho = 0` (`2/5`), `rho = 1/3` (`6/13`), and `rho = 1/2` (`1/2`).

**Module 2: `lean_proofs/Wall2N22/HeightFoldingAndReset.lean` (30 public theorems)**
- `swapped_dscr_preserves_opnorm_bound`, `entangled_dscr_swap_reset_blowup`, `active_reset_trap_dscr2_c3_witness`: Exact `2^{d_scr}` op-norm blowup trap (`d_scr = 2, c = 3`: `1/8 -> 4/8 = 1/2`), plus `unentangled_mixed_dscr_reset_blowup`.
- `active_dscr_reset_noop_on_ideal`: `IsCoherentlyUncomputed rhoIdeal => resetDScr rhoIdeal = rhoIdeal` identically over `GaussInt`.
- `active_dscr_reset_preserves_ideal_opnorm`, `active_dscr_reset_erases_bad_dscr_leakage`, `active_dscr_reset_idempotent`, `active_dscr_reset_diag_l1_contraction`, `active_dscr_reset_stabilizes_telescoping`: Complete stabilization proof preserving `dist (rhoActual N) (rhoIdeal N) <= N * errStep` with zero `2^{d_scr}` bleed.
- `iter_degree_ge_pow2`, `barrington_depth_blowup`, `savitch_cutwidth_obstruction`: Non-parking algebraic height-folding obstructions.
- `dag_eval_balance_identity`, `dag_eval_master_sub_sqrt_iff`, `dag_eval_dual_sub_sqrt_iff`: Master `alpha + beta < 1` iff theorem (primal `+ b` and dual `+ h` branches), plus 0-axiom witnesses `cook_mertz_on_hyperbola` (`(1, 0) -> 1/2`), `savitch_on_hyperbola` (`(0, 1) -> 1/2`), `sublinear_height_breaks_wall2` (`(4/5, 0) -> 4/9 < 1/2`), and `hybrid_height_width_breaks_wall2` (`(1/2, 1/3) -> 3/7 < 1/2`).

---

## Executable Python Verification Summary (`verify_n22_hierarchical_and_folding.py`)

All 4 experiments and all hygiene gates passed in under 1 second (`evidence_n22_hierarchical_and_folding.json`):

### Exp 1: `[7, 4, 3]` Hamming Linear-Code Replay & `d_min = 2` Negative Control
- **Hamming Certificate:** All `16` codewords verified linear (`256/256` pairs), `d_min = 3 > 2 * 1`, all `128/128` 7-bit blocks uniquely radius-1 decoded by the `O(b)` syndrome decoder (zero lex-min search).
- **Full-Block `beta = 1, c_max = 2` Lemma 5 Execution:** 7-bit blocks (`b = 7`), compressed 4-bit Hamming witness (`4 < 7`), revisit schedule `[0, 1, 0]` (`c_max = 2`), all 7/7 bits mutated (`mutated_bits_mask_bin = "1111111"`), exact ground-truth output match (`z = 0`, `blk0 = 1011010`), `1760` real zero-memoization `GF(2^4)` Lemma 5 `add_calls`, `8` distinct mid-run dirty pool SHA-256 digests, and 100% bit-exact SHA-256 pool restoration (`9904ac4e9b7e1ef315112ed6ed9570dc3fddcdee3a6514c4dba0d3b291d05993`).
- **`d_min = 2` Negative Control (`[4, 2, 2]`):** Target block `0001` has 2 distinct radius-1 encodings `(00, 0001)` and `(01, 0100)`, cancelling char-2 sum `1 + 1 = 0`.

### Exp 2: `D = 1, 2, 3` Multi-Level & Heavy-Light Cubic Wall Audit
- Multi-level `D = 1, 2, 3`: `3780` configs checked, `0` violations, `18` tight equalities (e.g., `D = 3, E = 2, L = 2, R = 4, m_eff = 2, g_eff = 2, w_v = 2, S = 4 => 64 = 64`).
- Heavy-light `theta = 2`: `2520` configs checked, `0` violations, `5` tight equalities (e.g., `E = 2, H_hot = 2, L = 4, R = 8, m_eff = 4, g_eff = 4, b_2 = 4, S = 8 => 1024 = 1024`).
- `d_rev` N19 rescaling: `1440` configs checked, `0` violations.

### Exp 3: Exact Complex Hermitian Jacobi Simulation of Active `D_scr` Reset (`dim = 64`)
Configuration: `S_stack = 1, D_scr = 2, C = 3` (`dim = 64`, `2^{-c} = 0.125`).
- **Trap Run (`D_scr <-> C[0..1]` swap + active reset):** `||rho||_infty` jumps from `0.125` to `0.500` (exact `4.0x = 2^2` blowup, `abs_err = 0.0`).
- **Stabilization Run (3 phases, coherent uncomputation on `Good` + `Bad`-branch leakage + active reset before every child oracle call):**

| Phase | `||Phi(rho_ideal) - rho_ideal||_1` | `||rho_ideal||_infty` err | `Pr[D_scr != 0]` pre-reset | `Pr[D_scr != 0]` post-reset | Trace dist pre -> post |
|---:|---:|---:|---:|---:|---|
| 1 | `0.0` | `2.78e-17` | `0.051339` | `0.0` | `0.223248 -> 0.202525` |
| 2 | `0.0` | `0.0` | `0.060475` | `0.0` | `0.242305 -> 0.234864` |
| 3 | `0.0` | `2.78e-17` | `0.073885` | `0.0` | `0.229335 -> 0.195644` |

Final trace distance `0.195644 <= 3 * 0.223248 = 0.669745` (exact telescoping bound holds with strict CPTP contraction at every phase boundary).

### Exp 4: Master `alpha + beta = 1` Frontier Table at `T = 2^40`

| Regime | `(alpha, beta)` | `alpha + beta` | Optimal Space Exponent | Beats `T^{1/2}`? | `log_2(Space)` at `T = 2^40` |
|---|---|---:|---:|---|---:|
| Cook-Mertz `TreeEval` | `(1, 0)` | `1.000` | `1/2 = 0.500000` | No | `20.0000` |
| Savitch / Pebbling | `(0, 1)` | `1.000` | `1/2 = 0.500000` | No | `20.0000` |
| Sublinear-Height `TreeEval` | `(4/5, 0)` | `0.800` | `4/9 = 0.444444` | Yes | `17.7778` |
| Hybrid Height-Width `DAG-Eval` | `(1/2, 1/3)` | `0.833` | `3/7 = 0.428571` | Yes | `17.1429` |

Linear-code residual replay comparison (`2 / (5 - 2 * rho)` at `T = 2^40`):
- `rho = 0`: exponent `2/5 = 0.400000` (`log_2(Space) = 16.0000`, breaks `T^{1/2}`).
- `rho = 1/3`: exponent `6/13 = 0.461538` (`log_2(Space) = 18.4615`, breaks `T^{1/2}`).
- `rho = 1/2`: exponent `1/2 = 0.500000` (`log_2(Space) = 20.0000`, boundary).

---

## Artifacts Inventory

- `lean_proofs/lakefile.toml`, `lean_proofs/lean-toolchain`, `lean_proofs/Wall2N22.lean`
- `lean_proofs/Wall2N22/HierarchicalReplay.lean` (46 public theorems)
- `lean_proofs/Wall2N22/HeightFoldingAndReset.lean` (30 public theorems)
- `lean_proofs/AxiomAudit.lean` -> `lean_proofs/axiom_audit_output.txt` (76/76 theorems clean)
- `lean_proofs/leanchecker_receipt.txt` (3/3 leaf modules `EXIT_CODE=0`)
- `verify_n22_hierarchical_and_folding.py` -> `evidence_n22_hierarchical_and_folding.json`
- `FINDINGS_N22_HIERARCHICAL_AND_FOLDING.md`
- `.gitignore` (ignoring `lean_proofs/.lake/`, `__pycache__/`, `*.pyc`)
