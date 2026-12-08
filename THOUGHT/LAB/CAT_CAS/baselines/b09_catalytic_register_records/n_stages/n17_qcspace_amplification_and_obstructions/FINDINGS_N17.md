# Stage N17 Findings: Bennett Phase-Free QCSPACE/BQCSPACE Product Amplification and Bare-Metal Wall 2 Obstructions

## 1. Executive Summary

Stage N17 delivers a zero-Mathlib Lean 4.35.0 formal certificate (`Wall2N17`, 73 public theorems across two modules, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`, standard Lean axioms only, sequentially verified by `leanchecker --verbose` on every leaf module) paired with an exact Python verification suite (`verify_n17.py`, runtime < 0.1s, 100% pure 7-bit ASCII across all non-`.lean` files).

Headline results:

1. **Stage N16 Section 4.3 Self-Correction -- Bennett Phase-Free `QCSPACE` & `BQCSPACE` Product Amplification (Mechanism 2A, `GO`):**
   - Stage N16 Section 4.3 argued that catalyst-dependent phases `e^{i theta(x, tau)}` emitted by a computational-basis `QCSPACE` subroutine `U` would decohere a parent quantum superposition across an `h`-level recursive DAG.
   - Stage N17 proves that wrapping ANY zero-error computational-basis `QCSPACE` unitary `U` in Bennett uncomputation `W = U^dagger o CNOT_{anc -> out} o U` cancels arbitrary `tau`-dependent unit phases identically (`phi_inv(tau) * phi(tau) = 1`) on EVERY parent superposition `alpha : Fin N -> R` (`bennett_phase_cancellation_general`, `bennettWrap_exact`).
   - Negative control: raw `U` without `U^dagger` strictly decoheres superpositions, mapping `|+>` orthogonally to `|->` (`<+|-> = 0`, fidelity `0.0`) under `phi(0) = 1, phi(1) = -1` (`raw_U_decoheres_superposition`).
   - Formal reconciliation with Stage N16's `pure_state_catalysis_factors`: the composite wrapper `W = U^dagger o CNOT o U` is linear and acts globally as `V_ans tensor I_cat` (constant phase `1`, catalyst-independent output `b_0 xor ans`) on all superpositions EVEN WHEN its internal subroutine `U` carries strictly non-constant `tau`-dependent phases `phi(0) != phi(1)` (`bennett_reconciles_with_n16_factorization`). Thus Stage N16's `pure_state_catalysis_factors` remains 100% true, while its Section 4.3 conclusion that basis catalysis cannot support phase-free recursive superposition amplification is overturned.
   - Inductive measurement-free coherent quantum recursion across `h` levels computes exact root Boolean outputs, uncomputes clean workspace wires `(w1, w2)` back to `|0>|0>` with zero garbage leakage, and restores arbitrary shared catalyst superpositions `alpha` phase-free (`evalQDAG_exact_and_phase_free`, `evalQDAG_garbage_zero`), witnessed non-vacuously on a depth-3 `GaussInt` (`N = 4`, 2 catalyst qubits) DAG with distinct non-constant phases `{1, -1, i, -i}` at all 6 nodes (`witnessQDAG_depth3_exact`).
   - **Bounded-Error `BQCSPACE` Amplification Budget Invariance:** When a bounded-error `BQCSPACE(B^a, B^c)` block makes at most `2^{k_0 * B^a}` calls per level across `h = T / B` levels, amplifying each block coherently to error `eps_0 = 2^{-m * h * k_0 * B^a}` (`m >= 2`) guarantees union-bound total error `N_calls * eps_0 <= 1/3` (`bqcspace_error_budget_sufficient`) while multiplying the clean stack `h * B^a` by only the constant factor `1 + m * k_0` (`bqcspace_amplification_budget_invariance`). Both exact `QCSPACE` and bounded-error `BQCSPACE` therefore inherit the exact **`a < 1/2 /\ a + c < 1`** sub-square-root amplification threshold (`qcspace_amplification_iff`), with concrete witnesses `(a=1/4, c=5/8) -> 5/11 < 1/2` (`qcspace_witness_quarter_five_eighths`) and `(a=0, c=9/10) -> 9/19 < 1/2` (`qcspace_witness_zero_nine_tenths`), while `a + c = 1` remains locked at `1/2` (`qcspace_williams_hyperbola_locked`).

2. **Formal Closure of Mechanisms 1A, 1B, 1C, 2B, and 2C (`KILL` as Wall 2 offense):**
   - **Mechanism 1A (Clean-Seeded Beaver / Syndrome Extraction):** Closed by finite-counting pigeonhole (`syndrome_pigeonhole_lower_bound`: every `E : Fin (2^{s_cat}) -> Fin (2^{s_clean})` has a syndrome fiber `>= 2^{s_cat - s_clean}`, witnessed at `s_cat = 8, s_clean = 3 -> fiber >= 32` in `syndrome_pigeonhole_witness_8_3`) AND algebraic cross-term persistence (`beaver_layer1_int`, `beaver_layer2_int`, `beaver_layer1_f2`, `beaver_layer2_f2`, with concrete non-vanishing layer-2 cubic cross-term witnesses `beaver_layer2_cross_term_witness_int`, `beaver_layer2_cross_term_witness_f2`).
   - **Mechanism 1B (`UT_k` Affine-Conjugate Register Encoding):** Closed by the exact `GL_2(Z)` / `UT_2(Z)` ring-automorphism collapse `T (M + T^{-1} tau T) T^{-1} = T M T^{-1} + tau` (`affine_conjugate_eq_additive`, `ut2_conjugate_eq_additive`) and exact multiplicative dirty cross-term expansion (`affine_conjugate_mul_cross_terms`, `ut2_conjugate_mul_cross_terms`), witnessed by a non-commuting `SL_2(Z)`/`UT_2(Z)` example whose cross term is strictly non-zero and input-dependent (`ut2_cross_term_nonvanishing_witness`).
   - **Mechanism 1C (`A_5` Wreath-Product / Cube-Balance Sweep Amortization):** Closed by Stage N16's Part 2 cyclic butterfly shift and 3-way cube-balance audit (`cube_balance_three_way`, `cube_balance_sharpness`): on `M_adv*(c)` at `r = M = W = B^{1/3}`, cyclic shifts `rotl(v, 2^{t mod log W})` expand the cross-round transition monoid out of the 60-element group `A_5` within `log_2 W` rounds, and a single sweep of `M = B^{1/3}` sequential `A_5` butterfly blocks has depth `Omega(B^{1/3} log B)`, placing `NC^1`/catalytic evaluation at `s_clean = Omega(B^{1/3} log B)` (`a = 1/3`) and `s_cat = O(B^{2/3})` (`c = 2/3`), locked on the `a + c = 1` hyperbola.
   - **Mechanisms 2B & 2C (QSVT / Fefferman-Remscrim Matrix Powering & Feynman-Kitaev Compressed-Clock Hamiltonian):** Closed by the cube-balance Hilbert-space dimension and configuration-width wall (`cube_balance_config_width_power_law`, `cube_balance_config_width_exceeds_sqrt`, `nat_log2_two_pow`, `qsvt_fk_hilbert_dim_and_config_wall`, concrete witness `qsvt_fk_witness_r2395`): at `r = M = W >= 2` with `T_ph = r^3`, the live configuration width `N = M * W = r^2` obeys `N^3 = T_ph^2` (`N = T_ph^{2/3}`), `N^2 = r * T_ph > T_ph` (`N > sqrt(T_ph)`), and `log_2(2^N) = N`. Consequently both QSVT/Fefferman-Remscrim (`log_2(M_dim) = N` qubits for a `2^N x 2^N` transition unitary) and Feynman-Kitaev (`Omega(N)` qubits for the `|config_t>_work` register) pay `Omega(T_ph^{2/3}) >> sqrt(T_ph)` qubits.

---

## 2. Lean 4.35.0 Formal Certificate Inventory

Project root: `lean_proofs/` (`autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, zero Mathlib, zero `native_decide`).

| Module | Public Theorems | Key Certified Theorems |
|---|---:|---|
| `Wall2N17.QuantumCatalyticAmplification` | 39 | `bennett_phase_cancellation_general`, `phaseCatalyticUDag_comp_U`, `phaseCatalyticU_comp_UDag`, `bennettWrap_exact`, `raw_U_decoheres_superposition`, `bennett_reconciles_with_n16_factorization`, `evalQDAG_exact_and_phase_free`, `evalQDAG_garbage_zero`, `witnessQDAG_depth3_exact`, `bqcspace_call_bound_exponent`, `bqcspace_error_budget_sufficient`, `bqcspace_amplification_budget_invariance`, `qcspace_amplification_iff`, `qcspace_williams_hyperbola_locked`, `qcspace_witness_quarter_five_eighths`, `qcspace_witness_zero_nine_tenths` |
| `Wall2N17.ClassicalAndQuantumObstructions` | 34 | `sum_fiberCount_eq`, `exists_fin_ge_avg`, `syndrome_pigeonhole_lower_bound`, `countPred_mod8_mul`, `syndrome_pigeonhole_witness_8_3`, `beaver_layer1_int`, `beaver_layer2_int`, `beaver_layer2_cross_term_witness_int`, `beaver_layer1_f2`, `beaver_layer2_f2`, `beaver_layer2_cross_term_witness_f2`, `ut2_mul_inv`, `ut2Inv_mul`, `affine_conjugate_eq_additive`, `affine_conjugate_mul_cross_terms`, `ut2_conjugate_eq_additive`, `ut2_conjugate_mul_cross_terms`, `ut2_cross_term_nonvanishing_witness`, `cube_balance_config_width_power_law`, `cube_balance_config_width_exceeds_sqrt`, `nat_log2_two_pow`, `qsvt_fk_hilbert_dim_and_config_wall`, `qsvt_fk_witness_r2395` |
| `AxiomAudit` | 73/73 audited | Only standard axioms (`propext`, `Classical.choice`, `Quot.sound`, or none); 0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 `Lean.trustCompiler` (`lean_proofs/axiom_audit_output.txt`). |

Sequential leaf `leanchecker --verbose` receipts (`lean_proofs/leanchecker_receipt.txt`):
- `Wall2N17.QuantumCatalyticAmplification`: `EXIT_CODE=0`
- `Wall2N17.ClassicalAndQuantumObstructions`: `EXIT_CODE=0`
- `AxiomAudit`: `EXIT_CODE=0`

---

## 3. Exact Python Verification Highlights (`evidence_n17.json`)

Executed in `0.090s` using Python standard library only (`cmath`, `math`, `json`):

### 3.1 Exact Complex Unitary Depth-3 Quantum DAG Simulation (`N = 4, 8, 16`)
| Catalyst Scale | Depth-3 Trials | Bennett Max L2 Error | Bennett Min Fidelity | Max Garbage Wire Norm | Raw `U` on `|+>` Fidelity | Raw `U` Random Mean Fidelity |
|---|---:|---:|---:|---:|---:|---:|
| 2 qubits (`N = 4`) | 20 | `2.885e-15` | `0.9999999999999964` | `0.0` | `0.0` (`L2 = 1.414`) | `0.289` (`min 0.028`) |
| 3 qubits (`N = 8`) | 20 | `2.515e-15` | `0.9999999999999971` | `0.0` | `0.0` (`L2 = 1.414`) | `0.221` (`min 0.002`) |
| 4 qubits (`N = 16`) | 12 | `2.288e-15` | `1.0000000000000000` | `0.0` | `0.0` (`L2 = 1.414`) | `0.127` (`min 0.026`) |

Every trial used fresh random continuous unit phases `e^{i theta(v, tau)}` at all 6 DAG nodes, active mid-computation catalyst phase rotations `phi_pre` before recursive child calls, and random normalized complex superpositions `|psi_cat>`. Bennett uncomputation achieved `< 3e-15` L2 error and `0.0` garbage-wire norm across all 52 depth-3 runs, while raw `U` collapsed `|+>` fidelity to `0.0` and random superposition mean fidelity to `0.127 - 0.289`.

### 3.2 Obstruction 1A, 1B, and 2B/2C Checks
- **1A Syndrome-Pigeonhole (`s_cat = 8, s_clean = 3`):** Across 25 extractors (5 structured + 20 random), `min(max_fiber) = 32 >= 32`. Exhaustive 64/64 `F_2` truth-table check verified exact layer-1 and layer-2 Beaver identities, with 12/64 cases having a non-zero cubic cross term `(x & t2 & t3) ^ (y & t1 & t3)` and 16/64 layer-2 outputs corrupted away from `x & y & z`.
- **1B `UT_2` and `UT_3` Conjugation Collapse:** 100/100 random integer `UT_2` trials and 100/100 random integer `UT_3` trials matched both `T (M + T^{-1} tau T) T^{-1} = T M T^{-1} + tau` and the exact 4-term multiplicative expansion, with 200/200 trials exhibiting non-zero dirty cross terms. Lean `UT_2` witness confirmed `T M_1 T^{-1} = [[4, -9], [1, -2]] != M_1`, `cross1 = [[4, -4], [2, 1]] != 0`, and `cross1 != cross1' = [[1, 2], [1, 3]]`.
- **2B/2C Cube-Balance Wall (`T = 2^40`, `T_ph = T / 80 = 1.374e10`):** Continuous cube balance gives `r = 2395.36` and `N = T_ph^{2/3} = 5.738e6` qubits (`48.94x` larger than `sqrt(T_ph) = 1.172e5` and `5.47x` larger than `sqrt(T) = 1.049e6`). Discrete Lean witness `r = 2395` satisfies `T_ph = 13,737,779,875`, `N = 5,736,025`, `N^3 = T_ph^2`, and `N^2 / T_ph = 2395`.

---

## 4. The Single Unified Open Question Remaining on Wall 2

With Stage N17 repairing Stage N16 Section 4.3 (reviving both exact `QCSPACE` and bounded-error `BQCSPACE` Product Amplification at `a < 1/2, a + c < 1`) and formally sealing Mechanisms 1A, 1B, 1C, 2B, and 2C, both the classical and quantum Wall 2 frontiers collapse to ONE single live open question:

> **Unified Wall 2 Open Question:** Does there exist ANY `B`-step 2-tape deterministic Turing machine block simulator running in classical catalytic space `CSPACE(B^a, B^c)`, exact quantum catalytic space `QCSPACE(B^a, B^c)`, or bounded-error quantum catalytic space `BQCSPACE(B^a, B^c)` with `a < 1/2` and `a + c < 1`?

- **Positive answer (classical `CSPACE`):** Immediately implies `DTIME(T) <= DSPACE(O(T^{c / (1 - a + c)})) <= DSPACE(T^{1/2 - eps})`, breaking Williams (STOC 2025).
- **Positive answer (quantum `QCSPACE` or `BQCSPACE`):** By Stage N17's Bennett Phase-Free Recursive Amplification Theorem (`evalQDAG_exact_and_phase_free`, `bqcspace_amplification_budget_invariance`, `qcspace_amplification_iff`), immediately implies `DTIME(T) <= BQSPACE(O(T^{c / (1 - a + c)})) <= BQSPACE(T^{1/2 - eps})`, entering the open Watrous window `[T^{1/4}, T^{1/2})` (and if `< T^{1/4}`, breaking classical `DSPACE(sqrt(T))` via Watrous `BQSPACE(S) <= DSPACE(O(S^2))`).
- **Honest status:** Reviving `QCSPACE`/`BQCSPACE` Product Amplification removes the phase-decoherence barrier from the amplification engine, but does NOT yet construct a concrete `B`-step block simulator beating the `a + c = 1` hyperbola (currently matched by Cook-Mertz at `(1/3, 2/3)` and Williams at `(1/2, 1/2)`).

---

## 5. Hygiene Verification Summary

Verified automatically by `verify_n17.py` across all files in `n17_qcspace_amplification_and_obstructions/`:
- **Pure 7-Bit ASCII Gate (`b < 128`):** 100% PASS (`0` non-ASCII bytes across all non-`.lean` files including `FINDINGS_N17.md`, `verify_n17.py`, `evidence_n17.json`, `lakefile.toml`, `lean-toolchain`, `axiom_audit_output.txt`, `leanchecker_receipt.txt`, `.gitignore`, `lake-manifest.json`).
- **Lean Purity Gate:** 100% PASS (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` custom `axiom` declarations, `73/73` public theorems audited in `AxiomAudit.lean`, `3/3` sequential leaf `leanchecker --verbose` PASS).
