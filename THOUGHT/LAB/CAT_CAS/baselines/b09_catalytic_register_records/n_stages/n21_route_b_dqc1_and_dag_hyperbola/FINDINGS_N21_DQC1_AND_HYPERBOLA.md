# Stage N21 Findings: Unital Thermal-Channel Entropic DQC and DAG Hyperbola Obstructions

**Stage:** N21 (`n21_route_b_dqc1_and_dag_hyperbola`)
**Frame:** `bridge` | **Carrier:** `catalytic_tape`
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`)
**Formal Certificate:** 69 public theorems across 2 modules (`Wall2N21.HyperbolaObstructions` + `Wall2N21.UnitalThermalDQC`), 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms, 3/3 leaf modules verified by `leanchecker --verbose`.
**Executable Verifier:** `verify_n21_dqc1_and_hyperbola.py` (stdlib-only `/usr/bin/python3`, 0.70s runtime, all 5 suites PASS, `frame_lint.py` PASS).

---

## 1. Executive Summary & Honest Wall 2 Scope

Stage N21 audits Tracks 1-4 of Route B (`DQC1` / unital thermal catalysis and worst-case `DAG-Eval` hyperbola breaking) with zero mirages:

1. **Tracks 1, 2, and 3 DO NOT break `a + c = 1` on worst-case `DAG-Eval(m, b_0)`:**
   - **Catalytic Parking / One-Time-Pad Obstruction (Classical + Quantum Unital POVM, ZERO microstate restoration assumed):** You cannot park `w > a` bits of live state (such as Williams 2025's `O~(B^(1/2))` stack) into a maximally mixed catalytic tape `C` (`I_C / 2^c`) across a child oracle call. Both classically (under per-message catalytic injectivity) and quantumly (for ANY unital/norm-preserving channel `||rho_x||_infty <= 2^(-c)` and ANY POVM `{M_x}_{x < 2^w}`), the average recovery probability is unconditionally bounded by `2^(a - w)`, forcing exact recovery to satisfy `a >= w`.
   - **Hyperbola Invariance & Mirage Closures (`a + c = 1`):**
     - `k`-level super-node collapsing leaves `(m / k) * (k * b_0) = m * b_0` invariant, closing `Z_6` / matching-vector single-node degree tricks as `a + c < 1` breakers.
     - `P_scr = B^delta` micro-node shrinking cancels `B^delta` identically (`B^(1 - c + delta) / B^delta = B^(1 - c)`).
     - Bounded-depth blocks (`D_block = B^((1 - c) * gamma)`, `gamma < 1`) collapse to global circuit depth `D_tot = (T / B) * D_block = Space` -- standard Cook-Mertz on a globally low-depth circuit, NOT a new worst-case `a + c < 1` breakthrough.
     - Self-contained `B`-step blocks (0 child oracle calls) already live in `DSPACE(O(sqrt(B log B)))` by Williams 2025; the true Wall 2 bottleneck is an oracle-calling block with `a < 1/2` and `a + c < 1` persistent bits across child queries.

2. **Track 4 Delivers ONE Genuine Positive Generalization + Exact Bleed & Boundary Laws:**
   - **GENUINE POSITIVE BREAKTHROUGH -- Unital Thermal-Channel Entropic `DQC` (`Phi_u(I_C) = I_C`, ZERO Microstate Restoration `tau -> tau`):** For classical/deterministic parent query indices `u`, ANY sequence of irreversible unital thermal channels (convex mixtures of unitaries over `GaussInt` OR doubly stochastic / bistochastic matrices) conserves `||rho_t||_infty <= 2^(-c)` AND contracts trace distance (`||Phi(rho) - Phi(sigma)||_1 <= ||rho - sigma||_1`). Consequently, Stage N19 + N20's ideal-state telescoping bound `||rho_N - rho_N^ideal||_1 <= N * err_step` and conditional sub-sqrt Wall 2 threshold (`a < 1/2` and `a + c < 1`, e.g. `a = 1/5, c = 3/5 -> Space = T^(3/7) < T^(1/2)`) hold **WITHOUT microstate restoration `tau -> tau`**.
   - **Sharp Min-Entropy Bleed Ceiling:** Conditioned post-selection obeys `p_y * ||rho_y||_infty <= ||rho||_infty`. Trace-preserving `q`-qubit reset obeys `||Phi_reset(rho)||_infty <= 2^q * ||rho||_infty`, compounding to `2^(t * q)` over `t` calls and imposing a hard global reset budget `Q_tot <= c` (and `Q_tot <= O(S)` across `N = 2^S` calls; bleeding even 1 bit/call destroys `I_C / 2^c` in `c << 2^S` calls). Non-resetting projective measurements embed unitarily via deferred measurement into `s + q` clean qubits.
   - **Two Non-Vacuous Negative Controls:**
     1. Superposed parent queries `(|u_0> + |u_1>)/sqrt(2)` with query-dependent kicks `V_0 = I, V_1 = X` on `I_C / 2` collapse reduced-state off-diagonal coherence `0.5 -> 0.0` (visibility `1.0 -> 0.0`).
     2. Non-unital `q = 1` reset on `c = 3` strictly doubles `||rho||_infty` per call (`0.125 -> 0.25 -> 0.50 -> 1.0`).
   - **Holographic Boundary & Programmable Conjugation:** Purifying `I_C / 2^c` into a two-sided `|TFD>` on `L tensor R` requires `2 * c` qubits (`c` purifying qubits, collapsing catalysis whenever `s < c`). Conversely, conjugating a programmable boundary kick `V_prog != I` by a fixed unitary scrambler `U` (`U^dagger V_prog U`) remains unital (`I_C / 2^c` preserved) while staying strictly non-identity and preserving distinctness of boundary kicks, breaking the GJW identity-channel (`U^dagger I U = I`) trap.

**Scope Guardrail:** The positive Unital Thermal-Channel Entropic `DQC` theorem strictly generalizes the catalytic error-control engine (removing `tau -> tau` microstate restoration completely), while remaining explicitly **CONDITIONAL** on an oracle-calling `DQC` block simulator achieving `a < 1/2` and `a + c < 1`. Stage N21 does NOT claim an unconditional crossing of Wall 2 on worst-case `DAG-Eval`.

---

## 2. Formal Lean 4.35.0 Certificate Inventory (69 Public Theorems)

### Module 1: `lean_proofs/Wall2N21/HyperbolaObstructions.lean` (35 Public Theorems)

| Category | Key Theorems | Mathematical Statement |
|---|---|---|
| Foundations (13) | `finSum_const`, `finSum_le_finSum`, `finSum_add`, `finSum_mul_left`, `finSum_mul_right`, `finSum_swap`, `finSum_single_le`, `finSum_eq_single`, `finSum_indicator_le`, `countBool_all_true`, `nodup_fin_list_length_le`, `countBool_injective_on_subset_le`, `pack2_injective` | Zero-Mathlib finite sums, double-sum swapping, subset injection pigeonhole bound (`countBool p <= n`), and exact 2D index packing. |
| Classical Parking Wall (4) | `classical_parking_recovered_count_le`, `classical_parking_exact_wall`, `classical_parking_exact_global_inj_wall`, `classical_parking_lossy_wall` | Under per-`x` injectivity in `tau` (NO `tau -> tau` restoration), at most `2^(a + c)` pairs decode correctly; exact recovery forces `w <= a`; `(1 - eps)` recovery forces `(eps_den - eps_num) * 2^w <= eps_den * 2^a`. |
| Quantum Unital POVM Parking Wall (10) | `gMul_conj_self_re`, `vecNormSq_basisVec`, `povm_full_implies_diag`, `povm_trace_sum_eq`, `quantum_unital_povm_parking_trace_bound`, `quantum_unital_povm_parking_wall`, `quantum_unital_povm_parking_lossy_wall`, `quantum_unital_povm_parking_exact_wall`, `williams_parking_failure_concrete_witness`, `williams_parking_asymptotic_witness` | Full `GaussInt` matrix POVM completeness `sum_x (S * M_x) = S * I_D` implies `sum_x Tr(S * M_x) = D * S`; for ANY scaled states `2^c * rho_x <= I_D` (`||rho_x||_infty <= 2^(-c)`), `sum_x Tr((S * M_x)(2^c * rho_x)) <= S * 2^(a + c)`, forcing `P_succ <= 2^(a - w)` and exact `w <= a`. Concrete witnesses: `(w=5, a=2, c=6) -> P_succ <= 1/8`; `(w=1/2, a=1/5, c=3/5) -> a < w`. |
| Hyperbola Invariance & Mirages (8) | `supernode_hyperbola_invariance`, `supernode_exponent_invariance`, `micro_node_pebble_cancellation`, `micro_node_exponent_cancellation`, `bounded_depth_mirage_identity`, `hyperbola_exact_half`, `sub_sqrt_iff_below_hyperbola`, `self_contained_vs_oracle_calling_witness` | Exact `m' * (k * b_0) = m * b_0` and `(d - c - delta) + (c + delta) = d`; exact `(m_base * P_scr) / P_scr = m_base` and `(d - c + delta) - delta = d - c`; bounded-depth `D_tot = Space` identity; exact `c / (1 - a + c) < 1/2 <-> a + c < 1` threshold. |

### Module 2: `lean_proofs/Wall2N21/UnitalThermalDQC.lean` (34 Public Theorems)

| Category | Key Theorems | Mathematical Statement |
|---|---|---|
| Bistochastic & Mixed-Perm Channels (8) | `finSumInt_sub`, `natAbs_add_le`, `natAbs_finSumInt_le`, `bistochastic_preserves_uniform`, `bistochastic_linf_conserved`, `bistochastic_l1_contraction`, `mixed_perm_is_bistochastic`, `mixed_perm_l1_contraction` | Doubly stochastic (`rowSum = colSum = D_w`) unitality, `L^infty` conservation, exact `L^1` contraction `||M p - M q||_1 <= D_w * ||p - q||_1`, and concrete mixed-permutation-unitary `L^1` contraction. |
| Mixed-Unitary `GaussInt` Channels & Telescoping (7) | `mixed_unitary_unital`, `mixed_unitary_opnorm_conserved`, `mixed_unitary_trajectory_opnorm_conserved`, `mixed_unitary_trace_dist_contraction`, `unital_thermal_telescoping_step`, `unital_thermal_telescoping_induction`, `unital_thermal_dqc_sub_sqrt_preserved` | Unitality `Phi(I) = I`, multi-step operator-norm conservation without `U^dagger` restoration, trace-distance contraction, `N`-step ideal-state telescoping `dist (rho N) (rhoIdeal N) <= N * errStep`, and preservation of the conditional `a < 1/2` and `a + c < 1` Wall 2 threshold (`a = 1/5, c = 3/5 -> 3/7 < 1/2`). |
| Min-Entropy Drift, Reset Bleed & Deferred Measurement (10) | `projective_postselection_opnorm_bound`, `conditioned_postselection_opnorm_bound`, `reset_channel_opnorm_bound`, `iterated_reset_opnorm_blowup`, `global_reset_budget_ceiling`, `one_bit_per_call_violates_budget`, `one_bit_per_call_concrete_witness`, `xorFinPow2_involutive`, `stinespringPerm_involutive`, `deferred_measurement_space_accounting` | Exact `p_y * ||rho_y||_infty <= ||rho||_infty`, `||Phi_reset(rho)||_infty <= 2^q * ||rho||_infty`, `t`-call `2^(t * q)` blowup, `Q_tot <= c` ceiling, `S = 10, c = 100 -> 1024 > 100` violation witness, and norm-preserving Stinespring CNOT unitary embedding in `s + q` clean qubits. |
| Concrete Negative Controls (3) | `superposed_query_decoherence_zero_offdiag`, `identical_unitary_preserves_coherence`, `reset_blowup_witness_q1_c3` | Exact `4 x 4` `GaussInt` partial trace: `V_0 = I, V_1 = X` zeroes `<0|Tr_C(rho)|1> = 0` vs `V_0 = V_1 = I` (`(2, 0) != 0`); `q = 1, c = 3` reset strictly doubles op-norm `1/8 -> 2/8`. |
| Holographic & Programmable Conjugation (6) | `holographic_tfd_purifying_accounting`, `programmable_conjugation_norm_preserving`, `programmable_conjugation_opnorm_conserved`, `programmable_conjugation_non_identity`, `programmable_conjugation_preserves_distinct`, `programmable_conjugation_concrete_witness` | `|TFD>` requires `2 * c` qubits (`s + c < 2 * c` when `s < c`); `U^dagger V_prog U` preserves norm/`I_C`, remains strictly non-identity whenever `V_prog != I`, preserves distinctness, plus explicit 2-qubit (`dim = 4`) `GaussInt` witness with `X_0, Z_0`. |

---

## 3. Executable Numerical Verification Summary (`evidence_n21_dqc1_and_hyperbola.json`)

Executed via `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n21_dqc1_and_hyperbola.py` (runtime **0.70s**, stdlib-only):

1. **Experiment 1 -- Catalytic Parking Obstruction (Classical + Quantum Unital POVM): `PASS`**
   - Classical (`w = 4, a = 2, c = 3`, ceiling `2^(a - w) = 0.25`, `32 / 128` pairs):
     - `faithful_prefix_xor_pad`: `32 / 128 = 0.2500` (hits tight bound).
     - `modular_nonrestoring_mix`: `16 / 128 = 0.1250 <= 0.25`.
     - 10 random adversarial per-`x` injective encoders: max `32 / 128 = 0.2500 <= 0.25`.
   - Quantum Unital POVM (`w = 3, a = 1, c = 2`, `D = 8`, ceiling `2^(a - w) = 0.25`, `Tr(I_D) = 8`):
     - Max parked state op-norm `||rho_x||_infty = 0.24356 <= 0.25`.
     - Pretty Good Measurement (PGM) POVM completeness error `5.36e-15`, min eigenvalue `0.01384 > 0`.
     - Scaled trace sum `sum_x Tr(M_x (2^c rho_x)) = 5.3105 <= 8 = Tr(I_D)`.
     - PGM average recovery probability `0.16595 <= 0.25`; random unitary basis `0.12442 <= 0.25`.

2. **Experiment 2 -- Unital Thermal-Channel Entropic `DQC` (ZERO Restoration): `PASS`**
   - Parameters: `S_stack = 1, C = 3, dim = 16, |Bad| = 1, eps_0 = 0.125`, op-norm ceiling `2^(-3) = 0.125`.
   - Irreversible 4-branch random-Pauli thermal channel `Phi_thermal` on `C` (`weights = [0.40, 0.25, 0.20, 0.15]`):
     - Exact unitality error `||Phi_thermal(I_C / 8) - I_C / 8||_max = 0.0`.
     - **Verified absence of microstate restoration (`tau -> tau`):** on pure microstate `|0><0|`, `Phi_thermal` drops fidelity to `0.40 < 1.0` and purity to `0.285 < 1.0`.
   - 3-step recursion telemetry:
     - Step 0: `||rho_0^ideal||_infty = 0.125`, `||rho_0^actual||_infty = 0.125`, `||rho_0^actual - rho_0^ideal||_1 = 0.0`.
     - Step 1: `||rho_1^ideal||_infty = 0.11130`, `||rho_1^actual||_infty = 0.11148` (all `<= 0.125`), `||Delta_1||_1 = 0.23064 <= 0.23064 <= 2.0`.
     - Step 2: `||rho_2^ideal||_infty = 0.08955`, `||rho_2^actual||_infty = 0.08884`, thermal step strictly contracts trace distance `0.23064 -> 0.14326`, `||Delta_2||_1 = 0.21334 <= 0.35764 <= 4.0`.
     - Step 3: `||rho_3^ideal||_infty = 0.07561`, `||rho_3^actual||_infty = 0.07845`, thermal step strictly contracts trace distance `0.21334 -> 0.12058`, `||Delta_3||_1 = 0.13587 <= 0.41326 <= 6.0`.
     - Max op-norm ceiling violation across all steps: `0.0`.

3. **Experiment 3 -- Both Negative Controls: `PASS`**
   - **Reset Blowup (`q = 1, c = 3`):** `||rho_t||_infty` follows exact `2^(t - c)` across `t = 0, 1, 2, 3`: `0.125 -> 0.25 -> 0.50 -> 1.0` (`abs_err = 0.0`, `Tr(rho_t) = 1.0` at every step).
   - **Superposed Parent Query Decoherence (`U x C = 2 x 2`):** `V_0 = I, V_1 = X` collapses reduced off-diagonal coherence `0.5 -> 0.0` (visibility `1.0 -> 0.0`), whereas `V_0 = V_1 = I` preserves `0.5 -> 0.5` (visibility `1.0 -> 1.0`).

4. **Experiment 4 -- Programmable Conjugation Witness (3-Qubit Scrambler): `PASS`**
   - 3-qubit (`dim = 8`) chaotic scrambler `U` (non-Clifford `H, T, CNOT, CZ` circuit): unitarity error `6.66e-16`.
   - `W_1 = U^dagger X_0 U` and `W_2 = U^dagger Z_0 U`:
     - Unitarity errors: `1.22e-15` and `1.33e-15`.
     - `I_8 / 8` fixed-point preservation errors: `1.53e-16` and `1.67e-16`.
     - Frobenius distances from identity: `||W_1 - I||_F = 4.0`, `||W_2 - I||_F = 4.0`, `||W_1 - W_2||_F = 4.0`, while `||U^dagger I U - I||_F = 1.76e-15`.

5. **Experiment 5 -- Automated Hygiene & Kernel Gates: `PASS`**
   - Non-ASCII bytes across all non-`.lean` files: `0`.
   - Forbidden Lean tokens (`sorry`, `admit`, `native_decide`, custom `axiom`, `unsafe`, `implemented_by`): `0`.
   - `AxiomAudit`: `69 / 69` public theorems audited, standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound` or zero axioms).
   - Sequential 3-leaf `leanchecker --verbose` (`lean_proofs/leanchecker_receipt.txt`): `Wall2N21.HyperbolaObstructions` (`EXIT_CODE=0`), `Wall2N21.UnitalThermalDQC` (`EXIT_CODE=0`), `AxiomAudit` (`EXIT_CODE=0`).
   - `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py`: `OK` (`EXIT_CODE=0`).

---

## 4. Implications for Wall 2

1. **No Naive Nesting Across Oracle Calls:** Any `a + c < 1` oracle-calling block simulator (classical or quantum/unital) CANNOT park `> B^a` live bits into `C` across a child query. Future Route B attempts must therefore achieve `a + c < 1` either via non-parking algebraic recomputation or via structured block locality (as in N18/N19/N20).
2. **Microstate Restoration Is Permanently Eliminated for Classical-Query `DQC`:** By dropping `tau -> tau` restoration in favor of unital thermal equilibrium `Phi_u(I_C) = I_C` (mixed-unitary / bistochastic channels), any physical or algorithmic thermalizing bath with zero reset bleed (`Q_tot <= O(S)`) and classical parent query control inherits the full Stage N19 + N20 error-telescoping guarantee.
3. **Hard Design Constraints for Physical / Holographic Realizations:** Maintaining `||rho_t||_infty <= 2^(-c)` forbids per-call qubit resets (`Q_tot <= O(S)`), forbids unentangled superpositions over distinct catalytic scramblers (`V_0 != V_1` kills interference visibility), and forbids two-sided `|TFD>` purification without paying `c` clean qubits; however, single-sided programmable boundary conjugation `U^dagger V_prog U` cleanly preserves `I_C / 2^c` while breaking the GJW identity trap.
