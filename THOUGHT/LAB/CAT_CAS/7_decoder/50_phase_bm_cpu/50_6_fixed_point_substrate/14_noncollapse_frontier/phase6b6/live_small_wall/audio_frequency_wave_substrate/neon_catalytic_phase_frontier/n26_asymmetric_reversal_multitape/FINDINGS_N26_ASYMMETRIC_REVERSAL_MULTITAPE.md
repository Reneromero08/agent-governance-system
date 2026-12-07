# Stage N26 Findings: Unconditional Non-Oblivious Full-Speed (beta = 1, alpha = 1) Asymmetric Secondary-Reversal k-Tape Wall-2 Breakthrough

**Stage:** N26 (`n26_asymmetric_reversal_multitape/`)
**Status:** PASS (all formal Lean 4.35.0 proofs, sequential 3-leaf `leanchecker --verbose`, 86-theorem `AxiomAudit`, 4-experiment stdlib Python verifier, and `frame_lint.py` verified)
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms)
**Frame / Carrier:** `FRAME: bridge`, `CARRIER: catalytic_tape`

---

## 1. Executive Summary & Verification Receipt

Stage N26 establishes an unconditional, completely **non-oblivious**, **full-speed (`beta = 1, alpha = 1`)** deterministic space simulation and corresponding `DSPACE(s(n))` time lower-bound breakthrough on `k`-tape nonlinear Turing machines whose primary Tape 1 has **unrestricted reversals (`r_1 = Omega(T)`, `c_max_1 = Omega(T)`)** while secondary writable tapes `h in {2, ..., k}` incur at most `r_sec <= r = O(T^eta)` total data-dependent head reversals (`0 <= eta < 1/6`).

By dynamically cutting outer epochs strictly at secondary-tape reversal events (Refinement 3: direction reset `dir_h := NONE` at each epoch boundary, storing the last written cell `pos_last_h = pos_h(t_end - 1)`), every secondary tape is automatically monotone (`c_max = 1`) inside every epoch `e in {0, ..., r}`. Consequently, no secondary tape ever reads its own writes within an epoch: Tape-1 block-partitioned Family-137 factored replay eliminates **all** secondary block witnesses from `Y` (`0` secondary block bits in `Y`, **ZERO `P^{(sec)}` predicates**), carrying only `1` symbol bit `cur_sym_h` per secondary tape in controller state `z` and querying a deterministic prior-epoch oracle `EvalCell_h(e - 1, j)` on fresh secondary head moves.

Under a **single global Tape-1 offset `a_1 in [0, b)`** with uniform Tape-1 block width `b` and **bottom-up `E_cap[0..r]` discovery** under global budget `E_tot_max` (Refinement 2), the simulation achieves:
- **Deterministic Space Upper Bound (for ANY non-uniform epoch split `sum_{e=0}^r T_e <= T`):**
  `DSPACE(O~((r + 1)^{3/5} T^{2/5})) = DSPACE(O~(T^{(2 + 3*eta)/5})) < T^{1/2}` for all `0 <= eta < 1/6`, reaching **`DSPACE(O~(T^{2/5}))`** at `r_sec = O(1)` (`eta = 0`)!
- **Exact Balanced Nested Lemma-3 5th-Power Tightness (Refinement 1):**
  On balanced `(r + 1)`-epoch instances (`forall e, (r + 1) * T_e >= T`), `(3 * S)^5 >= (r + 1)^3 * T^2 * w_v^2`, proving `eta < 1/6` is mathematically tight in this nested Lemma-3/5 architecture (`T <= (3 * S)^2` when `r + 1 >= T^{1/6}`).
- **Unconditional `DSPACE(s(n))` Time Lower Bounds & Halting Corollary 13 (`0 <= eta < 1/6`):**
  - `DSPACE(s(n)) \not\subseteq TIME_{k-tape, asym-rev(eta)}(s(n)^{5/(2 + 3*eta) - eps})`
  - `H \notin TIME_{k-tape, asym-rev(eta)}(N^{5/(2 + 3*eta) - eps})` (public-symbol-interface virtual input, zero logspace-closure assumption), peaking at **`s(n)^{5/2 - eps}` (`2.500`)** at `eta = 0` on full-speed, non-oblivious, incompressible `k`-tape TMs!

| Artifact | Verification Metric | Result |
|---|---|---|
| `lean_proofs/Wall2N26/ReversalCutReplay.lean` | Public theorems / errors / warnings | 43 / 0 / 0 |
| `lean_proofs/Wall2N26/AsymmetricReversalBounds.lean` | Public theorems / errors / warnings | 43 / 0 / 0 |
| `lean_proofs/axiom_audit_output.txt` | Audited theorems / zero-axiom / forbidden | 86 / 15 / 0 |
| `lean_proofs/leanchecker_receipt.txt` | Sequential 3-leaf `leanchecker --verbose` | `EXIT_CODE=0` x 3 |
| `verify_n26_asymmetric_reversal_multitape.py` | 4 experiments + hygiene gates (`/usr/bin/python3`) | PASS (`8.61s < 15s`) |
| `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` | Frame and carrier compliance | PASS (rc = 0, 0 violations) |

---

## 2. Three Mandatory Pre-Launch Refinements (Strategist Audit #197)

All three refinements from `@strategist`'s adversarial pre-launch audit (`#197`) are formalized in Lean 4.35.0 and executed live in `verify_n26_asymmetric_reversal_multitape.py`:

### 2.1 Refinement 1: Balanced Exact 5th-Power Tightness Hypothesis
- **Why nested Lemma-3 clean frames accumulate:** While the 3-register `GF(2^4)` dirty pool IS safely shared across all `r + 1` nested epochs (because Lemma 5 restores all 3 dirty registers bit-exact on return, needing only `3 * max_e d_e` dirty bits), each active epoch `e` MUST keep its clean loop indices `(u_e, v_e)` (`|u_e| + |v_e| = b_e + L_e w_v`) and Lemma-5 stack frames `stack_e` live across `P^{(1)}_{e, i} -> EvalCell_h(e - 1, j')`.
- **Why balancedness is required:** Because `x^{2/5}` is concave, `(3 * S)^5 >= (r + 1)^3 * T^2 * w_v^2` holds as a worst-case lower bound on **balanced** `(r + 1)`-epoch instances (`forall e : Fin (r + 1), T <= (r + 1) * T_e e`), NOT arbitrary unbalanced splits.
- **Formal Lean Proofs:**
  - `balanced_nested_lemma3_fifth_power_wall`: Pure-`Nat` proof via `e_min := argminFin s_e` (`(r + 1) * s_min <= finSum s_e <= 3 * S`), deriving `(r + 1)^2 * (3 * S)^5 >= (r + 1)^7 * s_min^5 >= (r + 1)^5 * T^2 * w_v^2` and cancelling `(r + 1)^2 > 0` to yield `(r + 1)^3 * T^2 * w_v^2 <= (3 * S)^5`.
  - `nested_lemma3_eta_sixth_barrier`: Proves both cleared-exponent failure (`q <= 6 * p -> 5 * q <= 2 * (2 * q + 3 * p)`) AND direct power collapse (`T <= (r + 1)^6 /\ 1 <= w_v -> T <= (3 * S)^2`), certifying `eta < 1/6` as an exact barrier of the nested Lemma-3/5 architecture.
  - `unbalanced_split_beats_balanced_lower_bound` (0 axioms): Concrete concavity witness (`r = 1, T = 100, T_0 = 100, T_1 = 0, s_0 = 7, s_1 = 0`: both per-epoch 5th-power bounds hold, yet `(7 + 0)^5 = 16807 < 80000 = 2^3 * 100^2`).

### 2.2 Refinement 2: Single Global Offset `a_1` + Bottom-Up `E_cap[0..r]` Discovery
- **Algorithm:** For each candidate global Tape-1 offset `a_1 in [0, b)` with ONE uniform Tape-1 block width `b`, maintain `E_cap[0..r]` (`(r + 1) * O(log T)` bits) and `budget_rem := E_tot_max = (r + 1) + ((r + 1) + T / b) / L`. Discover `E_cap[0], E_cap[1], ..., E_cap[r]` strictly **bottom-up**: increment `u = 1..budget_rem` until `isEpochEnd(H_{e, u}) == true`, lock `E_cap[e] := u`, subtract `u` from `budget_rem`, and abort `a_1` immediately upon budget exhaustion.
- **Non-Uniform `T_e` Invariance:** Because total stack is linear in `sum_{e=0}^r E_cap[e]`, uniform `b` achieves `O~((r + 1)^{3/5} T^{2/5})` identically for **EVERY** non-uniform split `sum_{e=0}^r T_e <= T`, including adversarial `T_0 = T - (2r - 1), T_{1..r-1} = 2, T_r = 1`.
- **Formal Lean Proofs:**
  - `global_offset_averaging_with_r_cuts`: Single global offset `a_1 : Fin b` satisfies BOTH `b * sum_{e=0}^r R_e(a_1) <= b * (r + 1) + T` and `sum_{e=0}^r R_e(a_1) <= (r + 1) + T / b`.
  - `bottom_up_budget_sum_bound`: `sum_{e=0}^r (R_e e + L - 1) / L <= (r + 1) + ((r + 1) + T / b) / L`.
  - `uniform_b_nonuniform_Te_space_bound` & `uniform_b_nonuniform_Te_from_trajectories`: End-to-end total nested clean space bound across arbitrary non-uniform Tape-1 trajectories.
  - `asym_rev_exponent_balance`: Verifies all four live space terms (`(r+1)*b`, `(r+1)*L*w_v`, `E_tot*(L/q)`, `E_tot*q*w_v`) balance to the exact cleared exponent `(2*q + 3*p) / (5*q) < 1/2`.

### 2.3 Refinement 3: Direction Reset `dir_h := NONE` & `pos_last_h = pos_h(t_end - 1)`
- **Direction Reset:** Reset `dir_h := NONE (0)` (`2` bits/tape) at the start of every epoch `e`. The first nonzero move locks `dir_h := m_h in {-1, +1}`; epoch `e` ends on the first step where `exists h >= 2, dir_h != NONE /\ m_h = -dir_h` (or `t + 1 == T`).
- **Critical Cross-Tape Boundary Edge Case:** Store **`pos_last_h = pos_h(t_end - 1)`** (the cell of the LAST WRITE in epoch `e`, NOT `pos_h(t_end)`) in `H_{e, E_cap[e]}`. When another secondary tape `h' != h` triggers an epoch-ending reversal at `t_end - 1` while tape `h` steps forward onto a fresh unwritten cell `pos_end = pos_last_h + d`, `pos_end` lies strictly outside `[min(pos_start, pos_last_h), max(pos_start, pos_last_h)]`, so `EvalCell_h(e, pos_end)` cleanly tail-calls `EvalCell_h(e - 1, pos_end)`.
- **Discrete IVT Last-Visit Lookup:** Inside `[min(pos_start, pos_last_h), max(pos_start, pos_last_h)]`, the **last** non-terminal visit `i*` with `pos_h_start(i*) <=_d j` is guaranteed to contain the exact final write to `j`, unifying multi-visit stationary spans, 1-step epochs, and boundary reversals.
- **Formal Lean Proofs:**
  - `dir_reset_epoch_count_le_r_plus_1`: Direction-reset epoch count `<= globalRevStepCount + 1`.
  - `monotonic_written_cells_no_revisit` & `monotonic_step_fresh_cell`: Automatic `c_max = 1` per secondary tape in every epoch; every nonzero step enters an unvisited cell.
  - `evalCell_closed_interval_exact` & `pos_end_outside_written_interval_when_fresh_step`: Exact written-interval iff plus explicit exclusion of fresh unwritten `pos_end = pos_last + d`.
  - `evalCell_last_visit_discrete_ivt`: Constructive `lastSat` proof that `t_last in [vStart i*, vStart (i* + 1))`.
  - `stationary_span_cur_sym_exact`: 1-bit `cur_sym_h` agrees bit-for-bit with the full secondary tape across arbitrary stationary spans and Tape-1 block crossings.

---

## 3. Complete Lean 4.35.0 Theorem Inventory (86 Public Theorems, 15 Zero-Axiom)

### 3.1 Module 1: `Wall2N26/ReversalCutReplay.lean` (43 Public Theorems)
- **Global Offset Averaging & Bottom-Up Budget (17 theorems):** `finSum_zero`, `finSum_add`, `finSum_const`, `finSum_mul_left`, `finSum_le_finSum`, `finSum_swap`, `finSum_eq_single`, `argminFin_le_avg`, `exists_fin_le_avg`, `finSum_stepCrosses_succ_le_one`, `finSum_stepCrosses_pred_le_one`, `finSum_stepCrosses_zero`, `finSum_trajCrossings_le_moves`, `finSum_div_le_div_finSum`, `global_offset_averaging_with_r_cuts`, `bottom_up_budget_sum_bound`, `concrete_global_offset_r_cuts_witness` (0 axioms).
- **Direction-Reset Monotonic Engine & `EvalCell_h` (13 theorems):** `allFin_eq_true_iff`, `allFin_true`, `anyFin_eq_true_iff`, `dir_reset_epoch_count_le_r_plus_1`, `mono_trace_dirLe_of_le`, `monotonic_written_cells_no_revisit`, `monotonic_step_fresh_cell`, `evalCell_closed_interval_exact`, `pos_end_outside_written_interval_when_fresh_step`, `evalCell_last_visit_discrete_ivt`, `stationary_span_cur_sym_exact`, `concrete_cross_tape_boundary_pos_last_witness` (0 axioms), `concrete_stationary_and_1step_epoch_witness` (0 axioms).
- **Char-2 Factored Uniqueness (ZERO `P^{(sec)}`), Stack Descent & Negative Control (13 theorems):** `updateFin_same`, `updateFin_other`, `asymInRangeCtrl_sel1`, `asymRefRun_length`, `asymLastCtrl_append_singleton` (0 axioms), `asymGuardValidY_append_singleton`, `asym_rev_replay_iff_true_trace`, `asym_rev_replay_buffers_exact`, `char2_sum_unique_witness`, `asym_rev_char2_sum_unique_witness`, `epoch_stack_strictly_decreasing_e`, `nested_epoch_stack_depth_le_r_plus_1`, `nonmonotonic_t2_stale_read_corrupts` (0 axioms).

### 3.2 Module 2: `Wall2N26/AsymmetricReversalBounds.lean` (43 Public Theorems)
- **Uniform-`b` Space Bounds & Chen-Yap Attribution (5 theorems):** `uniform_b_nonuniform_Te_space_bound`, `uniform_b_nonuniform_Te_from_trajectories`, `asym_rev_exponent_balance`, `chen_yap_all_tapes_rev_space_bound` (0 axioms), `chen_yap_vs_asym_rev_honest_comparison`.
- **Sub-Sqrt Iff, Concrete Witnesses & N18 Separation (10 theorems):** `asym_rev_sub_sqrt_iff`, `asym_rev_beats_williams_of_eta_lt_sixth`, `eta_0_two_fifths` (0 axioms), `eta_1_20_fortythree_hundredths` (0 axioms), `eta_1_12_nine_twentieths` (0 axioms), `eta_1_10_twentythree_fiftieths` (0 axioms), `eta_1_8_nineteen_fortieths` (0 axioms), `eta_1_6_hits_williams_barrier` (0 axioms), `n26_strictly_separates_from_n18_at_full_speed`, `n26_lower_bound_hierarchy_chain` (0 axioms).
- **Refinement 1 Exact 5th-Power Balanced Barrier (7 theorems):** `lt_of_pow_lt_pow`, `le_of_pow_le_pow`, `single_epoch_cube_lower_bound`, `single_epoch_fifth_power_lower_bound`, `balanced_nested_lemma3_fifth_power_wall`, `nested_lemma3_eta_sixth_barrier`, `unbalanced_split_beats_balanced_lower_bound` (0 axioms).
- **Constructive `DSPACE(s(n))` & Halting Cor. 13 Engine (21 theorems):** `le_log2_of_two_pow_le`, `two_pow_ge_succ`, `polylog_absorbed_by_two_pow`, `polylog_absorbed_by_power`, `strict_power_little_o`, `strict_rational_power_little_o`, `diagonal_language_separates_enumeration` (0 axioms), `oddPow2Pair_left_inv`, `oddPow2Pair_ge_snd`, `cantor_diagonal_concrete`, `doubling_cap_eff_exponent_lt_one`, `simulation_fits_strictly_inside_dspace`, `dspace_not_subset_time_class`, `dspace_complete_halting_lower_bound`, `asym_rev_dspace_time_lower_bound`, `asym_rev_halting_lower_bound`, `asym_rev_eta0_dspace_five_halves_sep`, `asym_rev_eta112_dspace_twenty_ninths_sep`, `asym_rev_eta110_dspace_fifty_twentythirds_sep`, `asym_rev_eta18_dspace_forty_nineteenths_sep`, `asym_rev_super_inverse_fails_sublinear`.

---

## 4. Executable Verification Suite Results (`verify_n26_asymmetric_reversal_multitape.py`)

Total runtime: **`8.61s`** (`8.6143s`, stdlib Python 3 only, `/usr/bin/python3`, wrapped in `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`, saved to `evidence_n26_asymmetric_reversal_multitape.json`).

### 4.1 Exp 1: Real Zero-Memoization `GF(2^4)` Lemma 5 Shared 3-Register Dirty Pool
- **Machine:** Genuine input-dependent non-oblivious 2-tape nonlinear TM (`T = 7`, `beta = 1.0`, `t2_moves = 7`, `alpha = 1`, `r_1 = 4`, `c_max_1 = 2`, `r_2 = 1`, `c_max_2 = 1`, Tape-1 block width `b = 2`, `L = 2`, `t2_witness_bits_in_Y = 0`).
- **Paired Non-Oblivious Inputs:**
  - `Input_A_early_rev`: Tape-2 reversal at **`t_rev = 2`**, **`pos_last_2 = 1`** (Epoch 0 written interval `[0, 1]`; cell 2 unwritten in Epoch 0 -> tail-calls `t2_init[2]`).
  - `Input_B_late_rev`: Tape-2 reversal at **`t_rev = 3`**, **`pos_last_2 = 2`** (Epoch 0 written interval `[0, 2]`; cell 2 written in Epoch 0 -> replayed catalytically from Epoch 0!).
- **Exhaustive Pure Factored Uniqueness:** `16/16` unique witnesses in Epoch 0 and `64/64` unique witnesses across all `(h_in, a_0, a_1) in {0..3}^3` in Epoch 1 with ZERO `P^{(sec)}` and ZERO input leakage.
- **Shared 3-Register Catalytic Execution (3 random nonzero dirty seeds per input, 6/6 PASS):**
  - Input A: `1,817,234` Lemma 5 `Add` calls per seed, `34` live catalytic `EvalCell_2(0, j)` calls, 100% exact ground-truth match (final state, heads, all 4 Tape-1 cells, all 5 Tape-2 cells), mid-execution SHA-256 mutation (`109f19842425fcea` -> `fd4219cb9688aab5` -> `109f19842425fcea`), and 100% in-flight cross-epoch dirty-pool preservation!
  - Input B: `1,814,400` Lemma 5 `Add` calls per seed, `32` live catalytic `EvalCell_2(0, j)` calls, 100% exact ground-truth match, mid-execution SHA-256 mutation (`a173afd3bc8de0b5` -> `2b070129a7ea01b3` -> `a173afd3bc8de0b5`), and 100% bit-exact restoration across all 3 seeds!
- **Global Offset Contrast (`T = 7, b = 2, r = 1`):** `R_bound = 2 + 7 // 2 = 5`; good offset `a_1 = 0` achieves `R_tot = 3 <= 5`, while bad offset `a_1 = 1` incurs `R_tot = 6 > 5`.

### 4.2 Exp 2: Corner Cases, Sharp Negative Controls, & 40-Run Scale Audit
- **(2a) 3-Tape Cross-Tape Reversal Boundary (`pos_last_h` vs buggy `pos_h(t_end)`):** Tape 3 triggers a reversal at `t_end - 1` while Tape 2 steps onto fresh unwritten cell `pos_last_2 + 1 = 2`. Exact `pos_last_h` simulator matches ground truth 100% (`final_state = 3`), whereas buggy `pos_h(t_end)` endpoint corrupts output (`final_state = 2 != 3`).
- **(2b) Stationary Multi-Visit Span & 1-Step Reversal Epoch:**
  - Stationary Tape 2 across 3 consecutive Tape-1 block crossings: discrete-IVT last-visit `i*` matches ground truth 100%, while buggy first-visit lookup corrupts output.
  - 1-step total trace (`T = 1`, `epoch_lengths = [1]`) and 1-step tail epoch (`T = 3`, `epoch_lengths = [2, 1]`): 100% exact match.
- **(2c) Non-Monotonic Tape-2 Negative Control (`T = 128, r = 4`):** Allowing a Tape-2 reversal inside epoch 0 triggers `98` stale reads and strictly corrupts final output, whereas reversal-cut simulation matches ground truth 100%.
- **(2d) 40-Run Live Scale Audit (`T in {64, 128, 256, 512}`, `r in {0, 1, 2, 4, 8}`, Balanced vs Adversarial Non-Uniform):**
  - **40/40 exact ground-truth match** (final state, heads, full Tape 1, full Tape 2), `t2_witness_bits_in_Y = 0`, `t2_moves == T` (`beta = 1.0`).
  - **40/40** satisfy global offset bound `sum R_e(a_1) <= (r + 1) + T // b` AND bottom-up budget `sum E_cap <= E_tot_max` (with `40/40` exercising real multi-block Tape-1 crossings `sum_R > r + 1` and `37/40` exercising multi-chunk `sum_E_cap > r + 1`).
  - Sample `T = 512, r = 8` Balanced: `epoch_lengths = [56, 56, 58, 56, 55, 56, 55, 55, 65]`, `sum_R = 45 <= 94`, `sum_E_cap = 13 <= 24`, `full_cmax_t1 = 101`, `max_epoch_cmax_t1 = 17`, `max_cmax_t2 = 1`.
  - Sample `T = 512, r = 8` Adversarial Non-Uniform: `epoch_lengths = [497, 2, 2, 2, 2, 2, 2, 2, 1]`, `sum_R = 52 <= 94`, `sum_E_cap = 15 <= 24`, `full_cmax_t1 = 87`, `max_epoch_cmax_t1 = 86`, `max_cmax_t2 = 1`.
  - Across all 40 runs: `min_full_trace_cmax_tape1 = 13`, `max_epoch_cmax_tape1 = 86`, **`max_cmax_tape2 = 1` (ZERO `c_max >= 2` violations)**.

### 4.3 Exp 3: Balanced 5th-Power Tightness Grid & `T = 2^40` Parameter / `DSPACE` Lower-Bound Table
- **Balanced 5th-Power Grid:** `360` balanced `(r, T, w_v, b, L, q)` configurations tested with **`0` violations** of `(3 * S)^5 >= (r + 1)^3 * T^2 * w_v^2`, plus **`12` exact tight equality witnesses** where `(m * s_e)^5 == m^3 * T^2 * w_v^2`.
- **`T = 2^40` Space & `DSPACE(s(n))` Lower-Bound Table (Full-Speed `beta = 1, alpha = 1`, Unrestricted Tape 1):**

| `eta` (`r_sec = T^eta`) | Lean 0-Axiom Witness | N26 Space `gamma` | N26 `DSPACE` LB `1/gamma` | Beats Williams (`1/2`, `2`) | N18 at `beta = 1` (`2/3`, `4/5`) | `T = 2^40` Ratio `T^{gamma - 1/2}` |
|---|---|---|---|---|---|---|
| `0` (`r_sec = O(1)`) | `eta_0_two_fifths` | `2/5` (`0.400`) | **`5/2` (`2.500`)** | YES | FAILS (`2/3, 4/5`) | `0.0625` (`1/16`) |
| `1/20` | `eta_1_20_fortythree_hundredths` | `43/100` (`0.430`) | **`100/43` (`2.326`)** | YES | FAILS (`2/3, 4/5`) | `0.1436` |
| `1/12` | `eta_1_12_nine_twentieths` | `9/20` (`0.450`) | **`20/9` (`2.222`)** | YES | FAILS (`2/3, 4/5`) | `0.2500` (`1/4`) |
| `1/10` | `eta_1_10_twentythree_fiftieths` | `23/50` (`0.460`) | **`50/23` (`2.174`)** | YES | FAILS (`2/3, 4/5`) | `0.3299` |
| `1/8` | `eta_1_8_nineteen_fortieths` | `19/40` (`0.475`) | **`40/19` (`2.105`)** | YES | FAILS (`2/3, 4/5`) | `0.5000` (`1/2`) |
| `1/6` (barrier) | `eta_1_6_hits_williams_barrier` | `1/2` (`0.500`) | `2/1` (`2.000`) | NO (exact barrier) | FAILS (`2/3, 4/5`) | `1.0000` |

### 4.4 Exp 4: Automated Hygiene & Kernel Gates
- **Pure 7-bit ASCII:** `0` non-ASCII bytes and `0` em-dashes across ALL non-`.lean` files.
- **Lean 4.35.0 Purity:** `0` occurrences of `sorry`, `admit`, `native_decide`, custom `axiom`, `unsafe`, or `implemented_by`.
- **AxiomAudit:** `86/86` declared public theorems covered (`0` missing), `15` zero-axiom theorems, `0` forbidden axioms (`sorryAx`/`ofReduceBool`).
- **Sequential 3-Leaf `leanchecker --verbose`:** `Wall2N26.ReversalCutReplay`, `Wall2N26.AsymmetricReversalBounds`, and `AxiomAudit` all `EXIT_CODE=0` (`3/3`).
- **`frame_lint.py`:** `EXIT_CODE=0`, `FRAME: bridge` / `CARRIER: catalytic_tape` verified, `0` unqualified crossing claims.

---

## 5. Honest Attribution & Explicit Scope Boundary

- **Comparison with Chen-Yap (1991) / Hong (1985):** Classical reversal-to-space simulation proves that if **ALL** `k` tapes (including Tape 1) have at most `r` reversals total, direct recursive monotonic-epoch simulation uses `O((r + 1) log T)` space (`chen_yap_all_tapes_rev_space_bound`, strictly better than N26 whenever all tapes are reversal-bounded, `chen_yap_vs_asym_rev_honest_comparison`). However, Chen-Yap / Hong collapses completely to `Omega(T)` the instant even ONE tape (Tape 1) performs unrestricted `Theta(T)` reversals. Stage N26 strictly separates from Chen-Yap / Hong by permitting unrestricted Tape-1 reversals (`r_1 = Theta(T)`, `c_max_1 = Theta(T)`) via composition with Family-137 catalytic block replay.
- **Comparison with OpenAI Family 137 & Williams (2025):** Family 137 achieves `DSPACE(O~(T^{2/5}))` on 1-tape TMs (with read-only input tape, zero writable secondary tapes); Williams achieves `DSPACE(O(sqrt(T log T)))` on general `k`-tape TMs. Stage N26 lifts Family 137's `2/5` frontier to **writable, full-speed (`beta = 1, alpha = 1`), non-oblivious `k`-tape TMs** with `r_sec = O(1)` secondary reversals (and beats Williams across `0 <= eta < 1/6`).
- **Comparison with Stages N18-N22:** At full speed `beta = 1`, full writable space `alpha = 1`, full visit communication `gamma_c = 1`, incompressible tapes (`rho = 1`), and non-oblivious trajectories, Stages N18 (`2/3` and `4/5`), N19 (requires `O(log T)`-constructible oblivious schedule and `beta < 1`), and N20/N22 (requires `rho < 1/2` linear-code residual) ALL fail to beat `T^{1/2}` (`n26_strictly_separates_from_n18_at_full_speed`). Stage N26 breaks through strictly below `T^{1/2}` down to `T^{2/5}` under asymmetric secondary reversal bounds alone.
- **Explicit Open Wall-2 Scope Note:** Stage N26 does **NOT** resolve unrestricted general `k`-tape Wall 2 where **both** Tape 1 and secondary tapes perform `r_sec = Omega(T^{1/6})` or `Omega(T)` arbitrary non-oblivious reversals at full speed `beta = 1, alpha = 1` on incompressible data. Within nested Lemma-3/5 replay, `balanced_nested_lemma3_fifth_power_wall` and `nested_lemma3_eta_sixth_barrier` prove that `eta = 1/6` is an exact architectural barrier; pushing past `eta >= 1/6` toward general unrestricted `k`-tape `DTIME(T) subseteq DSPACE(T^{1/2 - eps})` remains genuinely open.
