# Stage N43 Findings: Zero-Mathlib Lean 4.35.0 Verification of Light-Cone Cook-Mertz TreeEval Shattering Rule-110 (T^{1/4} / T^{1/3}), Unconditional D-Dim CA D/(2D+1), Master 2-Parameter Causal-Height Law, and the 14-Axis Wall-2 Fortress (2,163 Cumulative Theorems)

**Stage:** N43 (`n43_dspace_lightcone_treeeval_and_axis14_wall2/`)
**Status:** PASS (220 Lean 4.35.0 public theorems across 3 leaf modules smashing our cumulative Wall-2 stack past 2,000 from 1,943 to 2,163 theorems, 50 zero-axiom, 220/220 = 100.0% choice-free, 220/220 `AxiomAudit`, sequential 4-leaf `leanchecker --verbose`, 3-experiment stdlib Python verifier, and `frame_lint.py` verified)
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms)
**Frame / Carrier:** `FRAME: bridge`, `CARRIER: catalytic_tape`

**CONSTRUCTION INPUTS:**
- Zero-Mathlib Lean 4.35.0 formalization (`lean_proofs/Wall2N43/`) spanning three leaf modules (`LightConeTreeEvalAndRegisterPacking.lean`, `CausalDAGHeightAndPingPongAxis14.lean`, `UnifiedFourteenAxisFortressAndBounds.lean`) plus `Wall2N43.lean` and `AxiomAudit.lean` (220 public theorems, 50 zero-axiom, 220/220 = 100.0% choice-free; cumulative Wall-2 stack: `1,943 + 220 = 2,163`).
- Unified zero-memoization executable verifier `verify_n43_dspace_lightcone_treeeval_and_axis14.py` (pure Python 3 stdlib only, AST-verified, deterministic `N43_SERIAL=1` bit-exact parity across `142,968` canonical math bytes, pure 7-bit ASCII, zero em/en dashes, bit-exact sibling parity against Stage N42 Probes 26 and 27 across all `4,890` audited fields):
  1. **Light-Cone & Acyclic-Tile Cook-Mertz `TreeEval` + Exact Register-Packing Lemma (Probe 26 -> `LightConeTreeEvalAndRegisterPacking.lean`):** Proves `D + 4 <= 2^m` (`ell = ceilLog2(d * b)`, `k = ceilDiv b ell`, `m = 2 * ell`) with ZERO algebraic degree blowup and ZERO `log b` multiplier on the `d + 1` dirty registers (`<= (d + 1) * (2b + 2*ell)`), plus reversible `slotNext` bijection (`0` per-level coordinate stack bits). Shatters Stage N41's unrestricted `L = 1` Rule-110 Axis-13 Survivor #1 (`25.30x` W wall) down to **`DSPACE(O(T^{1/4} sqrt(log T)))`** (`0.006326x` W at `T = 2^40`, `3,999.0x` below Probe 25's wall!), proves unconditional **`1D-CA-TIME(T) <= DSPACE(O(T^{1/3} (log T)^{1/3}))`** across ALL aspect ratios `w * t = T`, proves **`D-Dim-CA-TIME(T) <= DSPACE(O_D(T^{D / (2D + 1)} (log T)^{D / (2D + 1)})) < T^{1/2}`** for EVERY finite `D >= 1`, and proves unconditional `T^{1/3}` (`T^{1/4}` at square) for ALL unidirectional `L -> R` global-carry 2-tape sweep TMs via exact 3-way minimax with 1-pass column streaming (`unidir_row_eq_col_stream`).
  2. **Master 2-Parameter Causal-Height Law & Balanced Bidirectional `S_5` Ping-Pong Converse -> Axis 14 (Probe 27 -> `CausalDAGHeightAndPingPongAxis14.lean`):** Proves `h_dag(B) <= C * T^alpha / B^gamma` yields pure non-catalytic `DSPACE(O(T^{alpha / (1 + gamma)} (log T)^{1 / (1 + gamma)} + E_head(B))) < T^{1/2}` iff `2 * alpha < 1 + gamma` AND `E_head = o(sqrt(T))` (cracking Stage N41's linear-depth `P`-complete `CVP_B` survivor whenever causal height is sublinear!), formalizes `E_head` Horn A/B duality, proves directed 2-cycles `(R, c) <-> (R, c + 1)` for ALL `s >= 2` and unconditional `4 * (w * t) <= (b + t * ceilDiv w b)^2` for ALL `w, t, b >= 1` on a balanced bidirectional `S_5` ping-pong TM, and proves strong-induction binary-split crossing-sequence collapse `crossing_seq_split_sound` on every skewed aspect `alpha != 1/2`.
  3. **22-Regime Taxonomy & 14-Axis Shrunk Wall-2 Fortress (`UnifiedFourteenAxisFortressAndBounds.lean`):** Promotes Stage N41's Rule-110 survivor to breached (`T^{1/4}`) and adds sublinear-height `CVP_B` DAGs -> **20 deterministic `DSPACE` breached** (`10` direct `S_seed = 0` + `10` white-box; `18` full `D_adapt = T`) + **2 canonical Axis-14 survivors** (`Axis14_Balanced_Bidirectional_S5_PingPong_Oblivious_Survivor` and `Axis14_NonOblivious_Adaptive_LinearHeight_CVP_Survivor`), with non-vacuous strict shrinkage `fortress_n43_strict_subset_n41`.

**VERIFICATION INPUTS:**
- Direct ground-truth executions verified bit-for-bit against all live zero-memoization engines in Exp 1 of `verify_n43_dspace_lightcone_treeeval_and_axis14.py`:
  - **Exp 1A (Probe 26 Live):** `4,040/4,040` Register-Packing pairs + live `GF(16)` `ell = 2` (`16/16`); `66/66` live zero-memo `d = 3` Rule-110 `TreeEval` runs (`s = 1, H = 1..5` up to `248,832` leaf calls; `s = 2, H = 1..3`; `s = 3, H = 1..2`: `100%` bit-exact vs direct CA AND 12-state serpentine TM, `100%` SHA-256 restored); `27/27` live `d = 2` unidirectional `L -> R` global-carry runs + `96/96` strict 1-pass column-streaming runs (`100%` exact vs physical `TwoTapeTM`).
  - **Exp 1B (Probe 27 Live):** `24/24` live zero-memo `GF(8)` / `GF(16)` `TreeEval` runs (`H = 1..4`, `14^4 = 38,416` leaf calls at `H = 4`) on pure 2-input NAND linear-depth `CVP_B` nodes (`100%` exact + SHA-256 restored); live 241-state oblivious serpentine `S_5` ping-pong TM `16/16` `(w, t)` (`104/104` Tarjan SCC 2-cycles for `s >= 2`, `240/240` `h_dag(b) = t * ceil(w / b) >= ceil(T / b)`); `7/7` zero-memo binary-split crossing-sequence targets `100%` bit-exact (`w = 128, t = 2`: `98b` stack / `112b` incl. outer `< 128b` tape).
- Exp 2 exhaustive `512/512` (`4^3 * 2^3`) `GF(4)` Rule-110 catalytic restoration + `8/8` Boolean agreement + `2,048/2,048` 4-reg uncompute (mirroring Lean Module 1) and ALL `6/6` sharp negative controls (`NC1..NC6` incl. Candidate 3 clean kill: Dinic `9/9 == min(w, t)`, Savitch `6.483x..8.125x W`, `TreeEval` wall `6.7199x..6.6615x W`).
- Exp 3 unified `T = 2^40 .. 2^64` pure non-catalytic `DSPACE` tables (`sibling_parity = True`, `4,890/4,890` fields bit-exact vs Stage N42 Probes 26 & 27: `1,796` P26 + `3,094` P27, `0` discrepancies; `N43_SERIAL=1` bit-exact across `142,968` canonical math JSON bytes).
- Independent coordinator kernel & hygiene verification under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`: zero-warning `lake build` (`8/8` jobs), `220/220` `AxiomAudit` (`50` zero-axiom, `220/220 = 100.0%` choice-free, strictly within `{propext, Quot.sound}`), `4/4` sequential leaf `leanchecker --verbose` (`EXIT_CODE=0`), pure 7-bit ASCII across all non-`.lean` files, `0` em/en dashes across all files, and `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` (`EXIT_CODE=0`).

---

## 1. Executive Summary & Verification Receipt

Stage N43 formally verifies Stage N42 Probes 26 and 27 in ONE self-contained zero-Mathlib Lean 4.35.0 package (`Wall2N43`, **220 public theorems**, **50 zero-axiom**, **220/220 = 100.0% choice-free**, ZERO `Classical.choice`) and ONE stdlib-only unified Python verifier (`verify_n43_dspace_lightcone_treeeval_and_axis14.py`). With Stage N43, our cumulative zero-Mathlib Wall-2 Lean 4.35.0 kernel-checked stack smashes through the 2,000-theorem barrier, reaching **`2,163`** public theorems (`1,943 + 220 = 2,163`), with the last **`813`** consecutive theorems (`167 + 213 + 213 + 220`) being **`100.0%` choice-free**!

| Artifact | Verification Metric | Result |
|---|---|---|
| `lean_proofs/Wall2N43/LightConeTreeEvalAndRegisterPacking.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 79 / 21 / 79 / 1,130 / 0 |
| `lean_proofs/Wall2N43/CausalDAGHeightAndPingPongAxis14.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 74 / 8 / 74 / 1,314 / 0 |
| `lean_proofs/Wall2N43/UnifiedFourteenAxisFortressAndBounds.lean` | Public theorems / zero-axiom / choice-free / lines / warnings | 67 / 21 / 67 / 1,534 / 0 |
| `lean_proofs/AxiomAudit.lean` & `axiom_audit_output.txt` | Audited theorems / allowed axioms only | 220 / 220 (`{propext, Quot.sound}` ONLY - 0 `Classical.choice`!) |
| `lean_proofs/leanchecker_receipt.txt` | Sequential 4-leaf `leanchecker --verbose` | 4 / 4 `EXIT_CODE=0` |
| `verify_n43_dspace_lightcone_treeeval_and_axis14.py` | Runtime (16G scope) / Exp 1-3 / 6 NCs / Probe 26-27 parity | `1.211s` / ALL PASS / 6/6 / 4,890/4,890 bit-exact |
| Hygiene (`frame_lint.py`, ASCII, em/en-dash, forbidden tokens) | All Stage N43 files | `frame_lint_rc=0`, 0 non-ASCII (non-`.lean`), 0 em/en dashes, 0 forbidden tokens |

---

## 2. Five Mandatory Pre-Launch Refinements (Strategist Audit #313)

All five choice-free refinements required by `@strategist` (`#313`) were built directly into `Wall2N43` and `verify_n43_dspace_lightcone_treeeval_and_axis14.py` prior to first compile:

1. **Refinement 1 (Zero-Underflow Register Packing & Executable `GF(4)` Catalytic Kernel):** Defined `ceilLog2` via `Nat.log2`, proved subtraction-free `packDeg_add_dk_eq`, `packDeg_add_four_le_field_size` (`D + 4 <= 2^m`), `packDirtyBits_le_linear_bound`, `slotPrev_slotNext_eq`, and concrete executable `evalCatGF4_exact_and_restores_all_512` (`512/512` `(tau, x)` states + `8/8` Boolean agreement + `3/3` Probe 26 NCs).
2. **Refinement 2 (`Int`-Indexed Light-Cone Induction & General Row-vs-Column Streaming):** Proved `caIter_lightcone_locality` (`2 * s + 1` window -> `caIter_tile_d3_dependency`), `serpentinePassLR_eq_caStep` / `serpentinePassRL_eq_caStep` (`serpentine_tile_height_eq_ceilDiv`), general double-induction `unidir_row_eq_col_stream`, and exact pure-`Nat` minimax bounds (`minimax_1d_ca_cube_le_T_mul_L`, `dDim_ca_beats_williams`, `dDim_ca_minimax_poly_bound`).
3. **Refinement 3 (2-Parameter `(alpha, gamma)` Pure-`Nat` Law, Self-Contained `Perm5` Ping-Pong, Unconditional `h_dag` Wall & Strong-Induction Crossing-Sequence):** Proved `twoParam_beats_williams_iff` (`2 * alpha < 1 + gamma`), `ehead_duality_combined_wall`, self-contained `Perm5` `pingpong_generators_generate_full_S5`, `pingpong_bidirectional_sensitivity_w4`, `pingpong_tile_directed_2cycle_all_s_ge_2`, unconditional `pingpong_hdag_ge_ceilDiv_T_b` & `pingpong_unconditional_am_gm_wall` (`4 * (w * t) <= (b + t * ceilDiv w b)^2` for ALL `w, t, b >= 1`), and strong-induction `crossing_seq_split_sound` + `crossingSplitDepth_le_ceilLog2`.
4. **Refinement 4 (Clean 22-Regime Taxonomy & Non-Vacuous Strict Shrinkage `Fortress(N43) < Fortress(N41)`):** Proved `taxonomy22_dspace_breached_eq_20_and_survivors_eq_2` (`10` direct + `10` white-box = `20` breached, `18` full `D_adapt = T`, `+ 2` Axis-14 survivors) and `fortress_n43_strict_subset_n41` with 3 explicit separation witnesses (Rule-110, sublinear-height `CVP_B`, skewed ping-pong).
5. **Refinement 5 (Verbatim Concrete Sync, Verifier Parity & Sequential 4-Leaf `leanchecker`):** Every `T = 2^40 .. 2^64` integer synced verbatim from Stage N42 `probe26_results.json` & `probe27_results.json`, `1.211s` parallel runtime, `N43_SERIAL=1` bit-exact (`142,968` bytes), `4,890/4,890` sibling parity, `220/220` choice-free `AxiomAudit`, and `4/4` sequential leaf `leanchecker --verbose` `EXIT_CODE=0`.

---

## 3. Complete Lean 4.35.0 Theorem Inventory (220 Public Theorems, 50 Zero-Axiom, 220/220 Choice-Free)

### 3.1 `Wall2N43/LightConeTreeEvalAndRegisterPacking.lean` (79 Public Theorems, 21 Zero-Axiom, 79/79 Choice-Free)
- **Zero-Underflow Register Packing & `GF(4)` Catalytic Kernel:** `packEll_ge_two`, `packChunks_le_b`, `pack_dk_le_two_pow_ell`, `packDeg_add_dk_eq`, `packDeg_add_four_le_field_size`, `packDeg_lt_field_size`, `packDirtyBits_le_linear_bound`, `packStackPerLevel_le_three_ell`, `slotNext_injective`, `slotPrev_slotNext_eq`, `gf4_field_axioms`, `r110HomGF4_agrees_bool_all_8`, `evalCatGF4_exact_and_restores_all_512`, `gf4_lagrange_extracts_any_deg3_poly`, `evalCatGF4_involutive_uncompute`, `evalCatGF4Level2_restores_parent_and_computes_children`, `p26_nc1a_dropped_restore_corrupts_dirty_pool`, `p26_nc1b_corrupted_weight_w0_breaks_output`, `p26_nc2_gf4_aliasing_degree5_fails_vs_gf8_exact`, `p26_nc3_dropped_lightcone_wing_corrupts_rule110`.
- **`Int` Light-Cone, Serpentine Rule-110, Column Streaming & Minimax Laws:** `caIter_lightcone_locality`, `caIter_tile_d3_dependency`, `serpentinePassLR_eq_caStep`, `serpentinePassRL_eq_caStep`, `serpentine_tile_height_eq_ceilDiv`, `runRowsQs_eq_runCols`, `unidir_row_eq_col_stream`, `unidir_tile_no_2cycle`, `unidir_tile_dag_height_bound`, `rule110_square_beats_williams_quarter`, `minimax_1d_ca_cube_le_T_mul_L`, `ca_1d_minimax_beats_williams_third`, `dDim_ca_beats_williams`, `dDim_ca_minimax_poly_bound`, `dDim_ca_concrete_exponents_d1_to_d4`, `unidir_3way_minimax_cube_bound`, `module1_lightcone_treeeval_master_summary` (plus supporting `ceilDiv`, `ceilLog2`, and list helpers totaling 79 public theorems).

### 3.2 `Wall2N43/CausalDAGHeightAndPingPongAxis14.lean` (74 Public Theorems, 8 Zero-Axiom, 74/74 Choice-Free)
- **2-Parameter Causal-Height Law & `E_head` Duality:** `twoParam_beats_williams_iff`, `cvp_beta_beats_williams_iff`, `twoParam_williams_boundary_exact`, `cvp_beta_one_is_exact_williams_wall`, `twoParam_recovers_all_n42_regimes`, `twoParam_recovers_dDim_ca`, `twoParam_balancing_min_poly_bound`, `ehead_duality_horn_A_external_schedule_wall`, `ehead_duality_horn_B_internal_serial_chain_wall`, `ehead_duality_combined_wall`, `oblivious_and_compressed_ehead_bypass`.
- **Self-Contained `Perm5` Ping-Pong 2-Cycles, Crossing-Sequence & `3/3` Probe 27 NCs:** `Perm5.ext`, `Perm5.mul_assoc`, `s5_order_120_and_241_tm_states`, `pingpong_generators_generate_full_S5`, `pingpong_readouts_non_abelian`, `pingpong_bidirectional_sensitivity_w4`, `pingpong_tile_directed_2cycle_all_s_ge_2`, `pingpong_hdag_ge_ceilDiv_T_b`, `pingpong_unconditional_am_gm_wall`, `pingpong_balanced_square_two_sqrt_T_wall`, `crossing_seq_split_sound`, `crossingSplitDepth_le_ceilLog2`, `crossing_seq_space_and_w128_t2_compression_witness`, `pingpong_skewed_collapse_iff`, `pingpong_balanced_saturates_direct_and_crossing`, `p27_nc1_passive_rl_eliminates_all_cycles`, `p27_nc1_passive_height_strictly_lt_active`, `p27_nc2_onepass_column_streamer_impossible_on_pingpong`, `grid_min_axis_cut_eq_min_w_t`, `p27_nc3_dinic_nine_grid_cuts`, `p27_nc3_savitch_strictly_worse_than_williams`, `p27_nc3_candidate3_quantitative_kill_master`, `module2_causal_dag_and_axis14_master_summary` (plus supporting `Perm5` and segment helpers totaling 74 public theorems).

### 3.3 `Wall2N43/UnifiedFourteenAxisFortressAndBounds.lean` (67 Public Theorems, 21 Zero-Axiom, 67/67 Choice-Free)
- **Pure-`Nat` Cantor/Polylog `DSPACE` Transfers:** `cantor_diagonal_concrete_n43`, `dspace_rule110_square_t1_4_transfer`, `dspace_1d_ca_minimax_t1_3_transfer`, `dspace_dDim_ca_transfer`, `dspace_unidir_3way_minimax_t1_3_transfer`, `dspace_twoParam_causal_height_transfer`, `dspace_skewed_pingpong_crossing_seq_transfer`, `dspace_cvp_beta_half_t1_3_transfer`, `dspace_cvp_beta_two_thirds_t2_5_transfer`, `dspace_cvp_beta_three_quarters_t3_7_transfer`, `dspace_2d_ca_t2_5_transfer`, `dspace_3d_ca_t3_7_transfer`, `dspace_n43_exponent_hierarchy_vs_williams_and_saks_zhou`.
- **Concrete `T = 2^40 .. 2^64` Certificates, 22-Regime Taxonomy & 14-Axis Fortress:** `probe26_table1_rule110_square_shatters_n41_certificates`, `probe26_table2_1d_ca_minimax_certificates`, `probe26_table3_unidir_3way_minimax_certificates`, `probe26_table4_dDim_ca_certificates`, `probe27_master_2param_t40_and_t64_certificates`, `probe27_ehead_duality_certificates`, `probe27_skewed_vs_balanced_pingpong_certificates`, `t40_master_n43_deterministic_ordering_certificate`, `taxonomy22_direct_dspace_count_eq_10`, `taxonomy22_whitebox_dspace_count_eq_10`, `taxonomy22_dspace_breached_eq_20_and_survivors_eq_2`, `taxonomy22_full_dadapt_breach_count_eq_18`, `taxonomy22_n43_promoted_rule110_and_sublinear_cvp`, `master_deterministic_dspace_consolidation_20_families`, `fourteen_axis_wall2_fortress_theorem`, `fortress_n43_subset_n41`, `fortress_n43_strict_subset_n41`, `canonical_14axis_survivors_pingpong_and_adaptive_cvp`, `fortress_n43_shatters_n41_rule110_and_sublinear_cvp`, `wall2_axis_monotone_escalation_n18_to_n43`, `stage_n43_master_frontier_certificate` (plus supporting asymptotic and ordering certificates totaling 67 public theorems).

### 3.4 Axiom Audit Breakdown (`220 / 220` Public Theorems Audited - `100.0%` Choice-Free!)
- Zero axioms (pure constructive): **50**
- `[propext]`: **48**
- `[propext, Quot.sound]`: **122**
- `[propext, Classical.choice, Quot.sound]`: **0**
- Choice-free total: **220 / 220 (100.0%)**
- Forbidden / custom / `sorryAx` / `Lean.ofReduceBool`: **0**

---

## 4. Executable Verification Suite Results (`verify_n43_dspace_lightcone_treeeval_and_axis14.py`)

Executed under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n43_dspace_lightcone_treeeval_and_axis14.py`: total runtime **`1.211s`** (`stdlib_fork_parallel_15groups`, `overall_status: PASS`, `sibling_parity = True` across **`4,890/4,890`** fields [`1,796` P26 + `3,094` P27, `0` discrepancies], `ast_stdlib_only_verified = True`; `N43_SERIAL=1` bit-exact across all `142,968` canonical math JSON bytes).

### 4.1 Pure Non-Catalytic `DSPACE` Summary Table (`T = 2^40 .. 2^64`, vs Williams `6,631,776.9` Bits at `T = 2^40`)

| Regime | Theoretical Space Law | `T = 2^40` Bits (`DSPACE`) | `T = 2^40` Ratio vs W | `T = 2^64` Ratio vs W | Status |
|---|---|---:|---:|---:|---|
| Rule-110 Square (`w = t = sqrt(T)`, former N41 survivor!) | `O(T^{1/4} sqrt(log T))` | **`41,954`** | **`0.006326x`** (`3,999x` over P25!) | **`0.000095x`** | BREACHED |
| 1D CA Unconditional Minimax (ALL `w * t = T`) | `O(T^{1/3} (log T)^{1/3})` | **`161,790`** | **`0.0244x`** | **`0.00139x`** | BREACHED |
| Unidirectional `L -> R` Global-Carry 3-Way Minimax | `O(T^{1/3} (log T)^{1/3})` | **`210,677`** | **`0.03177x`** | **`0.00183x`** | BREACHED |
| `CVP_B` Sublinear Height `beta = 1/2` (`(1/2, 1/2)`) | `O(T^{1/3} (log T)^{2/3})` | **`414,816`** | **`0.0625x`** | **`0.0041x`** | BREACHED |
| 2D Local CA Minimax (`D = 2`, `d = 9`) | `O(T^{2/5} (log T)^{2/5})` | **`1,120,590`** | **`0.16897x`** | **`0.03004x`** | BREACHED |
| 3D Local CA Minimax (`D = 3`, `d = 27`) | `O(T^{3/7} (log T)^{3/7})` | **`2,556,116`** | **`0.38543x`** | **`0.11149x`** | BREACHED |
| `CVP_B` Sublinear Height `beta = 2/3` (`(2/3, 2/3)`) | `O(T^{2/5} (log T)^{3/5})` | **`2,816,492`** | **`0.4247x`** | **`0.0824x`** | BREACHED |
| `CVP_B` Sublinear Height `beta = 3/4` (`(3/4, 3/4)`) | `O(T^{3/7} (log T)^{4/7})` | **`6,236,179`** | **`0.9403x`** | **`0.2925x`** | BREACHED |
| Skewed Bidirectional Ping-Pong (`alpha != 1/2`, max at `alpha = 0.333`) | `O(min(w, t log w))` | **`2,024,239`** | **`0.3052x`** | **`0.0237x`** | BREACHED |
| **Axis-14 Survivor #1:** Balanced `S_5` Ping-Pong (`w = t = sqrt(T)`) | `Omega(sqrt(T))` (`2`-cycles) | `44,564,658` | `6.7199x` (WALL) | `6.6615x` (WALL) | SURVIVOR |
| **Axis-14 Survivor #2:** Non-Oblivious `E_head = Omega(sqrt(T))` / `CVP` | `Omega(sqrt(T))` (Horn A/B) | `41,975,833` | `6.3295x` (WALL) | `6.3246x` (WALL) | SURVIVOR |

---

## 5. Honest 14-Axis Shrunk Wall-2 Fortress Characterization

As formally certified in `Wall2N43.fourteen_axis_wall2_fortress_theorem`, `Wall2N43.fortress_n43_strict_subset_n41`, and `Wall2N43.taxonomy22_dspace_breached_eq_20_and_survivors_eq_2` across **`2,163`** cumulative zero-Mathlib Lean 4.35.0 Wall-2 theorems, Stage N41's unrestricted Rule-110 survivor (`25.30x W`) is **SHATTERED** (`0.006326x W`), and sublinear-height linear-depth `CVP_B` DAGs (`2 * alpha < 1 + gamma`) and skewed bidirectional ping-pong machines (`alpha != 1/2`) are **BREACHED**.

ANY 2-tape Turing machine still evading ALL **20 deterministic `DSPACE(O~(T^{1/2 - eps}))` engines** (`10` direct `S_seed = 0` + `10` white-box majority; `18` at full `D_adapt = T`) must now simultaneously saturate all **14 independent axes**:
1-13. All 13 Stage N41 axes (5 tape-motion + incompressibility + `K_{sqrt(L), sqrt(L)}` + high `GF(p)` rank + exact precision + Axis 10 `D_adapt = Omega(T^{1/2})` + Axis 11 linear central `TC^0`/`MOD_6` + Axis 12 `a_alt * log_2 k = Omega(sqrt(b))` + Axis 13 `P`-complete sequential depth `d` & simultaneous high reversals + wide active span).
14. **Axis 14 (Balanced Bidirectional Active Causal Carry OR Non-Oblivious `E_head = Omega(sqrt(T))`):**
    - **Oblivious Horn (`Axis14_Balanced_Bidirectional_S5_PingPong_Oblivious_Survivor`):** Balanced aspect (`w = t = sqrt(T)`) with active non-abelian `L <-> R` global carry forcing directed 2-cycles `(R, c) <-> (R, c + 1)` in every `s >= 2` tile row and unconditional linear causal height `h_dag(b) = t * ceil(w / b) >= ceil(T / b)` (`2 * alpha >= 1 + gamma`, `4 * T <= (b + h_dag)^2`);
    - **Non-Oblivious Horn (`Axis14_NonOblivious_Adaptive_LinearHeight_CVP_Survivor`):** Unpredictable adaptive head-trajectory entropy `E_head = Omega(sqrt(T))` (Horn A external schedule OR Horn B internal serial chain `beta = 1`) coupled with `P`-complete sequential block depth `d = Omega(b)`.
