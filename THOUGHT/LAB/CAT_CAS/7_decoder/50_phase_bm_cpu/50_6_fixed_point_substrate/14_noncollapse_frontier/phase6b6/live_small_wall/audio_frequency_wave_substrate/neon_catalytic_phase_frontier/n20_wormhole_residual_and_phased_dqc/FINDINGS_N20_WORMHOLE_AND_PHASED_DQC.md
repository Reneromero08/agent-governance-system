# Stage N20 Findings: Wormhole Anchor+Residual `beta = 1` Factored Replay & Phased Disposable-Scratch Entropic `DQC`

## Executive Summary

Stage N20 (`n20_wormhole_residual_and_phased_dqc/`) formally verifies (zero-Mathlib Lean 4.35.0, `87/87` public theorems, `0` warnings, `0` errors, `3/3` sequential explicit leaf `leanchecker` PASS) and executes (`verify_n20_wormhole_and_phased_dqc.py`, stdlib-only, pure 7-bit ASCII, `0.088s`) two complementary results incorporating every sharpening and guardrail from `@strategist`'s audit `#167`:

1. **Part 1 -- Unconditional `beta = 1, alpha = 1, c_max >= 2` Deterministic `DSPACE` Breaches (`1A, 1B`) & Sharp Counting Wall (`1C`):**
   - **Theorem 1A (Windowed Active-Cell Locality + Time-Cap Visit Cut):** For any `k`-tape TM moving at full speed `beta = 1, alpha = 1` with arbitrary revisits (`c_max >= 2`) whose contiguous `<= b`-step windows each touch `<= u = O(b^rho)` distinct cells per tape, adding a **Time-Cap Visit Cut** forcing any visit to terminate at duration `b` keeps total visits `R <= 1 + (k + 1) T / b` (cleared: `b * R <= b + (k + 1) * T`) while guaranteeing `u_t <= u` for every visit simultaneously across any averaged offset tuple `(a_1..a_k)`. Canonical strictly-sorted sparse active-cell lists `(pos, oldVal, newVal)` with `P^{(1)}` rejecting both untouched listed cells and accessed unlisted cells achieve exact uniqueness (`sparse_visit_iff_true_trace`) and `DSPACE(O~(T^{2 / (5 - 2*rho)})) < T^{1/2}` iff `rho < 1/2`.
   - **Theorem 1B (Wormhole Anchor `U_e` + Transport `R_t` + Sparse Residual `delta_t`, ALL `b` Cells Read & Written):** Even when **every single cell** (`u_active = b`) of every visited block is read and written at `beta = 1, alpha = 1, c_max >= 2`, if visited blocks lie within Hamming distance `u = O(b^rho)` of an anchor-transport family `{R_r(U_e)}_{r < M}` (`33_mera_compression` Wormhole regime, with uniformly computable or `O(S)`-bit epoch-stored `U_e`), enforcing exact **lex-min canonicality** `(wt(delta), r)` yields unique canonical witnesses (`wormhole_canon_encode_unique`, `wormhole_replay_iff_true_trace`), eliminating mod-2 collision cancellation and achieving `DSPACE(O~(T^{2 / (5 - 2*rho)})) < T^{1/2}` iff `rho < 1/2` (`rho = 0 -> T^{2/5}`, `rho = 1/3 -> T^{6/13}`).
   - **Theorem 1C (Exact Incompressibility Wall):** Finite pigeonhole non-surjectivity (`multiblock_decoder_not_surjective`) proves that any codec with `A` anchor bits and `w` residual bits per block strictly misses `M`-block tapes whenever `A + M * w < M * b`. For worst-case unstructured `beta = 1, alpha = 1, c_max >= 2` machines (`M_adv^{*(c)}`) with `A = O(b)` and `M = R = T / b`, this forces `R * w = Omega(T)`, snapping directly back to Wall 2 (`S >= T^{1/2}`) and sharply separating compressible `beta = 1` regimes (`1A, 1B`) from unstructured worst-case `beta = 1`.

2. **Part 2 -- Restoration-Free Halting Bound, Entropy-Creation Ceiling (`2A`), & Phased Disposable-Scratch `O(B^c)` Entropic `DQC` (`2B`):**
   - **Theorem 2A(i) (Restoration-Free Reversible Halting Bound):** Over a finite state space `V` (`|V| = 2^{s + c}`) with an injective partial transition `next` (classical reversible / permutation-unitary TMs) and an **entry-only** initial subset `S_init` (`in-degree(S_init) = 0`, WLOG `+1` clean `started` bit), all halting trajectories from `S_init` are acyclic and strictly pairwise vertex-disjoint (`entry_only_trajectories_disjoint_and_acyclic`), yielding `sum_{tau in Good} (T(tau) + 1) <= 2^{s + c}` (`restoration_free_halting_sum_pow2`) and cleared average runtime `E_{tau in Good}[T(tau)] <= 2^s / (1 - eps_0) - 1` (`restoration_free_halting_avg_bound`) -- generalizing BCKLS14 even with **ZERO** restoration of `tau`. Dropping `in-degree(S_init) = 0` immediately breaks the bound (`reentry_breaks_disjointness_counterexample`: `7 > 4`).
   - **Theorem 2A(ii) (Exact Operator-Norm Entropy-Creation Ceiling):** From unitary operator-norm conservation `rho_t <= 2^{-c} I_{s + c}`, ANY unitary on `|0^s><0^s| tensor (I_C / 2^c)` satisfies `Tr((|0^k><0^k| tensor I_{s + c - k}) rho_t) <= 2^{s - k}` (`entropy_creation_ceiling_scaled`, `entropy_creation_exponential_decay`), proving exponentially vanishing clean-bit creation `Pr[|0^k>] <= 2^{-(k - s)}` for every `k > s` without von Neumann entropy logs.
   - **Theorem 2B (Phased Disposable-Scratch `O(B^c)` Entropic `DQC` Architecture):** Adding `d_scr = O(B^c)` disposable clean scratch qubits reset to `|0^{d_scr}>` before every oracle/phase boundary on `rho_{t-1}^{ideal}` collapses the bad projector to rank `2^{S_stack} * |Bad|` (`phased_dqc_bad_weight_pow2`), paying **ZERO `2^{d_scr}` error penalty** (whereas unreset `D_scr` pays the full `2^{d_scr}` factor: `nonreset_dscr_pays_2_pow_dscr_witness`). Total space `S_stack + d_scr + c = O(max(S_stack, B^c))` preserves the exact conditional sub-sqrt threshold `a < 1/2 /\ a + c < 1` (`phased_dqc_sub_sqrt_iff`, witness `a = 1/5, c = 3/5 -> T^{3/7} < T^{1/2}`), allowing `2^{O(B^c)}` internal unitary time + `O(B^c)` disposable scratch per phase (evading both Theorem 2A(i) and Buhrman et al. Theorem 9's `2^{O(B^a)}` ceiling).
   - **Honest Scope Guardrail (2B):** Theorem 2B is strictly **conditional** on a `DQC` block simulator with `a < 1/2 /\ a + c < 1` (with classical `BPSPACE` corollary). Crucially, `D_scr = O(B^c)` does **NOT** trivially solve a `B`-step block via naive Williams `O(sqrt(B log B))` nesting: `D_scr` must be cleanly erased back to `|0^{d_scr}>` before every child oracle call, so only `B^a` persistent clean bits (plus catalytic `C`) survive across child calls.

---

## 1. Zero-Mathlib Lean 4.35.0 Formal Certificate (`lean_proofs/Wall2N20/`)

- **Toolchain & Purity:** Lean `v4.35.0`, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, zero Mathlib, `0` errors, `0` warnings, `0` `sorry`/`admit`/`native_decide`/custom axioms.
- **Axiom Audit (`lean_proofs/axiom_audit_output.txt`):** All `87/87` public theorems depend exclusively on standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`, or `0` axioms).
- **Independent Kernel Replay (`lean_proofs/leanchecker_receipt.txt`):** Sequential explicit leaf `leanchecker --verbose` PASS (`EXIT_CODE=0`) on all `3/3` leaves:
  1. `Wall2N20.WormholeReplay` (`EXIT_CODE=0`)
  2. `Wall2N20.PhasedEntropicDQC` (`EXIT_CODE=0`)
  3. `AxiomAudit` (`EXIT_CODE=0`)

### 1.1 `Wall2N20/WormholeReplay.lean` (57 public theorems)

- **Theorem 1A (Windowed Locality + Time-Cap Cut + Sparse Uniqueness):**
  - `exists_good_offset_single_tape`, `exists_good_offset_k_tapes`: Constructive finite averaging over `b` offsets giving `b * totalCrossings <= k * T`.
  - `splitTimeCap_all_le_b`, `splitTimeCap_sum`, `splitTimeCap_cuts_bound`: Time-cap splitting guarantees every visit has duration `<= b` with extra cuts `D` obeying `b * D <= T`.
  - `time_cap_visit_count_bound`: Cleared integer bound `b * R <= b + (k + 1) * T` for `R = 1 + C + D`.
  - `strictlySortedFrom_nodup_pos`, `strictlySortedFrom_eq_of_mem_iff`, `extractTrueSparse_canon`, `extractTrueSparse_mem_iff`: Strictly increasing position invariant forbids duplicates and forces unique list equality from identical membership.
  - `sparse_visit_iff_true_trace`, `char2_sparse_sum_unique_witness`: Exact iff uniqueness of canonical sparse list under `P^{(1)} + P^{(sec)} + Guards 1/2` and exact char-2 XOR sum extraction.
  - `sparse_dummy_entry_causes_mod2_cancellation`: Concrete non-vacuous negative control showing omitting the "all listed cells touched" check accepts both `L_true = [(0, false, true)]` and forged `L_forged = [(0, false, true), (1, false, false)]`, cancelling `1 + 1 = 0` in char 2, whereas `sparseVisitAccepted` accepts only `L_true`.
- **Theorem 1B (Wormhole Anchor + Transport + Sparse Residual):**
  - `wormhole_canon_encode_unique`, `wormhole_canon_encode_exists`: Exact uniqueness and existence of lex-min `(wt(delta), r)` canonical Wormhole encodings for every `u`-representable block.
  - `wormhole_replay_iff_true_trace`, `char2_wormhole_sum_unique_witness`: Exact iff uniqueness and char-2 sum extraction for full-block visits (reading & writing all `b` cells).
  - `wormhole_collision_of_close_transports`: General constructive lemma proving that whenever `wt(R_a(U) XOR R_b(U)) <= 2 * u` with `a != b`, a block `B` exists admitting two distinct `<= u`-weight encodings.
  - `wormhole_noncanonical_collision_cancels`: Concrete `b = 4, M = 2, u = 1` negative control (`R_0(U) = 0000`, `R_1(U) = 1100`, `B = 1000`) proving `1 + 1 = 0` cancellation without lex-min tie-breaking and exact recovery with `isCanonWormhole`.
- **Theorem 1C (Incompressibility Wall) & Exponents:**
  - `fin_not_surjective_of_lt`, `codec_missing_blocks`, `multiblock_incompressibility`, `multiblock_decoder_not_surjective`, `incompressibility_residual_lower_bound`: Elementary pigeonhole non-surjectivity proving `A + M * w < M * b -> 2^{A + M * w} < 2^{M * b}` and forcing `R * w = Omega(T)` on worst-case unstructured `beta = 1`.
  - `wormhole_balance_identity`, `wormhole_sub_sqrt_iff`: Single-level factored balance `b = (R * w_v)^{2/3}` yields `S = O~(T^{2 / (5 - 2*rho)}) < T^{1/2} <-> 2 * rho < d`.
  - Zero-axiom concrete witnesses: `wormhole_witness_rho_0` (`2/5 < 1/2`), `wormhole_witness_rho_1_3` (`6/13 < 1/2`), `wormhole_boundary_rho_1_2` (`4/8 = 1/2`), `wormhole_incompressible_rho_1` (`2/3 > 1/2`).

### 1.2 `Wall2N20/PhasedEntropicDQC.lean` (30 public theorems)

- **Theorem 2A(i) (Restoration-Free Reversible Halting Bound):**
  - `entry_only_trajectories_disjoint_and_acyclic` (0 axioms!), `entry_only_trajectory_acyclic`, `entry_only_trajectories_vertex_disjoint`: Induction establishing strict acyclicity and pairwise vertex-disjointness under `StepInjective` + `EntryOnly`.
  - `nodup_fin_list_length_le`, `restoration_free_halting_sum_le`, `restoration_free_halting_sum_pow2`, `restoration_free_halting_avg_bound`: Exact pigeonhole bound `sum_{tau in Good} (T(tau) + 1) <= 2^{s + c}` and cleared average bound `(eps_den - eps_num) * sum <= eps_den * |Good| * 2^s` with zero restoration.
  - `reentry_breaks_disjointness_counterexample`: Concrete `s = 1, c = 1` (`|V| = 4`) injective chain `0 -> 1 -> 2 -> 3 -> none` with `S_init = {0, 1}` violating `EntryOnly`, giving `(3 + 1) + (2 + 1) = 7 > 4 = 2^{1 + 1}`.
- **Theorem 2A(ii) (Operator-Norm Entropy-Creation Ceiling):**
  - `unitary_rayleigh_bound_preserved`, `unitary_trajectory_opnorm_conserved`, `entropic_initial_state_opnorm_bound`: Exact `GaussInt` unitary conservation of `rho_t <= 2^{-c} I`.
  - `projector_trace_le_rank`, `entropy_creation_ceiling_scaled`, `entropy_creation_exponential_decay`: Proves `Tr((|0^k><0^k| tensor I_{s + c - k}) (2^c rho_t)) <= 2^{s + c - k}` and `2^{k - s} * scaledTrace <= 2^c` for all `k > s` (`Pr[|0^k>] <= 2^{-(k - s)}`).
- **Theorem 2B (Phased Disposable-Scratch `O(B^c)` Entropic `DQC`):**
  - `phased_dqc_bad_weight_independent_of_dscr`, `phased_dqc_bad_weight_pow2`: Proves ideal-boundary bad weight `<= 2^{S_stack} * |Bad|`, strictly independent of `d_scr` (zero `2^{d_scr}` penalty).
  - `nonreset_dscr_pays_2_pow_dscr_witness`: Contrast negative control proving unreset `D_scr` pays the full `2^{d_scr}` exponential penalty.
  - `phased_ideal_telescoping_step`, `phased_ideal_telescoping_induction`, `phased_dqc_error_budget_vanishes`: Ideal-state telescoping and vanishing error budget independent of `d_scr`.
  - `phased_space_envelope`, `phased_dqc_balance_identity`, `phased_dqc_sub_sqrt_iff`, `phased_dqc_witness_a_1_5_c_3_5`: Total space `S_stack + d_scr + c = O(max(S_stack, B^c))`, exact `a + c < 1` threshold, and 0-axiom witness `a = 1/5, c = 3/5 -> 3/7 < 1/2` with `d_scr = O(B^{3/5}) >> O(B^{1/5})`.

---

## 2. Executable Verification Results (`verify_n20_wormhole_and_phased_dqc.py`)

Executed via `/usr/bin/python3` (stdlib-only) under `MemoryMax=16G, MemorySwapMax=0`: **`PASS` in `0.088s`** (`evidence_n20_wormhole_and_phased_dqc.json`).

### 2.1 Theorem 1A (Time-Cap Cut & Sparse Map Uniqueness)

- **Windowed Locality + Time-Cap Cut (`T = 128`, `b = 8`, `u = 3`, `k = 2`, strict `beta = 1, alpha = 1`):**
  - Verified `max_window_cells = 3 <= u` across all contiguous `<= 8`-step windows on both tapes.
  - Exhaustive check over all `8 x 8 = 64` offset pairs `(a_1, a_2)`:
    - **Without time-cap cut:** `64/64` offset pairs violated the visit cap (`max_duration = 105`, `max_active_cells = 8 > 3`).
    - **With time-cap cut:** `0/64` offset pairs violated the cap (`max_duration = 8 <= b`, `max_active_cells = 3 <= u`).
  - Best offset pair `(2, 3)` achieved `R = 29` visits (`14` boundary crossings + time-cap cuts, `c_max = 20` revisits), satisfying `b * R = 232 <= 392 = b + (k + 1) * T`.
- **Exhaustive Sparse-Map Uniqueness (`b = 4`, `5^4 = 625` canonical sorted lists):**
  - Strict `P^{(1)} + P^{(sec)}`: accepted **exactly `1/625`** (`L_true = [(0, 1, 0), (2, 1, 0)]`), char-2 sum = `1`.
  - Broken verifier omitting "all listed cells touched": accepted **`4/625`** (3 forged lists adding subsets of untouched cells `{1, 3}`), char-2 sum cancelled to **`0`**.

### 2.2 Theorem 1B & 1C (Full-Block `beta = 1` Wormhole Lemma 5 + Wall)

- **End-to-End `beta = 1, u_active = b = 4` (ALL `4` Cells Read & Written!) Real Zero-Memoization `GF(2^4)` Lemma 5 Execution:**
  - All 4 bit positions mutated across the `c_max = 2` revisit run (`mutated_bits_mask_bin = "1111"`).
  - Exhaustive lex-min canonicality confirmed `1/10` unique encoding for all 4 representable blocks.
  - Executed `172` real zero-memoization `GF(2^4)` Lemma 5 `Add(V, lam, t)` calls on a random nonzero 32-register dirty pool (`max_stack_frames = 2`), reproducing exact reference `z = 1` and final blocks `["1101", "1101"]` while mutating intermediate pool states and restoring the pool **100% bit-exact** (`SHA-256 = 8619cde4c9043f60a393896eed0043d1ab7a48664454bbdcd70d626a5a58b951`).
- **Non-Canonical Collision Negative Control:**
  - For `R_0(U) = 0000`, `R_1(U) = 1100` (`wt = 2 <= 2 * 1`), `B = 1000`: dropping lex-min tie-breaking accepted 2 pairs `(0, 1000)` and `(1, 0100)` causing `1 + 1 = 0` char-2 cancellation; enforcing lex-min accepted only `(0, 1000)` and recovered `1`.
- **Theorem 1C Counting Wall & `T = 2^40` Exponent Table (`Williams sqrt(T) = 1,048,576` bits):**

| Regime | `rho` | Exponent `2 / (5 - 2*rho)` | Sub-`sqrt(T)` | `T = 2^40` Space (approx bits) |
| :--- | :--- | ---: | :---: | ---: |
| Zero residual | `0/1` | `0.400000` (`2/5`) | YES | `65,536` |
| Quarter residual | `1/4` | `0.444444` (`4/9`) | YES | `224,721` |
| Cubic witness | `1/3` | `0.461538` (`6/13`) | YES | `360,975` |
| Near-boundary | `2/5` | `0.476190` (`10/21`) | YES | `541,882` |
| Exact threshold | `1/2` | `0.500000` (`1/2`) | NO | `1,048,576` |
| Incompressible (`1C`) | `1/1` | `0.666667` (`2/3`) | NO | `106,528,681` |

### 2.3 Theorem 2A (Restoration-Free Halting Graph & Hermitian Jacobi Entropy Ceiling)

- **Finite Reversible Configuration Graph (`s = 3, c = 4, |V| = 128`, `14` Good seeds, `2` Bad seeds, `eps_0 = 0.125`):**
  - Verified `StepInjective`, `EntryOnly` (`in-degree(S_init) = 0`), strict acyclicity and pairwise vertex-disjointness, and **`0/14` catalytic restorations**.
  - `sum_{tau in Good} (T(tau) + 1) = 97 <= 128 = 2^{3 + 4}`, `avg_T = 5.928571 <= 8.142857 = 2^3 / (1 - 0.125) - 1`.
- **Re-Entry Counterexamples (`in-degree(S_init) != 0`):**
  - Minimal (`s = 1, c = 1, |V| = 4`): `sum = 7 > 4` (`1.75x`).
  - Larger (`s = 2, c = 3, |V| = 32`): `sum = 228 > 32` (`7.125x`).
- **Exact Complex Hermitian Jacobi Entropy-Creation Ceiling (`s = 2, c = 4, dim = 64`):**
  - Operator norm conserved to `7.63e-17` (`target = 0.0625`).
  - Across `k = 2, 3, 4, 5`, `Pr[|0^k>] <= 2^{2 - k}` (`1.0, 0.5, 0.25, 0.125`) held for complex scrambling unitary `U` (`0.25, 0.125, 0.0625, 0.046875`) and was **tightly saturated** (`1.0, 0.5, 0.25, 0.125`) by adversarial packing `U_adv`.

### 2.4 Theorem 2B (2-Phase Disposable-Scratch `DQC` Complex Density-Matrix Simulation)

- **Configuration:** `S_stack = 1` qubit, `D_scr = 2` disposable scratch qubits, `C = 3` catalytic qubits (`dim = 64`, `|Bad| = 1`, `eps_0 = 0.125`, `N = 2` oracle calls).
- **Verified Metrics:**
  - Operator norm conserved to `2.78e-17` (`target = 0.125`) at every step.
  - Genuine mid-phase `D_scr` usage: `Pr[D_scr != 0] = 0.625` (Phase 1) and `0.75` (Phase 2).
  - Exact ideal boundary reset: `Pr[D_scr != 0 | rho_{t-1}^{ideal}] = 0.0` at both oracle calls; ideal bad weight = `0.125 <= 0.25 = 2^{S_stack} * eps_0` (eliminating the `2^{d_scr} = 4x` penalty vs naive `1.0`).
  - Exact trace-norm error via Hermitian Jacobi: `0.46058507 <= 2.0` after Oracle 1, `0.42452572 <= 4.0` after Oracle 2 (`ideal_telescoping_verified = True`).
  - Unreset negative control achieved bad weight `1.0 = 4 * 0.25`, confirming the `2^{d_scr}` penalty when `D_scr` is not erased.

---

## 3. Hygiene & Governance Gates

- **Pure 7-Bit ASCII:** `0` non-ASCII bytes across all non-`.lean` files (`.md`, `.py`, `.json`, `.txt`, `.toml`, `.gitignore`).
- **CAT_CAS Frame Hygiene:** `FRAME: bridge`, `CARRIER: catalytic_tape`, `CONSTRUCTION INPUTS` and `VERIFICATION INPUTS` declared in `verify_n20_wormhole_and_phased_dqc.py`; `frame_lint.py` exits `0` (`OK`).
- **Scope Containment:** All files created strictly inside `neon_catalytic_phase_frontier/n20_wormhole_residual_and_phased_dqc/`.
