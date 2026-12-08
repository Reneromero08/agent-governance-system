# Stage N19 Findings: Oblivious Chunked Hot-Cache Replay & Entropic DQC Operator-Norm Product Amplification

## Executive Summary

Stage N19 (`n19_chunked_replay_and_entropic_dqc/`) formally verifies and executes two distinct, scope-disciplined advances implementing every fix and sharpening from `@strategist`'s adversarial audit (`#157`):

1. **Breakthrough 1 (Unconditional Deterministic `DSPACE`):** For **oblivious `(E, H_hot)`-chunk-revisit-free `k`-tape Turing machines** (cold blocks visited in at most `c_max = 1` chunk per epoch; changing `Hot(e)` hot cache carried across chunk boundaries via `C_{e, s}`), setting `b_2 = 1` (globally optimal) eliminates Stage N18's `L * b_2 <= S` and `S^3 >= R^2 w_v^2` barrier (`beta = 3/4`), achieving:
   - `S(T) = O~(max(T^{(1 + eta)/3}, T^{(beta + eta)/2})) < T^{1/2}` iff `eta < 1/2 /\ beta + eta < 1`.
   - Concrete wins: `(beta = 4/5, eta = 1/10) -> T^{9/20} = T^{0.45}` (breaking Stage N18's `beta = 3/4` barrier, where N18 gave `T^{8/15} = T^{0.533333}`), `(beta = 1/2, eta = 1/10) -> T^{11/30}` (eliminating the false `beta > 1/2` floor and beating `T^{2/5}`), `(beta = 2/3, eta = 0) -> T^{1/3}`, and `(beta = 9/10, eta = 0) -> T^{9/20}`.
   - Sharpness (`c_max = 1` vs `c_max = 2`) is formally proved: a staggered `c_max = 2` revisit schedule forces intra-epoch nested weight-`g` chains of weight `>= E * (m - 1) * (g + 1)`, snapping directly back to Stage N18's barrier.
   - **Honest scope:** Breakthrough 1 applies strictly to oblivious `(E, H_hot)`-chunk-revisit-free `k`-tape TMs. It does **NOT** claim that Pippenger-Fischer oblivious conversion preserves `c_max = 1` (Pippenger-Fischer's periodic `2^j`-step conveyor shifts revisit cold levels `Theta(L / 2^j)` times per epoch whenever `H_hot < 2^j < L`).

2. **Breakthrough 2 (Conditional Entropic `DQC` Amplification):** Initializing a recursive `h = T / B`-level unitary simulation with maximal entropy on the dirty tape (`rho_0 = |0^S><0^S| tensor (I_C / 2^c)`) conserves operator norm `||rho_t||_infty = 2^{-c}` across arbitrary unitary trajectories, yielding `Tr((I_S tensor Pi_Bad) rho_t) <= 2^S * eps_0` and an exact, interference-proof ideal-state telescoping trace-norm bound `||rho_N - rho_N^{ideal}||_1 <= 4 N sqrt(2^S (eps_0 + delta / 2))`.
   - Evades Buhrman et al. (`arXiv:2506.16324`) Theorem 9's `2^{O(B^a)}` worst-case `QCSPACE` block runtime ceiling by allowing `2^{O(B^c)}` internal unitary steps on `C`, while staying inside `2^{O(S + B^c)} = 2^{O(Space)}` for standard `BQSPACE(Space)`.
   - Cleanly separates **general quantum `U`** (arbitrary superposition / non-restoring on `Bad`, holding whenever `|Bad| / 2^c <= 2^{-5S}`) from **decisive quantum / classical reversible `U`** (`RCSPACE`/`BPSPACE`, where `W = U^dagger CNOT U` ALWAYS restores `|0, tau>` identically even on `tau in Bad`, enabling shared-seed `E_walk` Margulis-Gabber-Galil Expander Chernoff amplification `1/3 -> 2^{-5S}` with ZERO poisoning), backed by an explicit **indecisive-quantum poisoning negative control**.
   - **Honest scope:** Breakthrough 2 is explicitly a **CONDITIONAL theorem** (`a < 1/2 /\ a + c < 1 => DTIME(T) <= BQSPACE(T^{c/(1 - a + c)}) < T^{1/2}`, plus classical lossy `RCSPACE`/`BPSPACE` corollary) -- conditional on constructing a `DQC` block simulator with `a < 1/2` and `a + c < 1`. It does NOT claim an unconditional proof of `DTIME(T) <= BQSPACE(o(sqrt(T)))`.

---

## 1. Zero-Mathlib Lean 4.35.0 Formal Certificate (`lean_proofs/Wall2N19/`)

All 3 modules and `AxiomAudit.lean` compile cleanly under Lean 4.35.0 with zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`, 0 `admit`, 0 `native_decide`, and 0 custom axioms. All **79 public theorems** are audited in `lean_proofs/axiom_audit_output.txt`, and all **4 leaf submodules** pass sequential `leanchecker --verbose` (`lean_proofs/leanchecker_receipt.txt`, `EXIT_CODE=0` on each).

### 1.1 `Wall2N19/ChunkedReplay.lean` (32 public theorems)

- **Chunk Existence, Uniqueness & `c_max = 1` Equivalence:**
  - `chunked_replay_iff_true_trace`: Proves `chunkAccepted M H A1 ASec q Y = true <-> Y = (refChunkRun ...).1` using strictly `<= 2`-argument predicates `P_hot(H_{e, s-1})`, `P_cold1(i, H_{e, s-1}, A_{e, i}^{(1)})`, and `P_coldSec(h, j, H_{e, s-1}, A_{e, h, j})` with Guard 1 (terminal padding) and Guard 2 (in-range control).
  - `char2_chunk_sum_unique_witness`: Characteristic-2 XOR sum over all candidate chunk transcripts extracts the unique true output with zero mod-2 cancellation.
  - `epoch_cold_revisit_free_matches_full_trace`: Under `c_max = 1` (`ChunkAvoids1`, `ChunkAvoidsSec` in chunks `0..s-1`), every cold block visited in chunk `s` still holds its epoch-start value `A_e` at chunk entry.
- **Depth-1 Linear XOR Slice Assembly of `C_{e, 0}` (`#157` Fix 3):**
  - `linear_xor_slice_exact_and_restores`: Proves `tgt ^= q_tmp; Add(A, lam, q_tmp); tgt ^= q_tmp; Add(A, lam, q_tmp)` computes `(wxor tgt val, q_tmp)` in char 2, canceling arbitrary dirty `q_tmp` and restoring `q_tmp` bit-exact.
  - `linear_xor_assembly_exact_and_restores`: Inductive assembly of all `H_hot` slices of `C_{e, 0}` accumulates every slice exact, restores `q_tmp` bit-exact, and bounds active recursion depth `<= 1` (`O(1)` stack per epoch, avoiding the `E * H_hot` stack trap when `Hot(e)` changes!).
- **Epoch-DAG Weighted-Path Stack Bound:**
  - `chunk_dag_weighted_path_bound`: Potential-function proof that EVERY dependency path from `epochBoundary E` to `init` in the `c_max = 1` chunked DAG has total stack weight `W <= E * (m + g + 3)`, paying `g` at most once per epoch even when `L * b_2 >> S`.
- **Sharpness Negative Control (`c_max = 2`):**
  - `staggered_schedule_cmax_two`: Proves the staggered revisit pattern `i_t in {chunk t, chunk t + 1}` has `c_max = 2`.
  - `staggered_cmax2_path_weight_ge` & `staggered_cmax2_recovers_n18_barrier`: Exhibits an explicit valid path in the `c_max = 2` DAG of weight `W >= E * (m - 1) * (g + 1)` satisfying `E * m * g <= 2 * (E * (m - 1) * (g + 1))` for `m >= 2` (snapping back to Stage N18's `R * b_2` / `S^3 >= R^2 w_v^2` barrier).
  - `cmax2_skipping_mid_checkpoint_corrupts`: Explicit 1-tape 2-chunk TM proving that reading stale `A_{e, 0}` instead of `B_{e, 1, 0}` accepts a forged transcript `Y_stale != Y_true`.

### 1.2 `Wall2N19/ChunkedExponents.lean` (17 public theorems)

- **Global Optimality of `b_2 = 1` (`#157` Fix 2):**
  - `b2_one_globally_optimal` & `b2_gt_one_strictly_worse`: Proves `E * (T * 1 + T_2 * b_1) <= E * (T * b_2 + T_2 * b_1)` for all `b_2 >= 1` (strict for `b_2 > 1, E > 0, T > 0`), plus exponent form `b2_exp_zero_globally_optimal`.
  - `chunk_q_amgm_lower_bound` & `chunk_q_balance_achieved`: AM-GM bound `(E * m + E * q * b_2)^2 >= 4 * E * R * b_2`, tight at `m = q * b_2`.
- **Exact Sharpened Sub-`1/2` Iff Boundary & Sub-Regimes:**
  - `chunked_sub_sqrt_iff`: `max(2 * (d + eta), 3 * (beta + eta)) < 3 * d <-> (2 * eta < d /\ beta + eta < d)`.
  - `chunked_eliminates_beta_half_floor`: Any `beta <= 1/2` with `eta < 1/2` strictly achieves `< T^{1/2}`.
  - `regime1_balance` & `regime1_b1_globally_optimal`: For `3 * beta + eta <= 2 * d`, `b_1 = T^{(1 + eta)/3}` achieves optimal `S = O~(T^{(1 + eta)/3})`.
  - `regime2_balance_b1_complement` & `regime2_balance_b1_mid`: For `3 * beta + eta >= 2 * d`, both `b_1 = T^{1 - beta}` and `b_1 = T^{(beta + eta)/2}` achieve `S = O~(T^{(beta + eta)/2})`.
- **Zero-Axiom Concrete Witnesses:**
  - `witness_beta_4_5_eta_1_10` (`9/20 = 0.45 < 1/2`, `beta = 4/5 > 3/4`),
  - `witness_beta_1_2_eta_1_10` (`11/30 < 2/5 < 1/2`),
  - `witness_beta_2_3_eta_0` (`1/3 < 2/5 < 1/2`),
  - `witness_beta_9_10_eta_0` (`9/20 < 1/2`, `beta = 9/10`),
  - `n19_breaks_n18_beta_three_quarters_barrier` (N18 `max(2/5, 2 * beta / 3)` gives `8/15 = 0.533333 > 1/2` while N19 gives `9/20 = 0.45 < 1/2`).

### 1.3 `Wall2N19/EntropicDQC.lean` (30 public theorems)

- **Operator-Norm Entropy Conservation:**
  - `unitary_rayleigh_bound_preserved` & `unitary_trajectory_opnorm_conserved`: Exact finite-dimensional `GaussInt` quadratic-form proof that any sequence of norm-preserving unitaries conserves `||rho_t||_infty <= 2^{-c}`.
  - `entropic_initial_state_opnorm_bound`: Proves `rho_0 = |0^S><0^S| tensor (I_C / 2^c)` satisfies `||rho_0||_infty <= 2^{-c}`.
  - `entropic_bad_weight_bound` & `entropic_bad_weight_pow2`: Proves `Weight(Bad, rho_t) <= 2^S * (|Bad| / 2^c)` for any subset/projector `Bad`.
- **Ideal-State Telescoping & Squared Error Budget (`#157` Bug 1 Fix):**
  - `ideal_telescoping_step` & `ideal_telescoping_induction`: Telescopes strictly on `rho_{t-1}^{ideal}` (where BOTH `|0^{B^a}>` and `||rho_{t-1}^{ideal}||_infty = 2^{-c}` hold), giving `dist(rho_N, rho_N^{ideal}) <= N * err_step`.
  - `finSum_cauchy_schwarz`: Finite-dimensional Cauchy-Schwarz inequality.
  - `dqc_error_budget_vanishes` & `dqc_error_budget_with_delta`: With `eps_0 <= 2^{-5S}` and `N <= 2^S`, proves `(4 * N)^2 * (2^S * eps_0) <= 16 * 2^{-2S}` (and `32 * 2^{-2S}` with Good-subspace error `delta <= 2^{-5S}`), plus concrete witness `dqc_error_budget_concrete_S4` (`16 / 256 < 1/4`).
- **Decisive vs Indecisive Bennett Restoration Dichotomy (`#157` Bug 2 Fix):**
  - `decisive_bennett_always_restores_even_on_bad`: Proves that for any decisive `U` (`U |0, tau> = |y(tau)> |psi(tau)>`, including classical reversible `RCSPACE`/`BPSPACE` and entangled decisive quantum `U`), `W = (I tensor U^dagger) CNOT (I tensor U)` ALWAYS restores `|0, tau>` identically even when `y(tau) != ans(x)` (`tau in Bad`).
  - `hadamard_scaled_involution`, `indecisive_bennett_fails_restoration`, `indecisive_second_step_poisoned`: Explicit concrete `GaussInt` negative control (`U = H` scaled by `sqrt(2)`) proving `W |0>_tgt |0>_ans` leaks `2/4` mass into `|ans = 1>`, cannot equal any product state `|v>_tgt tensor |0>_ans`, and poisons subsequent walk steps.
- **Shared-Seed `c' = c + O(S)` Exponent Preservation (`#157` Bug 3 Fix):**
  - `entropic_dqc_sub_sqrt_iff`: Cleared integer proof of `c / (1 - a + c) < 1/2 <-> a + c < 1` (`2 * c < d - a + c <-> a + c < d`).
  - `shared_seed_preserves_space_envelope` & `recursion_call_log_budget`: Proves adding one shared top-level `E_walk` of size `K * S` preserves `O(S + B^c)` space and keeps `(2 M K)^h <= 2^{O((T/B)(B^a + log T))} = 2^{O(S)}`.
  - `entropic_dqc_evades_buhrman_thm9_witness`: Concrete witness `a = 1/5, c = 3/5 -> Space = 3/7 < 1/2` with `c > a` (`2^{O(B^c)} >> 2^{O(B^a)}`).

---

## 2. Executable Python Verification Results (`evidence_n19_chunked_and_dqc.json`)

Executed via `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n19_chunked_and_dqc.py` (Python 3 stdlib only, pure 7-bit ASCII, `FRAME: bridge`, `CARRIER: catalytic_tape`; total runtime `1.5471s`, `frame_lint.py` clean).

### 2.1 Breakthrough 1 Executable Evidence

- **Exhaustive Chunk Uniqueness (`q = 2`, 2 epochs, changing `Hot(e)`):** All 4 chunks (`16` candidates each) accepted **1/1** unique candidate matching `Y_true` (`[14, 5, 15, 0]`) and matched the direct 2-tape TM reference trajectory identically.
- **Zero-Memoization `GF(2^4)` Lemma 5 Dirty Pool Simulation:**
  - Changing hot sets: `Hot(0) = [0, 0]` -> `Hot(1) = [1, 2]` (block `t2[2]` transitions cold -> hot via `C_{1, 0}` assembly; block `t1[0]` transitions hot -> cold).
  - Exact output match: `z_sim = 1 = z_ref`, `t1_sim = [0, 0, 1] = t1_ref`, `t2_sim = [0, 1, 1] = t2_ref`.
  - Calls & stack: `3708` Lemma 5 `Add` calls, `max_stack_frames = 3`, `c_e0_assembly_max_depth = 1`, `21754 / 21754` bit-exact `q_tmp` restorations in linear XOR slice assembly, plus standalone 8-slice `GF(2^8)` assembly check (`True`).
  - SHA-256 pool restoration: `init = 9904ac4e9b7e1ef315112ed6ed9570dc3fddcdee3a6514c4dba0d3b291d05993`, genuine mid-execution mutations observed (`51f491d7...`, `7a82e037...`, `c626ed65...`), `final = 9904ac4e9b7e1ef315112ed6ed9570dc3fddcdee3a6514c4dba0d3b291d05993` (`100%` bit-exact).
- **`c_max = 2` Negative Control:**
  - Stale-read corruption confirmed (`stale_chunk2_out = 1 != true_chunk2_out = 0`).
  - Exact DP longest weighted path (`E = 3, g = 4`):

| `m` | `c_max = 1` Exact Stack | `c_max = 1` Lean Upper `E(m+g+3)` | `c_max = 2` Exact DP Stack | `c_max = 2` Lean Lower `E(m-1)(g+1)` | Blowup (`c_max=2 / c_max=1`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 18 | 27 | 21 | 15 | 1.1667x |
| 4 | 24 | 33 | 51 | 45 | 2.1250x |
| 8 | 36 | 45 | 111 | 105 | 3.0833x |
| 16 | 60 | 69 | 231 | 225 | 3.8500x |

- **Asymptotic Parameter Audit (`T = 2^40`, Williams `sqrt(T) = 1,048,576` bits):**

| Witness | `beta` | `eta` | Optimal `b_2` | Stage N19 Exp | Stage N18 Exp `max(2/5, 2*beta/3)` | `T = 2^40` N19 Space (approx) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Breaks `beta = 3/4` & N18 | `4/5` | `1/10` | 1 | `0.450000` (`9/20`) | `0.533333` (`8/15`) | `262,144` |
| Eliminates `beta > 1/2` floor | `1/2` | `1/10` | 1 | `0.366667` (`11/30`) | `0.400000` (`2/5`) | `26,008` |
| Reaches `T^{1/3}` | `2/3` | `0` | 1 | `0.333333` (`1/3`) | `0.444444` (`4/9`) | `10,321` |
| Approaches `beta -> 1` | `9/10` | `0` | 1 | `0.450000` (`9/20`) | `0.600000` (`3/5`) | `262,144` |

### 2.2 Breakthrough 2 Executable Evidence

- **Exact Complex Density-Matrix Simulation (`dim = 32`: `S = 2, c = 3, |Bad| = 1, eps_0 = 0.125, N = 4` calls on non-restoring `Bad` unitary):**
  - Exact Hermitian Jacobi eigensolver confirms `||rho_t||_infty = 0.125 = 2^{-3}` at every step (`max_opnorm_deviation = 5.55e-17`).
  - Marginal bad weight: `0.125 <= 0.500 = 2^S * eps_0` at every step.
  - Ideal-state telescoping verified at all 4 steps: cumulative `||rho_4 - rho_4^{ideal}||_1 = 0.928439819 <= 11.313708499 = 4 * 4 * sqrt(4 * 0.125)`.
  - Secondary `dim = 64` (`S = 2, c = 4, N = 3` calls) check: `||rho_3||_infty = 0.0625`, `||rho_3 - rho_3^{ideal}||_1 = 0.3024257406 <= 6.0`.
- **Explicit Reversible Margulis-Gabber-Galil Expander Walk on `Z_16^2` (`256` vertices, `c = 8`, ONE shared `E_walk` seed):**
  - All 8 MGG generators verified bijective and exactly invertible.
  - Exponential Chernoff decay on structured bad set (`base = 82/256 = 0.320312`):
    - `M = 1`: `0.320312`
    - `M = 11`: `0.243103`
    - `M = 31`: `0.155396`
    - `M = 61`: `0.083557`
    - `M = 121`: `0.034851`
    - `M = 241`: `0.004456` (`73 / 16384`)
  - Exact reversible uncomputation of `(x, y, err_votes)`: `1024 / 1024` trials bit-exact restored.
  - Decisive entangled quantum `U` (`|psi_rest> = 0.6|0> + 0.8i|1>`): `0.0` restoration error on both `y = 0` and `y = 1`.
- **Indecisive Quantum Poisoning Negative Control (`M = 3` naive walk starting at `tau_0 = 1` -> `(Bad=1, Good=2, Good=3)`):**
  - A decisive `U` achieves `1.0` majority accuracy and `0.0` work-qubit leakage.
  - An indecisive `U` outputting `|+>` on `Bad` leaks `0.5` probability into `|work = 1>` at step 1, permanently fails restoration (`final_work1_leakage_prob = 0.5`), and poisons Good steps 2 and 3, collapsing majority accuracy from `1.0` to `0.5`.

---

## 3. Verification & Hygiene Receipts

- **Lean 4.35.0 Build:** `lake build` passed (`8 jobs`, 0 errors, 0 warnings).
- **AxiomAudit (`lean_proofs/axiom_audit_output.txt`):** `79 / 79` public theorems depend only on standard Lean axioms (`0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
- **Sequential Leaf `leanchecker` (`lean_proofs/leanchecker_receipt.txt`):** `Wall2N19.ChunkedReplay`, `Wall2N19.ChunkedExponents`, `Wall2N19.EntropicDQC`, and `AxiomAudit` all passed (`EXIT_CODE=0` on all 4).
- **Pure 7-Bit ASCII & CAT_CAS Hygiene:** `0` non-ASCII bytes across all non-`.lean` files (`.md`, `.py`, `.json`, `.txt`, `.toml`, `.gitignore`), `0` forbidden Lean tokens, and `frame_lint.py` returned `OK`.
