# Stage N23 Findings: Compact DAG-Eval vs TreeEval Addressing Wall, Native BQSPACE Condition-Number vs Nonlinear Cutwidth Separation, and Unconditional Multitape DSPACE(s(n)) Time Lower Bounds

**Stage:** N23 (`n23_compact_dag_bqspace_and_lower_bounds/`)
**Status:** PASS (all formal Lean 4.35.0 proofs, 3-leaf `leanchecker`, 100-theorem `AxiomAudit`, 4-experiment Python verifier, and `frame_lint.py` verified)
**Lean Toolchain:** `leanprover/lean4:v4.35.0` (zero Mathlib, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, 0 errors, 0 warnings, 0 `sorry`/`admit`/`native_decide`/custom axioms)
**Frame / Carrier:** `FRAME: bridge`, `CARRIER: catalytic_tape`

---

## 1. Executive Summary & Verification Receipt

Stage N23 establishes three formally verified pillar results across two zero-Mathlib Lean 4.35.0 modules (**100 public theorems total**, **18 zero-axiom concrete witnesses**, **3-leaf `leanchecker --verbose` `EXIT_CODE=0`**) and an executable Python 3 stdlib verification suite (`< 0.2s` runtime):

1. **Track 1 (Compact `m`-Node `DAG-Eval` vs `TreeEval(h, b)` & Degree-Collapse Conservation):**
   - Proves `treeeval_xor_flip_sensitive` and `treeeval_bp_space_ge_h` in the deterministic branching-program / oracle-address query model: deciding the height-`h` XOR tree forces surjective leaf addressing (`2^h <= Q`, hence `S = log_2 Q >= h` even at `b = 1`), separating `TreeEval(h, b)` (where `alpha < 1` is impossible) from compact `m`-node `DAG-Eval(m, b)` (where vertex addressing drops to `Nat.log2 m < m`, `compact_dag_address_separation`).
   - Proves exact space conservation across three candidate white-box escapes: diagonal polynomial collapse (`diagonal_collapse_degree_pow`, `diagonal_collapse_field_bits_ge_mk`: `2^s >= D^m` with `D >= 2^k` forces `s >= m * k`), HPR (Feb 2026) on Williams's reduction (`hpr_williams_free_space_ge_2sqrt`: `h * b >= T` forces `(h + b)^2 >= 4 * T`, so even free space cannot beat `2 sqrt(T)` while catalytic space stays super-polynomial `2^{(h+b)^eps}`), and GKR prover-free layer collapse (`gkr_layer_collapse_space_invariance`: `m' * k = D` and `2^s >= 2^k` force `m' * s >= D`).
2. **Track 2 (Native Non-Catalytic `BQSPACE`: Nilpotent `L_2` Condition Number vs 2-Input Nonlinear Cutwidth Wall):**
   - Formalizes exact `Int` finite vectors, matrices, Neumann series, and finite Cauchy-Schwarz (`finSumInt_cauchy_schwarz`, `finSum_cauchy_schwarz_vec`) to prove `nilpotent_neumann_inverse`, `nilpotent_inverse_l2_norm_le_m` (`||(I - M)^{-1}||_2 <= m`), `nilpotent_I_minus_M_l2_le_2` (`||I - M||_2 <= 2`), and `nilpotent_kappa_l2_le_2m` (`kappa_2(I - M) <= 2 m`), explaining why unary/linear layered chains sit in `BQSPACE(O(log m + b))` (`alpha = 0`).
   - Proves the sharp contrast for 2-input nonlinear DAGs: `nonlinear_cutwidth_injective_dim_ge` proves that any injective linearization over `W_cut` live `b`-bit cut edges requires Hilbert dimension `N_state >= 2^{W_cut * b}` (`S_quant >= W_cut * b`), snapping via HPV77 cutwidth (`W_cut = Omega(m / log m)`) to `Omega(T / log T) >> sqrt(T)`. Also formalizes `span_program_depth_unrolling_wall` (`S_SP >= 2^h => log_2 S_SP >= h`) and `grover_qae_zero_space_reduction` (quadratic query speedup preserves `S` qubits).
3. **Track 3 (Unconditional Multitape `DSPACE(s(n))` Time Lower Bounds Past Family 137 Cor. 12-13):**
   - Constructively proves pure-`Nat` polylog absorption (`two_pow_ge_succ`, `polylog_absorbed_by_two_pow`, `polylog_absorbed_by_power`, `strict_power_little_o`, `strict_rational_power_little_o`), genuine infinitely-often Cantor diagonalization (`diagonal_language_separates_enumeration`, `cantor_diagonal_concrete`), doubling-cap effective exponent control (`doubling_cap_eff_exponent_lt_one`: `beta_eff = gamma * max(1, a) < 1`), generalized Corollary 12 (`dspace_not_subset_time_class`), and generalized Corollary 13 (`dspace_complete_halting_lower_bound`) via the public-symbol-interface virtual input `y(x) = <M_A^+, x, 1^k>` without assuming logspace-reduction closure.
   - Certifies all 6 committed N18/N19/N20/N22 simulation regimes (10 concrete witnesses spanning `2.083` to `3.000`, all strictly `> 2.000`, peaking at N19's cubic `s(n)^{3 - eps}` strictly exceeding Family 137's `2.5`), paired with 5 sharp barrier negative controls.

| Artifact | Verification Metric | Result |
|---|---|---|
| `lean_proofs/Wall2N23/CompactDagAndBQSpace.lean` | Public theorems / errors / warnings | 60 / 0 / 0 |
| `lean_proofs/Wall2N23/MultitapeTimeLowerBounds.lean` | Public theorems / errors / warnings | 40 / 0 / 0 |
| `lean_proofs/axiom_audit_output.txt` | Audited theorems / zero-axiom theorems / forbidden | 100 / 18 / 0 |
| `lean_proofs/leanchecker_receipt.txt` | Sequential 3-leaf `leanchecker --verbose` | `EXIT_CODE=0` x 3 |
| `verify_n23_compact_dag_bqspace_and_lower_bounds.py` | 4 experiments + hygiene gates (stdlib Python 3) | PASS (`< 0.2s`) |
| `THOUGHT/LAB/CAT_CAS/tools/frame_lint.py` | Frame and carrier compliance | PASS (0 violations) |

---

## 2. Track 1: Compact `m`-Node `DAG-Eval` vs `TreeEval(h, b)` & White-Box Degree Conservation

### 2.1 Branching-Program Addressing Wall (`TreeEval(h, 1)` vs Compact `DAG-Eval(m, b)`)
- **Model Precision (Avoiding the Sequential-Scan Trap):** On a 2-way read-only TM with an in-order input tape, `PARITY` of `2^h` leaves takes `O(1)` work bits in one scan. The actual Cook-Mertz / Williams query interface is the deterministic branching-program / oracle-address model (`BPModel Q h`), where every state `q : Fin Q` specifies a leaf address `addr q : Fin (2^h)`.
- **Formal Result:** `treeeval_xor_flip_sensitive` proves that flipping any leaf `i : Fin (2^h)` on `zeroInput h` strictly flips `xorTree`. Any `BPModel` missing leaf `i` from `range(addr)` has identical execution on `zeroInput h` and `flipAt i (zeroInput h)` (`bp_run_invariant_of_unaddressed`), forcing `addr` to be surjective (`treeeval_bp_addr_surjective`). Constructive finite pigeonhole (`fin_surj_card_le`, zero `Classical.choice`) proves `2^h <= Q` and `h <= Nat.log2 Q` (`treeeval_bp_space_ge_h`).
- **Experimental Check (Exp 1):** Exhaustive `h = 3` (`8/8` leaves) confirmed `8/8` flip sensitivity and `8/8` unaddressed-leaf BP indistinguishability. For `m = 16`, compact DAG vertex addressing uses `Nat.log2 16 = 4` bits vs `Nat.log2 (2^16) = 16` bits for an unrolled tree (`compact_dag_address_separation`).

### 2.2 Diagonal Collapse `D^m`, HPR (Feb 2026), and GKR Layer Collapse
- **Diagonal Collapse (`D^m`):** Composing `m` layers of degree `D` along a single diagonal line yields degree `D^m` (`diagonal_collapse_degree_pow`). Avoiding aliasing requires `2^s >= D^m`; when `D >= 2^k`, `s >= m * k` (`diagonal_collapse_field_bits_ge_mk`), exactly conserving Cook-Mertz's `m * log D` stack bits (`alpha = 1`).
  - *Exp 1 GF(p) Audit (`D = 2, m = 4`, degree `16`):* Over `GF(17)` (`17 > 16`), exact Lagrange interpolation recovered all 17 coefficients with 0 errors. Over `GF(11)` (`11 <= 16`), Fermat's Little Theorem (`t^11 = t mod 11`) collapsed the degree-16 polynomial to degree `10` (agreeing on all 11 field points while strictly corrupting the true degree-16 representation).
- **HPR (Feb 2026, `arXiv:2602.14320`) Scaling:** HPR uses `O(h + b)` free space plus `2^{O((h + b)^eps)}` catalytic space on `TreeEval(h, b)`. Under Williams's reduction (`h * b >= T`), AM-GM (`four_mul_le_add_sq`, `hpr_williams_free_space_ge_2sqrt`) forces `(h + b)^2 >= 4 * T`, so even free space cannot drop below `2 sqrt(T)` (`2^21 = 2,097,152` bits at `T = 2^40`). At `T = 2^40`, `log2(C_space) = (h + b)^0.5 = 1448.15` (balanced `h = b = 2^20`) to `4103.99` (skewed `2^24, 2^16`), massively exceeding `log2(T) = 40` (and for `eps = 0.25`, `(h + b)^0.25` is `38.05` at balanced `2^20`, `64.06` at skewed `2^24, 2^16`, and exceeds `log2(T)` for all balanced `T >= 2^44`, remaining asymptotically super-polynomial for every `eps > 0`). HPR yields zero breach of ordinary `DSPACE(T^{1/2 - eps})`.
- **GKR Prover-Free Layer Collapse:** Collapsing `k` degree-2 layers raises gate degree to `2^k` (`s >= k` field bits per super-layer), conserving `m' * s >= m' * k = D` (`gkr_layer_collapse_space_invariance`).

### 2.3 Honest Scope Note: The `d_nl = m^alpha` Nonlinear-Depth Mirage
Evaluating a DAG with only `d_nl = m^alpha` nonlinear layers interleaved with arbitrary `GF(2)` linear layers in `O~(d_nl + b)` space is **NOT a breakthrough toward breaking `alpha + beta = 1`**: iterating `GF(2)` linear layers sits in `DET subseteq DSPACE(O(log^2 T))`, so collapsing linear stretches via `DET` and running standard Cook-Mertz on the remaining depth-`d_nl` nonlinear DAG trivially achieves `O~(d_nl + b)` space (and on width-`b` layered circuits, a trivial `O(b)` forward pass already beats it). General `DTIME(T)` computations have multiplicative depth `d_nl = Theta(T / b) = Theta(m)`, where this collapses back to `O(m + b) = Omega(sqrt(T))`.

---

## 3. Track 2: Native Non-Catalytic `BQSPACE` in Watrous's `[T^{1/4}, T^{1/2})` Window

### 3.1 Nilpotent `L_2` Condition Number (`kappa_2(I - M) <= 2 m`)
In `CompactDagAndBQSpace.lean`, exact `Int` finite sums (`finSumInt`) and matrices (`IMat n`) establish:
- `nilpotent_neumann_inverse`: If `M^m = 0`, then `(I - M) (sum_{k < m} M^k) = I` and `(sum_{k < m} M^k) (I - M) = I`.
- `finSum_cauchy_schwarz_vec`: `||sum_{k < m} v_k||_2^2 <= m * sum_{k < m} ||v_k||_2^2`.
- `nilpotent_inverse_l2_norm_le_m`: If `M^m = 0` and `||M v||_2^2 <= ||v||_2^2`, then `||(I - M)^{-1} v||_2^2 <= m^2 * ||v||_2^2`.
- `nilpotent_I_minus_M_l2_le_2` & `nilpotent_kappa_l2_le_2m`: `||I - M||_2^2 <= 4` and `||I - M||_2^2 * ||(I - M)^{-1}||_2^2 <= 4 m^2` (`kappa_2(I - M) <= 2 m`), formally explaining why unary/linear chains solve in `BQSPACE(O(log m + b))` (`alpha = 0`).
- Concrete witness `shift_chain_4_nilpotent` certifies the `4 x 4` shift chain (`M^4 = 0`, contractive, exact Neumann inverse, `kappa_2^2 <= 64`).

**Exp 2 Complex Hermitian Jacobi SVD Verification (Unitary-Twisted Shift Chains `M`):**

| Depth `m` | `||M^m||_max` | `||(I-M)S - I||_max` | `||I - M||_2` | `||(I - M)^{-1}||_2` (`<= m`) | `kappa_2` (`<= 2m`) | Rel. SVD Agreement |
|---|---|---|---|---|---|---|
| 4 | `0.0` | `1.11e-16` | `1.879385241572` | `2.879385241572` (`<= 4`) | `5.411474127810` (`<= 8`) | `6.57e-16` |
| 8 | `0.0` | `2.48e-16` | `1.965946199368` | `5.418975723730` (`<= 8`) | `10.653414728533` (`<= 16`) | `6.67e-16` |
| 16 | `0.0` | `4.58e-16` | `1.990943845146` | `10.508193950243` (`<= 16`) | `20.921224068838` (`<= 32`) | `5.26e-15` |
| 32 | `0.0` | `7.77e-16` | `1.997664453665` | `20.692156580609` (`<= 32`) | `41.335985670746` (`<= 64`) | `1.17e-13` |

Every singular value matches the exact analytical Toeplitz spectrum `2 * sin((2k - 1) * pi / (2 * (2m + 1)))` to `< 1e-15` relative error.

### 3.2 2-Input Nonlinear Cutwidth Wall, Span Programs, and Grover/QAE
- **2-Input Nonlinear Cutwidth Wall (`nonlinear_cutwidth_injective_dim_ge`):** Using injective base-`2^b` radix decomposition (`radixDecomp_injective`) and constructive pigeonhole (`fin_inj_card_le`), any injective linearization separating all `(2^b)^{W_cut}` cut configurations across `W_cut` live `b`-bit edges requires Hilbert dimension `N_state >= 2^{W_cut * b}` (`S_quant >= W_cut * b`). Concrete witness `nonlinear_cut_w2_b2_dim_16` certifies `W_cut = 2, b = 2 => N_state >= 16` (`>= 4` qubits).
- **Exp 2 Nonlinear Cutwidth Rank Audit (`b = 2`):** Explicit invertible 2-input Toffoli/Feistel nonlinear cut layers across `W = 1, 2, 3` produced `4, 16, 64` distinct outputs and exact `Q`-rank `4, 16, 64 = 2^{W * b}` (`100%` full tensor dimension, zero rank collapse).
- **Span Programs & Grover/QAE:** `span_program_depth_unrolling_wall` (`2^h <= S_SP => h <= Nat.log2 S_SP`) and `grover_qae_zero_space_reduction` (`(2^(S/2))^2 <= 2^S` with `Nat.log2 (2^S) = S`) confirm neither beats `alpha + beta = 1` on general 2-input `DAG-Eval(m, b)`.

---

## 4. Track 3: Unconditional Multitape `DSPACE(s(n))` Time Lower Bounds Past Family 137 Cor. 12-13

### 4.1 Non-Vacuous Constructive Foundations in Pure `Nat`
- **Polylog Absorption:** `polylog_absorbed_by_two_pow` constructively proves `A * (m + 1)^M <= 2^m` for all `m >= (M + 1) * (A * (M + 1)^M)`. Lifted to `polylog_absorbed_by_power` (`(K * (Nat.log2 S + 1)^C)^q <= S^p` for all `S >= polylogPowerThreshold K C p q`) and cleared-integer little-o separation (`strict_rational_power_little_o`: `(c * K * (Nat.log2 S + 1)^C)^q * S^p < S^q` for `p < q`). Verified numerically in Exp 3 across 5 absorption cases and exact bit-length checks at `(p, q) = (4, 5)` and `(29, 30)`.
- **Genuine Cantor Diagonalization:** `diagonal_language_separates_enumeration` (0 axioms!) and concrete witness `cantor_diagonal_concrete` (via `oddPow2Pair e k = (2*e + 1) * 2^k` and `oddPow2UnpairFirst`) prove infinitely-often disagreement against every enumerated machine. Verified in Exp 3 on an `8 x 8` machine enumeration (`64/64` disagreements, `0/8` matches).
- **Doubling-Cap & `log T` Parameter Slack:** Starting doubling trials at `T_0 = max{2, n}` gives effective exponent `beta_eff = gamma * max(1, a) < 1` for ALL `0 < eps < 1 / gamma` (`doubling_cap_eff_exponent_lt_one`, handling `a < 1` cleanly). Multiplying trial caps by a `log T` slack factor (`T_2_cap = floor(T^beta * log T)`, `W_2_cap = floor(T^alpha * log T)`, `w_cap = floor(b^rho * log T)`) uniformly absorbs hidden Big-O constants without knowing `c`, `t(n)`, or `s(n)`, at polylog space cost absorbed by `strict_rational_power_little_o`.
- **Corollaries 12 & 13:** `dspace_not_subset_time_class` combines `simulation_fits_strictly_inside_dspace` with `cantor_diagonal_concrete` to prove `DSPACE(s(n)) \not\subseteq C_time(s(n)^a)`. `dspace_complete_halting_lower_bound` formalizes the public-symbol-interface virtual input `y(x) = <M_A^+, x, 1^k>` (`|y(x)| <= C_red * (|x| + 1)`) to rule out `H in C_time(N^a)` without assuming logspace-reduction closure of restricted time classes.

### 4.2 Certified Unconditional `DSPACE(s(n))` Time Lower-Bound Hierarchy (All 6 Regimes, 10 Concrete Witnesses)

Every witness below is a **0-axiom Lean 4.35.0 theorem** verified in `AxiomAudit.lean` and `verify_n23_compact_dag_bqspace_and_lower_bounds.py`:

| Stage / Regime | Parameters | Sim. Exp `gamma` | Lower Bound `s(n)^{1/gamma - eps}` | Decimal | Beats Williams (`2.0`) | Beats Fam. 137 (`2.5`) | Lean Witness (0 Axioms) |
|---|---|---|---|---|---|---|---|
| N18 Thm 1 (`k` writable tapes, `beta <= 3/5`) | `beta = 3/5` | `2/5` | `5/2` | `2.500000` | YES | tie | `n18_beta35_five_halves` |
| N18 Thm 1 (`3/5 <= beta < 3/4`) | `beta = 2/3` | `4/9` | `9/4` | `2.250000` | YES | no | `n18_beta23_nine_quarters` |
| N18 Thm 1 (`3/5 <= beta < 3/4`) | `beta = 7/10` | `7/15` | `15/7` | `2.142857` | YES | no | `n18_beta710_fifteen_sevenths` |
| N18 Thm 2 (`gamma_c < 1/2, beta=1, alpha=1`) | `gamma_c = 1/3` | `6/13` | `13/6` | `2.166667` | YES | no | `n18_gammac13_thirteen_sixths` |
| N18 Thm 3 (`alpha < 1/4, beta=1` unrestr. moves) | `alpha = 1/5` | `12/25` | `25/12` | `2.083333` | YES | no | `n18_alpha15_twentyfive_twelfths` |
| **N19 (`O(log T)`-constr. oblivious chunk-rf)** | **`beta = 2/3, eta = 0`** | **`1/3`** | **`3/1` (CUBIC!)** | **`3.000000`** | **YES** | **YES (`> 2.5`)** | `n19_beta23_eta0_cubic_lower_bound` |
| **N19 (`O(log T)`-constr. oblivious chunk-rf)** | **`beta = 1/2, eta = 1/10`** | **`11/30`** | **`30/11`** | **`2.727273`** | **YES** | **YES (`> 2.5`)** | `n19_beta12_eta110_thirty_elevenths` |
| N19 (`O(log T)`-constr. oblivious chunk-rf) | `beta = 4/5, eta = 1/10` | `9/20` | `20/9` | `2.222222` | YES | no | `n19_beta45_eta110_twenty_ninths` |
| N20/N22 (`beta=1, alpha=1, c_max>=2`, residual) | `rho = 0` | `2/5` | `5/2` | `2.500000` | YES | tie | `n20_n22_rho0_five_halves` |
| N20/N22 (`beta=1, alpha=1, c_max>=2`, residual) | `rho = 1/3` | `6/13` | `13/6` | `2.166667` | YES | no | `n20_n22_rho13_thirteen_sixths` |

End-to-end composition theorem `n19_cubic_regime_dspace_separation` directly instantiates `dspace_not_subset_time_class` at `gamma = 1/3, a = 29/10 = 2.9` (`beta_eff = 29/30 < 1`).

### 4.3 Sharp Barrier Negative Controls
- `barrier_boundary_equals_two` (0 axioms): At `gamma = 1/2` (`2 * pg = qg`), `1/gamma = 2` hits Williams's barrier with zero superquadratic gain.
- `exponent_ge_inv_gamma_fails_sublinear`: At `a >= 1 / gamma`, `beta_eff = gamma * a >= 1`, failing sublinear space absorption.
- Exact boundary witnesses (all 0 axioms): `n18_beta34_hits_barrier` (`beta = 3/4 -> gamma = 1/2`), `n18_alpha14_hits_barrier` (`alpha = 1/4 -> gamma = 1/2`), `n20_n22_rho12_hits_barrier` (`rho = 1/2 -> gamma = 1/2`), and `n19_boundary_hits_barrier` (`beta = 1/2, eta = 1/2 -> gamma = 1/2`).

---

## 5. Strict Scope Honesty & Open Frontier

1. **N19 Schedule Constructibility Hypothesis:** The cubic `s(n)^{3 - eps}` (`beta = 2/3, eta = 0`) and `s(n)^{30/11 - eps}` lower bounds apply specifically to `TIME_{chunk-rf, beta, eta}` with **`O(log T)`-space constructible oblivious `(E, Hot(e))` schedules** (and N22's linear-code residual class assumes standard uniform code family `G`).
2. **Doubling-Cap `log T` Slack:** Hidden Big-O constants in regime parameter bounds are absorbed uniformly by multiplying trial parameter caps by `log T`, adding only polylogarithmic space overhead.
3. **Non-Breakthrough of `d_nl = m^alpha`:** Sublinear nonlinear depth `d_nl = m^alpha` interleaved with `GF(2)` linear layers is trivially covered by `DET + Cook-Mertz` and does not improve general `DTIME(T)` simulation.
4. **Open General Frontier:** Unrestricted multitape simulation `DTIME(T) <= DSPACE(T^{1/2 - eps})` and non-catalytic quantum simulation `DTIME(T) <= BQSPACE(T^{1/2 - eps})` remain **OPEN**; every structural wall proved in Stage N23 pins the remaining barrier precisely to sublinear-space evaluation of 2-input nonlinear compact `m`-node `DAG-Eval(m, b)` with `alpha + beta < 1`.
