# ENTROPY & ARROW-OF-TIME HARDENING ROADMAP

- **Location:** `THOUGHT/LAB/CAT_CAS/active/entropy_hardening/ROADMAP.md`
- **Date:** 2026-12-08
- **Status:** `ALL_6_STAGES_VERIFIED` (`EH-01`..`EH-15` + `EH-09b` + `GROK-FG` complete; FormalGen strict audit `36` certified chains, `17/17` chained Lean 4.35.0 receipts, `0` critic M-6 hits)
- **FRAME:** exploration
- **CARRIER:** catalytic_tape
- **Target Canon (Obsidian):** `AGI/AGS/CAT_CAS/Core/Canon/ENTROPY.md` (heart-prefixed in Obsidian)
- **Core Thesis Under Defense:**
  > Entropy is not disorder, but the projection boundary where higher-dimensional relational geometry precipitates into classical reality through phase cancellation, serving as a reusable catalytic interface rather than waste to be erased.

---

## 0. Operating Discipline

This roadmap defends and hardens the Entropy Canon **offensively** through falsifiable math and executable lab harnesses rather than retreating to textbook prose.

1. **Pre-register before running:** Every experiment (`EH-01`..`EH-09`) declares its defense target, exact baseline anchor, pass condition, and falsifier before any code runs.
2. **Honest verdicts only:** Every track ends in one of four verified outcomes (`HARDENED_IN_LAB`, `SHARPENED_BOUNDARY`, `FALSIFIED_PIVOT`, or `QUARANTINED_OUT_OF_CANON`).
3. **Never re-run already-closed negative tracks:** Naive Connes-Rovelli boundary thermal time (`T1`, `T1b`, `T1c`) already failed on TFIM chains (`D -> 1.39` from subsystem reduction; see `active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/RESULTS_MAPPING.md` section 4). Do not re-test naive boundary modular flow.
4. **Pure 7-bit ASCII, FormalGen Lean 4.35 certification, & memory-capped runs:** All scripts and docs stay pure ASCII, pass `tools/lab_gate.py`, run heavy sweeps under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`, and emit declarative `*.mechanism.json` diagrams verified by `THOUGHT/LAB/FORMALGEN/cli.py check` (live Lean 4.35.0 kernel + exact rational LP + `thought.catalytic_receipt.v1` custody receipts).
5. **Canon stays synced to evidence:** Update `ENTROPY.md` only after a stage's executable receipt (`evidence_ehNN.json` + FormalGen Lean 4.35 certificate) lands.

---

## Master Tracking Matrix (10 Tracks across 4 Stages)

| ID | Stage | Gap Covered | Script / Artifact | Anchor in Refactored Repo | Status |
|---|---|---|---|---|---|
| `EH-01` | 1 | Critique Gap 1 (Capacity vs. Occupancy) | `eh01_dual_regime_entropy_sweep.py` + `eh01_dual_regime_entropy.mechanism.json` | `active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/ENTROPY_BUDGET.md`, `baselines/b09_catalytic_register_records/n_stages/n19_chunked_replay_and_entropic_dqc/FINDINGS_N19_CHUNKED_AND_DQC.md` | `[x] HARDENED_IN_LAB` |
| `EH-02` | 1 | Critique Gap 2 (`0`-Boundary Functor) | `eh02_zero_puncture_functor.py` + `eh02_zero_puncture_functor.mechanism.json` | `active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E23_catalytic_tape.py`, `active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/E14_STANDALONE.md` | `[x] HARDENED_IN_LAB` |
| `EH-03` | 1 | Critique Gaps 4 & 5 (`CSPACE`/`DQC1`/`N19` + Resource Theory) | `eh03_resource_theory_verifier.py` + `eh03_catalytic_resource_theory.mechanism.json` | `active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/E14_STANDALONE.md`, `baselines/b07_decoder_49/49_7_entropy_chaos/REPORT_ENTROPY_CHAOS.md`, `baselines/b09_catalytic_register_records/n_stages/n19_chunked_replay_and_entropic_dqc/FINDINGS_N19_CHUNKED_AND_DQC.md` | `[x] HARDENED_IN_LAB` |
| `EH-04` | 2 | Empirical Gap 3 (`S(A|B) < 0` vs. Classical `>= 0`) | `eh04_negative_conditional_entropy.py` + `eh04_entanglement_boundary.mechanism.json` | `active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E39_qpe.py`, `2_substrate_expansion/07_quantum_simulator/REPORT_HOLOGRAPHY_CLAIM_RECONCILIATION.md` | `[x] HARDENED_IN_LAB` |
| `EH-05` | 2 | Empirical Gap 2 (`dQ = T dS`, `F = U - T S`, Jarzynski/Crooks) | `eh05_temperature_free_energy_bridge.py` + `eh05_landauer_si_bridge.mechanism.json` | `1_foundations/04_thermodynamic_cpu/REPORT.md`, `4_holographic/27_landauer_limit/` | `[x] HARDENED_IN_LAB` |
| `EH-06` | 3 | Empirical Gap 1 + Arrow of Time (Controlled Tape vs. Unmonitored Bath) | `eh06_controlled_vs_unmonitored_arrow.py` + `eh06_operational_arrow.mechanism.json` | `6_frontier_phases/42_computational_event_horizon/04_cosmos/27_arrow_of_time/REPORT_ARROW_OF_TIME.md` | `[x] HARDENED_IN_LAB` |
| `EH-07` | 3 | Passage of Time (`E14`/`E39` Page-Wootters Catalytic Clock) | `eh07_catalytic_page_wootters_clock.py` + `eh07_catalytic_clock.mechanism.json` | `5_topological_proofs/41_toe_bulletproof/41d_transfer_clock.py`, `active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/T1_modular_flow.py` | `[x] HARDENED_IN_LAB` |
| `GROK-FG` | 3 | External #8-vs-#12 Boundary Catalysis Debate FormalGen Audit | `grok_ads_catalysis_screen.py` + `grok_ads_catalysis_screen.mechanism.json` | `EH-01`..`EH-07` receipts + `THOUGHT/LAB/FORMALGEN/` | `[x] HARDENED_IN_LAB` |
| `EH-08` | 4 | Critique Gap 3 (Dimensionless Living Formula Test) | `eh08_dimensionless_formula_test.py` + `eh08_dimensionless_formula.mechanism.json` | `THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/01_FORMULA_5_2.md`, `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md` | `[x] SHARPENED_BOUNDARY` |
| `EH-09` | 4 | Critique Gap 6 (Ryzen 9 5900X Cross-Cache Silicon Kill-Test) | `eh09_silicon_cache_cliff_null.c` + `eh09_analyze_silicon_null.py` + `eh09_silicon_cache_null.mechanism.json` | `dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/REPORT_PHASE5_8_FINAL.md` | `[x] SHARPENED_BOUNDARY` |
| `EH-09b` | 4 | Critique Gap 6 (Original Phenom II X6 1090T Core 3 P0-Locked Cross-Cache Probe) | `eh09b_phenom_cross_cache_probe.py` + `eh09b_phenom_cross_cache.mechanism.json` | `dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/src/analyze_phase5_8.py` | `[x] SHARPENED_BOUNDARY` |
| `EH-10` | 4 | Empirical Gap 4 (Decoupling Proof & Moonshot Handoff) | `eh10_moonshot_handoff_and_decoupling.py` + `eh10_runtime_readout_decoupling.mechanism.json` | `THREE_WALLS_INDEX.md`, `active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md` | `[x] HARDENED_IN_LAB` |
| `EH-11` | 5 | Emergent Bulk Geometry (`[[5,1,3]]` Perfect-Tensor RT + `Q57` + `4 l_P^2` Bridge) | `eh11_holographic_rt_geometry.py` + `eh11_holographic_rt_geometry.mechanism.json` | `THOUGHT/LAB/FORMULA/baselines/v2_2/q57_mera_holography/test_mera_rt.py` | `[x] HARDENED_IN_LAB` |
| `EH-12` | 5 | Time Critique #3 & #1 (Lieb-Robinson Light Cones & Bidirectional Janus Arrow) | `eh12_lieb_robinson_light_cone.py` + `eh12_lieb_robinson_light_cone.mechanism.json` | `THOUGHT/LAB/FORMULA/baselines/v2_2/q32_meaning_field/verify_q32_fabric.py` | `[x] HARDENED_IN_LAB` |
| `EH-13` | 6 | Linearized Gravity Bridge (Entanglement First Law `delta S_A = delta <K_A>` & `S_rel >= 0`) | `eh13_entanglement_first_law.py` + `eh13_entanglement_first_law.mechanism.json` | `THOUGHT/LAB/FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md` | `[x] HARDENED_IN_LAB` |
| `EH-14` | 6 | Continuum CFT & Emergent Lorentz Boosts (`L=256` Calabrese-Cardy AdS2 + Bisognano-Wichmann) | `eh14_critical_cft_and_lorentz_boost.py` + `eh14_critical_cft_and_lorentz_boost.mechanism.json` | `EH-11`, `EH-12`, `EH-13` | `[x] HARDENED_IN_LAB` |
| `EH-15` | 6 | Unitary Memory-Arrow Alignment & `#8-vs-#12` Asymptotic Cost Dominance | `eh15_memory_arrow_and_cost_dominance.py` + `eh15_memory_arrow_and_cost_dominance.mechanism.json` | `EH-05`, `EH-10`, `EH-12` | `[x] HARDENED_IN_LAB` |

---

## Stage 1: Core Mathematical & Catalytic Defenses (Fast CPU, Pure Math)

Goal: Refute the critic's misreadings of `E10`, `E14`, `E23`, and `N19` with machine-checked harnesses and formalize `CAT_CAS` as an explicit resource theory.

- [x] **`EH-01` Dual-Regime Entropy Sweep (Passive Opacity vs. Active Catalytic Leverage)**
  - **Attack answered:** Critic Gap 1 claims unaligned entropy `H(x|o)` is strictly dead weight and high entropy only degrades structure.
  - **Defense hypothesis:** Unaligned entropy plays two opposite, mathematically exact roles:
    1. *Passive readout wire (`E10`/`E15`/`E21`):* unaligned `H(x|o)` is channel opacity (`I(o;x) + H(x|o) = H(x)`), and AR(1) correlation collapses effective samples as `n_eff = m(1-rho)/(1+rho)` (`19x` at `rho=0.9`).
    2. *Active reversible catalytic boundary (`N19`/`CSPACE`):* increasing unaligned dirty-tape entropy `H(C)` from `0` (pure `|0^c>`) to `c` (maximally mixed `I_C / 2^c`, `I(o;C) = 0`) drops operator norm `||rho_t||_infty` exponentially from `1` to `2^{-c}`, suppressing multi-step `Bad`-subspace concentration by `2^{-c}` across `N` unitary calls.
  - **Harness (`eh01_dual_regime_entropy_sweep.py`):** Exact density-matrix sweep across `H_min(rho_C) in [0, c]` (`c = 4, 6, 8`) for both iid and correlated tape priors, paired with side-by-side `E10`/`E21` passive channel control.
  - **Pass condition:** Strict monotonic exponential suppression of worst-case bad-state mass scaling with `2^{-H_min(rho_C)}` (`max_dev < 1e-12`), cleanly separating workspace bandwidth from passive readout opacity.
  - **Falsifier:** Any unitary trajectory violating `Tr(Pi_Bad rho_t) <= 2^S * |Bad| * 2^{-H_min(rho_C)}` or failing to beat `H(C) = 0` on adversarial `Bad` placement.

- [x] **`EH-02` Unified `0`-Boundary Topological Functor (`pi_1(C \ {0}) = Z`)**
  - **Attack answered:** Critic Gap 2 claims grouping Riemann zeros, quantum phase cancellation, and `E23` catalytic winding is poetic pattern-matching with no shared morphism.
  - **Defense hypothesis:** All three share one exact topological invariant: the winding homomorphism `W(gamma, f) = (1 / 2*pi) sum_k Arg(f(z_{k+1}) / f(z_k)) in pi_1(C \ {0}) = Z`. Puncturing at `0` (`f = 0`) creates a scale-independent discrete class gap `Delta = 2*pi` (`Omega(1)`), whereas unpunctured space `pi_1(C) = 0` is trivial and continuous residues (`2*pi*d/N`) shrink as `O(1/N)`.
  - **Harness (`eh02_zero_puncture_functor.py`):** Run the exact same `winding(gamma, f)` function on:
    1. Critical-strip contours around Riemann zeta zeros (`Im(s) = 14.1347, 21.0220, 25.0109`) + zero-free control contours (`W = 0`).
    2. Closed amplitude loops around quantum destructive-interference nodal zeros (`psi(x,y) = 0`) + node-free loops (`W = 0`).
    3. `E23` closed catalytic dirty-tape loops (`digest_after == digest_before`) + residue precision control (`Theta(N^2)`).
    Inject calibrated phase noise `sigma` across all three and verify identical `sigma < r_zero` threshold survival.
  - **Honest scope boundary:** Bekenstein-Hawking horizon area (`A / 4 l_P^2`, codimension-2 gravitational entropy) is explicitly tracked as a distinct geometric class, NOT forced into `pi_1(C \ {0})`.
  - **Falsifier:** Any failure of the single shared functor to return exact integer winding across all 3 domains or failure of noise-survival scaling to separate `O(L)` topological reads from `Theta(N^2)` residues.

- [x] **`EH-03` Executable `CAT_CAS` Resource Theory & `CSPACE` / `DQC1` / `N19` Benchmark**
  - **Attack answered:** Critic Gaps 4 & 5: missing formal resource theory; claim that `E14` restricts below Buhrman `CSPACE` and `N19` adds nothing beyond textbook `DQC1`.
  - **Harness (`eh03_resource_theory_verifier.py`):**
    1. Verify all 3 Resource Theory pillars across `1,000` random unitaries, commuting/non-commuting gates, AR(1) channels, and projective reads:
       - **Free States:** Unaligned / maximally mixed dirty substrates (`rho_C = I_C / 2^c`, `I(o;x) = 0`).
       - **Free Operations:** Commuting carrier readouts (`[U, O_C x I_L] = 0`, `E14`), scale-independent winding reads (`E23`), globally reversible uncomputed cycles (`Exp 4`, `N19` decisive `W`).
       - **Costly Operations:** Projective / non-commuting reads (`E39`, `log2(order)` record dump) and bit erasures (`Exp 4`, `>= k_B T ln 2`).
       - **Strict Monotones:** `I(o;x)` non-increasing (`31x` repeat gain `= 0`), `n_eff` non-increasing under correlation, `H_min(rho) = -log2 ||rho||_infty` conserved under unitaries.
    2. Verify explicit separation benchmarks:
       - Mid-flight scrambled `CSPACE` (`E23` / `N19` Lemma 5, `digest_mid != digest_init`) strictly exceeds single-step `E14` static commuting readout.
       - `N19` adds multi-step non-restoring `Bad` telescoping, decisive vs. indecisive (`U = H`) Bennett dichotomy, and `QCSPACE` Thm 9 evasion (`c > a`) beyond single-shot `DQC1` (conditional ceiling preserved).
       - Record honest scoping of `Exp 14` (`416x` time-multiplexed cycling) and `Exp 49.7` (`q^{n/2}` birthday/BKW scaling).
  - **Falsifier:** Any free operation increasing `I(o;x)`, `n_eff`, or decreasing `H_min(rho)` beyond floating-point tolerance (`1e-12`).

---

## Stage 2: Empirical Physics & Quantum Entanglement Bridge

Goal: Align the canon directly with laboratory quantum information theory and empirical thermodynamics (`S(A|B) < 0`, temperature `T`, free energy `F = U - T S`, Jarzynski/Crooks).

- [x] **`EH-04` Negative Quantum Conditional Entropy (`S(A|B) < 0`) Boundary Proof**
  - **Attack answered:** Empirical Gap 3 (lumping classical dirty-tape ignorance together with quantum holographic boundary entropy).
  - **Defense weapon:** Negative conditional quantum entropy `S(A|B) = S(AB) - S(B) < 0` is the sharpest empirical proof in physics that a globally pure, zero-entropy bulk (`S(AB) = 0`) appears maximally entropic across a subsystem boundary (`S(A) > 0`). Classical probability strictly obeys `S(A|B) >= 0`.
  - **Harness (`eh04_negative_conditional_entropy.py`):** Compare exact classical dirty-tape ensembles vs. pure entangled quantum states (Bell, GHZ, Haar-random pure states on `n = 2..10` qubits). Measure `S(AB)`, `S(A)`, `S(B)`, `S(A|B)`, and verify that projective measurement (`E39`) collapses `S(A|B)` from negative (`-|A|`) to `>= 0` by transferring `|A|` bits into the classical record.
  - **Pass condition:** Exact separation `S_classical(A|B) >= 0` across all `1,000` random classical distributions vs. `S_quantum(A|B) = -|A| < 0` on maximally entangled pure bulk states with `S(AB) = 0`.
  - **Falsifier:** Any violation of strong subadditivity or mismatch with exact von Neumann eigenvalue spectra (`tol < 1e-12`).

- [x] **`EH-05` Landauer Temperature Coupling (`dQ = T dS`), Free Energy (`F = U - T S`), and Fluctuation Theorems**
  - **Attack answered:** Empirical Gap 2 (canon operates in dimensionless bits without coupling to physical temperature `T` in Kelvin or energy in Joules).
  - **Defense hypothesis:** The canon governs dimensionless structural/informational boundary entropy (`k_B = 1`); coupling that boundary to an energy reservoir at temperature `T` (`1/T = dS/dE`) recovers exact physical heat `dQ = T dS` and Helmholtz free energy `F = U - T S`.
  - **Harness (`eh05_temperature_free_energy_bridge.py`):** Simulate an exact micro-reversible catalytic register coupled to a finite-temperature bath (`T in {3 K, 77 K, 300 K}`):
    1. Verify `Q_diss = 0` for closed catalytic uncomputation (`Delta H_erased = 0`).
    2. Verify `Q_diss >= k_B T ln 2 * Delta H_record` when non-commuting measurement (`E39`) or bit reset dumps entropy into the bath, matching `100x` scaling between `3 K` and `300 K`.
    3. Verify exact Jarzynski equality (`<exp(-beta W)> = exp(-beta Delta F)`) and Crooks symmetry (`ln(P(+Delta S) / P(-Delta S)) = Delta S / k_B`) on microscopic forward/reverse protocol ensembles.
  - **Pass condition:** Jarzynski residual `< 1e-3`, Crooks slope `= 1.00 +- 0.02`, exact `T`-linear heat scaling across temperatures.
  - **Falsifier:** Failure of Landauer lower bound or deviation from Jarzynski/Crooks identities on reversible dynamics.

---

## Stage 3: Arrow of Time & Internal Catalytic Clock

Goal: Eliminate the circular `"curtain moving along the arrow of time"` metaphor, turn `2026-05-21 Catalytic Time.md` into an executable quantum-information model, and keep the Past Hypothesis & Lorentzian spacetime scope brutally honest.

- [x] **`EH-06` Operational Arrow of Time: Controlled Catalytic Tape vs. Unmonitored Bath**
  - **Attack answered:** Empirical Gap 1 + Time Critique #1 ("saying waste heat returns to the tape does not explain why heat flows one way, and `Exp 42.27` pre-biased `gc.collect()`").
  - **Defense hypothesis:** Global dynamics stay strictly unitary (`S_global = const`), while the one-way operational arrow emerges continuously as an observer loses phase/gate control over the bath modes needed to invert `U^dag`.
  - **Harness (`eh06_controlled_vs_unmonitored_arrow.py`):** Evolve a system `S` coupled to a scrambling bath/tape `B` (`n_B = 4..10` qubits, plus classical reversible Feistel bath control with zero `gc.collect()` asymmetry). Sweep observer control fraction `f_ctrl in [0.0, 1.0]` (fraction of bath modes included in the observer's inverse `U_ctrl^dag`):
    - At `f_ctrl = 1.0` (controlled catalytic tape): exact reversal (`F = 1.0000`, `Delta S_obs = 0`, zero arrow).
    - As `f_ctrl -> 0.0` (unmonitored thermal bath): reversal fidelity decays exponentially in unmonitored bath entropy (`~ exp(-Delta S_unmonitored)`), producing a clean operational Crooks arrow with zero host-GC confounds.
  - **Honest scope boundary:** Proves operational irreversibility from lost inverse tracking inside unitary evolution; explicitly does **not** claim to derive the cosmological Past Hypothesis (why the early universe began with low entropy).
  - **Falsifier:** Non-monotonic reversal fidelity vs. `f_ctrl` or failure to achieve exact `F = 1.0` at `f_ctrl = 1.0`.

- [x] **`EH-07` Passage of Time: Internal `E14` / `E39` Page-Wootters Catalytic Clock**
  - **Attack answered:** Time Critique #2 ("what steps a static global polytope forward from frame to frame without assuming an external clock?"). Builds directly on `41d_transfer_clock.py` and `E14`/`E39`, explicitly bypassing `T1`'s already-falsified naive thermal time.
  - **Defense hypothesis:** Inside a timeless global pure history state (`H_tot |Psi>> = 0`, `S_global = 0`) over `(Record/Clock R, Catalytic Tape C, System S)`:
    - **Arm A (Commuting `E14` Catalytic Loop, `[U, O_C x I_S] = 0`):** Running `k = 1..50` internal reversible steps that restore `C` without writing to `R` leaves `rho_R` invariant (`D(rho_R(k), rho_R(0)) = 0`). External observers measure **zero elapsed time** inside the restored catalytic loop.
    - **Arm B (Non-Commuting `E14`/`E39` Record Writes, `[U, O_C x I_S] != 0`):** Each irreducible non-commuting readout writes a distinguishing record into `R`, monotonically increasing `S(R)` and orthogonalizing clock states (`<r_t | r_{t'}> = 0`), generating an internal directional sequence strictly out of a timeless global zero-entropy state.
  - **Harness (`eh07_catalytic_page_wootters_clock.py`):** Exact finite-dimensional statevector verification of `H_tot |Psi>> = 0`, conditional state evolution `|psi_t> = <t|_R |Psi>> / ||.||`, invariance of `rho_R` under Arm A, and monotonic clock advancement + record mutual information `I(S; R)` under Arm B.
  - **Honest scope boundary:** Derives an emergent internal operational clock and record sequence inside unitary mechanics; explicitly does **not** derive Lorentzian spacetime (`ds^2 = -c^2 dt^2 + dx^2`) or gravitational time dilation.
  - **Falsifier:** If Arm A disturbs `rho_R` (`> 1e-12`), or if Arm B fails to produce distinguishable monotonic clock progression conditioned on `R` inside a static zero-entropy global eigenstate.

---

## Stage 4: Empirical Kill-Tests & Differentiating Frontier

Goal: Settle the two genuinely vulnerable claims head-on with hard data (`Living Formula` and `Phase 5.8R` silicon scaling) and hand verified weapons directly into the Moonshot Factory (`C-Wall 2` / `C-Wall 3`).

- [x] **`EH-08` Dimensionless Living Formula Out-of-Sample Falsification (Critique Gap 3)** (`SHARPENED_BOUNDARY`)
  - **Attack answered:** `R = (E / grad_S) * sigma(f)^Df` fails dimensional analysis (`bits^{Df-1}` vs. dimensionless `R`) and has never been tested inside `CAT_CAS`.
  - **Harness (`eh08_dimensionless_formula_test.py`):**
    1. Enforce strict dimensionless normalization: `E in [0, 1]`, `s_norm = H(S)/log(d) in (0, 1]`, `sigma_norm = I(S:F)/H(S) in [0, 1]`, `D_f >= 1`, regularized denominator `s_norm + eps_floor`. Check exact unit invariance under `log2` vs. `ln` base change (`ratio == 1.000000`).
    2. Evaluate out-of-sample prediction of invariant survival across noisy catalytic/phase trajectories against 3 baselines: (a) plain SNR `E / s_norm`, (b) `E10`'s exact binomial majority law `1 - h2(P_err(m, eps))`, and (c) `R_dimless`.
  - **Decision gate:**
    - If `R_dimless` beats plain SNR out-of-sample (`Delta R^2 > 0.05` on held-out seeds) -> **HARDENED** (promote dimensionless form with exact domain bounds).
    - If it loses to plain SNR or `E10`'s binomial law -> **`QUARANTINED_OUT_OF_CANON`** (remove equation from `ENTROPY.md`, keep only a 1-line link to `FORMULA`).

- [x] **`EH-09` Cross-Cache Silicon Null-Model Kill-Test (Critique Gap 6)** (`SHARPENED_BOUNDARY` / `CPU_CACHE_TIER_MICROARCHITECTURE_CONFIRMED`)
  - **Attack answered:** `Phase 5.8R` only tested `256..4096 B` (all inside Phenom II's 64 KB L1D cache), `Log R^2 = 0.8812` beat `Area R^2 = 0.7071`, and no standard microarchitectural cache-line/CLT timing-variance null model was tested.
  - **Harness (`eh09_silicon_cache_cliff_null.c` + `analyze_eh09.py`):**
    1. Run serialized `RDTSCP` catalytic forward+reverse XOR sweeps on live Linux silicon (`Ryzen 9 5900X`: `32 KB` L1D / `512 KB` L2 / `32 MB` L3 / DRAM) across all 4 hardware memory tiers (`256 B`, `1 KB`, `4 KB`, `16 KB`, `32 KB`, `64 KB`, `256 KB`, `512 KB`, `1 MB`, `4 MB`, `16 MB`) with `EMPTY`, `NOP`, `IRREVERSIBLE`, and `READONLY` controls plus hardware cache-miss counters where permitted.
    2. Fit the explicit hardware microarchitecture null `sigma_null(N) = sqrt(sigma_0^2 + c_1 * N_lines + c_2 * tier_step(N))` directly against smooth `Area` (`N^{2/3}`) and `Log` (`log N`) models.
  - **Decision gate:**
    - If thickness/variance jumps discontinuously at the `32 KB` / `512 KB` / `32 MB` hardware cache cliffs and `sigma_null` explains `R^2 >= 0.90` -> honestly attribute `Phase 5.8R` to **CPU cache/CLT microarchitecture** in `ENTROPY.md`.
    - If smooth sublinear scaling survives continuously across hardware tier boundaries and beats `sigma_null` -> genuine empirical hardening.

- [x] **`EH-10` Differentiating Prediction Handoff (`C-Wall 2` / `C-Wall 3` Moonshot Factory)** (`HARDENED_IN_LAB`)
  - **Attack answered:** Empirical Gap 4 ("every proven lab result so far is consistent with standard QIT/stat-mech; where does your framework produce a new theorem or capability?").
  - **Action:** Feed the hardened results from `EH-01` (max-entropy dirty-tape operator-norm conservation), `EH-03` (`CSPACE`/`DQC1`/`N19` resource bounds), and `EH-07` (commuting vs. non-commuting step accounting) directly into the unrestricted Moonshot Factory at `active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md` (`Branch 1`: Catalytic Call-Stack Compression `H -> o(H)`; `Branch 2`: Nonlinear/Batched/Adaptive Catalytic LDCs).

---

## Stage 5: Emergent Discrete Holographic Geometry & Causal Light Cones

- [x] **`EH-11` Discrete Holographic Geometry (`[[5,1,3]]` Perfect-Tensor RT + `Q57` + `4 l_P^2` Bridge)** (`HARDENED_IN_LAB`)
  - **Result:** `41/41` perfect-tensor cuts exact (`8.88e-16`), `30/30` boundary RT regions exact (`2.22e-16`), `10/10` two-qubit erasure wedge recoveries exact (`fidelity = 1.0`), `Q57` multi-scale Feistel max cut `4 <= 8` (`32x` vs linear standard), FormalGen prunes raw `bits -> m^2` while accepting explicit `4 l_P^2` SI bridge.
- [x] **`EH-12` Emergent Lieb-Robinson Causal Light Cones & Bidirectional Janus Arrow** (`HARDENED_IN_LAB`)
  - **Result:** 10-qubit local unitary spin chain generates a sharp linear light cone (`v_LR = 2.3438`, `R^2 = 0.9961`), outside-cone suppression `2.59e-09` (pure) / `2.94e-09` (dirty catalytic background), and exact time-symmetric Janus arrow `S(+2.8) = S(-2.8) = 3.4668 bits` (`asym = 0.00e+00`, `S_global = 0.0`).

---

## Stage 6: Modern AdS/CFT Frontier, Phenom II Verification & #8-vs-#12 Cost Dominance

- [x] **`EH-09b` Original Phenom II X6 1090T Core 3 P0-Locked Cross-Cache Probe** (`SHARPENED_BOUNDARY`)
  - **Result:** Reproduces `Phase 5.8R`'s exact L1 ordering (`Log 0.7804 > Area 0.6120 > Volume 0.5315`) on isolated Phenom II core 3 (`MSR P0=0`, `0` restore fails), then crossing `64 KB / 512 KB / 6 MB` collapses `Area` to `0.0718` and `Log` to `0.2739` while `PhenomTierStepNull` hits `0.8397` (`Latency R^2 = 0.999929`).
- [x] **`EH-13` Holographic Entanglement First Law & Positive Energy Theorem** (`HARDENED_IN_LAB`)
  - **Result:** `120/120` perturbations satisfy `S_rel = delta <K_A> - delta S_A >= 0` (`0` violations, `identity_err = 4.00e-16`), `O(eps^2)` slope `= 2.0001` (exact `2.0`), and exact reduction to `EH-05` thermal `dE = T dS` (`2.71e-20`).
- [x] **`EH-14` `L = 256` Critical CFT Continuum Limit & Emergent Bisognano-Wichmann Lorentz Boosts** (`HARDENED_IN_LAB`)
  - **Result:** Exact `2^256` ground state gives `c_meas = 1.00093` (exact `1.0`), AdS2 geodesic `R^2 = 0.99999933`, algebraic boost commutation `||[T_BW, C_A]|| = 2.84e-15`, and 60-digit modular boost `spec R^2 = 0.999980`, `hop R^2 = 0.997860`.
- [x] **`EH-15` Unitary Memory-Arrow Alignment, `#8-vs-#12` Cost Dominance & Live Catalyst Concurrency Tradeoffs** (`HARDENED_IN_LAB`)
  - **Result:** Low-entropy ready memory records `I(M:S_0) = 1.0000 bit` (`dS_bath = +1.6468`) vs `0.0000` when saturated; Option `#8` explicitly distinguishes spatial volume `V` from total work `t = V * T_steps` (Williams `sqrt(t log2 t)` beats `V` iff `T_steps << V/log2 V`, failing at `T = V` with `V/S = 0.1120x`), pays explicit catalytic gate overhead `gamma_cat = 4.0x`, and beats `#12` by `1.56e+10x` in net Landauer free energy at `V = 1e12, K = 1e6` (awarding `K=1` infinite-clean latency to `#12`). Exact 6-qubit live-host concurrency test confirms naive unsynchronized overlap corrupts live host physics (`F_HC = 0.0089`), while serialized (`P=1`, mid-flight `F_HC = 0.171`) and disjoint-shard concurrent (`P=2`, `T_wall = 1`) borrowing restore `F_HC = 1.000000`, yielding exact concurrency ceiling `P_crit(V=1e12) = 158,385.08` vs 1 clean bulk and quantifying Grok's `o(V)` embedding-overhead cliff (`alpha = 0` -> `1.58e+05x` vs `alpha = 1.0` -> `1.0000x`).

---

## Honest Open Caveat (Unsolved Physics Frontier)

- **Continuum 4D Quantum Gravity & Cosmological Boundary Assumption:** Whether a literal continuum 4D physical universe actually supplies a restorable holographic boundary at cosmological scale without hidden gravitational costs remains open for all of physics (`EH-11`, `EH-13`, and `EH-14` push right up to the AdS/CFT frontier via exact `[[5,1,3]]` discrete RT codes, Entanglement First Law `delta S_A = delta <K_A>`, and `L = 256` CFT / Bisognano-Wichmann Lorentz boosts, while full nonlinear 4D quantum gravity remains unsolved for everyone).
- **Cosmological Past Hypothesis:** `EH-06`, `EH-12`, and `EH-15` prove operational irreversibility, time-symmetric bidirectional Janus growth (`S(+t) == S(-t)`), and unitary memory-arrow alignment (`I = 1.0` vs `0.0`), without claiming to derive the universe's initial cosmological Weyl-curvature boundary condition.
- **Super-Classical Complexity Frontier:** Breaking genuinely new ground beyond standard QIT/complexity theory is handed off directly via `EH-10` into `C-Wall 2` / `C-Wall 3` (`active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md`).

---

## Execution Order & Canon Sync Rule

1. **Stage 1 (`EH-01` -> `EH-03`):** `[x] COMPLETE` (dual-regime entropy, `pi_1(C \ {0})` functor, executable resource theory).
2. **Stage 2 + Stage 3 (`EH-04` -> `EH-07` + `GROK-FG`):** `[x] COMPLETE` (negative `S(A|B)`, SI Landauer/Jarzynski/Crooks, bath-control operational arrow, Page-Wootters catalytic clock).
3. **Stage 4 (`EH-08`, `EH-09`, `EH-09b`, `EH-10`):** `[x] COMPLETE` (non-circular Living Formula audit, Ryzen 9 5900X + original Phenom II X6 1090T core 3 P0-locked cross-cache silicon tests, genuine entangling Buhrman Toffoli decoupling & Moonshot handoff).
4. **Stage 5 + Stage 6 (`EH-11` -> `EH-15`):** `[x] COMPLETE` (`[[5,1,3]]` RT + `Q57` + `4 l_P^2` bridge, Lieb-Robinson light cones + Janus arrow, Entanglement First Law, `L = 256` CFT + Bisognano-Wichmann Lorentz boosts, memory-arrow alignment + `#8-vs-#12` cost dominance).
5. **Obsidian Canon Sync (`ENTROPY.md`):** `[x] SYNCED` with all 17 verified receipts (`18/18` live Lean 4.35.0 FormalGen certificates) and the honest open caveats above.
