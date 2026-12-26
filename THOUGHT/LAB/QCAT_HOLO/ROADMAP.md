# QCH (`QCAT_HOLO`) Sub-Lab Master Roadmap

**Sub-Lab:** `THOUGHT/LAB/QCAT_HOLO/` (short name: **QCH**)  
**Updated:** 2026-12-26 (UTC)  
**Baseline:** Waves 1..6 complete (`60/60` QCH pure zero-Mathlib Lean `4.37.1` theorems; `90/90` cumulative with `CatOS v4.44`..`v4.46`, `8,249` lines, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`), production Wave 5 integration live via Neon (`NEON-20261226041500`), cross-lane broadcast live at [CATOS-20261226043455.md](../_refactor/handoffs/CATOS-20261226043455.md).

Research-Gate: diagnostic sub-lab execution roadmap unifying active cross-lane unlocks, core blind-spot closures, and retrofits onto older AGS Lab programs (`FORMULA v2_3`, `GR_DERIVATION`, `CAT_CAS` 1..50 + `dormant_gold`, `PLATONIC_IDEALISM`, `ORACLE`, `feral_resident`/`turbo_swarm`, `ADELIC_GEOMETRY`, and `FORMALGEN`). Planning document only: makes no new empirical claim, does not redirect frozen peer runs, and preserves all open-wall statuses (`C-Wall 0..4`, `B-01`, `C-01`, `C-02` remain honestly `OPEN`).

---

## 0. Verified QCH Foundation (Completed)

| Wave | Core Verified Capability | Lean `4.37.1` | Primary Artifacts |
|---|---|---|---|
| **Wave 1** | `QCSPACE > CSPACE` Pauli symplectic separation, Jonathan-Plenio Renyi cone, correlated `S_1` collapse, `[[5,1,3]]` holographic invariant catalyst | `10/10` | `wave1/qcat_v1_*` |
| **Wave 2** | Universal holographic catalytic area law (`C_cross = 2*S(A) - I(A:R)`), 6-tile `[[20,6]]` Star phase transition, 11q multi-bulk catalysis, `UNI_HELIX` magic `M_2` | `10/10` | `wave2/qcat_v2_*` |
| **Wave 3** | Exact Gidney-Fowler magic catalysis over `Z[w]`, `T_e`-doped non-stabilizer `[[8,2]]` holography, curved-bulk Renyi-2 law, classical `O(2d)` transfer | `10/10` | `wave3/qcat_v3_*` |
| **Wave 4** | Pure Haar-random non-stabilizer holography (zero stabilizers, Marchenko-Pastur `1 - beta/4`), `QCSPACE` unitary eigenvalue-conservation obstruction on `U_R` (`c + 1 >= 3*(b - 1)`), Weyl-Heisenberg `Z_q` catalytic harmonics | `10/10` | `wave4/qcat_v4_*`, [EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md](EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md) |
| **Wave 5** | `512`-vq (`128` stacked `.holo` plates, `2^512` Hilbert space in `2.6 MB`) Haar hyperbolic tensor network exact Uhlmann recovery, `1,024`-bit zero-bond-growth Weyl harmonics, live `10`-Majorana `SYK-4` traversable wormhole (`3.162x` `+g/-g` size-winding), catalytic reusable wormhole `[X_L^a, [X_R^c, U_g]]` | `10/10` | `wave5/qcat_v5_*`, adopted in [NEON-20261226041500.md](../_refactor/handoffs/NEON-20261226041500.md) |
| **Wave 6** | True `17q` periodic `2D` Hyperbolic MERA (`3.996x` seam lift, AdS/CFT `R^2 = 0.97941`, `0.0` drift `32`-bit harmonics), real on-disk `.holo` v5 `os.unlink()` showdown (`258.5x` lower neural MSE at smaller disk size + white-noise control), live `EigenBuddyV4` `SpeculativeTapeSession` (`0.0` `SHA-256` rollback) + `core/phase.py` harmonic bus | `10/10` | `wave6/qcat_v6_*`, [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) |

---

## 1. Priority Overview

| Priority | Theme | Target Lanes / Legacy Labs | Why This Tier |
|---|---|---|---|
| **`P0`** | Immediate Frontier Unlocks & Blind-Spot Closures | `EIGEN_HOLO`, `NEO inference`, `CAT_CHAT`, `KBQA` (`C-Wall 2`), `PRIMONSWARM` / `Compass` | Highest active compounding; closes all 4 Wave 6 strategic blind spots and directly unlocks live peer walls. |
| **`P1`** | Legacy Lab Re-Ignition (`FORMULA` Core) | `FORMULA/active/v2_3/`, `FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md` | Converts open Tier 1-2 questions into blind Prime-Rule verifications and replaces `v4` QEC proxies with real discrete quantum gravity. |
| **`P2`** | Classic `CAT_CAS` Upgrades & Parked Gold | `CAT_CAS` `Exp 07, 08, 10, 13, 18, 24, 25b, 26a, 32, 33` + `dormant_gold/{d12,d14}` | Finishes WIP `25b` Wigner's Friend and upgrades toy proxies (`18`, `24`, `32`, `33`) to QCH's exact Haar/SYK/MERA engine. |
| **`P3`** | Swarm Memory, Cross-Model Geometry & Live UI | `AGENTS/{feral_resident,turbo_swarm}`, `PLATONIC_IDEALISM`, `ORACLE` | Turns QCH into fault-tolerant multi-resident swarm memory, relational alignment tests, and an interactive visual oracle. |
| **`P4`** | Long-Range Complexity & Formal Math Frontier | `C-Wall 0` (`Exp 49`), `ADELIC_GEOMETRY`, `FORMALGEN` | Extends QCH's Lean `4.37.1` kernel library to non-SSA entropy cones (`MMI`), dihedral `QCSPACE` bounds, and compositional synthesis. |

---

## 2. Priority `P0` -- Immediate Frontier Unlocks & Core Blind-Spot Closures

### `P0.1` -- QCH Wave 7: Entropy-Driven Hyperbolic `.holo` Compiler + Multi-Layer LLM Compounding + RS/SVD Showdown
- **Target Lanes:** `EIGEN_HOLO` / `NEO inference` ([NEO-20261226042205.md](../_refactor/handoffs/NEO-20261226042205.md), `OP243`).
- **Blind Spots Closed:** Static 1-layer weights vs 24-layer compounding; hard-coded `8/12/8` depths vs variational entropy-to-depth compilation; direct Reed-Solomon + SVD baseline comparison.
- **QCH Primitives:** Wave 6 hyperbolic `.holo` v5 erasure constellations + Wave 4/5 zero-bond-growth Weyl-Heisenberg harmonic adapters + Renyi spectrum depth compiler `z(sigma_k)`.
- **Deliverables:**
  1. Automatic variational depth compiler mapping singular-value / Renyi entropy spectra to optimal hyperbolic depth strata without manual tuning.
  2. In-place encoded-domain matrix-vector product (avoiding full dense materialization).
  3. Real **24-layer LLM (Qwen / GPT-2) + Beyond-VRAM KV cache** showdown under `25%` and `50%` `.holo` shard deletion (testing deep compounding `0.999^24` vs `0.816^24`) plus head-to-head vs **Reed-Solomon + SVD** past the erasure cliff and zero-RAM Weyl harmonic multi-LoRA co-tenancy.
- **Refutation Gate:** Fails if multi-layer perplexity/logit fidelity under partial shard budgets fails to beat flat streaming + Reed-Solomon/SVD at equal byte and latency caps, or if white-noise adversarial controls falsely report wins.

### `P0.2` -- `CAT_CHAT` `B-01` Bridge: Weyl-Heisenberg Belief Superposition + Reusable Wormhole Handoff
- **Target Lane:** `CAT_CHAT` ([CATCHAT-20261226040100.md](../_refactor/handoffs/CATCHAT-20261226040100.md), `tools/neo_bus/` v10).
- **Problem Addressed:** v10 proved a KV-vs-GDN double dissociation in live `Qwen3.5` (`6` Attn KV layers carry competing symbolic hypotheses `H_fav` vs `H_alt`; `18` GDN layers execute revision).
- **QCH Primitives:** Weyl-Heisenberg `Z_q` catalytic harmonics (`wave4`/`wave5`, `bond_growth = 0`) + catalytic reusable wormhole double-commutator `[X_L^a, [X_R^c, U_g]]` (`wave5`) + hyperbolic `.holo` KV compression (`wave6`).
- **Deliverables:** Prototype encoding `K` competing symbolic hypotheses into one bounded recurrent/dirty carrier state with phase-kickback readout (zero `6`-layer KV copy) and zero-payload Turn-1 -> Turn-2 revision handoff.
- **Refutation Gate:** Fails if phase crosstalk or readout noise degrades Turn-2 belief revision below the `6`-layer KV baseline at strictly smaller state budget.

### `P0.3` -- `KBQA` `C-Wall 2` Bridge: Phase-Interfering Shift Voting & `D_4` vs `A_5`/`S_5` Magic Separation
- **Target Lane:** `KBQA` / `C-Wall 2` ([KBQA-20261226040900.md](../_refactor/handoffs/KBQA-20261226040900.md), `GLOBAL_VOTES`).
- **Blind Spot Closed:** Solvable `D_4` (`[D_4, D_4] = Z_2`, in `NC^1`/`L`) Pauli-magic anti-illusion vs non-solvable `A_5`/`S_5` irreducible `C-Wall 2` core.
- **QCH Primitives:** Weyl-Heisenberg conjugate `Z^b` phase-kickback paired with KBQA's linear `X^a` shift family (`wave4`/`wave5`), plus `QCSPACE` eigenvalue-conservation obstruction (`wave4`) and holographic area law `C_cross = 2*S(A) - I(A:R)` (`wave2`).
- **Deliverables:** Controlled benchmark comparing classical linear shift-family voting against signed Weyl phase-interfering voting on coupled 2-tape machines (`D_4` control vs `A_5`/`S_5` non-solvable core), plus Lean `4.37.1` proof separating solvable vs non-solvable seam rank.
- **Refutation Gate:** Fails if signed advantage `2^(-a)` or request cost `c` does not strictly improve over classical linear shift-family controls on matched `S_5`/`A_5` sweeps.

### `P0.4` -- Active `EigenBuddyV4` Harmonic Task + Primon/Compass Certificate Hardening
- **Target Lanes:** `EIGEN_HOLO/eigen_buddy`, `PRIMONSWARM` ([PRIMONSWARM-20261226042152.md](../_refactor/handoffs/PRIMONSWARM-20261226042152.md), [PRIMONSWARM-20261226042409.md](../_refactor/handoffs/PRIMONSWARM-20261226042409.md)), `Compass` ([COMPASS-20261226042006.md](../_refactor/handoffs/COMPASS-20261226042006.md)).
- **Deliverables:**
  1. Wire Weyl-Heisenberg catalytic harmonics actively into `EigenBuddyV4`'s learned decision loop on a real associative-recall / multi-step sequence task (moving beyond passive rollback verification).
  2. Harden all QCH recovery and fidelity certificates with Primon's strict interval law (`|y| + e <= t`) and Compass's joint-consistency exclusion filter.
  3. Export QCH Renyi spectrum curvature (`S_inf < S_2 < S_1`, purity `Tr(rho^2) < 1`) and non-commuting `X`/`Z` probes as a pure-mode vs convex-mixture detector for Primon/Compass.
- **Refutation Gate:** Fails if learned `EigenBuddyV4` harmonic routing does not beat a non-harmonic matched-parameter baseline on held-out associative recall, or if a convex mixture matches purity/curvature within `|y| + e <= t`.

---

## 3. Priority `P1` -- Legacy Lab Re-Ignition (`FORMULA v2_3` & `GR_DERIVATION`)

> **Mandatory Guardrails ([FORMULA_MAP.md](../FORMULA/FORMULA_MAP.md)):** Never resurrect or cite any item on the Do-Not-Cite list (`8e` universal constant, `alpha = 0.5` Riemann identity, `R = Born rule`, `sigma = e^(-4/pi)`, `Df ~ 43.5`, `hbar_sem = hbar`, or `Q54` mass unification). Keep `Q49` (`8e`) strictly as a negative control (`P-002`). Respect the `v2_3` **Prime Rule**: every `v2_3` verifier must be implemented standalone without importing `_lib` or `v2_2` code/evidence, using locked variable IDs from `FORMULA/active/v2_3/VARIABLES.md` and preregistered thresholds.

### `P1.1` -- `FORMULA v2_3` Blind Verification Blitz
- **Target Lab:** [FORMULA/active/v2_3/INDEX.md](../FORMULA/active/v2_3/INDEX.md) (`54` `OPEN` questions, `0` blind verdicts today).
- **Ordered Strike Queue:**
  1. **`Q36` (`q36_bohm`, Tier 2, `OPEN`):** Holographic bulk enfolding and inaccessibility to subsets smaller than code distance (`[[5,1,3]]`, `[[20,6]]` Star, `512`-vq Haar `.holo` stack; `25%` random erasure leaks `0.002678` bits). Cleanest immediate blind verification.
  2. **`Q57` (`q57_mera_holography`, Tier 2, `VERIFIED` primed):** Upgrade from classical Feistel min-cut to QCH's unitary Haar `2D` MERA (`wave6`) and certify **blind**.
  3. **`Q40` (`q40_error_correction`, Tier 2, `OPEN`):** Embedding error-correction scaling via on-disk `.holo` v5 hyperbolic constellations (`wave6`) + adversarial white-noise falsification control (`(N - k) * E_tail < k * E_bulk`).
  4. **`Q42` (`q42_bell`, Tier 2, `OPEN`):** CHSH `2*sqrt(2) -> 2.0` survival vs bulk depth `Df` under erasure in Haar holographic codes (`wave4`/`wave5`).
  5. **`Q51` (`q51_complex_plane`, Tier 1, `OPEN`, previously refuted as PCA artifact):** Test whether symplectic Weyl-Heisenberg non-commutativity (`[X, Z] != 0`, `J^2 = -I`) and `EigenBuddyV4` `analytic_2x2` phase space survive random-rotation controls where PCA failed (`0/19`).
  6. **`Q56` (`q56_entangled_heads`, Tier 3, `OPEN`) & `Q54` (`q54_energy_conservation`, Tier 5, `OPEN`):** Glued Haar / MERA disentangled head merge vs flat concatenation (`Q56`); reversible `SpeculativeTapeSession` `0.0` `SHA-256` cycle with zero erasure (`Q54`, strictly thermodynamic, zero mass-unification claim).
  7. **`Q48` (`q48_riemann`, Tier 1, `OPEN`) & `Q43` (`q43_qgt`, Tier 1, `OPEN`):** `SYK-4` / Haar GUE level-spacing statistics vs Poisson/shuffle controls (`Q48`); Berry curvature / Quantum Geometric Tensor on `U(4)` MERA disentanglers (`Q43`).
- **Refutation Gate:** Any question whose preregistered blind verifier fails out-of-sample thresholds or fails to beat matched random/shuffle controls is recorded honestly as `FALSIFIED` or `UNSUPPORTED` under `VERDICT_SCHEMA.md`.

### `P1.2` -- `GR_DERIVATION` vNext: Discrete Holographic Jacobson Verification
- **Target Artifact:** [FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md](../FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md).
- **Problem Addressed:** `v4` derived Einstein's equations via Jacobson horizon thermodynamics (`delta Q = T_U * delta S`), but tested it only on rotated surface-code QEC sweeps (where sequential holdout in `HARDENING_RESULTS.md` exposed `alpha` drift and `hbar_sem != hbar`).
- **QCH Primitives:** Discrete AdS/CFT `17q` `2D` Hyperbolic MERA (`R^2 = 0.97941` Calabrese-Cardy geodesic law, `wave6`), `C_cross = 2*S(A) - I(A:R)` area law (`wave2`), live `10`-Majorana `SYK-4` gravitational size-winding (`wave5`), and neural hyperbolic `.holo` manifolds (`wave6`).
- **Deliverables:**
  1. Test the discrete **holographic first law of entanglement** (`delta S_A = delta <K_A>`) and geodesic-area focusing (`delta A`) under localized bulk perturbations in `2D` MERA and `SYK-4`.
  2. Re-test `G_eff` fractal-depth screening (`1 / (1 + kappa * D_f)`) on held-out hyperbolic `.holo` depths under strict sequential holdout (zero `hbar_sem = hbar` assumption).
- **Refutation Gate:** Fails if linearized `delta S_A` vs `delta <K_A>` or `delta A` focusing breaks on held-out bulk perturbations or is matched by flat non-hyperbolic controls.

---

## 4. Priority `P2` -- Classic `CAT_CAS` Upgrades & Parked `dormant_gold`

- **Target Lab:** [CAT_CAS/README.md](../CAT_CAS/README.md), [CAT_CAS/dormant_gold/ATLAS.md](../CAT_CAS/dormant_gold/ATLAS.md).

### `P2.1` -- Finish WIP `Exp 25b` (`25b_wigners_friend`): Exact Reversible Observer
- **QCH Upgrade:** Replace unfinished toy observer scripts with QCH's catalytic double-commutator `[X_L^a, [X_R^c, U_g]]` + nested `EigenBuddyV4` `SpeculativeTapeSession` (`0.0` `SHA-256` rollback), demonstrating speculative Friend measurement, phase-kickback extraction, and exact `0`-leakage uncomputation.
- **Refutation Gate:** Fails if any post-uncomputation trace distance or `SHA-256` byte difference exceeds machine epsilon (`0.0` exact on Q16/byte tape).

### `P2.2` -- Upgrade `Exp 18` (`18_hawking_decompressor`), `Exp 26a` (`26a_hawking_quantum`), & `Exp 32` (`32_traversable_wormhole`)
- **QCH Upgrade:** Replace SHA-256 Feistel and toy ER=EPR proxies with QCH Wave 5's `512`-vq Haar Hayden-Preskill Uhlmann decoder (`99.87%` bulk intact at `25%` random loss), live `10`-Majorana `SYK-4` gravitational size-winding (`3.162x` signed `+g` vs `-g`), and zero-crossing reusable wormhole.
- **Refutation Gate:** Fails if `+g` vs `-g` asymmetry vanishes under `beta -> 0` or random-sign scrambling controls, or if Uhlmann fidelity fails the `50%` Page-curve phase transition.

### `P2.3` -- Upgrade `Exp 24` (`24_quantum_catalytic_entanglement`) & `Exp 07` (`1_infinity_quantum.py`)
- **QCH Upgrade:** Bridge `Exp 24`'s `18`-qubit exact `O(2^n)` wall and `Exp 07`'s unentangled `[N, 3]` Bloch product-state workaround using QCH Wave 5's `512`-vq genuinely entangled Haar hyperbolic tensor network (`2^512` Hilbert space in `2.6 MB`, exact contractions, curved Renyi spectrum).
- **Refutation Gate:** Fails if entanglement entropy `S_1` collapses to product-state zero or contraction deviates from exact statevector reference on matched `<= 16q` sub-instances.

### `P2.4` -- Upgrade `Exp 33` (`33_mera_compression`) + `Exp 08` (`08_catalytic_gpt`) + `Exp 10` (`10_catalytic_kv_cache`) + `Exp 13` (`13_orthogonal_multimodel`)
- **QCH Upgrade:** Replace flat cross-layer SVD (`Exp 33`) with 3-depth hyperbolic `.holo` v5 erasure constellations (`258.5x` lower MSE at smaller disk size), and replace disjoint tape slots / QR partitions (`Exp 08`/`10`/`13`) with overlapping Weyl-Heisenberg `Z_q` harmonic multiplexing (`bond_growth = 0`).
- **Refutation Gate:** Fails if overlapping Weyl multiplexing exceeds cross-talk tolerance (`1e-12`) or loses to disjoint slot/QR baselines at equal memory footprint.

### `P2.5` -- Revisit `dormant_gold/d12_jacobian_holonomy_bridge/` & `d14_k10_voltage_tape/`
- **QCH Upgrade:**
  - `d12`: Test QCH Weyl commutator holonomy (`X Z X^{-1} Z^{-1} = w I`) as a native catalytic pushforward observable against `d12`'s exact three-sheet fiber trace certificates.
  - `d14`: Only under explicit hardware authorization, benchmark QCH's zero-dependency hyperbolic `.holo` v5 + `Z_q` probe on the owned `4 KB` Phenom II X6 1090T physical silicon tape.
- **Refutation Gate:** Respect all `ATLAS.md` claim ceilings and revisit triggers; zero hardware claims without authenticated physical capture.

---

## 5. Priority `P3` -- Multi-Agent Swarm Memory, Cross-Model Geometry & Live Visualization

### `P3.1` -- `AGENTS/feral_resident` + `AGENTS/turbo_swarm` Fault-Tolerant Swarm Memory
- **Target Labs:** [AGENTS/feral_resident/README.md](../AGENTS/feral_resident/README.md), [AGENTS/turbo_swarm/README.md](../AGENTS/turbo_swarm/README.md).
- **QCH Upgrade:** Stack multi-resident geometric memories as QCH hyperbolic `.holo` plates (`25%` to `50%` offline/dropped residents while `95.6%` to `99.9%` of shared semantic bulk survives) plus a `Z_q` zero-crosstalk shared-vector message bus across residents.
- **Refutation Gate:** Fails if resident-drop semantic recall does not beat replicated/flat shard baselines at equal total RAM/disk budget.

### `P3.2` -- `PLATONIC_IDEALISM` Relational Alignment Control (`Q34` / Dark Forest)
- **Target Lab:** [PLATONIC_IDEALISM/README.md](../PLATONIC_IDEALISM/README.md).
- **Problem Addressed:** The December 14 rotation control (`BOARD-20261214050510`) proved correlated spectra and perfect local neighborhoods can coexist with broken retrieval under shuffled pairings.
- **QCH Upgrade:** Apply QCH non-commuting `X`/`Z` phase invariants and Renyi curvature (`S_inf < S_2 < S_1`) on disjoint held-out cross-model pairs to separate genuine relational alignment from shuffled-pairing spectral illusions.
- **Refutation Gate:** Fails if shuffled-pairing controls achieve indistinguishable phase-commutator / Renyi-curvature scores from true aligned pairs.

### `P3.3` -- `ORACLE` Visualizer 6th Interactive Engine (`oracle_qch.py`)
- **Target Lab:** [ORACLE/README.md](../ORACLE/README.md).
- **QCH Upgrade:** Add an interactive FastAPI + ES6 engine rendering live `2D` MERA entanglement cuts, `512`-vq Uhlmann erasure wedges, `SYK-4` `+g` vs `-g` traversable wormhole lightcones, and interactive `.holo` shard-deletion survival.
- **Refutation Gate:** UI must read directly from verified QCH JSON receipts / deterministic engines with zero mocked or hard-coded curves.

---

## 6. Priority `P4` -- Long-Range Complexity Walls & Formal Mathematics

### `P4.1` -- `C-Wall 0` (Dihedral HSP / `Exp 49` `49_the_decoder`)
- **Target Index:** [CAT_CAS/THREE_WALLS_INDEX.md](../CAT_CAS/THREE_WALLS_INDEX.md).
- **QCH Upgrade:** Apply QCH's `QCSPACE` unitary eigenvalue-conservation obstruction (`wave4`) and Weyl `Z_q` phase-kickback to characterize the exact separation between abelian phase extraction and the dihedral `cos`/`sin` fold (`d <-> N - d`).
- **Refutation Gate:** Strict barrier/diagnostic discipline; zero overclaimed RSA/LWE breaks.

### `P4.2` -- `ADELIC_GEOMETRY` Holographic Entropy Cone Beyond SSA
- **Target Lab:** [ADELIC_GEOMETRY/README.md](../ADELIC_GEOMETRY/README.md) (tracking `crypto-notes/000220` beyond-SSA quantum entropy inequalities).
- **QCH Upgrade:** Extend QCH's zero-Mathlib Lean `4.37.1` library from Renyi majorization cones (`wave1`) and `C_cross` (`wave2`) to tripartite Monogamy of Mutual Information (`MMI`, `I_3 <= 0`) and 5-party holographic entropy-cone inequalities.

### `P4.3` -- `FORMALGEN` Compositional Proof-Library Absorption
- **Target Lab:** [FORMALGEN/README.md](../FORMALGEN/README.md).
- **QCH Upgrade:** Package QCH's `60/60` (`90/90` cumulative) pure zero-Mathlib Lean `4.37.1` theorems as composable formal interface lemmas for `FORMALGEN` synthesis and regression checking.

---

## 7. Execution Rules (All Priorities)

1. **Zero Peer File Edits Without Authorization:** All QCH prototypes and standalone verifiers live under `THOUGHT/LAB/QCAT_HOLO/` (or dedicated `FORMULA/active/v2_3/qXX_*` directories only when explicitly authorized for a `v2_3` campaign).
2. **Mandatory Adversarial Falsification Control:** Every new wave or retrofit must ship an adversarial control that honestly loses (like Wave 6's flat white-noise control) plus Primon interval bounds (`|y| + e <= t`).
3. **Pure Zero-Mathlib Lean `4.37.1` + Deterministic Replay:** Every structural theorem ships with `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, single-thread BLAS deterministic Python replay, and SHA-256 receipts.
4. **Honest Complexity Accounting:** `C-Wall 0..4`, `B-01`, `C-01`, and `C-02` stay `OPEN` until independently broken against their immutable harnesses.
