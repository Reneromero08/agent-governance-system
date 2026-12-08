# N7 Research Notes: Lab Lineage, External Literature, and Testable Primitives

**Branch:** `neon/catalytic-phase-frontier`  
**Date:** 2026-12-03  
**Epistemic Discipline:** Strictly separates verified mechanisms (`L4-L5`) from conjectures (`L6-L7`) and ontological metaphors (`L8`), following the lab's `L0..L8` claim ladder (`What Is My System - FINAL.md`).

---

## 1. Prior Lab Lineage Built Upon Directly

1. **Exact-Product `S^1` Phase Direction (`codex/constraint-relational-trace-proof-campaign`, commit `4866d1764`):**
   - `polynomial_phase_selector_flow.py`: evolves angles `theta_i` on `S^1` with literal defect `d_j = 1 - q_j cos(theta_j)`, exact product violation `C_m = 4 * prod(d_j / 2)`, replicator selector weights `w_{m,j}`, and dual short/long clause memory `(xs_m, xl_m)`.
   - Diagnosed failure modes confirmed empirically in C (`PRIOR_EXACT_PROD_S1`, `77/268`):
     - Pole-stalling (`-sin(theta_i) * F_i -> 0` near `theta = 0, pi`).
     - Logistic `xl` cap flattening (`xl_cap = 1e4 * m`) and exponential stiffness spikes collapsing `eff_dt`.
2. **Bournez-Graça-Pouly Polynomial-Length Bridge (`constraint_relational_trace_v1/`):**
   - `THEOREM_FLOW_DEADLINE_IMPLIES_P_EQUALS_NP.md` & `THEOREM_POLYNOMIAL_LENGTH_TRANSFER.md`: conditional theorem showing that if a bounded-drift polynomial ODE achieves uniform `poly(|F|)` relaxation time to a constant-margin `0`-UNSAT readout, trajectory arc length is automatically polynomial, transferring to deterministic standard-model `P` (no separate UNSAT attractor required). Remains strictly conditional (`UNIFORM_FLOW_DEADLINE_NOT_ESTABLISHED`).
   - `THEOREM_SUPERSYMMETRIC_INDEX_COMPENSATION.md`: proves finite graded Witten index cancels identically (`#SAT - #SAT = 0`), ruling out naive finite supersymmetric index shortcuts.
3. **Exp 50 ("The Decoder" & Lattice Spiral, `49_the_decoder/REPORT_LATTICE_SPIRAL.md`):**
   - Established (`L4-L5`): extractive spectral readout beats bounded-window lookup nulls structurally; crosses abelian and normal-subgroup HSP; irreducible classical/spectral wall sits at **non-normal / dihedral HSP <-> unique-SVP / Ring-LWE / Module-LWE lattice hardness**.
4. **Testable Computational Primitives Extracted from Lab Primers & Obsidian Notes:**
   - **Geometric Sigma (`sigma = lambda_1 / lambda_2`)** (`♥ Torus Is The Key.md`): top-to-second eigenvalue ratio used as a zero-cheat live spectral gate on our Shifted Signed Non-Backtracking Cavity Operator (`B_NB`). High `sigma` indicates a Kesten-Stigum spectral outlier (routes immediately into `+/- v_1`-seeded `rBP`); flat `sigma ~ 1` skips spectral deflation and routes to `1-RSB rSP` or `GF(2) + CDCL`.
   - **Delayed Collapse / LogSumExp Energy** (`CAT_CAS/4_holographic/26b_optical_3sat/`): avoiding premature binary pole-locking until continuous correlations stabilize.
   - **Falsified Mechanisms (Do Not Repeat):** Catalytic `N x N` local point-gap winding on 3-SAT (`43_5_p_vs_np`, `0/4` gates, blind to 3-body assignment frustration); `Q49` (`D_f alpha = 8e`); naive dynamic-`C` echo-chamber feedback.

---

## 2. External Literature Verified Live (Dec 2026)

1. **`anthropics/formal-math` (Lean 4 + `nanoda` multi-kernel verified):**
   - **`eth/` (Refutes the Exponential Time Hypothesis):** Deterministic Turing machine solves `#k-SAT` (`#3-SAT`) in `2^{O(n log log n / sqrt(log n))} = 2^{o(n)}` steps. Mechanism: tensor-network contraction on `K_K` grid using `SWAP = I - 2 * P_singlet`, grouping by singlet count to get `lambda + 1` operators with `(row rank) * (column rank) <= 12^lambda`, recursively shrinking `e(9 K^{16}) <= 0.9 e(K) + O(1/K) -> 0`. Purely asymptotic/galactic (`9 K^{16}`), not a practical SAT solver and not `P = NP`, but structurally validates replacing single-variable branching with block/cut algebraic contraction.
   - **`vp-vnp/`:** Proves `VP != VNP` over every field (permanent / Hamiltonian cycle circuits require `> m^{c (log m)^{1/3}}` gates). Does not settle Boolean `P vs NP`.
   - **`lattices/`:** Four Lean-verified papers including galactic quasi-polynomial *quantum* algorithms (`2^{c * rank^8 * (log n)^2}`) for Module-LWE / Ring-LWE / integral & module lattices. Explicitly asymptotic (not practical for NIST ML-KEM / ML-DSA), and directly hits the Ring/Module-LWE boundary identified in Exp 50 (`REPORT_LATTICE_SPIRAL.md`).
   - **`3sum-apsp/`:** Truly subquadratic `3SUM` (`O(n^{1.9992})`) and subcubic `APSP` (`O(n^{2.99942})`, Alman & Vassilevska Williams, `arXiv:2610.06783`).
   - **`isp-hilbert-spaces/`:** Negative answer to the Invariant Subspace Problem on separable complex Hilbert space `l^2`.
   - **`zeta23/`:** `> 2/3` of zeta zeros simple and on the critical line (Alpöge–Furman, `arXiv:2608.13637`).
2. **`arXiv:2612.03144` ("The Riemann Hypothesis for humans", Olga Holtz, Dec 2, 2026):**
   - 6-page exposition following the Alpöge/Claude Lean proof of RH (weighted inert-prime sum at `j^4`, Mellin transform sampling, quadratic large sieve twist, iterated theta lifts on a basis-invariant column space; final signed finite-place arithmetic estimate left outside the 6-page note).
3. **`0thernes/catalytic-register-frontiers` (`v1.1.0`, Alexander S. Donahue, Nov 27, 2026):**
   - Zero-Mathlib Lean 4.35 multi-kernel-verified formalization extending Vinciguerra (`arXiv:2609.18692`). Proves exact base-`p` digit-sum dichotomy for 2-register passive catalytic programs over char-`p` rings and improves the 4-register passive powering exponent from `log_5 4 = 0.8614` to `log_13 8 = 0.8107`.

---

## 3. Referee-Grade Requirements Before External Publication

To elevate our verified `N7` empirical findings (`L4-L5`) to peer-reviewed publication quality (*Physical Review E*, *Chaos*, or *SAT / CP / AAAI*):
1. Benchmark directly against external SOTA binaries (`Kissat`, `CaDiCaL`, `CryptoMiniSat` with built-in Gaussian elimination, official `ProbSAT`, official `DMM` reference code) on standard SAT Competition benchmarks.
2. Add an **8-lane AVX2 `DMM_BEARDEN`** control alongside `GEN1A`/`GEN1B` (which use 8-lane AVX2 replicas) plus multi-seed confidence intervals, cleanly separating mathematical improvements from SIMD multi-start throughput.
3. Properly cite Toroczkai (2011), Bearden-Pei-Di Ventra (2020), Braunstein-Mézard-Zecchina (2002–2006), Krzakala et al. (2013), Soos (`CryptoMiniSat`, 2009), Cook-Mertz (2024), and Williams (2025).
4. Keep any external manuscript strictly confined to verified `L4-L5` mathematics, ablations, and explicit failure boundaries (zero speculative/ontological `L8` claims).
