# RIEMANN HYPOTHESIS COMPRESSION (HOLTZ `arXiv:2612.03144`)

- **Location:** `THOUGHT/LAB/CAT_CAS/active/riemann_holtz_2612/`
- **Date:** 2026-12-08
- **FRAME:** exploration
- **CARRIER:** catalytic_tape
- **Source Paper:** Olga Holtz (UC Berkeley), *"The Riemann Hypothesis for humans"*, `arXiv:2612.03144v1` (2026-12-02, 6 pp., `math.NT`; PDF SHA-256 `cc52385651353778acc526edd33bfad1943b1b43c2a19d4a2696fbf4c81eccc0`).
- **Paper Digest:** `ARXIV_2612_03144_NOTES.md`

---

### Phase geometry and finite observations

[Read the continuation of Raúl’s December 19 discussion](PHASE_BALANCE.md).
It links the four complex maps to the actual EH-02 winding test, reconstructs
the two finite Weil matrices and gives a pair invisible to both. These controls
do not change the status of estimate (A) or the existing evidence chain.

[December 19 source decisions and private archive recovery](PHASE_HISTORY.md) cover all 62 exchanges and both editions of the figures.

[Observer geometry](OBSERVER_GEOMETRY.md) · [Interactive probe](observer.html) · [Costs and replay](observer_geometry.json)

[Persistent research goal](observer_minimum/GOAL.md) · [Minimum observer state, recovery cost and results](observer_minimum/CONCLUSION.md)
[Read-only input and QEMU tradeoff](observer_minimum/READONLY.md)

## 1. Purpose & FormalGen Graph Role

This track ingests Olga Holtz's 6-page human-readable compression of the Alpoge/Claude/Sernau Lean proof of the Riemann Hypothesis (`arXiv:2612.03144`) into the live FormalGen graph as a 4-stage executable, Lean 4.35.0-certified compositional chain (`rh01 -> rh02 -> rh03 -> rh04`) that **wires directly into `entropy_hardening/eh02_zero_puncture_functor.mechanism.json`**, pulling `EH-02` (`pi_1(C \ {0}) = Z`) out of isolation into a 5-stage cross-directory certified chain.

### Provenance Discipline (Honest Boundary)
Holtz's 6-page paper intentionally separates **4 self-contained derived reductions** (classical pre-Nov-2026 analysis, quadratic large sieve, Landau's theorem, and basis-invariant adelic volume comparison) from **1 external finite-place arithmetic estimate `(A)`** on iterated theta lifts (referencing Alpoge `[1]` and Sernau's Lean 4 artifact `grh-lean` commit `72fead1` `[6]`). Our FormalGen mechanisms mirror that exact split:
- **Derived (`4` morphisms):** `rh01.adelic_volume_comparison` (`Lemma 4.1` + `Prop 5.1`), `rh02.fourth_power_mellin_quadrature` (`Lemma 2.1`), `rh03.heath_brown_quadratic_twist` (`Lemma 3.1`), `rh04.landau_rh_to_eh02_bridge` (`Theorem 1.1` -> `EH-02`).
- **Assumed (`1` morphism):** `rh01.finite_place_theta_estimate_A` (Estimate `(A)` / `Corollary 5.2`, explicitly tagged `"assumed"` inside this local verification suite because the full 17M-line Lean finite-place arithmetic proof lives externally in `[1]`/`[6]`).
- **Lean 4.35.0 scope:** FormalGen Lean 4.35.0 certificates verify categorical interface matching, dimensional hygiene, and domain-bound feasibility across `rh01..rh04 -> eh02`; they do not re-verify Sernau's external `grh-lean` proof from scratch.

---

## 2. Compositional Pipeline (`rh01 -> rh02 -> rh03 -> rh04 -> eh02`)

| Stage | Script & Mechanism | Holtz Result Verified | Provenance | Upstream Receipt |
|---|---|---|---|---|
| `RH-01` | `rh01_theta_volume_and_cutoffs.py` + `.mechanism.json` | `Lemma 4.1` (exact two-cutoff cancellation at `Q=18480`, `d=9239`) + `Prop 5.1` (basis-invariant adelic height `H(W)` & `G(W) <= H(W)/n + K_inf`) + external Estimate `(A)` | `derived` + `assumed` | root |
| `RH-02` | `rh02_fourth_power_mellin_quadrature.py` + `.mechanism.json` | `Lemma 2.1` (fourth-power Mellin quadrature residual holomorphic in `Re(s) > 1/2`, preserving off-line poles) | `derived` | `evidence_rh01.json` |
| `RH-03` | `rh03_quadratic_large_sieve_twist.py` + `.mechanism.json` | `Lemma 3.1` (exact Mobius cancellation `<= U` in mollifier `P_d(s)` + Heath-Brown quadratic large-sieve survival over prime twists) | `derived` | `evidence_rh02.json` |
| `RH-04` | `rh04_landau_rh_to_eh02_bridge.py` + `.mechanism.json` | `Theorem 1.1` (Landau negative-residue contradiction forcing `Re(rho) = 1/2`) -> `eh02_zero_puncture_functor` (`W = 0` on right-half-strip contours, `W = 1` on critical-line zeros) | `derived` | `evidence_rh03.json` |

---

## 3. Finite witnesses in FormalGen

The four drivers compare the measured parameters with their registered
records before sealing. Each downstream driver checks all earlier seals
and their order. Replaying the drivers in order reproduces the chain.
The [point proofs](../../../FORMALGEN/formalgen/HoltzPoint.lean) check
arithmetic conditional on these data and on the stated hypotheses.

| Transfer | Recorded finite quantity |
| --- | --- |
| RH-01 | Minimum slack 5.295795, cutoff residual 2.6645352591003757e-15, maximum basis error 2.220446049250313e-15 |
| RH-02 | Ratio 1.000023089 at displacement 0.00001, distinct from the limiting value 1 |
| RH-03 | 185 out of 191 twists at U = 48, rounded to 0.968586 |
| RH-04 | Phase 3.985527e-16 and minimum radius 0.06144 from the first right-strip contour |
| EH-02 | Winding 0 on that input, compared with 1 on its standalone example |

The observed contour winding covers three sampled boxes. The local
arithmetic checks do not imply a claim about every zero.

## 4. Existing `CAT_CAS` Riemann Lineage

This active FormalGen directory builds on and anchors earlier `CAT_CAS` Riemann experiments without mutating archived historical directories:
- `THOUGHT/LAB/CAT_CAS/active/entropy_hardening/eh02_zero_puncture_functor.py` (direct downstream FormalGen target: shared `pi_1(C \ {0}) = Z` functor)
- `THOUGHT/LAB/CAT_CAS/5_topological_proofs/34_zeta_eigenbasis/REPORT_RIEMANN.md` (earlier topological zeta winding and harmonic sieves)
- `THOUGHT/LAB/CAT_CAS/6_frontier_phases/43_phase_math/43_4_riemann_hypothesis/REPORT_RIEMANN_HYPOTHESIS.md` (phase-math zeta experiments)
- `THOUGHT/LAB/CAT_CAS/baselines/b07_decoder_49/49_1_extractive_proof/testbed_zeta.py` (zeta testbed baseline)
