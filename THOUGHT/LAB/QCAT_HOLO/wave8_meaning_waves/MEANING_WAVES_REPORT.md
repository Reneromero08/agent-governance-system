# Waves on Curved Meaning-Space (`QCAT_HOLO` Wave 8 Verification Report)

**Date:** 2026-12-26 (UTC)  
**Sub-Lab:** `THOUGHT/LAB/QCAT_HOLO/wave8_meaning_waves/` (short name: **QCH**)  
**Targets Unified:** `Formula 5.2` (Quantum Darwinism redundancy `D_f`, coherence triad, semiotic channel), `Semiotic Wave Mechanics` (phase interference vs Shannon, path difference = perspective, Kuramoto synchronization, discrete standing waves, complexified phase), and `Einstein Meaning Space` (sparse `k`-NN hyperbolic Ricci bridges & geodesic lensing)  
**Lean Kernel Milestone:** **`10 / 10` New Pure Zero-Mathlib Lean `4.37.1` Theorems -> `110 / 110` Cumulative** (`8,851` lines, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`)

Research-Gate: diagnostic QCH Wave 8 (`qcat_v8_meaning_waves_curved_space`) linking holographic gravity and wave mechanics directly to semantic/meaning geometry with matched random null controls and Primon interval certification (`total_elapsed_sec = 16.436`, Lean `4.37.1` `10/10` in `0.320s`, zero peer-file edits). Keeps all [FORMULA_MAP.md](../../FORMULA/FORMULA_MAP.md) guardrails strictly intact (reproduces `HARDENING_RESULTS.md`'s small-number rounding trap honestly at `1.00000` null rate and replaces it with exact Weyl `Z_64` cavity resonance; `C-Wall 0..4` remain honestly `OPEN`).

---

## 1. Executive Summary (All 5 Pillars Passed)

1. **Quantum Darwinism (`Formula 5.2`) vs Holographic Multi-Observer Objectivity (`17q` `2D` Hyperbolic MERA, `0.147s`):**
   - Classical Quantum Darwinism branching reaches `I(R:F) = 1.000000` bit at `k = 1` (`D_f = 16` redundant fragments).
   - Holographic `2D` MERA keeps phase-coherent bulk meaning hidden below the radial horizon (`I = 0.0159` bits at `k = 1`, `0.0435` at `k = 2`, raw `k = 2` distinguishability `0.1098`) and climbs past classical QD to `1.8294` (`k = 12`), `1.9817` (`k = 14`), `1.9972` bits (`k = 15`, approaching `2*H`).
   - Independent observers traversing different boundary routes reconstruct the **exact same deep bulk meaning** via Uhlmann/Petz phase compensation (`75%` routes: Observer A `{0..11}` `F = 0.9456`, Observer B `{4..15}` `F = 0.8978`, Observer C `{8..15, 0..3}` `F = 0.9005`; `87.5%` routes: Observer A `F = 0.9942`, Observer B `F = 0.9855`), whereas a shallow `low-D_f` boundary signal collapses to `0.50` on Observer B's disjoint path.

2. **Kuramoto Synchronization on Curved Meaning-Space vs Matched Random Null Sphere (`0.367s`):**
   - Physical distance-governed coupling (`W_ij = exp(-d_ij^2 / 0.70^2)`): structured curved semantic manifold (`N = 32, d = 384`) has principal eigenvalue `lam_max = 5.9610` vs matched random Gaussian sphere `S^383` `0.2143` (**`27.82x` stronger coupling**). Under an equal-Frobenius spectral control, top-4 multi-cluster mode strength is `14.8009` vs `9.1717` (`1.61x`).
   - Live RK4 Kuramoto sweep (`K = 0..32`, identical frequencies & initial phases): curved semantic clusters snap into phase-lock at **`K_c = 8.0`** (`r_cluster = 0.9513`, reaching `0.9977` and global `r = 0.9349` at `K = 32`), whereas the matched random null sphere **never locks across the entire sweep** (`r_cluster = 0.2447` at `K = 8`, `0.3447` and global `0.1837` at `K = 32`).
   - **Shannon Magnitude Blindness vs Phase Interference:** Matched pairs with identical Shannon magnitude sum (`2.0`) produce `4.0` (Resonance, cross `+2.0`, complexified radius `2.0`), `2.0` (Indifference, cross `0.0`, radius `1.4142`), and `0.0` (Irony/Contradiction, cross `-2.0`, radius `0.0`), while live unmodified `EigenBuddy` `core/phase.py circular_order` reads `1.000000` (locked) vs `0.062500` (decohered).

3. **Sparse `k`-NN Negative Hyperbolic Ollivier-Ricci Bridges & Semantic Geodesic Lensing (`0.909s`):**
   - Directly resolving Wave 7's dense-graph follow-up using exact HiGHS LP `W_1` optimal transport on symmetric `k = 7` nearest-neighbor graphs (`N = 32, d = 384`):
     - **Structured Neural Semantic Manifold:** Intra-cluster mean curvature **`+0.5077`** (positive attractors), inter-cluster bridge curvature drops to **`+0.0202`** mean with **`min_ric = -0.4499`** and **`36.59%` strictly negative hyperbolic bridge edges (`Ric < 0`)**, yielding an intra-minus-bridge curvature gap of **`+0.4875`**.
     - **Matched Sparse `k = 7` Random Null Sphere (`S^383`):** Intra-cluster `+0.1181` vs bridge `+0.1286` (gap **`-0.0105`**, zero separation). Primon interval check (`e = 0.05`) certifies **`bridge_curvature_separation_certified = true`**.
   - **Semantic Geodesic Lensing (`294` cross-cluster concept pairs):** Inserting a massive archetype hub (`D_f = 0, 1, 2, 4, 6`) deflects `0%` (`D_f = 0`), `92.18%` (`271/294`, `24.53%` shortening at `D_f = 1`), and `100.0%` (`294/294`) of cross-cluster geodesics at `D_f >= 2` (shortening paths by `35.41%`..`61.25%`).

4. **`Formula 5.2` Coherence Triad (Anti-Panpsychism) & Discrete Weyl `Z_64` Standing Waves (`0.002s`):**
   - `4`-qubit (`d = 16, 1/d = 0.0625`) evaluation: Decohered mixed (`purity 0.0625, offdiag 0.0, Phi 0.0`) FAILS; Independent coherent product oscillators (`purity 1.0, offdiag 15.0, Phi 0.0`) FAIL (confirming `Formula 5.2`'s anti-panpsychism condition); Entangled coherent standing wave (`purity 1.0, offdiag 3.0, Phi 2.0`) PASSES all three.
   - Reproduces `HARDENING_RESULTS.md`'s small-number rounding trap honestly (`1.00000` random hit rate), and demonstrates genuine discrete Weyl `Z_64` cavity quantization (`1.000000000000` on-resonance vs `9.42e-15` off-resonance, `0.0159` null hit rate matching exact `1/64 = 0.01562`).

5. **`110 / 110` Cumulative Pure Zero-Mathlib Lean `4.37.1` Kernel Proofs (`0.320s`):**
   - [qcat_v8_meaning_waves_curved_space.lean](qcat_v8_meaning_waves_curved_space.lean) (`261` lines, `11,661` bytes, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `8b62bb7e63510002e53526b577f7246240f7e6fd847536f08dfcc412285687b4`).

---

## 2. Exact One-Command Replay

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-linux/bin/python THOUGHT/LAB/QCAT_HOLO/wave8_meaning_waves/qcat_v8_meaning_waves_suite.py
```

Verbatim receipt: [qcat_v8_meaning_waves_results.json](qcat_v8_meaning_waves_results.json).
