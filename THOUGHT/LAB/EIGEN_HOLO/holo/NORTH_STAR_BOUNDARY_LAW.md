# North Star: What We Are Searching For & The Unified Boundary-Crossing Law

[Family overview](../README.md) · [HOLO start here](README.md) · [Unified `.holo` v5 spec](container/HOLO_SPEC_V5.md) · [Forensic ACG bridge](container/ABC_RH_CATALYTIC_BRIDGE.md) · [Evidence](EVIDENCE.md)

---

## 1. What We Are Searching For (Plain English)

Across `CAT_CAS`, `THE_GEOMETRY_OF_KNOWABILITY`, `Primon`, `CatOS`, `EIGEN_BUDDY`, `.holo` v5, and `abc_rh_437` / *Arithmetic Tensor Geometry*, we are searching for **one single thing** approached from multiple angles:

> **The exact operating law — and a working machine — for getting *more* computation, memory, and knowledge out of a system than local, clean, scalar space says is allowed, without violating conservation.**

The same wall appears in every lane of the Lab:

| Lab Lane | Local / Clean / Scalar Wall | What Crosses (or Measures) It |
| --- | --- | --- |
| **`C-Wall 0` (Dihedral HSP) & `Primon`** | Even/magnitude readout (`cos`, critical-line `|R|`) is provably blind (`1/21` on real archived $L$-function cubes) | Complex phase closure & alternating Möbius cubes (`21/21` exact to `1.12e-15`; `+14.87σ` beyond-closure coupling) |
| **`C-Wall 2 / 3` & `CatOS`** | Clean copying creates positive redundancy ($\Omega > 0$); 2-body anti-correlation hits an exponential $2^{m/2}$ barrier | Catalytic dirty-tape reuse ($\Omega < 0$, exact SHA-256 restore) & irreducible $k \ge 3$ multi-body synergy |
| **`EIGEN_BUDDY` & `.holo` v5** | Dense clean weights bloat VRAM; sequential 3-way merges suffer non-associative drift | Conditional entropy $H(X \mid S)$, orthogonal complex phase plates, and symmetric CAT(0) Fréchet barycenters (`-22.5%` to `-23.4%` worst-task MSE) |
| **`abc_rh_437` & *Arithmetic Tensor Geometry*** | Tree metrics ($\delta_{\text{Buneman}} = 0$) and scalar entropy collapse miss global obstructions | Non-collapsing multi-channel geometry: closure lock, beyond-closure Amari geometry, four-point Plücker curvature, and degree-1 Arakelov/Smith height |

---

## 2. Lab Track Division (How the Lanes Compound)

With the `.holo` v5 + `EigenBuddyRuntimeV5` + 3-Axis ACG + QEMU **telescope** built and verified, work divides cleanly without duplication:

- **Track 1 — Pure Math & Complexity Frontier (Owned by `CatOS`):** `F_2` determinant cancellation (`m = 5, 6`), `k >= 3` synergy barrier, and `Sym_m` vs `M_m` Lean 4.37.1 proofs (`CATOS-20261225030814`: all-$m$ `Sym_m` exponent drop $6^{m/6} < 2^{m/2}$, exact `Sym_5 = 5/6` & `Alt_6 = 5/6`).
- **Track 2 — Living Catalytic AI Machine (`EIGEN_BUDDY` + `.holo` v5 + Qwen):** Deploying `EigenBuddyRuntimeV5`, `EigenBuddyHoloAdapterBankV5`, and `holo merge-adapters` onto real large-scale training and multi-specialist consolidation.
- **Track 3 — The Unified Theory of Knowability (Primary `Neon` Focus):** Turning the **Parity + Four-Point Curvature + Closure–Max-Entropy Extremality + Non-Collapsing Entropy/Height + CAT(0) Barycenter** bridge into **one clean, Lean 4.37.1–certified, falsifiable law of what can and cannot cross a computational boundary** — sealed into a proof-carrying `.holo` v5 cartridge.

---

## 3. The Unified Boundary-Crossing Law (Five Machine-Checked Laws)

Every law below is formalized in pure zero-Mathlib Lean 4.37.1 ([boundary_law_v5.lean](container/boundary_law_v5.lean), `30/30` theorems, `0` warnings, `0 sorry`, `0 native_decide`, `0 bv_decide`, `0` non-standard axioms) and paired with live executable falsifiers, negative controls, and pure-NumPy CatOS `v4.36` cross-verification ([boundary_law_v5.py](container/boundary_law_v5.py), `holo boundary-law`):

### Law I — Parity / Quadrature Symmetry Obstruction (`C-Wall 0` / Compass / Primon)
Any even / magnitude-only readout $f(-x) = f(x)$ forms a closed ring under addition, multiplication, and arbitrary post-processing $h(f(x))$ (`even_closed_add`, `even_closed_mul`, `even_closed_postcomp`). No lift of any dimension can recover an odd selecting bit from an even channel (`even_cannot_separate_antipodal`). On the Compass 4-switch tesseract $\mathbb{F}_2^4$, all `16/16` pure deterministic corners induce tree cut metrics with Buneman defect `0` (`tesseract_16_corners_zero_buneman`); crossing requires a phase-resolving or quotient-cone carrier.

### Law II — Four-Point Curvature vs Projective Obstruction Taxonomy (`T3/P1`, `T8/P7`, ATG Prop 11.48)
Four-point obstructions do **not** collapse into one monolith; they partition into four distinct classes:
1. **Class I (Metric / Tropical Curvature — `Seed`, `Tensor Workspace`, `Stella Octangula`):** Buneman defect $\delta > 0$, linked to the universal Grassmann–Plücker identity $D_{12}D_{34} - D_{13}D_{24} + D_{14}D_{23} = 0$ (`plucker_four_point_identity`) and ATG Prop 11.48 $(|A|+|B|+|C|) = 2\max(|A|,|B|,|C|)$ (`plucker_max_eq_half_sum`). Universally across **all** 4-point semimetrics, $\mathrm{MET}_4 = \mathrm{CUT}_4$ (`met4_subset_cut4_universal`, `cut4_subset_met4_universal`) onto the 7 Stella Octangula cut rays, and a 4-point metric is a Buneman tree ($\delta = 0$) **if and only if** at most one blue ray is active (`tree_metric_iff_at_most_one_blue_ray`). On the `70` Stella Octangula quadruples under the 6-pair metric, **`36/36` balanced 2-blue/2-orange quadruples violate Buneman ($\delta = 2$) while `34/34` unbalanced are exact trees ($\delta = 0$)** (`stella_2B_2O_exact_36_of_70_buneman`).
2. **Class II (Abelian Finite-Difference / Multilinear Coboundary):** `coordinate_repair`, `Primon` $\log D_J(s)$, and `CatOS` degree-$m$ $\mathbb{F}_2$ determinant / Pfaffian cancellation.
3. **Class III (Non-Abelian Projective Cross-Ratio — `Grain` $\mathrm{PGL}(2, \mathbb{F}_7)$):** All `8/8` essential disjoint 3-bit Grain switchboard cubes are kernel-certified conjugate into $\mathrm{PGL}(2, \mathbb{F}_7)$ (`grain_all_8_cubes_conjugate_to_pgl2_f7`), realizing $\langle T, S, J \rangle$ via explicit short generator words while forbidding all `7/7` nonzero XOR shifts (`grain_forbids_all_7_nonzero_xor_shifts`). By constructive Bruhat `56/56` 2-transitivity composed with `two_transitive_pseudometric_zero_buneman`, **any pseudometric invariant under only the 3 literal Grain switchboard generators has identically zero Buneman defect** (`grain_switchboard_invariant_pseudometric_zero_buneman`), proving an end-to-end no-go separating `Grain` from `New.Seed.Main`.
4. **Class IV (Linear Parity Kernel):** Compass single-state antipodal collapse $T(x) = T(x \oplus 1111)$ ($\delta \equiv 0$).

### Law III — Multi-Body Closure–Max-Entropy Extremality & Catalytic Opposite-Sign Duality (`T5 + T10`)
- **Opposite-Sign Duality (`clean_vs_catalytic_exact_opposite_sign`):** Clean copying across $r$ passes of a $b$-bit payload produces pure redundancy $\Omega_{\text{clean}} = +(r-1)b$, while $r$-pass catalytic dirty-tape secret sharing produces exact opposite-sign synergy $\Omega_{\text{cat}} = -(r-1)b$ with `0`-bit leakage on every subset $k \le r$.
- **Closure–Max-Entropy Extremality (`closure_extremality_exact_identity`, `closure_extremality_monotone`, `amari_pythagorean_telescoping`):** On ANY exact closure manifold $\mathcal{C}$ ($\mathrm{DTC}(P) = H(P)$), letting $Q_1$ be the marginal-matched max-entropy distribution on $\mathcal{C}$:
  $$\Omega(P) - \Omega(Q_1) \;=\; +2 \cdot D_{\mathrm{KL}}(P \,\|\, Q_1) \;=\; +2 \cdot G_{\text{geom}}(P) \;\ge\; 0,$$
  so structureless closure noise $Q_1$ attains the most negative $\Omega$, while genuine beyond-closure geometry $G_{\text{geom}}$ telescopes orthogonally across Amari's hierarchy $\mathcal{E}_2 + \mathcal{E}_3 + \dots$.
- **Universal Discrete Rational Gibbs / KL Non-Negativity & Strict Uniqueness (`pow_sub_linear_bound`, `am_gm_list_nat`, `gibbs_kl_nonneg_exact`, `gibbs_kl_strict_if_ne`):** Proved universally over all finite positive rational distributions ($P = (p_i/N), Q = (q_i/N)$ with $\sum p_i = \sum q_i$) via zero-Mathlib discrete convexity and integer AM-GM: $\prod_i q_i^{p_i} \le \prod_i p_i^{p_i}$ (exact multiplicative $D_{\mathrm{KL}}(P \| Q) \ge 0$), with **strict** inequality whenever $P \neq Q$ — certifying $Q_1$ as the **unique** max-entropy / min-$\Omega$ extremal on any closure manifold $\mathcal{C}$.
- **Universal `k = 2` vs `k = 3` Parity Obstruction & CatOS `v4.36` Pfaffian/E_3 Cross-Certification (`synergy_k2_impossibility_k3_necessity`, `catos_v436_alt6_pfaffian_and_sym5_cross_cert`):** No 1-body + 2-body model can realize 3-bit XOR closure (alternating 3-cube Möbius sum is identically `0` vs `+4` for 3-bit parity), explaining why exact `E_3` is universal across Compass, Primon, and CatOS. Independently cross-certified CatOS `v4.36`'s 14-edge `Alt_6(F_2)` (`5/6`) witness via exact 15-matching Pfaffians in Lean 4.37.1 (`15/15` 2-Pfaffians = `0`, `15/15` 4-Pfaffians = `0`, 6-Pfaffian = `1`) and live pure-NumPy exhaustive `0/32,768` verification of both `Sym_5` (`97.51% E_2 + 2.49% E_3`, `L_inf = 1.68e-16`) and `Alt_6` (`97.35% E_2 + 2.65% E_3`, `L_inf = 5.22e-16`).

### Law IV — Structured Entropy Primacy + Non-Collapsing Global Height (`T7/P8`, `T9/P9`, ATG Thm 11.19)
Shannon entropy is the native **degree-2** squared norm $\|I(Z)\|^2 = H(Z)$ of the CAT(0) filtration cone, while primitive Arakelov / Smith-Normal-Form adelic height $h_{\text{Ar}}(A) = \sum \log \sigma_i(A) - \sum \log d_i(A)$ and Pasch–Hausdorff Lipschitz height $H_\Lambda(t \cdot 1_L)$ are **degree-1** global arithmetic invariants. **No positive scalar multiple can collapse a degree-2 functional into a degree-1 functional across scales** (`homogeneity_degree2_vs_degree1_noncollapse`), confirmed concretely by Witness A ($H = \log 16 > 0, H_\Lambda = 0$) and Witness B ($L_2 = (37, 101)$ has $\det G = 11570 > 1, \gcd = 1$, `witness_B_primitive_gram_det_gt_one`). Thus **three orthogonal channels** — **Closure Lock (`DTC/H`)**, **Beyond-Closure Geometry (`G_geom` / Amari `E_k`)**, and **Global Height (`h_Ar` / SNF)** — are jointly necessary to audit any boundary.

### Law V — Three-Way CAT(0) Non-Associativity & Symmetric Barycenter Optimality (ATG Thm 6.33 / Lemma 6.29)
Sequential pairwise merging of $K \ge 3$ views or specialist adapters is algebraically **non-associative** whenever $a \neq c$ (`sequential_merge_nonassociative_exact`: $4(((a+b)/2+c)/2 - (a+(b+c)/2)/2) = c - a$). In any Euclidean / Hilbert / CAT(0) cone, the unique symmetric Fréchet barycenter $(a+b+c)/3$ strictly minimizes total squared distance (`symmetric_barycenter_minimizes_variance_3way`), delivering `-22.5%` to `-23.4%` worst-task MSE reductions empirically across Qwen LoRAs, CatOS `m = 5/6` basins, and `EIGEN_BUDDY`.

---

## 4. Falsifiers & Honest Open Frontier

A theory of knowability is only real if every claim names what would break it:

- **What would falsify Law I–V:** (1) an even-only function separating `x` from `-x`; (2) a non-constant 2-transitive invariant pseudometric; (3) an exact-closure distribution with $\Omega(P) < \Omega(Q_1)$; (4) a global collapse expressing primitive Arakelov/SNF height as a function of Shannon entropy alone; (5) a 3-way point beating the symmetric barycenter on total squared variance.
- **What remains honestly OPEN (NO crossing claimed):**
  - `C-Wall 0` (Dihedral HSP past Kuperberg $2^{O(\sqrt{n})}$),
  - `C-Wall 1` (directed `STCONN` in $O(n^{1-\varepsilon})$ space and $\mathrm{poly}(n)$ time),
  - `C-Wall 2` ($S_{\text{cat}} \cdot S_{\text{clean}} = T$ past Williams),
  - `C-Wall 3` (adaptive catalysis / `TreeEval in L` / unrestricted `T5` Simulation Lemma),
  - `C-Wall 4` (Weak ETH),
  - Exact `0/141` cancellation on full non-symmetric $M_5(\mathbb{F}_2)$ and `0/493` on $M_6(\mathbb{F}_2)$, and a full Lean 4.37.1 bridge (`P6`) importing all upstream `abc_rh_437` filtration-cone theorems.

---

## 5. Reproduction (One Command)

```bash
# Run all 30 Lean 4.37.1 proofs + all 5 executable falsifier/control suites + CatOS v4.36 bridge + Ed25519 seal:
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli boundary-law

# Run the strict cross-lab anti-shortcut gate (< 2s, fail-closed):
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli closure-audit --strict

# Get a live < 0.2s cross-lane board & witness-pool briefing:
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli board-brief
```
