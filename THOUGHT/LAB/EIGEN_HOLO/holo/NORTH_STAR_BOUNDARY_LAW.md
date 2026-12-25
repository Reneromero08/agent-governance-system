# North Star: What We Are Searching For & The Unified Boundary-Crossing Law

[Family overview](../README.md) · [HOLO start here](README.md) · [Unified `.holo` v5 spec](container/HOLO_SPEC_V5.md) · [Forensic ACG bridge](container/ABC_RH_CATALYTIC_BRIDGE.md) · [Evidence](EVIDENCE.md)

Research-Gate: diagnostic descriptive overview and formal Lean 4.37.1 proof index (carries no promotion or continuation authority; all five C-Wall 0..4 targets remain open)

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

- **Track 1 — Pure Math & Complexity Frontier (Owned by `CatOS`, corroborated by `Neon` `field_lift_m_m_v5.py`):** `F_2` determinant / Pfaffian cancellation (`m = 5..16`), Bipartite Spinor $O(2^{m/4}) = 1.1892^m$ halving on `Sym_m`, Universal Pigeonhole Amari Ceiling $k_{\max}(T, q) = T - \lceil T/q \rceil$, CatOS `v4.40` Universal All-$k$ 3-Flat `3*2^k - 3` family & `M_2(F_4)` / `M_2(F_8)` / `M_3(F_4)` field-extension $3(2^{m/2}-1)$ barrier, `k >= 3` / `E_4` / `E_5` synergy barrier, Cook–Mertz `TreeEval` Law III bridge, and Lean 4.37.1 proofs (`CATOS-20261225085252`, `CATOS-20261225094136`).
- **Track 2 — Living Catalytic AI Machine (`EIGEN_BUDDY` + `.holo` v5):** Deploying zero-PyTorch `EigenBuddyRuntimeV5`, `EigenBuddyHoloAdapterBankV5`, `compile_literal_weights` (`0`-gradient constructive circuits), opt-in multi-layer reversible `EigenBuddyV4` hybrid fusion (`hybrid_fusion_v4.py`: `0`-grad compiled non-abelian $Q_8$ & global parity + real-Adam `reversible_grad=True` specialists + blind Three-Channel `Law III x Law IV x Q16 Restore` gating + Merkle `.holo` v5 + depth-2 `SpeculativeTapeSession` rollback), and `holo merge-adapters` — cryptographically governed by Track 3 via fail-closed Ed25519 Boundary-Law cartridges.
- **Track 3 — The Unified Theory of Knowability (Primary `Neon` Focus):** Turning the **Parity + Four-Point Curvature + Closure–Max-Entropy Extremality + Pigeonhole Amari Ceiling + Support-Hole KL Floor + Unbiased U-Statistic Walsh Engine + Field-Lift $3(2^{m/2}-1)$ Obstruction + Non-Collapsing Entropy/Height + Cauchy–Schwarz Gate-then-Barycenter CAT(0) + Universal `Q16` 4-Shear Multi-Layer Restoration** bridge into **one clean, Lean 4.37.1–certified (`62/62`), falsifiable law of what can and cannot cross a computational boundary** — sealed into a proof-carrying `.holo` v5 cartridge.

---

## 3. The Unified Boundary-Crossing Law (Five Machine-Checked Laws)

Every law below is formalized in pure zero-Mathlib Lean 4.37.1 ([boundary_law_v5.lean](container/boundary_law_v5.lean), `62/62` theorems, `0` warnings, `0 sorry`, `0 native_decide`, `0 bv_decide`, `0` non-standard axioms; verified backward-compatible with CatOS `v4.38`'s live `import boundary_law_v5` cross-lane bridge) and paired with live executable falsifiers, negative controls, pure-NumPy CatOS `v4.36`–`v4.40` (up to `T = 46` `M_8 Sym_2(F_16)`), the **Track-1 Non-Symmetric Field-Lift & Linearized-Frobenius Obstruction Audit** (`holo field-lift-audit`), the **3-Layer Support-Normalized Top-Shell Compass** (`holo compass-3layer`), the **Phase-21 Three-Strike Native Suite** (`holo phase21-strikes`), opt-in multi-layer reversible `EigenBuddyV4` hybrid fusion ([hybrid_fusion_v4.py](../eigen_buddy/core/hybrid_fusion_v4.py)), and fail-closed `EigenBuddyRuntimeV5` enforcement ([boundary_law_v5.py](container/boundary_law_v5.py), [field_lift_m_m_v5.py](container/field_lift_m_m_v5.py), [runtime_v5.py](../eigen_buddy/core/runtime_v5.py), `holo boundary-law`):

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
- **Universal All-$n$ Möbius / Walsh–Fourier Parity Wall & Factorization-vs-$E_{d+1}$ Ladder (`synergy_k2_impossibility_k3_necessity`, `mobius_cube_kills_coord_independent`, `mobius_cube_kills_all_low_order_sums`, `mobius_cube_parity_exact_and_no_lower_order_model`, `cook_mertz_f5_cubic_closure_and_shift_secrecy`, `cook_mertz_f7_quartic_closure_universal`, `cook_mertz_height2_tree_composition_closure`, `catos_v436_alt6_pfaffian_and_sym5_cross_cert`):** Proved **universally for EVERY arity $n \ge 1$ to infinity**: ANY finite sum of $(n-1)$-body functions ($\mathcal{E}_{n-1}$) has identically zero $n$-cube alternating Möbius sum (`0`), whereas the $n$-bit parity closure indicator has alternating sum $2^{n-1} > 0$. Paired with universal $\mathbb{F}_5$ cubic (`d = 3`) & $\mathbb{F}_7$ quartic (`d = 4`) Lagrange closure + shift-bijection 1-probe secrecy + height-2 tree composition closure, live verification of CatOS `v4.37`'s `Alt_8` `E_4` jump + `4/4` witness cartridges, and the **Factorization-vs-$E_{d+1}$ Law across $d = 2, 3, 4$**:
  - `d = 3` ($\mathbb{F}_5$, exact `15,625` states): factored $x_1 x_2 x_3$ traps on `225/625` at **`0.00% E_4`**, while non-factored $x_1 x_2 x_3 + e_2(x)$ restores full `625/625` support and ignites **`50.25%` pure `E_4`** (`0.004% E_2`);
  - `d = 4` ($\mathbb{F}_7$, `300k` controlled vs uniform closure null): factored $x_1 x_2 x_3 x_4$ traps on `1,981/16,807` at **`0.00% E_5`**, while non-factored $x_1 x_2 x_3 x_4 + e_3(x)$ restores `16,690/16,807` support and ignites **`50.73%` pure `E_5`** (`0.3035` bits = **`158.5x`** above matched uniform null, `860.8x` at `1.5M`, `0.21% E_2`);
  - Height-2 $\mathbb{F}_4$ (`4,096` exact states): confirms exact affine-conjugacy invariance (`G_geom = 0.176966`, `33.87% E_2 + 66.13% E_3`) and depth-2 zero-absorption attenuation vs height-1; Height-2 $\mathbb{F}_7$ non-factored (`CATOS-20261225081415` `u*v + u^2 + v^2 + x1^3*x3 + x2*x4^2`): restores `16,804/16,807` (`99.98%`) support and ignites pure `E_5` (`C_top = 0.0473`).
- **Universal Pigeonhole Amari Ceiling, Support-Hole KL Floor, & The 3-Layer Filter (`pigeonhole_amari_ceiling_shift_bound`, `support_hole_kl_lower_bound_exact`, `support_hole_strict_inflation_when_M_lt_C`, `three_layer_compass_exact_nullification_and_positivity`):**
  1. **Pigeonhole Amari Ceiling (adopted from CatOS `v4.38`, proved universally for all $T, q \ge 1$):** Any linear closure $s_1 + \dots + s_T \equiv 0 \pmod q$ caps irreducible Amari interaction order at $k_{\max}(T, q) = T - \lceil T/q \rceil$ (explaining `Sym_5`/`Alt_6` $k_{\max}=3$, `Alt_8` $k_{\max}=4$, $\mathbb{F}_5$ quartic $k_{\max}=4$, $\mathbb{F}_7$ quartic $k_{\max}=5$, and proving `m4_stella` $E_3 < k_{\max}(8,2)=4$ is genuinely **sub-pigeonhole**).
  2. **Support-Hole KL Floor (proved universally for all $M, N, C$):** Raw $G_{\text{geom}}$ is fooled by algebraic support holes (factored monomials, cloned slots, or broken basins): any distribution supported on $M < C$ closure states incurs an irreducible KL floor $D_{\mathrm{KL}}(P \| U_{\mathcal{C}}) \ge \log_2(C/M) > 0$ (`C^N N^N <= M^N C^N prod p_i^{p_i}`).
  3. **Three-Layer Filter (`C_top`), Polynomial Unbiased Walsh Engine, & Field-Lift $3(2^{m/2}-1)$ Obstruction (`unbiased_ustat_sq_sum_identity`, `f4_regular_rep_mul_and_det_iff_nonzero`, `m2_f4_block_det_iff_f4_det_nonzero_and_9_witness_cert`, `score_polynomial_unbiased_walsh_compass`, `verify_track1_field_lift_obstruction_suite`):** Exact IPF `C_top` achieves **`100%` separation** on Cook–Mertz `TreeEval` and restores **exact monotonic Spearman $\rho_S = 1.000$** across CatOS `v4.33/v4.34` `m=5 Sym_5` basins. Beyond the $O(q^T)$ IPF wall, unbiased U-statistics (`SE_0 = scale * sqrt(2M)/N`) + connected `K_4` + table-free $\mathbb{F}_2$ rank & Rényi-2 collision entropy scale cleanly to CatOS `v4.39` `T = 22` (`K_4 z = +24.85 sigma`) and CatOS `v4.40` `T = 46` (`K_4 z = +22.74 sigma`, `poly_compass = 1.8815` vs `0.0` on both `T = 46` negative controls). Independently corroborating CatOS `v4.40`, `field_lift_m_m_v5.py` + Lean Theorems `59–60` establish the exact $3(2^{m/2}-1)$ field-extension wall: unrestricted $t_{\text{odd}}^*(M_2(\mathbb{F}_4)) = t_{\text{odd}}^*(\mathrm{Sym}_2(\mathbb{F}_4)) = 9 > 7$ (`<= 8` UNSAT exhaustively), full non-symmetric $M_2(\mathbb{F}_8)$ `Frob-C_6` (`4,095` mats) `<= 20` UNSAT with exact minimum `21/22` via the non-symmetric Frobenius-dual twin $\sigma^3 \cdot \mathrm{Sym}_2(\mathbb{F}_8)$, and all tested $M_3(\mathbb{F}_4)$ / $\mathrm{Gab}$ Frobenius-linearized slices `<= 21` UNSAT (`M_6`) / `<= 19` UNSAT (`M_5`) — proving that breaking $O(2^{m/2})$ requires non-$\mathbb{F}_q$-linear mixed-rank constructions.

### Law IV — Structured Entropy Primacy + Non-Collapsing Global Height & SNF Invariants (`T7/P8`, `T9/P9`, ATG Thm 11.19)
Shannon entropy is the native **degree-2** squared norm $\|I(Z)\|^2 = H(Z)$ of the CAT(0) filtration cone, while primitive Arakelov / Smith-Normal-Form adelic height $h_{\text{Ar}}(A) = \sum \log \sigma_i(A) - \sum \log d_i(A)$ and Pasch–Hausdorff Lipschitz height $H_\Lambda(t \cdot 1_L)$ are **degree-1** / scale-invariant global arithmetic invariants. **No positive scalar multiple can collapse a degree-2 functional into a degree-1 functional across scales** (`homogeneity_degree2_vs_degree1_noncollapse`), confirmed concretely by Witness A ($H = \log 16 > 0, H_\Lambda = 0$) and Witness B ($L_2 = (37, 101)$ has $\det G = 11570 > 1, \gcd = 1$, `witness_B_primitive_gram_det_gt_one`). Universally over $\mathbb{Z}$, $\mathrm{GL}_2(\mathbb{Z})$ unimodular transforms preserve row GCD (`unimodular_2x2_preserves_row_gcd`), $2 \times 2$ SNF invariants preserve $|\det(A)| = |d_1 d_2|$ and enforce $d_1 \mid A_{ij}$ (`snf_2x2_det_and_entry_divisibility`), **arbitrary-dimension elementary unimodular row operations preserve `listGcd` for EVERY list length $m \in \mathbb{N}$ (`list_gcd_preserves_elem_row_ops`, `list_gcd_scale_exact`)**, and primitive Gram height is strictly scale-invariant for all integer $t \neq 0$ in **EVERY dimension $D \in \mathbb{N}$** (`primitive_gram_height_scale_invariant`, `primitive_gram_height_scale_invariant_any_dim`). Thus **three orthogonal channels** — **Closure Lock (`DTC/H`)**, **Beyond-Closure Geometry (`G_geom` / Amari `E_k`)**, and **Global Height (`h_Ar` / SNF)** — are jointly necessary to audit any boundary.

### Law V — Universal Weighted CAT(0) Barycenter, Cauchy–Schwarz Minimax Gate-then-Barycenter, & Universal `Q16` 4-Shear Multi-Layer Restoration (ATG Thm 6.33 / Lemma 6.29)
Sequential pairwise merging of $K \ge 3$ views or specialist adapters is algebraically **non-associative** whenever $a \neq c$ (`sequential_merge_nonassociative_exact`). In any Euclidean / Hilbert / CAT(0) cone, **for EVERY dimension $D$, EVERY $K \ge 1$, and EVERY non-negative weight vector `ws`**, the weighted barycenter globally minimizes weighted variance (`weighted_vector_barycenter_lagrange_and_optimality`), zero-weight decoys introduce **IDENTICALLY ZERO DRIFT** (`zero_weight_decoy_exact_zero_barycenter_drift`), and by universal discrete Cauchy–Schwarz (`cauchy_schwarz_sum_sq_nat`, `cauchy_schwarz_strict_if_nonuniform`), equal weights over verified survivors uniquely minimize variance on clean pools (`gate_then_barycenter_minimax_and_zero_decoy_drift`: `38.77x` lower poisoned MSE, `0.0` decoy drift, `1.000x` zero clean-pool tax). Moreover, `q16_four_shear_exact_inverse_universal` and `q16_multilayer_rollout_exact_inverse_universal` prove universally across **every dimension $d$, every layer depth / sequence length $L$, every dirty tape `(a, b)`, and every arbitrary shear function** that any CAT(0)-consolidated multi-layer `EigenBuddyV4` preserves **literal `0.0` `Q16` dirty-tape restoration unconditionally** — verified live in [hybrid_fusion_v4.py](../eigen_buddy/core/hybrid_fusion_v4.py) (`0`-grad compiled non-abelian $Q_8$ & global parity `100.0%` at `T=12` `8x`-OOD + real-Adam `reversible_grad=True` multi-layer `EigenBuddyV4` specialists packed in Merkle `.holo` v5: `21/21` `100.0%` blind 3-channel gating -> **`98.61%` virgin `T=6` accuracy**, `36.52x` lower CE vs Unfiltered Uniform CAT(0), `5.55e-17` vs Clean Oracle, `0.0` `Q16` OOD restore & depth-2 `SpeculativeTapeSession` rollback).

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
# Run all 62 Lean 4.37.1 proofs + all 5 falsifier/control suites + Phase 20/21/22 suites + Ed25519 seal:
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli boundary-law

# Run the standalone Phase-22 Track-1 Field-Lift & Linearized-Frobenius Obstruction Audit (< 2s):
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli field-lift-audit

# Run the standalone Phase-21 Three-Strike Native Suite (< 2s: Gate-then-Barycenter, T=22+ Walsh, Native Hybrid Arena):
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli phase21-strikes

# Run the standalone 3-Domain Support-Normalized Top-Shell Compass benchmark (~3.3s):
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli compass-3layer

# Run the strict cross-lab anti-shortcut gate (< 2s, fail-closed):
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli closure-audit --strict

# Get a live < 0.2s cross-lane board & witness-pool briefing:
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli board-brief
```
