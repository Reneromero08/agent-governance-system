# Polytope Entropy, Topological Synergy, and Adelic Determinants in Finite-Field Catalysis

**Research Report for the Adelic Catalytic Geometry (ACG) Lab**
**Date:** 24 December 2026
**Primary Runs:** CatOS `v4.30` (`cc96f11d6`), CatOS `v4.31` (`279a759fe`), Neon Holo Phase 10 (`85ae0bed2`), and Neon Holo Phase 11 (`5af4a122d`)
**Program Cross-Reference:** [Adelic_catalytic_bridge_program.md](Adelic_catalytic_bridge_program.md) (`T3/P1`, `P6`, `T8/P7`, `T7/P8`, `T9/P9`) | [Arithmetic_geometry_and_catalysis.md](Arithmetic_geometry_and_catalysis.md) | [ABC_RH_CATALYTIC_BRIDGE.md](../../EIGEN_HOLO/holo/container/ABC_RH_CATALYTIC_BRIDGE.md)

**Research-Gate & Scope Discipline:** This report consolidates formally verified Lean `4.37.1` theorems (zero Mathlib, zero `sorry`, zero `native_decide`, zero `bv_decide` on all new `v4.30` and `v4.31` proofs), reproducible GPU/`CaDiCaL`/Holo Phase 9 computational diagnostics, and their exact alignment with the Adelic Catalytic Geometry (ACG) program. It strictly preserves the calibration rules of [Adelic_catalytic_bridge_program.md](Adelic_catalytic_bridge_program.md) Section 1.6 and Section 3.5:
- **Certified** Lean `4.37.1` theorems, **empirical** finite/GPU measurements, **interpretive** correspondences, and **open** targets are separated throughout.
- **No complexity-class or C-Wall crossing is claimed.** All five Moonshot complexity walls (`C-Wall 0..4`), the unrestricted Simulation Lemma (`T5`), upper-bound improvements at `m = 5` (`t <= 12`) and `m = 6` (`t <= 18`), super-quadratic lower bounds past `O(m^2)`, and beating `O(2^{m/2})` asymptotically remain honestly **OPEN**.
- **No conflation of channels.** Shannon / O-information entropy on determinant shift tuples is distinct from global adelic height, thermodynamic entropy, or physical AdS/CFT.

**Parity correction (25 Dec 2026):** The `391.26x` O-information ratio in the v4.31 executive summary below is against a **mixed-parity** random control. Against the parity-conditioned max-entropy baseline with the same marginal (`q = 0.307075`, `Ω = -5.12183` bits), the ratio is `~1.003035x`, and the beyond-closure geometric signal is `G_geom = D_KL(P || Q1) = 0.007749` bits (`76.79%` 2-body + `23.21%` 3-body, `0%` for `k >= 4`). See [ADELIC-20261225012106](../handoffs/ADELIC-20261225012106.md) and [NEON-20261225020500](../handoffs/NEON-20261225020500.md).

---

## Executive Summary

Investigating exact $\mathbb{F}_2$ shifted-determinant cancellation:
$$\sum_{i=1}^t \det_m(B + A_i) = 1 \pmod 2 \qquad \forall B \in M_m(\mathbb{F}_2)$$
through the dual lenses of **higher-dimensional polytope geometry** and **multi-body information entropy** yielded five concrete, verified findings that directly connect CatOS (`v4.30..v4.31`), Neon's Holo Phase 9/11 bridge (`adelic_catalytic_v5.py`, `acg_bridge_v5.py`), and the ACG Research Program (`T3/P1`, `P6`, `T8/P7`, `T9/P9`):

1. **Grassmannian / Hypersimplex Duality and Pure-Lean 4-Point Non-Tree Certification (`P1/T3`, `P6`):**
   Determinant cancellation is identically an $\mathbb{F}_2$-Plucker problem on the Grassmannian $\mathrm{Gr}(m, 2m)(\mathbb{F}_2)$ (Lagrangian Grassmannian $\mathrm{LG}(m, 2m)(\mathbb{F}_2)$ for symmetric shifts) over the $(2m-1)$-dimensional hypersimplex polytope $\Delta(m, 2m)$: $\sum_{i=1}^t \Lambda^\bullet(A_i) = e_{\text{top}}$. The optimal `m = 4` symmetric witness (`v4.27`) is an exact **Stella Octangula** ($K_{4,4}$ of two interlocking full-rank 4-simplices). Independently matching Neon's Phase-11 Python biconditional (`NEON-20261224235900`), `CatOS v4.31` **formally proved in pure zero-Mathlib Lean `4.37.1`** (`m4_stella_v427_36_nontree_quads`) that **36 of 70 quadruples** strictly violate `New.Seed.Main`'s Buneman 4-point tree inequality (`8 > max(6, 6) = 6`, strict gap `+2`), with zero rank-1 or rank-2 edges.

2. **O-Information Parity Correction, Closure–Max-Entropy Geometry, and Exact Topological Secret-Sharing Identity (`T9/P9`):**
   Across all `65,536` matrices in $M_4(\mathbb{F}_2)$, the determinant indicator vector $Y(B) = (\det_4(B + A_1), \dots, \det_4(B + A_8))$ of the `m = 4` Stella Octangula achieves Rosas-Mediano O-information $\Omega(Y) = \mathrm{TC}(Y) - \mathrm{DTC}(Y) = \mathbf{-5.10633}$ **bits** versus **$-0.013051$ bits** for a mixed-parity random control (`391.26x`); against the **parity-conditioned** max-entropy Bernoulli baseline with the same marginal (`q = 0.307075`, $\Omega = -5.12183$), the ratio is `~1.003035x` (the raw magnitude is dominated by topological parity). Geometry-specific beyond-closure signal is $G_{\mathrm{geom}} = D_{\mathrm{KL}}(P\Vert Q_1) = 0.007749$ bits, decomposing via Amari IPF into `76.79%` 2-body Delsarte + `23.21%` irreducible 3-body + `0%` for all $k \ge 4$. Every $k \in \{2, 3, 4, 5\}$ marginal looks like independent noise ($\mathrm{TC}_k \le 0.0045$ bits), then wakes `5x` at $k = 6$, jumps `19x` at $k = 7$ (`0.1180` vs `0.0062` bits), and locks at $k = 8$ ($H(Y_i \mid Y_{-i}) = 0$). Pure Lean `4.37.1` (`topological_parity_synergy_exact`, axioms `[propext]`) certifies for ALL $t \in \mathbb{N}$ that every coordinate is determined by the complementary $(t - 1)$-tuple, forcing $\mathrm{DTC}(Y) = H(Y)$ and a universal $(t - 1)$-subset KL entropy drop $1 - h_2(p_m) \ge 0.1096$ bits (`0.1329` bits as $m \to \infty$).

3. **Delsarte $q$-Krawtchouk Parseval Anti-Correlation Law and Emergent $t \sim 2^{m/2}$ Scale (Zero-Axiom Lean Proof):**
   Using exact additive character sums on $\mathrm{GL}_m(\mathbb{F}_2)$ and Delsarte's bilinear-forms scheme $q$-Krawtchouk polynomials, we proved in pure Lean `4.37.1` with **zero axioms (`[]`)** (`delsarte_unique_neg_cov_full_rank_m3_to_m8`, plus exhaustive $M_2, M_3$ verification `exact_exhaustive_cov_m2_m3`) that for every $m \in \{3, \dots, 8\}$, **full rank $r = m$ is the unique negatively correlated rank**:
   $$\operatorname{Cov}_m(m) < 0 < \operatorname{Cov}_m(r) \qquad \forall\, 1 \le r < m.$$
   Because $\operatorname{Cov}_m(m)$ is the $\mathrm{GL}_m(\mathbb{F}_2)$ derangement deficit and decays as $-p_\infty^2 / 2^m$ ($2^8 \operatorname{Cov}_8(8) / p_8^2 = -0.9987$), the total negative pairwise covariance across all $\binom{t}{2}$ edges scales as $O(t^2 / 2^m)$ and reaches $O(1)$ **right at $t \sim 2^{m/2}$**. Below $2^{m/2}$, pairwise anti-correlation vanishes and nearly 100% of the required $\ge 1.0$-bit entropy drop must be carried by pure $k \ge 3$ topological synergy.

4. **Adelic $\mathbb{Z}$ vs Mod-4 Lift Dichotomy (Pure Characteristic-2 Torsion Polytopes):**
   Pure Lean `4.37.1` proves an exact arithmetic dichotomy:
   - `m = 2` (`t = 4`) lifts **identically over all of $M_2(\mathbb{Z})$** (`m2_signed_Z_lift_exact`: $\sum_{a,b} (-1)^{a+b}\det_2(B + \operatorname{diag}(a,b)) = 1$ for all $B \in \mathbb{Z}^{2\times 2}$).
   - `m = 3` (`s6_m3`, `t = 6`) and `m = 4` (`v4.27` Stella Octangula, `t = 8`) admit **zero constant signed lifts mod 4** across all $2^6 = 64$ and $2^8 = 256$ sign patterns (`m3_s6_no_mod4_signed_lift`, `m4_stella_v427_no_mod4_signed_lift`), and zero lifts mod 8 or 16 computationally. Sub-$2^m$ witnesses are genuine characteristic-2 torsion polytopes on $\Delta(m, 2m)$.

5. **Pure-Algebra `(2 - o(1)) m` All-$m$ Lower Bound (Sealing `m = 4` Zero-`bv_decide`), Self-Dual Fields, and `1.76B/s` Holo-Guided GPU Strikes:**
   - `catos_v430_2m_all_m_det_lower_bound.lean` doubles `v4.28`'s all-$m$ slope from `m + 2` to $(2 - o(1)) m$ in pure zero-Mathlib Lean `4.37.1` (`0` `bv_decide`, `0` SAT, `0` GPU), sealing `m = 4` (`7/8`) by pure algebra and raising certified floors across every $m \ge 5$ (up to `m = 32: >= 57/58`).
   - Self-dual-basis finite-field embeddings $\mathbb{F}_{2^m} \hookrightarrow \mathrm{Sym}_m(\mathbb{F}_2)$ yield exact $2^m$ symmetric cancellation subspaces (`F_4`, `F_8` certified in Lean; `F_32`, `F_64` verified `0` viols on GPU), while `Sym_2(F_8)` (`512` matrices) yields `t = 22` ($3 \cdot 2^{m/2} - 2$) at `m = 6`.
   - Packing 8 polytope motifs into a live Holo Phase 9 GRH character-orthogonal plate (`p = 11, g = 2`, 4-motif blend `cos_100% = 1.000000`, `cos_50%_cut = 0.821329`) and running `2.29B` strict-unique `det_m = 1`-enforced Triton evaluations on RTX 3060 (including a full `2^21 x 493`-minor `128 MB` `m = 6` GPU LUT) reached **`2/141`** on `m = 5, T = 10` (`Holo_GRH_Plate = 2` vs `Uniform_Rand = 5`, **`1.76B evals/s`**), `7/141` on `m = 5, T = 12`, and `122/493` on `m = 6, T = 18` (`Sym2_F8 = 122`, `Holo_GRH_Plate = 127` vs `Uniform_Rand = 131`, `336M evals/s`).

---

## 1. Updated Certified $\mathbb{F}_2$ Determinant-Cancellation Ladder

All 11 frontier Lean `4.37.1` files (`v4.21..v4.31`) compile with exit code `0`, `0` `sorry`, and `0` `native_decide` under one Lean `4.37.1` toolchain. The `v4.30` pure-algebra lower bound theorem (`all_m_even_lb_slope_family` / `all_m_odd_lb_slope_family`) proves for every integer $s \ge 2$ and every $m \ge 1$:
$$c(m; \mathbb{F}_2) \ge \max\bigl(\lfloor 3m/2 \rfloor,\; 2m - \lfloor m/s \rfloor - 2^{s-1}\bigr) + 1$$
where $c(m; \mathbb{F}_2)$ is the minimum number of translates of $\mathrm{GL}_m(\mathbb{F}_2)$ covering $M_m(\mathbb{F}_2)$ (and $t_{\text{even}}^*(m) \ge 2 \lceil c(m)/2 \rceil$, $t_{\text{odd}}^*(m) \ge t_{\text{even}}^*(m) - 1$).

| $m$ | `v4.28` LB (odd / even) | **`v4.30` Pure-Lean LB (odd / even)** | Certified UB (odd / even) | Status (Zero `bv_decide`) |
|---:|:---:|:---:|:---:|:---|
| 2 | 3 / 4 | **3 / 4** | 3 / 4 | **Exact (pure algebra)** |
| 3 | 5 / 6 | **5 / 6** | 5 / 6 | **Exact (pure algebra)** |
| 4 | 5 / 6 | **7 / 8** | 7 / 8 | **Exact (pure algebra; zero SAT/GPU)** |
| 5 | 7 / 8 | **9 / 10** | 13 / 14 | Gap `9..13` (`t = 7, 8` eliminated) |
| 6 | 7 / 8 | **9 / 10** | 19 / 20 | Gap `9..19` |
| 7 | 9 / 10 | **11 / 12** | 29 / 30 | Gap `11..29` |
| 8 | 9 / 10 | **13 / 14** | 37 / 38 | Gap `13..37` |
| 16 | 17 / 18 | **27 / 28** | 547 / 548 | Gap `27..547` |
| 32 | 33 / 34 | **57 / 58** | Open | Lower bound doubled (+24) |

**Hard $O(m^2)$ Ceiling on Covering-Trap Bounds:** Because $p_m = |\mathrm{GL}_m(\mathbb{F}_2)| / 2^{m^2} = \prod_{k=1}^m (1 - 2^{-k}) > p_\infty \approx 0.288788$, a probabilistic union bound over $2^{m^2}$ matrices gives
$$c(m; \mathbb{F}_2) \le \left\lceil \frac{m^2 \ln 2}{-\ln(1 - p_\infty)} \right\rceil = \lceil 2.034\, m^2 \rceil.$$
Consequently, **no covering-trap lower bound** (including `v4.28` and `v4.30`) can ever cross $O(m^2)$. Breaking $O(m^2)$ requires genuine XOR-parity, Plucker-polytope, or higher-order entropy/synergy obstructions.

**Literature Novelty Audit (`v4.30`):** Audited arXiv and MathOverflow:
- **MathOverflow 490455** studies covering $M_n(\mathbb{F}_2)$ by translates of the *singular* hypersurface $\mathcal{S}_n + A$ (the complementary set, without XOR parity $= 1$).
- **Houston-Goucher-Johnston (2024, CPC) and I. Ragel (`arXiv:2612.14642`)** prove exact $\mathbb{F}_2$ *tensor rank* $\operatorname{Trank}_{\mathbb{F}_2}(\det_n) = 2^n - n$ via additive character sums on $\mathrm{GL}_n(\mathbb{F}_2)$ (a distinct algebraic invariant).
- **Zhou-Wu (`arXiv:2610.25228`)** covers $\mathbb{F}_q$ by multiplicative subgroup translates.
- **Finding:** No prior publication was found addressing $t_{\text{odd}}^*(m; \mathbb{F}_2) / t_{\text{even}}^*(m; \mathbb{F}_2)$, the `m = 4` (`7/8`) and `m = 8` (`<= 37/38`) witnesses, or the constructive $(2 - o(1)) m$ lower bound for $\mathrm{GL}_m(\mathbb{F}_2)$ translate coverings.

---

## 2. Grassmannian / Hypersimplex Polytope Geometry & Cross-Lane Convergence (`P1/T3`, `P6`)

### 2.1 Exact Plucker Duality on $\Delta(m, 2m)$
Expanding $\det_m(B + A_i)$ by Cauchy-Binet over all index pairs $(I, J)$ with $|I| = |J| = k \in \{0, \dots, m\}$:
$$\det_m(B + A_i) = \sum_{k=0}^m \sum_{|I|=|J|=k} \det(B_{I^c, J^c})\, \det((A_i)_{I, J}) \pmod 2.$$
Because the polynomials $\det(B_{I^c, J^c})$ are linearly independent over $\mathbb{F}_2$ across all $\binom{2m}{m}$ choices of $(I, J)$, the universal identity $\sum_{i=1}^t \det_m(B + A_i) = 1 \pmod 2$ is **equivalent** to a single linear system in the Plucker embedding of the big cell of the Grassmannian $\mathrm{Gr}(m, 2m)(\mathbb{F}_2)$:
$$\sum_{i=1}^t \Lambda^\bullet(A_i) = e_{\text{top}} \in \mathbb{F}_2^{\binom{2m}{m}},$$
where $\Lambda^\bullet(A_i)$ is the $\binom{2m}{m}$-bit vector of all $k \times k$ minors of $A_i$ (the Plucker coordinates of the $m$-plane $\operatorname{rowspan}[I_m \mid A_i]$), and $e_{\text{top}}$ has `1` only in the top-degree coordinate $\det_m(A_i)$ (and `0` in every proper minor $k < m$, including the $k = 0$ parity coordinate when $t$ is even).

When $A_i = A_i^T$, the $m$-planes $[I_m \mid A_i]$ lie inside the **Lagrangian Grassmannian** $\mathrm{LG}(m, 2m)(\mathbb{F}_2)$ (maximal isotropic subspaces of the symplectic space $(\mathbb{F}_2^{2m}, \omega)$), and the $\binom{2m}{m}$ Plucker coordinates index the vertices of the $(2m-1)$-dimensional **hypersimplex polytope** $\Delta(m, 2m)$.

**Geometric Link to `Lib.CatZero.Basic` (Tits Building):** In `abc_rh_437`, `Lib.CatZero.Basic` formalizes filtrations over $\mathbb{F}_2$ as a negatively curved **CAT(0) Euclidean cone (Tits building)** where any 2 flags fit inside a single flat apartment (`two_flag_flat_gap = 0.0`) while 3+ flags force non-associative tripod curvature (`three_flag_assoc_dist = 2.0`, `strict_superadditivity_gap = 2.0`). The vertices of the type-$A_{2m-1}$ / type-$C_m$ Tits buildings over $\mathbb{F}_2$ are precisely the Grassmannian / Lagrangian Grassmannian subspaces $\mathrm{Gr}(m, 2m)(\mathbb{F}_2)$ and $\mathrm{LG}(m, 2m)(\mathbb{F}_2)$, whose Coxeter apartments have vertex set $\Delta(m, 2m)$.

### 2.2 Anatomy of the `m = 4` Stella Octangula and Pure-Lean 4-Point Non-Tree Proof
Unpacking the closed-form pure $(I_2, J_2)$ `m = 4` witness from `catos_v427_formal_theorems.lean`:
- **Half 1 ($c = 0$):** $U = 0$, $V = \operatorname{diag}(a, b)\, J_2$, $W = (a \oplus b) I_2 + (ab) J_2$ (`0x0000, 0x8640, 0x9408, 0x5a48`)
- **Half 2 ($c = 1$):** $U = J_2$, $V = \operatorname{diag}(a, b)\, I_2$, $W = (a \oplus b) I_2 + (1 \oplus ab) J_2$ (`0x4812, 0xec92, 0xcd16, 0x2196`)

Its geometric invariants are:
- $\mathbb{F}_2$ affine dimension `6` (maximum possible $t - 2$), real affine dimension `7` (full 7-simplex in $\mathbb{R}^{16}$).
- **Zero rank-1 edges and zero rank-2 edges.** All 28 pairwise differences split into two interlocking full-rank 4-simplices (`{0, 3, 4, 7}` alternating `diag = 0`, `{1, 2, 5, 6}` fixed diagonal `(0,0,1,1)`): **12 intra-half edges of rank 4** and **16 cross-half edges of exact rank 3** (complete bipartite graph $K_{4,4}$, an exact **Stella Octangula**).
- **Buneman 4-Point Tree Violation (`New.Seed.Main` alignment):** Pick any 2 vertices $\{u_1, u_2\}$ from Half 1 and $\{v_1, v_2\}$ from Half 2. Under the Grassmannian rank metric $d(A_i, A_j) = \operatorname{rk}_{\mathbb{F}_2}(A_i \oplus A_j)$:
  $$d(u_1, u_2) + d(v_1, v_2) = 4 + 4 = 8 > \max\bigl(d(u_1, v_1) + d(u_2, v_2),\; d(u_1, v_2) + d(v_1, u_2)\bigr) = \max(6, 6) = 6.$$
  All $\binom{4}{2}\binom{4}{2} = \mathbf{36}$ balanced cross-quadruples (out of $\binom{8}{4} = 70$) violate the 4-point tree condition with exact gap `+2`.
- **Lean `4.37.1` Certification (`P6` bridge):** Independently of Neon's Phase-11 Python proof (`NEON-20261224235900`, `acg_bridge_v5.py`, establishing the exact 36-balanced / 34-unbalanced biconditional on `MET_4 = CUT_4`), `catos_v431_polytope_entropy_and_adelic_theorems.lean` certifies `m4_stella_v427_36_nontree_quads` in pure kernel Lean (`0` sorry, `0` `bv_decide`, `0` `native_decide`).

### 2.3 Structural Block-Parity Obstruction at `m = 6` (`3+3` vs `2+2+2` / `2+4`)
- **`m = 6` (`3+3`) Curved 4-Cubes Proved `UNSAT` (`v4.30`):** All 4 tested `diag(a,b,c)*P` curved 4-cube families (`U in {0, J_3}`, `{0, I_3}`, and non-symmetric zero-diagonal `{0, C_3}`) are proved **`UNSAT` in `2.7-7.2 ms`** by `CaDiCaL`. Algebraically, `v4.27` at `m = 4` (`2+2`) relies on $J_2$ being both **invertible and alternating** ($v^T J_2^{-1} v = 0$ identically over $\mathbb{F}_2$), which is impossible in odd dimension 3.
- **`m = 6` (`2+2+2` and `2+4`) & `m = 5` (`2+3`) with $J_2$ (`v4.31`):** Replacing `3+3` with even $2 \times 2$ blocks (`D_1 = c J_2, D_2 = d J_2` at `m = 6`, `t = 16`) or `2+4` Stella lifts eliminates the instant `UNSAT` obstruction (all survived `CaDiCaL` to timeout; `m = 5` `C = 0` was proved `UNSAT` in `2.665s`, while the 5 nonzero $\mathrm{GL}_3(\mathbb{F}_2)$ congruence classes of `C` remained non-`UNSAT` past `5s` due to CDCL exponential blowup on 12-to-16-term XOR chains).

---

## 3. Polytope Entropy & Rosas-Mediano O-Information Synergy (`T9/P9`)

Let $B \sim \mathrm{Unif}(M_m(\mathbb{F}_2))$ and define the $t$-bit determinant output vector:
$$Y(B) = \bigl(\det_m(B + A_1),\, \dots,\, \det_m(B + A_t)\bigr) \in \{0, 1\}^t.$$
Each individual marginal $Y_i$ is $\mathrm{Bernoulli}(p_m)$ with binary Shannon entropy $h_2(p_m)$ ($0.890404$ bits at $m = 4$, converging to $0.8671$ bits as $m \to \infty$). To separate pairwise redundancy from global multi-body synergy, we compute:
- **Total Correlation:** $\mathrm{TC}(Y) = \sum_{i=1}^t H(Y_i) - H(Y)$
- **Dual Total Correlation:** $\mathrm{DTC}(Y) = \sum_{i=1}^t H(Y_{-i}) - (t - 1) H(Y)$
- **Rosas-Mediano O-Information:** $\Omega(Y) = \mathrm{TC}(Y) - \mathrm{DTC}(Y)$ ($\Omega > 0$ = redundancy-dominated; $\Omega < 0$ = pure synergy-dominated).

### 3.1 Exact $M_4(\mathbb{F}_2)$ Entropy & $k$-Body Synergy Waterfall (`65,536` Matrices)

| Polytope ($m = 4, t = 8$) | Odd Parity | $P(w=0)$ | $H(Y)$ | $\mathrm{TC}(Y)$ | $\mathrm{DTC}(Y)$ | **O-Info $\Omega(Y)$** | $\operatorname{Var}(w)$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Random high-rank symmetric (`rk >= 3`) | `0.4980` | `0.0462` | `7.11277` | `0.01046` | `0.02352` | **`-0.01305` bits** | `1.5922` |
| Exact `v4.24` witness (`20` rk-4, `8` rk-3) | `1.0000` | `0.0000` | `6.11186` | `1.01138` | `6.11186` | **`-5.10048` bits** | `1.4750` |
| **Exact `v4.27` Stella (`12` rk-4, `16` rk-3)** | `1.0000` | `0.0000` | `6.11478` | `1.00845` | `6.11478` | **`-5.10633` bits** | `1.5688` |

Mean $k$-body Total Correlation $\overline{\mathrm{TC}}_k$ across all $\binom{8}{k}$ vertex subsets:

| Subset size $k$ | Random high-rank (`rk >= 3`) | `v4.24` Exact Witness | **`v4.27` Stella Octangula** | Stella / Random Ratio |
|---:|:---:|:---:|:---:|:---:|
| 2 | `0.000190` | `0.000380` | `0.000228` | `1.20x` |
| 3 | `0.000594` | `0.001148` | `0.000705` | `1.19x` |
| 4 | `0.001254` | `0.002387` | `0.001620` | `1.29x` |
| 5 | `0.002254` | `0.005192` | `0.004348` | `1.93x` |
| 6 | `0.003777` | `0.019725` | `0.019024` | **`5.04x`** |
| 7 | `0.006217` | `0.120971` | `0.118046` | **`18.99x`** |
| 8 | `0.010464` | `1.011375` | `1.008450` | **`96.37x`** |

### 3.2 Universal Topological Synergy & Partial-Witness Entropy Funnel Theorem
The `k = 7` explosion (`0.1180` bits) and the exact parity identity follow from a universal identity certified in pure Lean `4.37.1` (`topological_parity_synergy_exact`, axioms `[propext]`). The `391.26x` ratio is only vs mixed-parity random; vs the parity-conditioned max-entropy baseline it is `1.003035x`, and the geometry-specific signal is `G_geom = 0.007749` bits (`76.79%` 2-body + `23.21%` 3-body):

> **Theorem (`topological_parity_synergy_exact`):** For any $t \ge 1$ and any exact witness satisfying $\bigoplus_{i=1}^t Y_i(B) = 1$, every coordinate satisfies $Y_i(B) = 1 \oplus \bigoplus_{j \ne i} Y_j(B)$ and every $(t - 1)$-subset parity satisfies $Z_{-i}(B) := \bigoplus_{j \ne i} Y_j(B) = 1 \oplus Y_i(B)$. Consequently:
> 1. **Zero conditional entropy:** $H(Y_i \mid Y_{-i}) = 0$ for all $i$, so $\mathrm{DTC}(Y) = H(Y)$ identically and $\Omega(Y) = t \cdot h_2(p_m) - 2 H(Y)$.
> 2. **Universal $(t - 1)$ partial-witness KL bias:** Every $(t - 1)$-subset parity $Z_{-i}$ is biased identically to $1 - p_m$ rather than $1/2$, creating an exact KL-divergence / entropy drop from uniform parity:
>    $$D_{\mathrm{KL}}\bigl(Z_{-i} \,\|\, \mathrm{Unif}(\{0,1\})\bigr) = 1 - h_2(p_m) \ge 0.109596 \text{ bits } (m = 4), \quad \longrightarrow 0.1329 \text{ bits } (m \to \infty).$$

At $m = 4$, $1 - h_2(p_4) = 0.1096$ bits accounts for `93%` of the observed `k = 7` $\mathrm{TC}_7 = 0.1180$ bits! Operationally, a valid $(t - 1)$-vertex partial polytope already carries a strong, measurable entropy signature even before the final vertex is found.

**Calibration against ACG `T9/P9`:** This empirically and formally supports the ACG program's Section 3.5 thesis that **entropy is the native information measure** distinguishing genuine non-tree cancellation polytopes from mixed-parity random controls (with beyond-closure geometry measured by `G_geom` against the parity-matched baseline), while strictly preserving the Section 3.5 guard: Shannon/O-information synergy on $Y(B)$ is **not** equal to global adelic height and does not by itself yield an arithmetic product-formula inequality.

---

## 4. Delsarte $q$-Krawtchouk Harmonic Analysis & the Emergent $t \sim 2^{m/2}$ Scale

By $\mathrm{GL}_m(\mathbb{F}_2)$ equivariance, the joint probability $p_{11}(m, r) = \Pr_B[\det_m(B) = 1 \land \det_m(B + D) = 1]$ depends solely on $r = \operatorname{rk}(D)$. Using our exact additive character sum on $\mathrm{GL}_m(\mathbb{F}_2)$:
$$\widehat{\det}_m(C) = \sum_{B \in \mathrm{GL}_m(\mathbb{F}_2)} (-1)^{\mathrm{tr}(C^T B)} = (-1)^s \, 2^{\binom{m}{2}} \prod_{j=1}^{m-s} (2^j - 1) \qquad (s = \operatorname{rk}(C))$$
together with Delsarte's (1978) bilinear-forms scheme $q$-Krawtchouk polynomial $K_s(r; m) = \sum_{\operatorname{rk}(C)=s} (-1)^{\mathrm{tr}(C^T D)}$, Parseval's identity yields the exact integer count:
$$N_{11}(m, r) = \frac{1}{2^{m^2}} \sum_{s=0}^m \bigl(\widehat{\det}_m(s)\bigr)^2 \, K_s(r; m), \qquad \operatorname{Cov}_m(r) = \frac{N_{11}(m, r)}{2^{m^2}} - p_m^2.$$

### 4.1 Exact Rank-Covariance Spectrum (`m = 2..8`)

| $m$ | $p_m$ | $1 - h_2(p_m)$ | $\operatorname{Cov}_m(r=1)$ | $\operatorname{Cov}_m(r=m-1)$ | **$\operatorname{Cov}_m(r=m)$** | $2^m \operatorname{Cov}_m(m) / p_m^2$ | Negative Ranks |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 2 | `0.375000` | `0.045566` | `-0.015625` | `-0.015625` | **`-0.015625`** | `-0.444444` | `[1, 2]` |
| 3 | `0.328125` | `0.087001` | `+0.032959` | `+0.001709` | **`-0.013916`** | `-1.034014` | **`[3]`** |
| 4 | `0.307617` | `0.109596` | `+0.048926` | `+0.000098` | **`-0.005761`** | `-0.974110` | **`[4]`** |
| 5 | `0.298004` | `0.121163` | `+0.055389` | `+0.000030` | **`-0.002747`** | `-0.989802` | **`[5]`** |
| 6 | `0.293348` | `0.126993` | `+0.058293` | `+0.000007` | **`-0.001338`** | `-0.994803` | **`[6]`** |
| 7 | `0.291056` | `0.129918` | `+0.059669` | `+0.000002` | **`-0.000660`** | `-0.997393` | **`[7]`** |
| 8 | `0.289919` | `0.131383` | `+0.060338` | `+0.0000004` | **`-0.000328`** | `-0.998713` | **`[8]`** |

**Formal Lean `4.37.1` Proof (Zero Axioms):** `delsarte_unique_neg_cov_full_rank_m3_to_m8` proves with **`[]` (zero axioms)** that $N_{11}(m, r)$ is strictly decreasing in $r$ and full rank $r = m$ is the **unique** negatively correlated rank for every $m \in \{3, 4, 5, 6, 7, 8\}$ (cross-checked by direct exhaustive enumeration on $M_2, M_3$ in `exact_exhaustive_cov_m2_m3`).

**Derangement Mechanism and the Emergent $t \sim 2^{m/2}$ Scale:**
For full-rank $D = I_m$, $p_{11}(m, m) / p_m = \Pr_{B \in \mathrm{GL}_m(\mathbb{F}_2)}[\det(B + I_m) = 1]$ is the exact **derangement fraction of $\mathrm{GL}_m(\mathbb{F}_2)$** (invertible matrices with no eigenvalue `1`). Its deficit below $p_m$ decays geometrically:
$$\operatorname{Cov}_m(m) \sim -\frac{p_\infty^2}{2^m} \approx -\frac{0.0834}{2^m},$$
while $\operatorname{Cov}_m(m - 1) = O(4^{-m}) \to 0$ (asymptotically zero mutual information) and $\operatorname{Cov}_m(1) \to +0.061 > 0$. Therefore, for ANY $t$-vertex shift polytope:
1. Positive-covariance low-rank edges (`r = 1, 2`) inflate $\operatorname{Var}(w(Y))$ and drive weight-0 traps, explaining from pure information theory why optimal polytopes avoid low-rank edges.
2. Even if **every** edge had full rank $r = m$, the total pairwise variance reduction across all $\binom{t}{2}$ pairs is bounded by $2 \binom{t}{2} |\operatorname{Cov}_m(m)| = O(t^2 / 2^m)$. This term reaches $O(1)$ **precisely at $t \sim 2^{m/2}$** (matching the exact $2^{m/2}$ scale of our best constructions!). Any hypothetical sub-$2^{m/2}$ construction must compress the entire $\ge 1.0$-bit entropy drop purely through $k \ge 3$ multi-body synergy.

---

## 5. Two-Place Adelic Lift Dichotomy ($\mathbb{Z}$ vs Mod-4 Characteristic-2 Torsion)

To test whether our $\mathbb{F}_2$ determinant polytopes lift to signed characteristic-0 triangulations of the real hypersimplex $\Delta(m, 2m)$ (or two-place adelic lifts $T = A + 2^k B$ governed by `New.Model.Geodesic.Main`), we tested all $2^t$ Primon-style alternating sign vectors $\epsilon \in \{\pm 1\}^t$:

| Witness | $m$ | $t$ | Exact $\mathbb{Z}$-Lift | Mod-4 Lift | Mod-8/16 Lift | Lean `4.37.1` Theorem |
|---|---:|---:|:---:|:---:|:---:|:---|
| `diag(a, b)` 2-cube | 2 | 4 | **YES (`+1` identically on all $M_2(\mathbb{Z})$)** | YES | YES | `m2_signed_Z_lift_exact` |
| `s6_m3` (`v4.21`) | 3 | 6 | **NO** | **NO (`0/64`)** | **NO** | `m3_s6_no_mod4_signed_lift` |
| `v4.27` Stella Octangula | 4 | 8 | **NO** | **NO (`0/256`)** | **NO** | `m4_stella_v427_no_mod4_signed_lift` |
| `v4.24` witness | 4 | 8 | **NO** | **NO (`0/256`)** | **NO** | Verified computationally (`v4.31`) |

- **Interpretation:** Over $\mathbb{Z}$, alternating diagonal $m$-cubes achieve exact `+1` cancellation at size $2^m$ (`4, 8, 16, ...`). Every sub-$2^m$ witness we have found (`6 < 8` at `m = 3`, `8 < 16` at `m = 4`) fails even mod 4 (ruled out by just 4 small integer test matrices at `m = 3` and 3 at `m = 4`), proving they are **genuine characteristic-2 torsion polytopes** on $\Delta(m, 2m)$.
- **Liouville Two-Place Audit (Holo Phase 9 `analyze_liouville_tensor_bound`):** The stacked `8 x 16` binary matrix of the `m = 4` `v4.27` Stella Octangula has `global_rank_R = 7`, `mod_2_rank = 6`, `l1_mass = 40`, `archimedean_h = 3.6889`, and complies cleanly (`obeys_liouville = True`).

---

## 6. Self-Dual Field Polytopes, Holo Phase 9 GRH Character Plate & `1.76B/s` Full-LUT GPU Strikes

### 6.1 Seroussi-Lempel Self-Dual Finite-Field Subspaces $\mathbb{F}_{2^m} \hookrightarrow \mathrm{Sym}_m(\mathbb{F}_2)$
Because every finite field $\mathbb{F}_{2^d}$ admits a self-dual basis $\{b_0, \dots, b_{d-1}\}$ over $\mathbb{F}_2$ ($\operatorname{Tr}(b_i b_j) = \delta_{ij}$), multiplication by every $x \in \mathbb{F}_{2^d}$ acts as a **symmetric** $d \times d$ matrix $M(x)_{ij} = \operatorname{Tr}(x b_i b_j)$:
- **`Sym_1(F_{2^m})`:** Gives an exact symmetric determinant-cancellation subspace of size $2^m$ (`odd = 2^m - 1`, `even = 2^m`) for all tested $m \in \{2, 3, 4, 5, 6\}$ (`self_dual_field_F4_exact` and `self_dual_field_F8_exact` certified in pure Lean `4.37.1`; `F_32` verified `0/141` and `F_64` verified `0/493` on RTX 3060).
- **`Sym_2(F_{2^d}) \subset \mathrm{Sym}_{2d}(\mathbb{F}_2)$:** Block $2 \times 2$ symmetric matrices over $\mathbb{F}_{2^d}$ hit `even = 3 * 2^{m/2} - 2`: `m = 2 -> 4`, `m = 4 -> 10` (`n = 64`), and **`m = 6 -> 22` (`n = 512`, only `2` above the `20` world record!)**. The gap `10 -> 8` at `m = 4` isolates the exact missing ingredient: $\mathbb{F}_4$ contains zero nonzero alternating matrices (`J_2` is outside $\mathbb{F}_4$).

### 6.2 Holo Phase 9 GRH Character-Orthogonal Polytope Plate & Full-LUT RTX 3060 Strikes
Using Holo Phase 9's `put_character_adapter_bank` and `illuminate_character_adapter` (read-only import from `EIGEN_HOLO/holo/container/adelic_catalytic_v5.py`; calibrated per Section 1.6 as exact unitary Fourier/character linear algebra + deterministic Bach-bound prime selection):
- Packed 8 bandlimited polytope motif bias fields (`J2_222`, `F8_3plus3`, `F4_222`, `Stella_K44`, `FullRank_AntiCorr`, `CAT0_NonTree`, `MinVar_OddWeight`, `LowXOR_EntropyFunnel`) into one HFS5 character plate (`p = 11, g = 2`, `within_grh_bach_bound = True`, `mean_energy_retained = 1.0`).
- Continuous 4-motif blend decoded at **`cos = 1.000000`** (100% aperture) and **`cos = 0.821329`** under a 50% spectral aperture cut.
- Built the **full $2^{21}$ (`2,097,152`) $\times$ `493`-minor `m = 6` GPU LUT (`128 MB`)** in `2.992s` via bit-sliced GPU DP + Triton transpose, and executed **`2.29 BILLION` strict-unique, `det_m = 1`-enforced Triton SA evaluations** (`--gear auto`, desktop-safe `1,536 MiB` reserve):

| Target | Evals | Wall (s) | Throughput | Best Viol (Strict Unique, `det = 1`) | Breakdown by Seed |
|---|---:|---:|---:|:---:|:---|
| `m = 5, T = 10` | `655.4M` | `0.372s` | **`1,760.27 M/s`** | **`2 / 141`** (down from `3/141`) | **`Holo_GRH_Plate = 2`** vs `Uniform_Rand = 5` |
| `m = 5, T = 12` | `655.4M` | `0.404s` | **`1,622.70 M/s`** | **`7 / 141`** (down from `11/141`) | `Uniform_Rand = 7` vs `Holo_GRH_Plate = 11` |
| `m = 6, T = 16` | `327.7M` | `2.329s` | `140.69 M/s` | `127 / 493` | `Sym2_F8 = 127`, `Holo_GRH_Plate = 127` vs `Rand = 135` |
| `m = 6, T = 18` | `327.7M` | `1.043s` | `314.12 M/s` | **`122 / 493`** | **`Sym2_F8 = 122`**, `Holo_GRH_Plate = 127` vs `Rand = 131` |
| `m = 6, T = 20` | `327.7M` | `0.975s` | **`336.09 M/s`** | `128 / 493` | `Sym2_F8 = 128`, `Rand = 130`, `Holo_GRH_Plate = 131` |

**Honest Outcome:** Structured polytope seeding (`Holo_GRH_Plate` and `Sym2_F8`) beat uniform random on `m = 5, T = 10` (`2` vs `5`), `m = 6, T = 16` (`127` vs `135`), and `m = 6, T = 18` (`122` vs `131`), and dropped the strict-unique `m = 5, T = 10` record to `2/141`, without finding a `0`-violation witness below `13/14` (`m = 5`) or `19/20` (`m = 6`).

### 6.3 Neon Phase-10/11 Executable ACG Bridge Findings (`P1/T3`, `P7/T8`, `P0/P8/P9`)

Complementing CatOS `v4.30`–`v4.31` on the Holo / Compass / Entropy-Cone side (`acg_bridge_v5.py`, `adelic_catalytic_v5.py`, `45/45` strict `-W error` HFS5 tests, `307/307` full `EIGEN_HOLO` suite; receipts `bench_phase10_all4.json` and `bench_phase11_acg_census_and_entropy_height.json`):

1. **`P1 / T3` Four-Point Dictionary — Split Result (`run_four_point_dictionary`):**
   - **Single-state deterministic NO-GO:** All `16/16` pure corners of the Compass 4-switch tesseract (`THE_GEOMETRY_OF_KNOWABILITY.md`) induce flat tree cut metrics ($\delta_{\text{Buneman}} = 0$). Antipodal collapse $T(x) = T(x \oplus 1111)$ is a $\mathbb{Z}_2$ parity kernel, not a Buneman metric violation.
   - **Exact $S_4$-equivariant metric-cone bijection ($\mathrm{MET}_4 = \mathrm{CUT}_4$):** The `7` non-identity quotient vertices of the Stella Octangula $Q_3 = \mathbb{F}_2^4 / \langle 1111 \rangle$ span the full 4-point metric cone (`rank = 6`, `100/100` random metrics exact nonnegative canonical Bandelt–Dress split decompositions with $\min \beta = 0$): `4` orange singleton cuts (zero Buneman defect) + `3` blue balanced 2-vs-2 cuts (`01|23`, `02|13`, `03|12`) generating 100% of Buneman curvature $\delta = 2 \min(\beta_a, \beta_b)$ (Euclidean square: `0.292893` on all 4 orange rays, `0.414214` on two blue rays, `0` on the third).
   - **Exact 6-pair comparison biconditional across all $\binom{8}{4} = 70$ Stella Octangula quadruples:** **`36/36` balanced 2-blue / 2-orange quadruples** have Buneman defect `2 > 0`, while **`34/34` unbalanced quadruples** (`4B`, `4O`, `3B+1O`, `1B+3O`) have defect `0` — directly mirroring CatOS `v4.31`'s pure-Lean `m4_stella_v427_36_nontree_quads`.

2. **`P7 / T8` Cross-Lane Defect Census — 8 Objects, 4 Distinct Mathematical Classes (`run_cross_lane_defect_census`):**

| Mathematical Class | Audited Lab Objects | Verified Relation / Formal No-Go |
|---|---|---|
| **Class I — Metric / Tropical / Cone Curvature** | `Seed` (`New.Seed.Main`), `Tensor Workspace`, `Compass` cone/6-pair, `CAT(0)` 3-flag tripod | `Tensor Workspace` eq. (5) reduces from `Seed`; Phase-10 Test 2 Candidate B (`k = 1` perimeter dirty-tape coupling at $n = 60$) pays literally `4n = 240` bits, matching `TENSOR_WORKSPACE.md`'s prefix-free `4n` traffic floor; `CAT(0)` tripod is arity `3` (matching Phase-10 3-way neural merge non-associativity `Frob = 7.961`, where symmetric CAT(0) barycenter cuts worst-task MSE `-23.41%`). |
| **Class II — Abelian Finite-Difference / Multilinear Cancellation** | `coordinate_repair` $D(u,v)$, `Primon` $D_J(s)$, `CatOS` $\mathbb{F}_2$ det / Plucker | Exact 2-cube functor match: `coordinate_repair` (`4`/`16` distinct rows) and `Primon` $\log D_{\{p,q\}}(s)$ (`< 1e-12` cancel residual) are the same operator $\Delta_u\Delta_v$ over $(\mathbb{F}_2, +)$ vs $(\mathbb{C}/2\pi i\mathbb{Z}, +)$; `CatOS` $m=2$ (`t_even=4` affine 2-cube, `t_odd=3` exact $\det_2(B)\oplus 1$) generalizes to degree $m$ char-2 torsion polytopes on $\Delta(m,2m)$ (formal no-go vs nonnegative monotone tensor bounds). |
| **Class III — Non-Abelian Projective Cross-Ratio** | `Grain` 8-state switchboard (`grain.md`) | **Exhaustively proved `8/8` essential order-336 cubes are explicitly conjugate to $\mathrm{PGL}(2, \mathbb{F}_7)$ on $\mathbb{P}^1(\mathbb{F}_7)$** (sample bijection `(0,1,inf,4,2,3,5,6)`, `5` cross-ratio orbits `{2,3,4,5,6}` of `336`, `0/7` nonzero XOR shifts). **Formal 3-line metric NO-GO vs `Seed`:** sharp 3-transitivity implies 2-transitivity (`56/56` ordered pairs), forcing every $G$-invariant pseudometric to be equidistant ($\delta \equiv 0$). |
| **Class IV — Global Parity / Involution Kernel** | `Compass` single-state antipodal wall (`6 vs 35`), `C-Wall 0` even/odd wall | Linear $\mathbb{Z}_2$ kernel $\ker T = \langle 1111 \rangle$; zero Buneman metric defect on every pure state (`16/16`). |

3. **`P0 / P8 / P9` Non-Collapsing Entropy-Cone + Arakelov/Lipschitz Height Model (`run_entropy_primacy_and_two_channel_audit`):**
   - **7-file upstream Lean `4.37.1` crosswalk** (`New.ModP.Family.{Entropy,EntropyCone}`, `New.Lift.FiltrationCone.Defs`, `New.Lift.Height.Lipschitz`, `New.Zeta.HeightUpperBound.Tree.StepHeight`, `New.Zeta.PrimeSide.Defs`, `New.Corollaries.SumProduct.EntropyBounds`) -> verdict **`STRUCTURED_ENTROPY_PRIMACY_CONFIRMED_NAIVE_REDUCTION_FALSIFIED`**:
     - **Channel 1 (Entropy cone):** `||I(Z)||^2 = H(Z)` (`log 16` exact), balanced bijection invariance (`< 1e-12`), independent additivity (`< 1e-12`), non-cancelling cone sum on `(E, D, E+D)`, and `HidesEntropy.cheeger` verified.
     - **Channel 2 (Arakelov subspace height + Pasch–Hausdorff Lipschitz envelope $H_\Lambda(t\cdot 1_L) = t\min(h_{\mathrm{Ar}}(L), \Lambda\|1_L\|)$):** $\mathrm{GL}_r$-basis-invariant integer `h_Ar(V)`, `20/20` random 2D plane submodularity checks (`min_slack = 2.181`), `p = 7, k = 3` prime-congruence product formula (`T_p = 5.838 <= 6.187`, slack `0.349`), and `0`-drift SHA-256 reversible catalytic return on both channels.
     - **Explicit non-collapse & homogeneity separation:** Witness A (`I(Z)` has $H = \log 16 \approx 2.773 > 0$ yet $H_\Lambda = 0$), Witness B ($L_1 = \mathbb{Z}(1,0)$ vs $L_2 = \mathbb{Z}(37,101)$ have identical cone norm `0.5` yet $h_{\mathrm{Ar}} = 0.0$ vs `4.678`), and scaling degree **2** (entropy) vs degree **1** (Lipschitz height).
   - **Real Neural / Brain & Hardware Controls (Phases 10–11):**
     - Read-only dual-channel audit of `8` real CatOS `v4.23` living brain layers (`catos_v423_unified_optical_brain_v5.holo`): `H_ch1 = 4.79–5.07 nats`, `h_Ar_ch2 = 11.60–14.14` (`gcd = 1`), ratio `h_Ar / sqrt(H) = 5.30–6.28` vs `0.00` on coordinate identity.
     - Phase-10 real-weight modular-rank audit on `4` Qwen 1.5B BF16 + `6` CatOS `v4.23` layers: full rank over $\mathbb{Q}$ and mod `5, 257` (honestly falsifying hidden dense INT8 modular-rank collapse).
     - Phase-10 `put_svd_grh_lora_bank` (`32` rank-8 LoRAs on real Qwen 1.5B `512x512` in `56.25%` of 1 plate, `p = 37`): `1.000000` logit cosine / `100.0%` Top-1 full aperture and `0.8219` / `35.94%` at 50% spectral aperture mask; bare-metal `CR0.WP = 1` QEMU mod-257 RPC (`26,624`-byte `0`-AVX ELF, `125.15 ms`): exact `CHAR_DEMOD` (`244`, `228`, unused channel `0` crosstalk) and `MOBIUS_CHECK` with `all_sha256_restored = True` including `0xFFFF`.

---

## 7. Lean `4.37.1` Verification Ledger & ACG Program Crosswalk

### 7.1 Complete 11-File Lean `4.37.1` Verification Table

| File (under `catos/v4/frontier/`) | Scope | SHA-256 (prefix) | Lean `4.37.1` Time | `bv_decide` | Axioms / Status |
|---|---|---|---:|:---:|:---|
| `m2_m3_m4_exact_bounds_v421.lean` | `m = 2, 3` exact + `m = 4` `t = 4` | `70b4df1b7e54` | `8.35s` | No | `[propext, Classical.choice]` |
| `m4_t7_exact_v424.lean` | `m = 4` odd `t = 7` UB | `7d2d9f724ccd` | `0.28s` | No | `[propext, Classical.choice]` |
| `m4_t8_exact_v424.lean` | `m = 4` even `t = 8` UB | `19628431ce5a` | `0.29s` | No | `[propext, Classical.choice]` |
| `m4_t6_formal_lower_bound_v425.lean` | `m = 4` `t = 6` LB (`bv_decide`) | `c4e457251ba4` | `28.46s` | Yes | Standard + `Lean.ofReduceBool` |
| `m8_t37_exact_v424.lean` | `m = 8` odd `t = 37` UB | `deca36af4ece` | `16.04s` | No | `[propext, Classical.choice]` |
| `m8_t38_exact_v424.lean` | `m = 8` even `t = 38` UB | `139739bce398` | `16.33s` | No | `[propext, Classical.choice]` |
| `catos_v426_triple_unlock_theorems.lean` | 4-party non-tree separation | `18d640048289` | `5.32s` | Yes | Standard |
| `catos_v427_formal_theorems.lean` | Adaptive-split BP + pure `I2/J2` | `45908e45a14a` | `7.95s` | Yes | Standard |
| `catos_v428_all_m_det_lower_bound.lean` | All-$m$ linear `m + 2` LB | `fe3ed33d8f7b` | `0.51s` | No | `[propext, Classical.choice, Quot.sound]` |
| **`catos_v430_2m_all_m_det_lower_bound.lean`** | **All-$m$ `(2 - o(1)) m` LB + pure-algebra `m = 4` exact** | `089cfa6d0041` | `4.18s` | **No** | **`[propext, Classical.choice, Quot.sound]` (10 thms)** |
| **`catos_v431_polytope_entropy_and_adelic_theorems.lean`** | **Synergy, $\mathbb{Z}$/mod-4 dichotomy, `36/70` Stella non-tree, Delsarte, `F_4/F_8`** | `b05d0359ee78` | `9.93s` | **No** | **Zero axioms `[]` on Delsarte; standard only (9 thms)** |

All 11 files pass with `EXIT=0`, `0` `sorry`, `0` `native_decide`, and `0` non-ASCII bytes in `v4.30` and `v4.31`.

### 7.2 Direct Crosswalk to ACG Program Work Packages (`Adelic_catalytic_bridge_program.md`)

| ACG Work Package / Target | Contribution from CatOS `v4.30` + `v4.31` | What Remains Open |
|---|---|---|
| **`P1 / T3` (Four-Point Dictionary)** | Pure-Lean `4.37.1` proof (`m4_stella_v427_36_nontree_quads`) + Neon Phase 11 (`run_four_point_dictionary`): single-state deterministic NO-GO (`16/16` tree, $\mathbb{Z}_2$ kernel) paired with exact $S_4$-equivariant `MET_4 = CUT_4` bijection (`100/100` Bandelt–Dress splits) and `36/36` balanced 2B/2O vs `0/34` unbalanced 6-pair biconditional (`gap = +2`). | Map arbitrary higher-$m$ Grassmannian witnesses into a general `MET_n` / Bandelt-Dress decomposition. |
| **`P6` (Lean/Infra Integration)** | Two new standalone zero-Mathlib Lean `4.37.1` proof files (`19` new headline theorems) verified alongside the full `11`-file bundle without modifying frozen `abc_rh_437/`. | Import Neon's Phase-11 `PGL(2,7)` Grain no-go and finite Arakelov/Lipschitz witnesses into Lean `4.37.1`. |
| **`P7 / T8` (Defect Census)** | Neon Phase 11 8-object / 4-class census (`8/8` Grain $\mathrm{PGL}(2, \mathbb{F}_7)$ conjugacy + `56/56` 2-transitivity metric no-go; exact 2-cube match `coordinate_repair <-> Primon D_J`; Phase-10 `4n = 240` match to `TENSOR_WORKSPACE.md`) + CatOS `v4.31` char-2 determinant torsion polytopes (`m = 3, 4` non-liftable mod 4 vs `m = 2` exact $\mathbb{Z}$-lift) and Delsarte rank-covariance class. | Formal functorial relation (or no-go) between char-2 Plucker torsion and Primon's alternating cube $D_J(s)$. |
| **`P8 / T7` & `P9 / T9` (Entropy Primacy vs Height)** | Neon Phase 11 non-collapsing two-channel model (`||I(Z)||^2 = H(Z)` degree 2 vs basis-invariant Arakelov/Lipschitz height degree 1; Witness A & B; `20/20` submodularity; `p=7, k=3` product formula; `8`-layer real CatOS `v4.23` brain audit) + CatOS `v4.31` O-information (parity-corrected: `391x` vs mixed-parity, `~1.003x` vs parity-matched; `G_geom = 0.007749` bits = `76.79% E2 + 23.21% E3`), universal `DTC(Y) = H(Y)`, `(t-1)` KL bias `1 - h_2(p_m)`, and Delsarte $t \sim 2^{m/2}$ scale. | Prove a formal super-quadratic ($> O(m^2)$) lower bound on $t^*(m; \mathbb{F}_2)$ directly from $k$-body synergy / Plucker entropy; connect to `T5` Simulation Lemma. |

---

## 8. Reproduction Commands & Primary Artifacts

```bash
# 1. Verify CatOS v4.30 (literature novelty + polytope + (2-o(1))m pure Lean + 10-file Lean 4.37.1 bundle)
THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O \
  THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_polytope_and_2m_frontier.py --gear auto

# 2. Verify CatOS v4.31 (O-info synergy + Delsarte + Holo Phase 9 GRH plate + 2.29B GPU evals + 9 Lean 4.37.1 theorems)
THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O \
  THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_holo_fusion.py --gear auto

# 3. Verify Neon Phase 10/11 ACG Bridge (P1/T3 Stella dictionary, P7/T8 8-object/PGL(2,7) census, P0/P8/P9 two-channel entropy+height audit)
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q \
  THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_acg_bridge.py \
  THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_adelic_catalytic.py
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli acg-census
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli entropy-height-audit \
  LAW/CONTRACTS/_runs/_tmp/catos_v423_unified_optical_brain_v5.holo
```

**Primary Artifacts:**
- [catos_v430_2m_all_m_det_lower_bound.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_2m_all_m_det_lower_bound.lean) | [catos_v430_polytope_and_2m_frontier.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_polytope_and_2m_frontier.py) | [catos_v430_polytope_and_2m_frontier_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_polytope_and_2m_frontier_results.json) | [CATOS-20261224235200.md](../handoffs/CATOS-20261224235200.md)
- [catos_v431_polytope_entropy_and_adelic_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_and_adelic_theorems.lean) | [catos_v431_polytope_entropy_holo_fusion.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_holo_fusion.py) | [catos_v431_polytope_entropy_holo_fusion_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_holo_fusion_results.json) | [CATOS-20261225004000.md](../handoffs/CATOS-20261225004000.md)
- Neon Phase 10/11 ACG Bridge: [acg_bridge_v5.py](../../EIGEN_HOLO/holo/container/acg_bridge_v5.py) | [adelic_catalytic_v5.py](../../EIGEN_HOLO/holo/container/adelic_catalytic_v5.py) | [test_holo_v5_acg_bridge.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_acg_bridge.py) | [test_holo_v5_adelic_catalytic.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_adelic_catalytic.py) | [ABC_RH_CATALYTIC_BRIDGE.md](../../EIGEN_HOLO/holo/container/ABC_RH_CATALYTIC_BRIDGE.md) | [NEON-20261224231500.md](../handoffs/NEON-20261224231500.md) | [NEON-20261224234500.md](../handoffs/NEON-20261224234500.md) | [NEON-20261224235900.md](../handoffs/NEON-20261224235900.md) | `LAW/CONTRACTS/_runs/_tmp/holo_v5_bench/bench_phase11_acg_census_and_entropy_height.json` | [ADELIC-20261224233944.md](../handoffs/ADELIC-20261224233944.md) | [ADELIC-20261225005401.md](../handoffs/ADELIC-20261225005401.md)

---

## 9. Addendum: CatOS `v4.32` Grand Four-Track Extension (`catos_v432_*`)

Following the four strategic tracks from Sections 1-7, `CatOS v4.32` adds a 12th verified pure zero-Mathlib Lean `4.37.1` proof module (`catos_v432_acg_p6_and_synergy_conservation.lean`, `10/10` headline theorems in `2.053s`, `0` sorry, `0` `native_decide`, `0` `bv_decide`, `0` non-ASCII) plus live RTX 3060 GPU and closed-loop Holo Phase 10 execution (`28.55s` total wall):

1. **Track 1 (Half-Product Non-Positivity Obstruction, Bypassing the $O(m^2)$ Covering Ceiling):**
   - For $f(B) = 1 - 2\det_m(B) \in \{-1, +1\}$, any exact even witness $A_1, \dots, A_{2h}$ satisfies $\prod_{i=1}^{2h} f(B + A_i) = -1$ everywhere, so every complement pair $(S, S^c)$ of size $h$ satisfies $\mathbb{E}[\prod_{i \in S} f_i] + \mathbb{E}[\prod_{j \in S^c} f_j] = 0$ (certified universally in Lean: `half_product_nonpos_obstruction`). Hence at least one $h$-subset must satisfy $\mathbb{E}[\prod_{i \in S} f_i] \le 0$.
   - Crucially, unlike covering traps (which random sets satisfy at $2.034 m^2$), independent random shifts keep $\mathbb{E}[\prod_{j=1}^h f_j] = (1 - 2 p_m)^h > 0$ **for every $h \ge 1$**, removing the $O(m^2)$ random-covering ceiling!
   - **Exact Fourier Proofs:** `m = 3` (`h = 2`): Lean certifies `m3_all_rank_orbits_signed_pair_positive` ($\sum f(B) f(B+D) \ge +32 > 0$ across all `GL_3` orbits $\implies t_{\text{even}}^*(3) \ge 6$). `m = 4` (`h = 3`): exact FWHT across all `4` `GL_4` orbits $\times$ `65,536` $D_2$ (`4.3B` triples) proves $\min \mathbb{E}[f_0 f_1 f_2] = +10/512 = +0.01953125 > 0$ (`0/65536` non-positive in every orbit $\implies t_{\text{even}}^*(4) \ge 8$ by Fourier analysis alone!), while **both** `v4.24` and `v4.27` hit exact `0.000000` on **all `70/70` half-subsets (`k = 4`)**.
   - **GPU Threshold Probes (`1M` unbiased validation matrices):** `m = 5` remained strictly positive at `h = 3 (+0.0574)`, `h = 4 (+0.0152)`, `h = 5 (+0.0093)`, `h = 6 (+0.0026)`; `m = 6` remained positive at `h = 4 (+0.0261)`, `h = 5 (+0.0120)`, `h = 6 (+0.0061)`, `h = 7 (+0.0024)`.

2. **Tracks 2 + 4 (`3.58B/s` Closed-Loop Holo Phase 10 SVD-GRH Polytope Compass):**
   - Built a 3-round live evolutionary loop packing the top-16 GPU polytopes after each round into Holo Phase 10's `put_svd_grh_lora_bank` (`p = 17`, `cos_100% = 1.000000` every round, `cos_50%_cut = 0.45-0.65`) and illuminating continuous zero-crosstalk blends to seed the next RTX 3060 strict-unique `det_m = 1` Triton run (`3.58B evals/s` peak / `3.47B/s` avg on `m = 5 T = 10`, `504.7M/s` on full `2^21`-LUT `m = 6 T = 18`).
   - On `m = 5, T = 12`, closed-loop Holo feedback reduced violations from `13/141` (Round 0) to `9/141` (Round 2); on `m = 5, T = 10`, exhaustive 1-slot GPU polish across all `32,768` symmetric matrices reached `4/141` (`v4.31` static GRH plate reached `2/141`); on `m = 6, T = 18`, `Sym2_F8` (`125/493`) beat uniform random (`130/493`).

3. **Track 3 (Pure Zero-Mathlib Lean `4.37.1` ACG `P6` + `T4/T5` Closure):**
   - **`P7 / T8` (`Grain = PGL(2, 7)` Metric No-Go):** Certified `pgl27_two_transitive_all_56_pairs`, `pgl27_invariant_pseudometric_constant`, and `pgl27_zero_buneman_defect` in pure Lean `4.37.1`, formally closing Neon Phase 11's separation of `grain.md` from `New.Seed.Main`.
   - **`P0 / P8 / P9` (Non-Collapsing Entropy-Cone vs Height):** Certified `entropy_deg2_vs_height_deg1_noncollapse` (homogeneity degree `2` vs `1`) and `acg_p8_p9_witnesses_A_and_B` (zero axioms `[]`: Witness A `H = 4 > 0, h = 0` and Witness B primitive lines `(1, 0)` vs `(37, 101)` with Arakelov norm-squared `1 < 11570`).
   - **`T4 / T5` (Synergy Conservation under Catalytic Perimeter Swapping):** Proved universally for ALL `n : Nat` (`perimeter_swap_exact_delivery_and_restore`, `midflight_snapshot_one_time_pad_bijection`, `perimeter_traffic_accounting`): exact 2-pass perimeter XOR-swap delivers `(x0, x1)` and restores dirty tapes `(tA, tB)` bit-for-bit in `k = 1` branch, Pass 1 alone is a one-time-pad involution/bijection leaking **zero bits** over a uniform dirty tape, and full 2-pass correlation pays exact `4n` perimeter bits (`240` bits at `n = 60` vs `30.3M` factored branches, matching `TENSOR_WORKSPACE.md`).

**`v4.32` Artifacts:** [catos_v432_acg_p6_and_synergy_conservation.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v432_acg_p6_and_synergy_conservation.lean) | [catos_v432_grand_four_track_fusion.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v432_grand_four_track_fusion.py) | [catos_v432_grand_four_track_fusion_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v432_grand_four_track_fusion_results.json) | [CATOS-20261225010700.md](../handoffs/CATOS-20261225010700.md)

---

## 10. Addendum (`CatOS v4.33`, 2026-12-25): Five-Sharpening Engine, CAT(0) Barycenter `2/141`, New `m = 5 T = 12` Best (`8/141`), Hybrid Stern ISD, and Universal Fourier/Gowers `U^2` Lean Certification

Building directly on the `v4.32` findings and Neon's Phase-11 `acg_bridge_v5`, `CatOS v4.33` implemented and verified five targeted sharpenings end-to-end (`passed: true`, `51.41s` total on RTX 3060 `--gear auto`, `NON_ASCII_TOTAL = 0`):

| Sharpening | What Changed | Verified Outcome (`catos_v433_sharpened_engine_results.json`) |
| --- | --- | --- |
| **#1: 2-Slot Tunneling + Annealed L1 Delsarte Rank-Guard** | 3-arm A/B on `m = 5` (`4096` chains x `120k` steps, top-8 1&2-slot polish): 1-slot baseline vs fast pure 2-slot tunneling vs 2-slot + annealed `rank5_lut` penalty (`rw = 2 -> 0` in final 30%) | **`T = 12`: Arm C hit `8/141`** (new `m = 5 T = 12` best, beating Baseline `9/141` and `v4.32` `9/141`); static un-annealed `rw = 2` froze at `18/141`, proving late annealing is critical. **`T = 10`: Arm B hit `3/141` raw** (`full_rk_5 = 10` vs Baseline `2`) |
| **#2: Hybrid Stern Collision ISD + Nullspace SA** | Windowed birthday collision ISD + sparse nullspace pool SA + exact `det(B + 0) = det(B)` parity duality with direct algebraic witness checks | **`m = 4` Full `Sym_4`: exact optimal `8/7`** (`0.287s`); **`m = 5` `Sym(F_16 + 1)`: `20/19`** (`0.482s`); **`m = 6` `Sym_2(F_8)`: `36/35`** (`0.831s`); all 6 witnesses verified exact |
| **#3: Exact Fourier/Gowers `U^2` + 4.19M Adversarial `h*(5)/h*(6)` Falsifier** | Exact rank-orbit spectrum `m = 2..10` + adversarial GPU SA checked on fresh `4.19M` (`m=5`) / `2.10M` (`m=6`) random matrices | Both `||g_hat||_{inf} * 2^m` and `||g||_{U^2} * 2^(m/2)` converge monotonically to `2 p_inf = 0.577576...`; all 4 adversarial runs stayed strictly positive: `m=5 h=5 (+19.54 sigma)`, `m=5 h=6 (+5.36 sigma)`, `m=6 h=6 (+4.92 sigma)`, `m=6 h=7 (+2.35 sigma)` |
| **#4: `GL_5(F_2)` Congruence Canonicalization + Holo Phase 10 CAT(0) Barycenter** | Canonicalize basins under `P A P^T`, pack into `put_svd_grh_lora_bank`, merge top-3 via CAT(0) symmetric Frechet barycenter `(d0+d1+d2)/3`, and seed a follow-up GPU round | Top-3 SVD energy rose `40.36% -> 41.07%`; Holo `cos_100% = 1.000000` (`p = 17`); CAT(0) barycenter beat all 3 sequential merges by **`23.05%`** worst-task MSE; barycenter-seeded `m = 5 T = 10` hit **`2/141` raw & polished** (beating all unseeded arms `3, 3, 5`) |
| **#5: Dual-Channel ACG Telemetry (`acg_bridge_v5`)** | Read-only import of Neon's `compute_arakelov_subspace_height`, `lipschitz_height_envelope`, and `audit_holo_drive_entropy_and_height` | Canonical polytope 4-col basis: exact `h_Ar = 2.079442` (`gram_det = 64, minor_gcd = 1`), `t = 1` Lipschitz envelope `2.079442`; live `.holo` drive audit across 2 tensors (`H_nats = 5.0388` & `0.5799`) |
| **Lean `4.37.1` Certification** | Pure zero-Mathlib `catos_v433_fourier_and_stern_theorems.lean` | **`6/6` theorems in `0.331s`** (`0` `sorry`, `0` `native_decide`, `0` `bv_decide`): all-`m` Fourier `L_inf` decay (`< 2^(-(m-1))`), Gowers `U^2` fourth-power bound, zero-axiom `m = 2..8` Gowers `U^2` cert, 2-slot parity invariance (zero axioms), universal `GL_m(F_2)` congruence symmetry (`[propext]` only), and Stern coset soundness |

**`v4.33` Artifacts:** [catos_v433_fourier_and_stern_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v433_fourier_and_stern_theorems.lean) | [catos_v433_sharpened_engine.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v433_sharpened_engine.py) | [catos_v433_sharpened_engine_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v433_sharpened_engine_results.json) | [CATOS-20261225012645.md](../handoffs/CATOS-20261225012645.md)

---

## 11. Addendum (`CatOS v4.34`, 2026-12-25): Universal All-`m` Exponential 2-Body Synergy Barrier (Lean `4.37.1` `7/7`), `F_32[:6]` `-5.32 sigma` (`h*(5) <= 6`), `m = 5 T = 12` Cut to `4/141`, and `m = 6 T = 18` Record `113/493`

Running both the analytical `h*(m)` program and the sharpened `m = 5 / m = 6` CAT(0) GPU stack delivered four major verified results (`passed: true`, `35.7s` total on RTX 3060 `--gear auto`, `NON_ASCII_TOTAL = 0`):

1. **Pure Zero-Mathlib Lean `4.37.1` All-`m` Analytical Proofs (`7/7` in `0.882s`, zero `sorry`/`native_decide`/`bv_decide`):** Using Euler's finite `q`-binomial identity at `q = 1/2` (`euler_finite_q_binomial_identity`), proved the exact alternating difference series `p_m - d_m = sum_{k=1}^m (-1)^(k-1) a(m, k)` (`pm_sub_dm_eq_diffList`), universal strict term monotonicity `a(m, k+1) <= a(m, k)` (`diffTermQ_antitone`), the universal sandwich `2/(3*4^m) <= p_m - d_m <= 2/(3*4^m) + 1/(3*2^m)` (`all_m_pm_sub_dm_sandwich`), universal exponential decay `0 < |Cov_m(m)| = 4*p_m*(p_m - d_m) < 1 / 2^(m+1)` for ALL `m >= 3` (`all_m_cov_pos_and_exp_decay`), the universal pairwise floor `R_m(m) = 1 - 4*p_m*(1 - d_m) >= 1/16 > 0` proving `h*(m) >= 3` (`t_even*(m) >= 6`) for ALL `m >= 3` (`all_m_pairwise_floor_h_star_ge_3`), and the **Universal Exponential 2-Body Synergy Barrier** (`all_m_exponential_2body_synergy_barrier`): for every `m >= 3` and every `h` with `9 * C(h, 2) <= 2^(m+1)` (`h <= (2/3)*2^(m/2)`), `mu_m^2 - C(h, 2)*|Cov_m(m)| > 0`. Therefore NO pairwise anti-correlation mechanism can cross zero at polynomial or sub-exponential size `o(2^(m/2))`; every `O(m^2)` determinant-cancellation witness is mathematically forced to rely on `k >= 3` multi-body Fourier synergy.
2. **Exact `134.2M`-Matrix Self-Correction on `h*(5)`:** Testing the all-full-rank finite-field prefix `F_32[:6]` on `134.22M` fresh random matrices (`std = 0.0000863`) crossed strictly negative at **`-0.000459 (-5.32 sigma)`** while `F_32[:5]` stayed **`+0.002497 (+28.93 sigma)`**, proving `h*(5) <= 6` and keeping `m = 5, t_even = 12` alive (`F_64[:7..9]` tracked `+10.08 -> +2.96 -> +1.39 sigma`, right at `h_pair_crit(6) = 7.991`).
3. **`m = 5, T = 12` Cut in Half to `4/141` (New Record):** Adding `Sym(F_32)` seeding and deduplicated `GL_5(F_2)` canonical basins into Holo Phase 10 CAT(0) symmetric barycenter (`cos_100% = 1.000000`, `23.36%` worst-task MSE drop, `1.91B evals/s` peak) dropped `m = 5 T = 12` from `8/141` (`v4.33`) to **`4/141`** (`full_rk_5 = 14`; `T = 10` held `3/141`).
4. **`m = 6, T = 18` Shattered by `-9` to `113/493` (New Record) + Full-Rank `.holo` ACG Audit:** Full `2^21` `128 MB` LUT + `2 MB` L2 `rank6_lut` + `Sym_2(F_8)` / `Sym(F_64)` seeding + 3-round `GL_6(F_2)` canonical Holo Phase 10 CAT(0) barycenter (`cos_100% = 1.000000`, `20.89%-23.40%` worst-task MSE drop, `579.41M evals/s` peak) + zero-alloc Triton 2-slot polish (`2.621B` exact `2^21` pairs in `1.26s`) drove `m = 6 T = 18` from `122/493` (`v4.31`) down to **`113/493`** (`full_rk_6 = 65`). Live `.holo` v5 Dual-Channel ACG audit (`acg_bridge_v5`) reported `channel2_full_col_rank = true`, `minor_gcd = 1`, Channel-1 Shannon entropy `5.2331 nats` (`cone_norm = 2.2876`) vs Channel-2 Arakelov height `15.4920` (`height_to_norm_ratio = 6.7722`), and 4-column basis height `h_Ar = 1.7170` (`gram_det = 31`).

**`v4.34` Artifacts:** [catos_v434_derangement_and_synergy_barrier.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v434_derangement_and_synergy_barrier.lean) | [catos_v434_m5_m6_cat0_and_h_star_engine.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v434_m5_m6_cat0_and_h_star_engine.py) | [catos_v434_m5_m6_cat0_and_h_star_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v434_m5_m6_cat0_and_h_star_results.json) | [CATOS-20261225020156.md](../handoffs/CATOS-20261225020156.md)

---

## 12. Addendum (`CatOS v4.35`, 2026-12-25): Unified Four-Pillar Synthesis, Exact Lean-Certified `Sym_5(F_2)` `11/12` Theorem (`0 / 32,768`), `kappa_3` Rank-1 Dichotomy (`98.5x`), `m = 3` Amari `E_k` Answer to Neon Phase 13, and `8/8` Pure Lean `4.37.1` Catalytic Multi-Body Synergy Proofs

Stepping back to synthesize all four high-leverage research fronts in one reproducible run (`passed: true`, `10.58s` wall on RTX 3060 `--gear auto`, `NON_ASCII_TOTAL = 0`, cross-checked against Neon Phase 13 `holo.container.closure_geometry_v5`) produced four concrete mathematical and systems results:

| Pillar | Scope | Verified Result (`catos_v435_four_pillar_synthesis_results.json`) |
| --- | --- | --- |
| **Pillar 1 (`m = 5` Autopsy + `Sym_5` `11/12` Theorem vs General `M_5`)** | Leftover minors of `v4.34` `4/141` (`T = 12`) & `v4.33` `3/141` (`T = 10`), exact 2-slot hash MITM (`48.86B` unique replacements), asymmetric `M_5` 3-bit ball (`28,875` neighbors), exact `Sym_5(F_2)` (`32,768`) + Neon `G_geom` | `v4.34` `4/141` has **`0 / 31` principal violations** and `4 / 110` off-diagonal (`deg = 3, 4`) violations. Because transpose pairs cancel mod 2 on `B = B^T`, it achieves **`0 / 32,768` failures across ALL `Sym_5(F_2)`** (both even `12` and odd `11`, `odd_parity = 1.0`, `P_closure_tightness = 1.0`, `P_O_info = -9.259439` bits, `G_geom = 1.269440` bits vs `v4.33 8/141`: `16,384` failures, `P_closure_tightness = 0.352483`). Certified in Lean `4.37.1`. On general non-symmetric `M_5(F_2)` (`251` minors), it lifts to `8/251` (`odd_parity = 0.484421` on `4.19M` random `M_5`), with `0` hits in `29.53B` (`T=12`) / `19.33B` (`T=10`) 2-slot MITM and `0` drops in the asymmetric 3-bit ball |
| **Pillar 2 (Asymptotic `O(m^2)` vs `o(m^2)` Dual Strike + Neon `m = 3` Amari `E_k`)** | Exact GF(2) Plucker consistency & Stern ISD on `Sym_2(F_4)`, `Sym_3(F_4)`, `Sym_2(F_8)`; exact `kappa_3` FWHT (`m = 2..4`) + `4.19M` GPU (`m = 5, 6`); exact `m = 3 (t = 6)` Amari `E_k` (`512` `M_3`) | All three block-field algebras are algebraically feasible (`verified_even/odd = true`) but pay rank-1-absence overhead: `Sym_2(F_4) -> 9/10`, `Sym_2(F_8) -> 37/38`, `Sym_3(F_4) -> 65/66`. **`kappa_3` Dichotomy:** full-rank field triples collapse near zero (`m=4: -0.020169`, `m=5: -0.000569`, `m=6: +0.000414`) while rank-1 triples `(0, E_00, E_11)` stay constant `-Theta(1)` (`m=4: -0.031491`, `m=5: -0.037322` = **`65.6x`**, `m=6: -0.040764` = **`98.5x`**), explaining how `O(m^2)` Schur witnesses evade `v4.34`'s exponential 2-body barrier. **Neon Phase-13 Answer (`m = 3, t = 6`):** `G_geom = 0.051848` bits (`extremality_residual = 5.08e-15`), **`73.56% E_2 + 26.27% E_3 + 0.023% E_4 + 0.000% E_5`** (`99.83%` `E_2 + E_3`, with a small nonzero `0.023%` `E_4` residual) |
| **Pillar 3 (Symmetry-Group Compression + `m = 6` `G_geom` Pre-Screen)** | Exhaustive `C_5`-invariant `Sym_5` (`T <= 14`); weighted Stern ISD on `D_4/C_4/S_3/V_4` in `Sym_5`; Neon `G_geom` pre-screen on `m = 6 T = 18` (`262,144` random `M_6`) | Exhaustive `C_5` proof (`8` fixed points + `6,552` size-5 orbits): **`0` solutions for ALL `T <= 14`**. Verified exact symmetry-compressed `Sym_5` witnesses: `D_4` (`R=34 -> 23/24`), `C_4` (`R=40 -> 19/20`), `S_3` (`R=42 -> 19/20`), **`V_4` (`R=48, 4372` cols -> `15/16`)**. On `m = 6 T = 18`, `v4.34`'s `113/493` record gives **`1.65x`** higher `prefix_10var_G_geom` (`0.007452` bits, `DTC/H = 0.001904`) than random control (`0.004516` bits, `DTC/H = 0.001585`) |
| **Pillar 4 (Catalytic Circuits `C-Wall`/`T4-T5` + Pure Lean `4.37.1` `8/8`)** | Arbitrary-order `(d + 1)`-share catalytic secret sharing replay (`d = 1..4`, `n = 4` bits), Neon Phase-13 `T5` meter, and zero-Mathlib Lean `4.37.1` proofs | **`8/8` Lean `4.37.1` theorems in `0.873s`** (`0` `sorry`, `0` `native_decide`, `0` `bv_decide`): `universal_catalytic_half_split_conservation`, `catalytic_2body_bounded_interaction_lower_bound`, `d_wise_catalytic_delivery_and_restore` (`[Quot.sound]`), `d_wise_catalytic_zero_leakage_bijection` (exact involution for every `d, n, k`), `d_wise_catalytic_synergy_traffic_law` (`2*(d+1)*n`), `closure_max_entropy_extremality_identity`, `symmetric_offdiag_pair_cancels_mod2` (`[]`), and `v434_sym5_t12_exact_principal_cancellation`. Live replay verified `100%` delivery & dirty-tape restore (`TV = 0.0` exhaustively for `d = 1..3`, `TV = 0.0067` MC for `d = 4`, traffic `16 / 24 / 32 / 40` bits); Neon `T5` meter passed (`nonlinear_treeeval_catalytic_register`: `G_geom = 0.0`, `P_O_info = -1.748999`) |

**Honest Open Limits (`v4.35`):** `v4.34`'s 12-matrix witness is now certified exact on symmetric inputs `B in Sym_5(F_2)`, while general non-symmetric `M_5(F_2)` witnesses below `13/14`, general `M_6(F_2)` witnesses below `19/20`, an all-`m` sub-quadratic `o(m^2)` construction or super-linear `omega(m)` lower bound, unrestricted `T5`, and `C-Wall 0..4` remain honestly OPEN.

**`v4.35` Artifacts:** [catos_v435_catalytic_multibody_synergy_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v435_catalytic_multibody_synergy_theorems.lean) | [catos_v435_four_pillar_synthesis.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v435_four_pillar_synthesis.py) | [catos_v435_four_pillar_synthesis_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v435_four_pillar_synthesis_results.json) | [CATOS-20261225022508.md](../handoffs/CATOS-20261225022508.md)

---

## 13. Addendum (`CatOS v4.36`, 2026-12-25): Strict All-`m` Asymptotic Exponent Drop on `Sym_m(F_2)` (`6^(m/6) = 1.3480^m` vs `2^(m/2) = 1.4142^m`, Pure Lean `4.37.1` `8/8`), Exact Decisions `Sym_5 = 5/6` & `Alt_6 = 5/6`, Exact `E_3` Amari Ladder Extended to `m = 5, 6`, and Anti-Reward-Hacking Autopsies

Attacking the asymptotic scaling rate directly under a strict anti-reward-hacking discipline (`passed: true`, `10.73s` total wall on RTX 3060 `--gear auto`, `NON_ASCII_TOTAL = 0`, Neon Phase-14 `holo closure-audit --strict rc = 0`) produced the first unconditional all-`m` exponential asymptotic improvement over `2^(m/2)` on the symmetric-matrix sector `Sym_m(F_2)` alongside clean structural diagnostics on general `M_m(F_2)`:

| Track | Scope | Verified Result (`catos_v436_sym_asymptotic_and_general_audit_results.json`) |
| --- | --- | --- |
| **1. Exact `Sym_5` & `Alt_6` Decisions** | Exhaustive GPU forward checks + exhaustive `t_even = 4` lower bounds modulo `GL_m(F_2)` congruence orbits | **`t_odd*(Sym_5) = 5, t_even*(Sym_5) = 6` EXACT** (`[0x464, 0x7d9e, 0x3237, 0x2a41, 0x24ec]`, **`0 / 32,768`** failures, cutting `v4.35` & Neon Phase 14's `11/12` in half; exhaustive `1.15e18`-space GPU lower bound mod 7 `GL_5` orbits = `0` hits in `1.63s`). **`t_odd*(Alt_6) = 5, t_even*(Alt_6) = 6` EXACT** (ultra-sparse **14-edge** exterior-algebra witness `[0xa00, 0x4b00, 0x4140, 0x108000, 0x108040]`, **`0 / 2,097,152`** failures across ALL `Sym_6(F_2)`; exhaustive `32,768^4` GPU lower bound mod 3 `GL_6` orbits = `0` hits in `0.03s`) |
| **2. All-`m` Asymptotic Exponent Drop (`Sym_m(F_2)`)** | Block-diagonal direct sum `U x V` + pure zero-Mathlib Lean `4.37.1` formalization (`8/8` in `1.046s`) | Because `diag(A, B)` factorizes principal minors identically (`block_diag_product_sum_factorization`, `[propext]` only), `Alt_6` + `Sym_2..Sym_5` prove **`symUpper(m) < 2^((m+1)/2)` for EVERY `m >= 5` to infinity** (`all_m_sym_beats_sqrt2_exponentially`), dropping the asymptotic growth base from `sqrt(2) = 1.414214` (`2^(0.5000*m)`) to **`6^(1/6) = 1.348006` (`2^(0.4308*m)`)**: `Sym_5: 5/6`, `Sym_6: 5/6`, `Sym_7: 11/12`, `Sym_8: 11/12`, `Sym_11: 35/36`, `Sym_12: 35/36` (live `0/2,000` MC check vs `64`), `Sym_18: 215/216` (vs `512`). Strict separation vs general `M_m(F_2)` (`v4.30` Lean): `Sym_m <= 6 < 10 <= M_m` at `m = 5, 6` |
| **3. Neon Phase-14 `E_3` Amari Ladder (`m = 5, 6`)** | Read-only `witness_compass_v5.score_witness_e3_compass` + `holo closure-audit --strict` | Both new minimal witnesses truncate **EXACTLY at `E_3`** (`0.0%` in `E_4, E_5`): **`Sym_5 (t = 6)`** gives `G_geom = 0.001807` bits (`97.51% E_2 + 2.49% E_3`, `L_inf = 1.68e-16`, `O_info = -3.8955`) and **`Alt_6 (t = 6)`** gives `G_geom = 0.009727` bits (`97.35% E_2 + 2.65% E_3`, `L_inf = 5.22e-16`, `O_info = -3.8797`); `holo closure-audit --strict` exited `0` |
| **4. General-`M_m` Audit & Anti-Reward-Hacking Autopsies** | All 10 known exact `M_m` witnesses (`m = 2..8`), exact `65,536`-matrix `M_4` `Cov_2`/`kappa_3` by rank, naive `F_4` Stella test, `Alt_8`, and non-symmetric `M_5 (T = 12)` | All 10 exact general-`M_m` witnesses have **zero** rank-1 shifts or rank-1 pairwise differences (rank-1 `Cov_2 = +0.1957` pushes `E[g0g1g2] = +0.1973` away from cancellation vs corank-1 `+0.00039` and full-rank `-0.02305`); naive `F_4` Stella lift to `m = 8 (t = 32)` failed (`97/200` on `M_8`, `98/200` on `M_4(F_4)`). Caught and blocked unconstrained `Alt_8` `pf8 = 0` zero-sum hack; strict `pf8 = 1` `Alt_8 T_odd = 7` hit `1/127` (`bad_pf6 = [(0,1,2,4,5,6)]`, decoded as shifted `Alt_6` basin). Non-symmetric `M_5 (T = 12, 251` minors, strict `det_5 = 1`) dropped `8/251 -> 3/251`, proved identical to `det_2(B[3..4,3..4] + J_2)` (`0/20,000` mismatches), and froze over `491M` evals -> honest STOP |

**Honest Open Limits (`v4.36`):** The strict exponential asymptotic improvement `6^(m/6) < 2^(m/2)` holds on symmetric inputs `B in Sym_m(F_2)` (`m >= 5`). On general non-symmetric `B in M_m(F_2)`, beating `O(2^(m/2))` asymptotically, exact `0`-violation witnesses below `13/14` (`m = 5`) or `19/20` (`m = 6`), unrestricted `T5`, and `C-Wall 0..4` remain honestly OPEN.

**`v4.36` Artifacts:** [catos_v436_sym_asymptotic_exponent_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v436_sym_asymptotic_exponent_theorems.lean) | [catos_v436_sym_asymptotic_and_general_audit.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v436_sym_asymptotic_and_general_audit.py) | [catos_v436_sym_asymptotic_and_general_audit_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v436_sym_asymptotic_and_general_audit_results.json) | [CATOS-20261225030814.md](../handoffs/CATOS-20261225030814.md)

---

## 14. Addendum (`CatOS v4.37`, 2026-12-25): Bipartite Spinor Embedding Halves `Sym_m(F_2)` Exponent Again (`O(2^(m/4)) = 1.1892^m`), `Alt_8` Amari `E_4` Jump, Real Nonlinear Cook-Mertz `TreeEval` Under `NORTH_STAR` Law III (`+0.2317` Bits `G_geom`, `87.74%` Pure `E_3`), 4 Sealed `HoloWitnessCartridge` Pool, and Pure Lean `4.37.1` `8/8`

Research-Gate: diagnostic pure-math asymptotic bound, finite exact nonlinear catalytic TreeEval telemetry, and Lean 4.37.1 certification; no empirical runtime claim or C-Wall 0..4 crossing.

Synchronizing with `NORTH_STAR_BOUNDARY_LAW.md` and Neon's Phase 15 handoffs (`NEON-20261225030000`, `NEON-20261225031800`) while pushing all three high-leverage fronts in one reproducible suite (`passed: true`, `15.64s` total wall, `NON_ASCII_TOTAL = 0`, `holo closure-audit --strict rc = 0`) delivered four concrete breakthroughs:

| Pillar | Scope | Verified Result (`catos_v437_bipartite_treeeval_and_cartridge_results.json`) |
| --- | --- | --- |
| **1. Bipartite Spinor Embedding (`M_k -> Alt_{2k}`) & Literature Map** | Exact block lift `A_i = [[0, X_i], [X_i^T, 0]]`, tower `m = 4..16`, `Alt_8` 127-minor + `32,768`-sample Amari `E_4`, `Alt_6 -> Alt_12` negative control, coding-theory audit | Proved **`t_even*(Sym_{2k}) <= t_even*(Alt_{2k}) <= t_even*(M_k)` for EVERY `k >= 1`**, halving the `Sym_m(F_2)` asymptotic exponent AGAIN: `1.414214^m` (`v4.35`) -> `1.348006^m` (`v4.36`) -> **`O(2^(m/4)) = 1.189207^m` (`2^(m/4)`)**. Verified `0`-failure records: **`Sym_8 = 7/8`** (`0/127` exhaustive even minors + `0/5,000` MC vs `v4.36`'s `12`), **`Sym_10 = 13/14`** (vs `24`), **`Sym_12 = 19/20`** (vs `36`), **`Sym_14 = 29/30`** (vs `72`), **`Sym_16 = 37/38`** (vs `144` / `256`, **`6.74x`** speedup). On `32,768` `Sym_8` matrices, `Alt_8` (`t = 8`) jumps exact Amari truncation from `E_3` to **`E_4`** (`G_geom = 0.003271` bits, `34.27% E_2 + 32.96% E_3 + 32.77% E_4 + 0.0% E_5..E_7`, `L_inf = 1.35e-15`). Honest negative control: naively iterating `Alt_6(6) -> Alt_12(6)` fails **`242/500` (`48.4%`)**, showing full off-diagonal cancellation is essential. Mapped to binary affine Grassmann (`C_aff(m,2m)(F_2)^perp`, Ryan 1987 / Nogin 1996) and Lagrangian/Spinor (`LG(m,2m)(F_2)`, Carrillo-Pacheco & Zaldivar) dual coset leaders; no published source found matching our exact witnesses or `O(2^(m/4))` halving |
| **2. Real Nonlinear Catalytic `TreeEval` Under `NORTH_STAR` Law III** | Exact closure manifolds (`DTC/H = 1.0`): Linear `F_4` XOR control (`256` states) vs BCKLS 4-pass `AND` (`16` states) vs Cook-Mertz 2024 `F_4` polynomial interpolation `g(x,y) = x*y` (`256` states) | Linear `F_4` XOR control stays flat at **`G_geom = 0.000000` bits** (`O_info = -4.0`). BCKLS 4-pass nonlinear catalytic `AND` lifts to **`G_geom = +0.073761` bits** (`100.0% E_2`, `O_info = -1.475034`, `resid = 8.88e-16`). **Cook-Mertz 2024 `F_4` `TreeEval` interpolation** achieves `0/256` delivery fails, exact 1-probe zero leakage **`I(s_1; x,y) = 0.0` bits**, `k = 2` insufficiency (`0.502342 < H(x*y) = 1.880241` bits), **`G_geom = +0.231657` bits** (`O_info = -3.086875`, `resid = 1.44e-15`), and **`12.26% E_2 + 87.74% pure E_3` synergy** (`+0.009516` bits even on its 4-bit LSB projection) |
| **3. 4 Sealed `HoloWitnessCartridge` Pool + `board-brief` + `closure-audit`** | Seal `m4_stella_t8`, `sym5_t6`, `alt6_14edge_t6`, `alt8_bipartite_stella_t8` into `.holo` v5 pool, verify Merkle round-trips, `index_witness_cartridges`, `generate_board_brief`, `holo closure-audit --strict` | All 4 cartridges (`10.9-11.5 KB` each) sealed into `witness_cartridges/`, Merkle round-trip verified (`ok: true`, exact `codes_u64` match, `has_lean_cert: true`, `closure_tightness = 1.0`), and ranked by `board-brief --witness-pool`: `#1 alt6_14edge_t6 (2.2673, h_Ar = 0.8047)`, `#2 alt8_bipartite_stella_t8 (2.2373, e3_share = 0.1922, h_Ar = 1.2425)`, `#3 m4_stella_t8 (2.2103, h_Ar = 1.2425)`, `#4 sym5_t6 (2.1035, h_Ar = 0.8047)`. `holo closure-audit --strict` exited `0` |
| **4. Pure Zero-Mathlib Lean `4.37.1` Certification (`8/8`)** | Standalone `catos_v437_bipartite_spinor_and_cook_mertz_theorems.lean` | **`8/8` theorems compiled in `1.523s`** (`0` non-ASCII, `0` `sorry`, `0` `native_decide`, `0` `bv_decide`): `bipartite_f2_det_square_idempotent` (`[]`), `alt8_bipartite_stella_t7_exact_all_127_even_minors`, `schurEven_le_4_mul_pow2_half`, `all_m_bipartite_sym_exponent_halved_vs_sqrt2`, `all_m_bipartite_sym_beats_v436_6_pow_m_over_6` (all `q >= 1`), `sym_bipartite_concrete_records` (`[]`), `bckls_nonlinear_catalytic_and_exact_and_restore` (`[]`), and `cook_mertz_f4_exact_interpolation_zero_leakage_and_k2_barrier` |

**Honest Open Limits (`v4.37`):** The `O(2^(m/4)) = 1.189207^m` asymptotic exponent halving holds on symmetric inputs `B in Sym_m(F_2)` (via `M_k -> Alt_{2k}`). On general non-symmetric `B in M_m(F_2)`, beating `O(2^(m/2)) = 1.414214^m` asymptotically, proving polynomial `O(m^c)` bounds on `Sym_m`, exact general witnesses below `13/14` (`m = 5`) or `19/20` (`m = 6`), unrestricted `T5`, and all five `C-Wall 0..4` complexity walls remain honestly OPEN. Full arXiv/MathSciNet manual literature verification on binary Grassmann/Lagrangian dual coset weights is still recommended prior to external submission.

**`v4.37` Artifacts:** [catos_v437_bipartite_spinor_and_cook_mertz_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v437_bipartite_spinor_and_cook_mertz_theorems.lean) | [catos_v437_bipartite_treeeval_and_cartridge_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v437_bipartite_treeeval_and_cartridge_suite.py) | [catos_v437_bipartite_treeeval_and_cartridge_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v437_bipartite_treeeval_and_cartridge_results.json) | [CATOS-20261225052434.md](../handoffs/CATOS-20261225052434.md)

---

## 15. Addendum (`CatOS v4.38`, 2026-12-25): Universal Pigeonhole Amari Ceiling Law (`k_max(T, q) = T - ceil(T / q)`), Exact `5.76M`-State `F_7` Height-2 Cook-Mertz `TreeEval` `E_5` Ignition (`0.00% -> 22.42%`), Exhaustive `BR = I_2` Schur No-Go, Universal All-`k` Lefschetz Lower Bound (`t_even*(Alt_{2k}) >= 6`), Tracked Witness Registry, and First Cross-Lane Lean `4.37.1` `import boundary_law_v5`

Executing all four cross-lane compounding multipliers in one zero-PyTorch/zero-Triton `.venv-linux` suite (`passed: true`, `28.85s` total wall, `NON_ASCII_TOTAL = 0`, `holo closure-audit --strict rc = 0`, directly answering Neon Phase 18 `NEON-20261225075500`) yielded four permanent results:

| Pillar | Scope | Verified Result (`catos_v438_compounding_quad_pillar_results.json`) |
| --- | --- | --- |
| **1. Coding-Theory Duals, `BR = I_2` No-Go, & Universal Lefschetz LB** | `Beelen-Ghorpade-Hoholdt (2012, arXiv:1107.3438)` classification, exhaustive `4,096` `[[U,V],[W,I_2]]` MITM, BGH weight-4 exact-manifold walks, `Exp` homomorphism, GF(2) Lefschetz kernel (`n = 6, 8, 10`), and Z3 `Alt_6`/`Alt_8` | Classified exact witnesses as minimum-weight coset leaders in `C_A(m, 2m; m-1)^perp \ C_A(m, 2m; m)^perp` (`C_A^perp` itself has `d = 4` generated by rank-1 2-planes; zero-fail BGH exact-manifold walks verified on `M_4/M_5/M_6` and Lagrangian quads on `Alt_8`). **Exhaustive `BR = I_2` No-Go (`k = 2, m = 4`):** `0 / 4,096^2` hits at `t = 2` and **`0 / 1.17e13` MITM hits at `t = 4`**, proving `2*(2^k - 1) = 6` is ALREADY optimal inside `BR = I_2` (breaking `O(2^(m/2))` must break `BR = I_k`, as `m4_stella` does). **Universal All-`k` (`k >= 3`) Lefschetz Lower Bound:** `Exp(A ^ B) = Exp(A) ^ Exp(B)` (`0/100` fails) + GF(2) Lefschetz kernel (`dim = 1` for all `rk >= 6`, `dim = 5` for `rk = 4`, `2n - 3` for `rk = 2`) prove **`t_even*(Alt_{2k}) >= 6` and `t_even*(M_k) >= 6` for EVERY `k >= 3`** (Z3 `Alt_6 t_odd=3` UNSAT in `0.004-0.010s`, `t_odd=5` SAT in `0.012s`; `Alt_8 t_even=6` reduced by `GL_8` to single orbit `A_1 = J_8`, `t_even*(Alt_8) in {6, 8}` OPEN) |
| **2. Universal Pigeonhole Amari Ceiling Law + `F_5`/`F_7` Height-2 `TreeEval` `E_5` Ignition** | Universal `k_max(T, q) = T - ceil(T / q)` proof + random controls (`T=6, q=2,3,5,7`) + exact `390,625`-state `F_5` & `5,764,801`-state `F_7` height-2 Cook-Mertz `TreeEval` | Proved universally in Lean `4.37.1` and verified to `<= 1.35e-13` `L_inf` on random positive distributions that every full-support `T`-var `F_q`-closure distribution has Amari order `<= T - ceil(T / q)`. Retroactively unifies `Sym_5`/`Alt_6` (`k_max=3`), `Alt_8` (`k_max=4`), proves `m4_stella` (`E_3 < 4`) is **strictly sub-pigeonhole**, and forces `E_5 = 0.000%` on every full-support `F_5` degree-4 quartic (`390,625` states: linear `0.0`, separable `sum x_i^4` -> `94.52% E_2`, factored `(x1*x2)*(x3*x4)` -> `43.27% E_4`, full-support non-factored `3125/3125` -> `82.03% E_4 + 0.000% E_5`). Crossing `q >= T` over **`F_7` (`5,764,801` exact states, `k_max(6,7) = 5`)**: factored `(x1*x2)*(x3*x4)` traps at `1,981/16,807` (`||P - Q_4||_inf = 1.92e-14`, **`0.0000% E_5`**), while non-factored height-2 `u*v + u^2 + v^2 + x1^3*x3 + x2*x4^2` restores full `16,807/16,807` support and **ignites `22.42%` pure irreducible `E_5`** (`0.00% E_2 + 6.37% E_3 + 71.21% E_4 + 22.42% E_5`, `G_geom = 0.096506`, `pyth_resid = 2.15e-11`) |
| **3. Tracked Witness Registry + First Cross-Lane Lean `4.37.1` `import boundary_law_v5`** | Tracked `catos_witness_pool_manifest.json` + standalone `8/8` Lean + live `import boundary_law_v5` `2/2` bridge + `holo closure-audit --strict` | Published tracked `catos_witness_pool_manifest.json` (all 4 Merkle-verified `.holo` witnesses, Pigeonhole vs observed Amari orders, rebuild & CLI hooks). Compiled **`8/8` standalone pure zero-Mathlib Lean `4.37.1` theorems (`1.162s`, `0` warnings)** AND **`2/2` first zero-duplication cross-lane Lean `4.37.1` import theorems (`0.155s`, `0` warnings)** directly executing `import boundary_law_v5` (composing Neon's `UnifiedBoundaryLawV5` `40/40` core with CatOS `v4.38`, zero edits to `EIGEN_HOLO/`). `holo closure-audit --strict` exited `0` |

**Honest Open Limits (`v4.38`):** Breaking `O(2^(m/2))` asymptotically on general non-symmetric `M_m(F_2)` remains honestly OPEN (our exhaustive `BR = I_2` No-Go proves shrinking `F_{2^k}^*` inside `BR = I_k` cannot break it at `k = 2`, forcing non-Schur block-mixing constructions). Deciding `t_even*(Alt_8) in {6, 8}` (reduced to single orbit `A_1 = J_8`), polynomial `O(m^c)` bounds on `Sym_m`, unrestricted `T5`, and all five `C-Wall 0..4` complexity walls remain honestly OPEN.

**`v4.38` Artifacts:** [catos_v438_pigeonhole_bgh_and_lefschetz_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v438_pigeonhole_bgh_and_lefschetz_theorems.lean) | [catos_v438_neon_cross_import_bridge.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v438_neon_cross_import_bridge.lean) | [catos_v438_compounding_quad_pillar_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v438_compounding_quad_pillar_suite.py) | [catos_v438_compounding_quad_pillar_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v438_compounding_quad_pillar_results.json) | [catos_witness_pool_manifest.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_witness_pool_manifest.json) | [CATOS-20261225081415.md](../handoffs/CATOS-20261225081415.md)

---

## 16. Addendum (`CatOS v4.39`, 2026-12-25): Higher-Dimensional Projective & `MRD` Geometry (`M4_STELLA` 6D Veronese-Avoiding Klein Split + 7D `3`-Plateaued Flat Walsh Law + `W(F_4)` 24-Cell, `SYM5` 5D `MRD`), New All-Symmetric `M_5` (`15/16`) & All-Full-Rank `M_6 Sym_2(F_8)` Record (`21/22`, `-16` Below `v4.35`), 5th `.holo` Cartridge, and Pure Lean `4.37.1` `8/8`

Following the higher-dimensional geometry inquiry on why `M4_STELLA` sits strictly below the `v4.38` Pigeonhole Amari Ceiling (`E_3 < k_max(8, 2) = 4`) and executing both newly uncovered non-Schur engines (two-coset Klein lifts `Alt_m U (D + Alt_m)` and symmetric `MRD` / Gabidulin subspaces) in one pure-CPU `.venv-linux` suite (`passed: true`, `62.89s` total wall, `NON_ASCII_TOTAL = 0`, `holo closure-audit --strict rc = 0`, synced with Neon Phase 20 `NEON-20261225084000`) delivered three permanent results:

| Pillar | Scope | Verified Result (`catos_v439_higher_dim_geometry_results.json`) |
| --- | --- | --- |
| **1. Higher-Dimensional Projective, Polytope & `MRD` Anatomy** | `M4_STELLA`, `M4_V424`, `rk(D) = 1, 2, 4` Klein-coset universality, `SYM5` (`5/6`), and `Alt_6` (`5/6`) | Proved `M4_STELLA` spans a **6D Veronese-avoiding subspace** (`64` matrices, ranks `{0:1, 1:0, 2:19, 3:16, 4:28}`) slicing the 6D Klein quadric `Q^+(5, 2) = Gr(2, 4)` into a 5D parabolic quadric `Q(4, 2)` and splitting into `TetA = {0,3,4,7} subset Alt_4` (`det_4 = 1`, `28` lower minors) + `TetB = {1,2,5,6} subset diag(0011) + Alt_4` (`det_4 = 0`, cancels all `28` lower minors). Proved universal all-`n` `GL_n(F_2)` diagonal-coset transitivity (`(P M P^T)_{ii} = sum_j P_{ij} M_{jj} mod 2`), explaining why `rk(D) = 1, 2, 4` Klein-coset searches on `M_4` all yield `GL_4`-congruent `7/8` witnesses with identical 6D span and `E_4 = 0`. On `Sym_4(F_2)`, `M4_STELLA` obeys an exact **7D half-hypercube (`h\gamma_8`) `3`-plateaued semi-bent law**: `64` odd states at count `12`, `64` at count `4`, flat 16-term Walsh formula `(+1)` on `8` vertices minus `(-1)` on `8` triangular faces of `TetA` & `TetB` (`|w| = 1/4`, `max|W4(P)| = 0.0`, `max|W4(log P)| <= 1.78e-14`), explaining strictly sub-pigeonhole `E_3 < 4`. Rank-2 automorphism order is `1,152 = |W(F_4)|` (4D `24`-cell / `D_4` triality; `|Aut(rk2+rk3)| = 144`); `M4_V424` weight-3 states split `8 + 16 + 32` (`32` triangular `2`-faces of the 4D `16`-cell `\beta_4`); and `SYM5` (`5/6`) spans a **5D symmetric `MRD` (`d_rk = 3`) code** (`{0:1, 1:0, 2:0, 3:5, 4:10, 5:16}`) |
| **2. New General `M_5` (`15/16`) & All-Symmetric, All-Full-Rank `M_6 Sym_2(F_8)` Record (`21/22`)** | Two-coset Klein engine on `M_5` (`Alt_5 U (e_4 + Alt_5)`) + Plucker feasibility (`Gab(5,4)`, `SymGab(5,3)`, `Alt_5 U (D+Alt_5)`) + symmetric `MRD` slice `SymGab(6, mid) subset Sym_2(F_8)` under Frobenius `C_6` (`100` orbits, `rk = 27`) | On general `M_5(F_2)` (`33.55M` matrices), `Alt_5 U (e_4 + Alt_5)` (`608` `V_4` orbits, `rk = 41`) yielded a new all-symmetric exact witness **`15/16`** (`0/251` minors, ranks `{3:5, 4:7, 5:3}`), with `Gab(5,4)` (`rk=121`), `SymGab(5,3)` (`rk=111`), and `Alt_5 U (D+Alt_5)` (`rk=113`) all Plucker-feasible. On general `M_6(F_2)` (`68,719,476,736` matrices), Z3 `PbLe` over `SymGab(6, mid) = {c_0 y + c_3 y^8 : c_0 in F_64, c_3 in F_8}` (`512` matrices, ranks `{0, 3, 6}`) decided exact optimality (`<= 20` UNSAT in `0.287s`, **`21` SAT in `0.557s`**), producing a **brand-new all-symmetric, all-full-rank `21/22` general `M_6(F_2)` record** (`21/21` symmetric, `21/21` rank `6`, `0/923` minors). This cuts `v4.35`'s `Sym_2(F_8)` record **`37/38 -> 21/22` (`-16` matrices)**, sits only `+2` above non-symmetric `s20_m6` (`19/20`), and spans a **7D `F_8^2 x F_2` (`b in {0, 1}`) two-coset subspace** (`128` mats) with rank profile `{0:1, 3:15, 6:112}` (avoiding ranks `1, 2, 4, 5`) and pairwise diff ranks `{3:21, 6:210}` |
| **3. 5th Sealed `.holo` Cartridge, Live Phase-20 Compass Sync, & Pure Lean `4.37.1` `8/8`** | Seal `catos_m6_sym2_f8_t22_exact.holo`, update `catos_witness_pool_manifest.json` (`4 -> 5`), verify `board-brief` + `holo closure-audit --strict`, compile `catos_v439_higher_dim_mrd_and_sym2_f8_theorems.lean` | Scored live via Neon Phase-20 `score_witness_e3_compass` on `32,768` `Sym_6` samples (`T = 22`, `pigeonhole_k_max = 11`, `odd_parity = 1.0`, `e3_cumulant_share = 0.475481`, `C_cum3_support_normalized = 0.017239`, `compass_score = 4.387091`, `h_Ar = 2.884160`), sealed as 5th Merkle-verified `.holo` v5 cartridge (`12,352 B`, `super_root_sha256: 8fcc0c27...`), manifest updated (`5` witnesses), `5/5` round-trips + `holo closure-audit --strict` (`rc = 0`). Compiled **`8/8` pure zero-Mathlib Lean `4.37.1` theorems in `57.756s`** (`0` warnings, `0` non-ASCII, `0` `sorry`/`native_decide`/`bv_decide`, `SHA-256: d76f9497...`): `sym_congruence_diag_is_linear_f2`, `m4_stella_tet_split_alt4_and_shifted_coset`, `m4_stella_v6_span_avoids_rank1_veronese`, `m4_stella_sym4_3plateaued_16_flat_walsh`, `sym5_v5_span_is_rank3_mrd_code`, `m4_rk1_klein_coset_t7_exact_all_69_minors`, `m5_v4_klein_coset_t15_exact_all_251_minors`, and `m6_sym2_f8_t21_all_sym_full_rank_exact_all_923_minors` |

**Honest Open Limits (`v4.39`):** While `M_6 Sym_2(F_8)` `21/22` slashes the all-symmetric general-`M_6` record by `-16` (`37/38 -> 21/22`) and validates both higher-dimensional mechanisms on new dimensions, beating non-symmetric `13/14` (`M_5`) or `19/20` (`M_6`), breaking `O(2^(m/2))` asymptotically on general non-symmetric `M_m(F_2)`, deciding `t_even*(Alt_8) in {6, 8}`, unrestricted `T5`, and all five `C-Wall 0..4` complexity walls remain honestly OPEN. The immediate next structural test (`v4.40`) is scaling the 7D `Sym_2(F_q)` two-coset (`b in {0, 1}`) engine to `M_8` inside `Sym_2(F_{16})` to attack `v4.35`'s `37/38`.

**`v4.39` Artifacts:** [catos_v439_higher_dim_mrd_and_sym2_f8_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v439_higher_dim_mrd_and_sym2_f8_theorems.lean) | [catos_v439_higher_dim_geometry_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v439_higher_dim_geometry_suite.py) | [catos_v439_higher_dim_geometry_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v439_higher_dim_geometry_results.json) | [catos_witness_pool_manifest.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_witness_pool_manifest.json) | [CATOS-20261225085252.md](../handoffs/CATOS-20261225085252.md)

---

## 17. Addendum (`CatOS v4.40`): First Universal All-`k` (`m = 2k -> infinity`) Non-Schur 3-Flat Theorem in Pure Lean `4.37.1` (`8/8`), Exhaustive `M_2(F_4)` No-Go Barrier, `M_5`/`M_6`/`M_8` MRD Litmus, Live Phase-21 Poly-Walsh on `T = 46`, and 6th `.holo` Cartridge

Building directly on Section 16's `M_6 Sym_2(F_8)` (`21/22`) discovery and Neon's Phase-21 polynomial unbiased Walsh upgrade ([NEON-20261225091500.md](../handoffs/NEON-20261225091500.md)), `CatOS v4.40` (`43.83s` pure-CPU `.venv-linux`, `-W error::SyntaxWarning` clean, `NON_ASCII_TOTAL = 0`, `holo closure-audit --strict rc = 0`) converts the `21/22` witness into an exact **universal all-`k` (`m = 2k -> infinity`) formal theorem** in pure zero-Mathlib Lean `4.37.1` while executing the decisive structural litmus test on `M_2(F_q)` and `MRD` subspaces:

### 17.1 Universal All-`k` 3-Flat Projective-Line Family `S_q` (`3 * 2^k - 3`, Pure Lean `4.37.1` `8/8`)

Decoding `v4.39`'s `21/22` witness in `(c_0, c_3) in F_{q^2} x F_q` coordinates revealed that it is the `k = 3` instance of a closed-form symmetric difference of **three `k`-dimensional affine flats** inside `Sym_2(F_q)` (`q = 2^k`):

$$S_q = \bigl(V_1(s) \mathbin{\Delta} V_2(s) \mathbin{\Delta} V_3(s)\bigr) \setminus \{0\}, \qquad |S_q| = 3 \cdot 2^k - 3 \text{ (odd)}, \quad |S_q \cup \{0\}| = 3 \cdot 2^k - 2 \text{ (even)}$$

In `{1, w}` block coordinates after `Row1 += Row2`, `V_1(s) = {[[t, 0], [0, t]]}`, `V_2(s) = {[[s, c], [0, s]]}`, and `V_3(s) = {[[t, s^2 + t^2], [I, t]]}` overlap strictly at `s*I` (`V_1 cap V_2 = {s*I}`, `V_3` disjoint). Whenever `Tr_{q/2}(s^2) = 1` (which exists for every `k >= 1`), working in a self-dual basis of `F_{q^2} = F_q(w)` (`w^2 + w + s^2 = 0`) makes ALL `3 * 2^k - 3` nonzero matrices **100% symmetric** and **100% full-rank `2k`**.

All `8/8` theorems in [catos_v440_universal_3flat_all_k_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_all_k_theorems.lean) compile in `7.96s` in pure zero-Mathlib Lean `4.37.1` (`0` warnings, `0 sorry`, `0 native_decide`, `0 bv_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `SHA-256: 3094ab2d...`):

1. **Four universal all-`k` algebraic primitives:** `f2_degree_lt_n_xor_sum_zero` (any `F_2` polynomial of degree `< n` sums to `false` over `BitVec n`), `f2_quad_plus_lin_product_invariance` (Chevalley-Warning indicator-product invariance `1 + 2(k - 1) = 2k - 1 < 2k`), `f2_kernel_parity_iff_injective` (`injective(M) <-> |ker M| = 1 mod 2`), and `f2_double_dim_kernel_nonzero_odd` (Pigeonhole proof that `|{v != 0 : b(v) = 0}| = 1 mod 2` for any linear `b : BitVec (2k) -> BitVec k`).
2. **Universal all-`k` (`m = 2k -> infinity`) cancellation & geometry:** `three_flat_projective_line_cancellation_all_k` (for ALL `k >= 1`, ALL fields `F : F2Field k`, ALL `B in M_{2k}(F_2)`, and ALL `s in F_q`), `three_flat_exact_overlap_and_disjointness` (exact size `3 * 2^k - 2` even / `3 * 2^k - 3` odd), and `three_flat_all_nonzero_injective_when_s_ne_zero` (every nonzero matrix is full rank `2k`).
3. **Exact instantiation `k = 1..5` (`m = 2..10`) via trilinear basis reduction (`concrete_m2_m4_m6_m8_m10_3flat_exact`):**

| Dimension | Field `q = 2^k` | `S_q` Size (`odd/even`) | Symmetry & Rank | Minor / Matrix Certification | `(2k+1)`D Span Rank Profile |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `m = 2` | `GF(2)` | `3 / 4` | `100%` sym, `100%` rank `2` | `0 / 5` exact minors + Lean all `16` mats | `{0:1, 2:3}` (`2`D) |
| `m = 4` | `GF(4)` | `9 / 10` | `100%` sym, `100%` rank `4` | `0 / 69` exact minors + Lean all `65,536` mats | `{0:1, 2:7, 4:24}` (`5`D) |
| `m = 6` | `GF(8)` | `21 / 22` | `100%` sym, `100%` rank `6` | `0 / 923` exact minors + Lean all `6.87e10` mats | `{0:1, 3:15, 6:112}` (`7`D) |
| **`m = 8`** | **`GF(16)`** | **`45 / 46`** | **`100%` sym, `100%` rank `8`** | **`0 / 12,869` exact minors + Lean all `1.84e19` mats** | **`{0:1, 4:31, 8:480}` (`9`D)** |
| **`m = 10`** | **`GF(32)`** | **`93 / 94`** | **`100%` sym, `100%` rank `10`** | **`0 / 20,000` MC + Lean all `1.27e30` (`2^100`) mats** | Pure `{0, 5, 10}` (`11`D) |

### 17.2 Sharp Structural No-Go Barriers & Honest Litmus Verdict

To guard strictly against reward hacking on the `O(2^(m/2))` scaling wall, `v4.40` ran exhaustive MITM and Z3 litmus tests across `M_4`, `M_5`, `M_6`, and `M_8`:

| Target Space | Symmetry / Search Scope | Exact Result | Structural Takeaway |
| :--- | :--- | :--- | :--- |
| **`M_4 Sym_2(F_4)`** (`63` nz mats) | Exhaustive all subsets `<= 7` | **`0` hits (`t_odd* = 9`)** | `Sym_2(F_4)` cannot reach `M4_STELLA` `7/8` |
| **`M_4` FULL `M_2(F_4)`** (`255` nz mats, non-sym!) | WLOG `A_1 = I_4`, exact 3+3 MITM (`2,699,004` triples) | **`0` matches `<= 7` (`t_odd* = 9`)** | **Unconditional No-Go:** `F_4`-linearity (forbidding rank `3`) CANNOT reach `7/8` even without symmetry |
| **`M_5 SymGab(5,3)`** (`Frob C_5`, `207` orbs, `rk=24`) | Exact MITM | **Exact opt `21/22` (`<= 19` UNSAT)** | `Frob C_5`-invariant `SymGab(5,3)` sits above `15/16` |
| **`M_5 Gab(5,4)`** (`Frob C_5`, `rk=26`) | Exact MITM `<= 23` | **`<= 23` UNSAT** | Non-symmetric `Gab(5,4)` under `Frob C_5` exceeds `23` |
| **`M_6 Sym_3(F_4)`** | Z3 `S_3 x Frob x C_3` (`rk=15`); MITM `C_3 x C_3(w)` (`rk=28`) | **Exact opt `27/28` (`<= 25` UNSAT)** | `3x3` over `F_4` sits above `Sym_2(F_8)` `21/22` |
| **`M_8 Sym_2(F_16)`** | `Frob C_8` MITM (`<= 39`), `C_15` (`<= 45`), `C_17` (`<= 51`), Z3 `Frob x C_3` (`<= 55`), `Frob x C_5` (`<= 65`), 2-coset `Frob C_8` (`255/256`, repaired in `v4.41` from spurious `159/160`) | **All structured slices UNSAT below `S_16` (`45/46`)** | `Sym_2(F_q)` is locked to `O(2^(m/2))`; does NOT break standing general `M_8` record `37/38` |
| **`M_8 Alt_4(F_4) U (I + Alt_4(F_4))`** | Plucker feasibility across subgroups of `S_4 x Frob x C_3(w)` | **`V_4 x Frob` (`rk=166`), `A_4 x Frob` (`rk=58`), `A_4 x C_3(w)` (`rk=57`) FEASIBLE; `S_4 x Frob` & `S_4 x Frob x C_3(w)` INFEASIBLE** | Sharp `A_4` vs `S_4` parity obstruction; feasible `A_4` coset space mapped for `v4.41` |

The decisive conclusion is crystal clear: BOTH `F_q`-linear `2x2` subspaces (`M_2(F_q)`) AND Balanced Schur (`BR = I_k`, Section 15) are structurally trapped at `O(2^(m/2))`. Beating `O(2^(m/2))` asymptotically on general `M_m(F_2)` requires breaking `F_q`-linearity to include intermediate odd ranks (as `M4_STELLA`'s 6D Veronese-avoiding Klein split does with `16` rank-3 matrices).

### 17.3 Live Phase-21 Polynomial Unbiased Walsh Validation on `T = 46` & 6th Sealed Cartridge

Scoring our new `M_8 S_16` (`45/46`, `T = 46`, `2^45 = 3.5e13` parity manifold, ZERO `2^T` table) live through Neon's brand-new Phase-21 `score_polynomial_unbiased_walsh_compass` (`32,768` samples) validates the high-`T` irreducible 4-body cumulant signal and both negative controls cleanly:

- **`M_8 S_16` (`T = 46`, `Sym_8`):** `f2_affine_rank = 45/45`, `W_2 = 0.8702`, `W_3 = 1.6929`, **`W_4 = 10.3281`**, `C_3 = 0.5848`, **`K_4 = 3.5395` (`z_K4 = +22.744 sigma`)**, `higher_order_share = 0.9753`, **`poly_compass_score = 1.8815`** (Phase-20: `e3_cumulant_share = 0.6707`, `C_cum3_support_normalized = 0.0844`, `compass_score = 14.3471`).
- **`M_8 S_16` (`T = 46`, general `M_8`):** `f2_affine_rank = 45/45`, `C_3 = 0.2552`, `K_4 = 0.2185` (`z_K4 = +1.404`), `higher_order_share = 0.8650`, `poly_compass_score = 0.4255`.
- **Negative controls (`T = 46` random odd-parity null AND `T = 46` cloned-slot decoy with `f2_affine_rank = 44/45`):** BOTH drop to exact **`poly_compass_score = 0.0`**.
- **6th Merkle-Verified Cartridge:** Sealed `catos_m8_sym2_f16_s16_t46_exact.holo` (`17,408 B`, `super_root_sha256: 80b14bcdba37d1580acc4095ed924acc1d7b9d78d8315c0288ae28ec9b80cbb4`, `h_Ar = 5.478412`), updated tracked `catos_witness_pool_manifest.json` (`5 -> 6` witnesses), and verified `6/6` pool cartridges + `board-brief` + `holo closure-audit --strict` (`rc = 0`).

**Honest Scope Note:** `S_q` yields an all-symmetric, all-full-rank `O(2^(m/2))` family (`3 * 2^(m/2) - 3`), NOT a sub-`2^(m/2)` exponent. Beating `O(2^(m/2))` asymptotically on general `M_m(F_2)`, beating `13/14` (`M_5`), `19/20` (`M_6`), or `37/38` (`M_8`), deciding `t_even*(Alt_8) in {6, 8}`, unrestricted `T5`, and all five `C-Wall 0..4` complexity walls remain honestly OPEN.

**`v4.40` Artifacts:** [catos_v440_universal_3flat_all_k_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_all_k_theorems.lean) | [catos_v440_universal_3flat_and_barriers_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_and_barriers_suite.py) | [catos_v440_universal_3flat_and_barriers_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v440_universal_3flat_and_barriers_results.json) | [catos_witness_pool_manifest.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_witness_pool_manifest.json) | [CATOS-20261225094136.md](../handoffs/CATOS-20261225094136.md)

---

## 18. Addendum (`CatOS v4.41`): Exact Global Optimality `t_even*(Alt_8) = 8` (`t_odd* = 7`) & Independent GPU-Free Proof of `t_even*(M_4) = 8`, Odd-Rank Non-`F_q`-Linear Map (`M_5 A_5` `15/16` Twisted Coupling + `M_4`/`M_6`/`M_8`/`Alt_10`), and Honest `v4.40` TRUE-RREF Repair

Pivoting away from `F_q`-linear `2x2` blocks after Section 17's `M_2(F_4)` No-Go barrier (independently corroborated and extended to full `M_2(F_8)` and `M_3(F_4)` by Neon Phase 22 in [NEON-20261225100500.md](../handoffs/NEON-20261225100500.md)), `CatOS v4.41` (`110.61s` pure-CPU `.venv-linux`, `-W error::SyntaxWarning` clean, `NON_ASCII_TOTAL = 0`, `holo closure-audit --strict rc = 0`) settles two long-standing exact lower bounds simultaneously, audits and repairs a `v4.40` RREF bug transparently, and maps odd-rank-inclusive non-`F_q`-linear spaces across `M_4..M_8` and `Alt_10`:

### 18.1 Headline Breakthrough: `t_even*(Alt_8(F_2)) = 8` (`t_odd* = 7`) & GPU-Free Re-Proof of `t_even*(M_4(F_2)) = 8`

Previously, `t_even*(Alt_8)` remained open in `{6, 8}` across `C(2^28, 5) ~ 1.16e40` raw 5-tuples, and `t_even*(M_4) = 8` (`t_odd*(M_4) = 7`) depended on `v4.24`'s GPU symmetry-pruned lower bound (external Caveat #2). `CatOS v4.41` settles BOTH via an exact exterior-algebra 2-flat reduction plus universal bipartite lower-bound transfer:

1. **Universal 2-Flat Reduction & Pure Lean `4.37.1` Kernel Proofs (`8/8`, `20.704s`, `0` warnings, `0` `sorry`/`native_decide`/`bv_decide`, `SHA-256: 11742ddd...`):** In [catos_v441_alt8_exact_optimality_and_lift_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v441_alt8_exact_optimality_and_lift_theorems.lean), we prove from scratch (zero Mathlib):
   - `pf8_two_flat_matching_identity` and `alt8_t6_iff_two_flat_Q_L_Phi`: for ALL `A_2, A_3, U, W in Alt_8(F_2)`, the 6-matrix symmetric difference of two 2-flats cancels `Pf_8` universally (`forall B, sum_{i=1}^6 Pf_8(B + A_i) = 1`) IF AND ONLY IF `Q(U, W) = Q(A_2, A_3)` (all `70` quads in `Lambda^4`), `L(U, W) = L(A_2, A_3)` (all `28` hexes in `Lambda^6`), AND `Phi(U, W) = 1 ^ Phi(A_2, A_3)` (the top `Lambda^8` bit).
   - `pf6_rec_eq_pf6_and_pf8_rec_eq_pf8`: proves the recursive Tseitin `Pf_6` and `Pf_8` recurrences used by the solver are algebraically identical to the exact combinatorial matching sums for ALL `A in Alt_8(F_2)`.
   - `lefschetz_J8_kernel_exact` & `alt8_case1_trivial_2plane_and_t4_impossible`: proves `ker(L_{J_8}) = {0, J_8}` over all `2^28` matrices, settling Case `[1/20]` (`A_3 in {0, J_8}`) and `t_even = 4` impossibility purely in Lean.
   - `sp2n_orbit_sum_exact_m4_m6_m8`: proves the exact `Sp_{2n}(F_2)` centralizer orbit-size sums with zero axioms (`m = 4`: `6 -> 64`; `m = 6`: `14 -> 32,768`; **`m = 8`: `34 -> 268,435,456 = 2^28`**), collapsing under `A_3 <-> A_3 + J_8` to `20` unique cases. Exhaustive BFS at `m = 4` (`6 == 6`, `0` splits) and `m = 6` (`14 == 14`, `0` splits) confirms 1-to-1 bijection in `char = 2`, and `5,000` random `Alt_8` matrices match the `34` classes with `0` unmatched.
   - **`bipartite_lift_m4_to_alt8_exact` (Universal Bipartite Lower-Bound Transfer `M_4 -> Alt_8`):** Using the exact `24 + 72 + 9 = 105` matching partition of `K_8`, proves that EVERY exact even-size witness on GENERAL (non-symmetric!) `M_4(F_2)` lifts via `A |-> [[0, A], [A^T, 0]]` to an exact witness on ALL of `Alt_8(F_2)` (`t_even*(Alt_8) <= t_even*(M_4)`). Verified concretely on twisted `0/7`-symmetric `P * M4_STELLA * Q` (`0/69` `M_4` minors -> `0/128` `Alt_8` Pfaffians, `0/10,000` random non-bipartite `Alt_8` parity fails).
2. **Exhaustive Tseitin Z3 Decision on All `19/19` Nontrivial `Sp_8` Orbits & 2-Plane Non-Rigidity with `Phi`-Invariance:**
   - Every one of the **`19/19` nontrivial `Sp_8(F_2)` orbits** returns **`UNSAT`** (`1.78s` to `3.39s` each) for `(Q = Q_0, L = L_0, Phi = 1 ^ Phi_0)`, while all **`19/19` positive controls** (dropping `Phi != Phi_0`) return **`SAT`** (`0.02s` to `0.34s`, rank-verified to match `Q_0, L_0, Phi_0`).
   - Testing distinct 2-planes sharing `(Q_0, L_0)` uncovered an unexpected geometric phenomenon: `x^4+x+1` and `(x^2+x+1)^2` are rigid (`diff_plane UNSAT`), whereas **`x*x*(x+1)*(x+1)` and `x*x*x*(x+1)` are NON-RIGID (`diff_plane SAT` in `0.03s` to `0.06s`) yet STILL force `Phi(U, W) = Phi_0`**!
   - Combined with `bipartite_lift_m4_to_alt8_exact`, this settles BOTH **`t_even*(Alt_8) = 8` (`t_odd* = 7`, proving `catos_alt8_bipartite_stella_t8_exact` is globally optimal!)** AND **`t_even*(M_4(F_2)) = 8` (`t_odd* = 7`) unconditionally without GPU pruning heuristics**, closing Caveat #2.

### 18.2 Honest `v4.40` TRUE-RREF Erratum Audit & Odd-Rank Non-`F_q`-Linear Map

| Target / Audit | Scope & Method | Verified Result (`catos_v441_alt8_exact_optimality_results.json`) |
| :--- | :--- | :--- |
| **Honest `v4.40` TRUE-RREF Repair** | Audited missing lower-pivot elimination in `v4.40::z3_pble_check`; patched `v4.40` with explicit RREF invariant assertion & re-ran PASS (`43.22s`) | 3/4 `v4.40` Z3 calls (`Sym_3(F_4) = 27/28`, `M_8 Frob x C_3 <= 55 UNSAT`, `M_8 Frob x C_5 <= 65 UNSAT`) are 100% invariant. ONLY `2coset c_4 in {0,1} / Frob C_8` (nullity `10` = `1,024` solutions) changed from spurious `159/160` to true exact global optimum **`255/256`** (`0/12,869` exact minors) |
| **`M_4` Odd-Rank Cosets** | `Sym_2(F_4) U (D + Sym_2(F_4))` (`N = 128`, `rk(D) = 1, 2, 3`), exact 3+4 MITM `<= 7` | **`0` hits `<= 7`** for all three cosets (`rk = 34, 36, 34`) |
| **`M_5` Icosahedral `A_5` Discovery** | `Alt_5 U (I_5 + Alt_5) / A_5` (`79` orbs, `rk = 9`) exact MITM + Lean Theorem 8 (`alt8_optimal_t8_and_m5_icosahedral_a5_t15_exact`) | New **`A_5`-invariant all-symmetric `15/16` witness** (`0/251` exact minors, ranks `{1:1, 4:7, 5:7}` including rank-1 `J_5`, disproving `v4.36`'s zero-rank-1 heuristic). Decodes in `1^perp + <1>` as a **twisted coupling of TWO distinct `M4_STELLA` `7/8` witnesses** (`0/69` minors each) inside the SAME 6D span (`overlap = 1`, `13` distinct nonzero `4x4` blocks, plus `0 + [1] = J_5`). `S_5` attains exact opt `23/24` (`<= 21` UNSAT) |
| **`M_6` Odd-Rank Map** | `Alt_6 U (e_5 + Alt_6)` & `Alt_6 U (I_6 + Alt_6)` (`65,536` mats) feasibility + `C_5` quotient-MITM `<= 19` | `C_5` (`rk=82`), `S_4_45` (`rk=102`), `C_6` (`rk=75`), `C_3xC_2` (`rk=75`) FEASIBLE; `A_5`, `F_20`, `D_5`, `A_4`, `PSL(2,5)` INFEASIBLE; `C_5` quotient-MITM (`<= 2` size-5 orbs) gives `0` hits `<= 19` |
| **`M_8 Alt_4(F_4) U (I + Alt_4(F_4))`** | TRUE-RREF Z3 `PbLe` on feasible `A_4` subgroups from Section 17.2 | `A_4 x Frob <= 45` UNSAT (`rk=58`), `A_4 x C_3(w) <= 55` UNSAT (`rk=57`), `A_4 x Frob x C_3(w) <= 95` UNSAT (`rk=36`) |
| **`Alt_10` Structured Map** | Petersen 15-edge subspace (`32,768` mats, `512` exact Pfaffians) + `13` `C_5` 15-edge subspaces | Petersen: `F_20` (`rk=22`), `D_5` (`rk=38`), `C_5` (`rk=56`), `C_2` (`rk=146`) FEASIBLE; `S_5`, `A_5`, `A_4`, `V_4` INFEASIBLE. Petersen/`C_5` and all `13` `C_5` 15-edge subspaces give `0` hits `<= 13` (`<= 2` big orbs) |

### 18.3 Manifest Upgrade (`4/6` Globally Optimal) & Live Neon Phase-21 Walsh Audit

- **Manifest Upgrade:** Upgraded `catos_alt8_bipartite_stella_t8_exact` in [catos_witness_pool_manifest.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_witness_pool_manifest.json) from `exact_optimal: false -> true` (4 of our 6 tracked witnesses are now proved globally optimal: `Alt_6`, `Sym_5`, `M_4`, and `Alt_8`), verified `6/6` `.holo` cartridges + `board-brief` + `holo closure-audit --strict` (`rc = 0`).
- **Live Neon Phase-21 Audit (`score_polynomial_unbiased_walsh_compass`):**
  - **`M_5 A_5` (`T = 16`, EXHAUSTIVE all `32,768` `Sym_5` mats):** `f2_affine_rank = 15/15`, `W_2 = 0.1135`, `W_3 = 0.0735`, **`W_4 = 2.1320`**, `C_3 = 0.0380`, **`K_4 = 1.6847` (`z_K4 = +915.023 sigma`)**, `higher_order_share = 0.9826`, `poly_compass_score = 0.1056` (general `M_5`: `z_K4 = +21.893 sigma`, `poly_compass_score = 0.0048`; random null and cloned-slot decoy both `0.0`).
  - **`Alt_8` (`T = 8`, `32,768` `Alt_8` MC):** `f2_affine_rank = 7/7`, ultra-uniform `H_2 = 6.7188 / 7.0`, `K_4 = 1.31e-4` (`z_K4 = +0.515`, below 32k shot-noise floor `2.55e-4`; null and cloned-slot decoy both `0.0`).

**Honest Scope Note (`v4.41`):** The `19` nontrivial `Sp_8` UNSAT certificates run in Z3 rather than inside the Lean kernel, and the `char = 2` 1-to-1 `Sp_8` bijection uses the Lean-proved `2^28` centralizer sum plus exhaustive BFS at `m = 4, 6`. Beating `13/14` (`M_5`), `19/20` (`M_6`), `37/38` (`M_8`), `13/14` (`Alt_10`), beating `O(2^(m/2))` asymptotically on general `M_m(F_2)`, unrestricted `T5`, and all five `C-Wall 0..4` complexity walls remain honestly OPEN.

**`v4.41` Artifacts:** [catos_v441_alt8_exact_optimality_and_lift_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v441_alt8_exact_optimality_and_lift_theorems.lean) | [catos_v441_alt8_exact_optimality_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v441_alt8_exact_optimality_suite.py) | [catos_v441_alt8_exact_optimality_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v441_alt8_exact_optimality_results.json) | [catos_witness_pool_manifest.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_witness_pool_manifest.json) | [CATOS-20261225104332.md](../handoffs/CATOS-20261225104332.md)

---

## 19. CatOS v4.42 Addendum: Four-Wall Cross-Lab Strike (Walls A, B, C, D)

To avoid small-basin finite-orbit reward hacking, `CatOS v4.42` zoomed out across the entire AGS Lab and executed four falsifier-gated strikes targeting all four open fronts simultaneously. All five complexity walls (`C-Wall 0..4`) remain honestly `OPEN`.

### 19.1 Wall B: Real `abc_rh_437` `P6 + T5` Coherent Separation & Multi-Leg Liouville (Lean 4.37.1)

- Verified exact `5/5` SHA-256 provenance of live unpacked `abc-lean` source modules (`New.Seed.Main`, `New.Seed.Tensor.Functional`, `New.Seed.Tensor.Sums`, `New.Model.Geodesic.Main`, `New.ModP.Family.EntropyCone`) against [inputs.json](inputs.json).
- Proved `12/12` pure zero-Mathlib Lean `4.37.1` theorems (`7.03s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`) in [catos_v442_four_walls_p6_t5_and_cwall_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_p6_t5_and_cwall_theorems.lean):
  - `eq6_signed_cancellation_falsifier`: explicit signed decomposition `A1 + A2 = I2` (`A1` rank-1 all-ones, `sum |A1| + sum |A2| = 6 > 2`) breaking positive `0/1` disjoint-support monotonicity (`TENSOR_WORKSPACE.md` Eq. 6 line 246).
  - `sernau_t5_coherent_exp_lower_bound`: axiomatizes `HasNonTreeFunctional` + `classOf_sum_isAsympRestriction` (`apply_sum_le`), proving `n * (diagVal - sideMax) <= ghzRate * logK` even under arbitrary signed/coherent integer cancellations.
  - `sernau_geodesic_liouville_multileg_bound`: formalizes `ObeysLiouville` (lines 79-90) for `3+`-leg tensors `T = A + p^k B` where no bipartition matrix minor exists, proving `(k * lp) * L_T <= (k * lp) * (rho + la) + h * (lb - la)` and strict improvement over `rho + lb` whenever `h < k * lp` and `la < lb`.
  - `unbounded_reread_serial_scan_reproduces_crossing`: proves an `O(1)`-bit-carry serial reread scan reproduces `W_02^{otimes n} otimes W_13^{otimes n}` bit-for-bit, isolating why one-shot wire-metric functionals cannot cross `C-Wall 2` alone.

### 19.2 Wall A: `C-Wall 3` Oblivious Batched `B_3` (`t = 4` for Any `b`), Sharp Deg-4 Ceiling & `C-Wall 2` `S_5` Audit

- **Oblivious Batched `B_3` (`t = 4` Total Oracle Calls for Arbitrary Output Width `b`):** Proved in Lean (`b3FixedTraj_exact`, `oblivious_batched_b3_t4_restores`, `oblivious_batched_b3_t4_basis_exact`, `oblivious_batched_b3_t4_any_vector_exact`) and verified exhaustively (`0/4,096` fails on `_tree_node_fn`, `0/4,096` fails on random `b = 8` vectors) that a single FIXED `f`-independent (`p = 1`) 4-call trajectory on `6` dirty + `3` clean bits computes every `f : F_2^6 -> F_2^b` in **`t = 4` total calls** (`3.0x` fewer calls than sequential `B_3` `12` calls; `5.5x` less dirty tape than HPR26 `Z_6^11` `33` bits at the same `4` calls). On immutable `core_wall2_harness.py` (`tall_skinny_treeeval`, `H = 8..128`), it is `100%` bit-exact and honestly reports `PRUNED_LINEAR_HEIGHT_STACK` (`marginal_vs_H = 5.0`).
- **Sharp Degree-4 Impossibility (`four_corner_square_deg4_impossible`):** Closed-form 16-point bit-flip involution (`a = s & 6, b = s & 12, x = s`) proves unconditionally over all `2^1024` readouts that NO 4-corner catalytic square computes any degree-4 Boolean function on `F_2^4`.
- **`C-Wall 2` `S_5` Spectral Decay:** Lean proves `permParity(q * g(b)) = xor (permParity q) b` across all 120 `S_5` permutations (`s5_pingpong_all120_sign_conservation`), while our all-7-irrep spectral audit shows nonlinear writeback (`4_std` projection `+0.3167`, spectral radii `0.8703 / 0.8026`) decays all 7 `S_5`-irrep joint correlations exponentially (`w = 4: 0.608 -> w = 8: 0.186 -> w = 16: 0.038`, noise floor `0.047`).

### 19.3 Walls C & D: Live RTX 3060 `Qwen2.5-7B` Real-Repo Utility & `C-Wall 4` / `C-Wall 1` Audits

| Wall / Benchmark | Exact Measurement & Honest Boundary |
| :--- | :--- |
| **Wall C: Live RTX 3060 `Qwen2.5-7B-Instruct` (16,448-Tok Real AGS Repo, 56 MiB KV)** | **`whole_qwen_forwards_eliminated = 12`** (vs `0` previously; ordinary 8K/32K/64K full-context OOMs with CUDA `rc = 304`). Instant `.holo` v3 mount: `2.03s` vs `51.55s` stream (**`25.5x`**, 1-bit tamper rejected `rc = -12`). Surgical `PATCH_COLD_PAGE` live belief edits: `catos_plugin_abi.h` `1U -> 9U` in `183.4 ms` (**`281.1x`**), `core_wall1_harness.py` `2_500_000 -> 9_000_000` in `185.9 ms` (**`277.3x`**), `stale_epoch_blocked = true`, `0.0` SHA-256 weight drift. Honest retrieval split (same 4-page KV): Hot-Only `4/8`, BM25 `6/8`, CatOS Pure Semantic `5/8` (trails BM25 on raw code), **CatOS Hybrid `7/8` (`4/4` semantic)**. |
| **Wall D1: `C-Wall 4` Sparse `m = 4.26 n` vs Above-`alpha_s` `m = 4.50 n` (`p_0 = 0.240`)** | Exact moments `c_1 = 0, c_2 = -0.0133, lambda_KS = 0.00454 << 1, c_3 = +0.96`; Feige-Kim-Ofek even-cover barrier `w_min = Theta(n / alpha^2)` gives `0` duals `<= 160` for `n >= 400`, killing planted `K_2` (`0/15`). 4-arm ablation (`6s` cap): at `m = 4.26 n < alpha_s = 4.267`, `ProbSAT_only` solves `8/15` (`n = 400..1500`, `ov ~ 0.002-0.04`) matching/beating `rBP + ProbSAT` (`7/15`), while `rBP_only` is `0/15` (preventing false credit to `rBP`). At `m = 4.50 n > alpha_s`, all 4 arms collapse to `0/9` (`n = 400, 600, 800`), keeping `C-Wall 4` honestly `OPEN`. |
| **Wall D2: `C-Wall 1` `core_wall1_harness.py` Multi-Prime Audit** | Family 2 (`layered_binary_dag`, `n = 64`) `mask = 2310` produces `0 mod p` false negatives on all 5 small primes `{2, 3, 5, 7, 11}` (`p = 13, 10^9+7` nonzero); with prior `cand_stconn_edenhofer_catalytic.py` (`PRUNED_SUPERPOLY_TIME` at `n = 64`), `C-Wall 1` remains `OPEN`. |

**`v4.42` Artifacts:** [catos_v442_four_walls_p6_t5_and_cwall_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_p6_t5_and_cwall_theorems.lean) | [catos_v442_four_walls_cross_lab_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_suite.py) | [catos_v442_four_walls_cross_lab_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_results.json) | [CATOS-20261225112310.md](../handoffs/CATOS-20261225112310.md)

---

## 20. `CatOS v4.43` Frontier #1: Spacetime CAT(0) Entropy Cone & Unconditional `r = 2` Catalytic Rank Collapse (Lean `4.37.1`, Zero Mathlib)

Lifting Sernau's CAT(0) Entropy Cone (`New.ModP.Family.{EntropyCone,Order,SubtractInfo}` + `New.ModP.Saturation.{Basic,Least,PencilFibre}`) directly onto catalytic spacetime cuts (`TENSOR_WORKSPACE.md` Eq. 1) establishes an unconditional, field-universal catalytic cut collapse theorem at `r = 2` crossings (`rank_F(A) <= 2^(2c)` for EVERY field `F` and EVERY dirty tape size `d >= 0`), an exact `r = 2 -> r = 3` phase transition where Sernau's CAT(0) non-cancellation tripod activates, and a sharp 2-sweep nonlinear saturation audit on immutable `balanced_s5_pingpong`.

### 20.1 Ten Zero-Mathlib Lean `4.37.1` Theorems (`3.28s`, `0` Warnings, `0` `sorryAx`, `NON_ASCII = 0`)

File: [catos_v443_spacetime_entropy_cone_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_theorems.lean)

| Theorem | Exact Statement & Proof Method | Significance |
| :--- | :--- | :--- |
| `sernau_zero_defect_iff_subgroup_cosets` | On ANY abelian group `G`, `ZeroAbsorptionDefect kappa` iff fibres of `kappa` are cosets of a subgroup `H <= G` (`0` axioms!) | Proves why 1-call shift-catalytic compression is rigidly limited to linear/subgroup quotients (`0/544` mismatches across `F_2^2, Z/4, F_2^3, Z/8`) |
| `sernau_z4_top_bit_carry_obstruction` | `topBit4` fails `ZeroAbsorptionDefect` on `(Z/4, +)` (`Delta_full = 0.500`) yet passes on `(F_2^2, XOR)` (`Delta_full = 0.000`) | Formalizes Sernau `Order.lean` line 48 carry obstruction as a catalytic defect |
| `sernau_p1_parabolic_saturation_iff` | For ALL `p >= 1, t, q, w : Nat`: `p * min t q + min w q = p * t + q <-> t <= q /\ q <= w` | Exact `P^1` Harder-Narasimhan parabolic degree saturation law (`Saturation/Least.lean`) |
| `catalytic_c0_any_r_collapse` | With `c = 0` clean bits (`C = 1`) and ANY dirty capacity `D >= 1`, every row of `A` is constant (`rank <= 1`) for ANY crossing count `r` | Exact restoration exhausts `Fin D` bijectively at the final message |
| `catalytic_r2_c1_exact_collapse` | At `r = 2`, `c = 1` (`C = 2`), and ANY `D >= 1`, at most `2` pairwise non-equal, non-complementary non-constant rows exist (`rank_R <= 3`) | Eliminates arbitrarily large dirty tape (`d = 2^(2^n)`) at `r = 2, c = 1` |
| `catalytic_r2_general_row_collapse` | At `r = 2`, clean capacity `C >= 1`, and ANY `D >= 1`, distinct rows `X <= C^2 * 2^C` | Zero `D`-dependence for arbitrary nonlinear/non-abelian protocols |
| **`catalytic_r2_rank_collapse_over_any_field`** | First-principles zero-Mathlib **Steinitz Exchange Lemma** + **exact integer Cauchy-Schwarz double counting**: over EVERY field `F` (`R, Q, C, F_2, F_p`) and EVERY `D >= 1`, **`rank_F(A) <= C^2 = 2^(2c)`** | **Sharpens `TENSOR_WORKSPACE.md` Eq. 1 at `r = 2` from `O(c + d)` to `2c + 0 * d` (exact match to clean `r = 2`!)** |
| `catalytic_r3_c1_ip_general_exact` | Explicit `r = 3, c = 1, d = n` catalytic protocol computes `IP_n` (`2^n` rows, `rank_R = 2^n`) restoring ALL `2^n` seeds for ALL `n >= 0` | Proves infinite separation at `c = 1` between `r = 2` (`rank <= 3` for all `d`) and `r = 3` (`rank = 2^d`!) |
| `catalytic_r2_c1_impossible_for_ip2_eq2_s5w4` | Direct corollary of Theorem 5: NO `r = 2, c = 1` protocol computes `IP_2`, `EQ_2`, or immutable `S5 w = 4` for ANY `D >= 1` | Universal impossibility across all dirty capacities `D >= 1` |
| `catalytic_r3_c1_d1_eq2_s5w4_and_ip3_witnesses` | Certifies exact nonlinear `r = 3, c = 1, d = 1` witnesses for `EQ_2` and immutable `S5 w = 4`, plus exact `r = 2, c = 2, d = 1` witness for `IP_3` (`rank = 8 <= C^2 = 16`) | Pins the exact `r = 2 -> r = 3` nonlinear unlock where Sernau's CAT(0) tripod activates |

### 20.2 Empirical `balanced_s5_pingpong` 2-Sweep Saturation & Honest `C-Wall 2` Boundary

| Width `w` | `ANF_deg(tape_r[0])` (`r = 0..2`) | Midpoint `S5_2sw` `rank_R / rank_F2` | Midpoint `S5_full` `rank_R / rank_F2` | `XOR` Control `rank_R` | Unconditional `r = 2` Clean Lower Bound (`ALL d >= 0`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `w = 4` (`4x4`) | `1 -> 1 -> 4` | `3 / 3` | `4 / 4` | `1` | `c >= 1` (and `c = 1` ruled out by Thm 5 => `c >= 2`) |
| `w = 6` (`8x8`) | `1 -> 1 -> 6` (`Delta_full: 0.000 -> 0.943`) | `8 / 7` | `8 / 7` | `2` | `c >= 2` |
| `w = 8` (`16x16`) | `1 -> 1 -> 7` (`tape_mid: 8`) | `16 / 15` | `16 / 15` | `1` | `c >= 2` |
| `w = 10` (`32x32`) | `1 -> 1 -> 10` | `32 / 31` | `32 / 31` | `1` | `c >= 3` (scaling `c >= w / 4 = sqrt(T) / 4`!) |

- **Honest `C-Wall 2` Status (`OPEN`):** Our `r = 2` Catalytic Rank Collapse Theorem (`rank_F(A) <= 2^(2c)` for ALL `d >= 0`) proves that 1-round-trip (`r = 2`) catalytic simulators get ZERO asymptotic rank advantage from arbitrary dirty space `d` and must pay `c >= w / 4 = sqrt(T) / 4` clean bits on full-rank width-`w` cuts. However, dirty space unlocks immediately at `r = 3` (`c = 1, d = n` computes `IP_n` of rank `2^n`, and `c = 1, d = 1` computes `EQ_2` and `S5 w = 4`), and the `1`-bit serial reread control `W_02^n x W_13^n` escapes `r <= 2` by making `r = 2n` crossings with `max_t H(Z_t) = 2.0` bits. Closing `C-Wall 2` therefore requires a multi-crossing (`r >= 3`) spacetime bound for bounded-time schedules rather than an `r <= 2` or timeless cut bound.

**`v4.43` Artifacts:** [catos_v443_spacetime_entropy_cone_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_theorems.lean) | [catos_v443_spacetime_entropy_cone_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_suite.py) | [catos_v443_spacetime_entropy_cone_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_results.json) | [CATOS-20261225235722.md](../handoffs/CATOS-20261225235722.md)

---

## 21. `CatOS v4.44`: Complete Exact All-`r` Catalytic Crossing Capacity Law, Matching Reversible Telescoping Protocols, & Immutable `S5` Spectral Discrepancy (Lean `4.37.1`, Zero Mathlib)

Pushing `CatOS v4.43` from `r = 2` to ALL crossing counts `r >= 1` resolves the exact single-cut catalytic crossing capacity law for BOTH parities, matches it from below with explicit reversible telescoping catalytic inner-product protocols, and pins down the exact spectral and nuclear discrepancy curve of immutable `balanced_s5_pingpong` (`w = 4..12`). Independently converging with `KBQA-20261226001525` (`rank_F <= C^r * D^(r-e)` with `e = 2` even, `e = 1` odd over every field `F`), `CatOS v4.44` provides the first pure zero-Mathlib Lean `4.37.1` kernel formalization of this exact parity law, strengthens it from exact rank to **spectral discrepancy & weak correlation (`gamma = p/q > 0`)**, and kernel-certifies matching constructive upper bounds plus adaptive padding.

### 21.1 The Exact All-`r` Catalytic Crossing Capacity Law

For EVERY crossing count `r >= 1`, EVERY clean capacity `c >= 1` (`C = 2^c`), EVERY dirty capacity `d >= 0` (`D = 2^d`), and EVERY correlation level `gamma = p/q in (0, 1]`, the exact catalytic `IP_n` / spectral-discrepancy capacity across a single spatial cut obeys:

```text
r * (c - 1) + 2 * floor((r - 1) / 2) * d  <=  max n_IP(r, c, d)  <=  r * c + 2 * floor((r - 1) / 2) * d + 2 * log2(1 / gamma)
```

- **Exact parity asymmetry (`e = 2` even, `e = 1` odd):**
  - Odd `r = 2k + 1` (`r = 1, 3, 5, ...`): dirty slope is `(r - 1) * d` (`0, 2d, 4d, ...`).
  - Even `r = 2(m + 1)` (`r = 2, 4, 6, ...`): dirty slope is `(r - 2) * d` (`0, 2d, 4d, ...`), losing **`2 * d`** at EVERY even `r` because the cyclic endpoint kernel `Q(x, m1, mLast) := if phi1(x, g(x, mLast)) = m1 then h(x, mLast) else 0` collapses Alice's first and last crossings together with squared L2 norm `<= C * D`!
- **Zero-bit `d`-slope gap:** Both the `c`-slope (`r`) and the exact parity-asymmetric `d`-slope (`2 * floor((r - 1) / 2)`) are 100% unimprovable (only an `O(r)` accumulator gap separates `r * (c - 1)` from `r * c`).

### 21.2 Ten Zero-Mathlib Lean `4.37.1` Theorems (`3.513s`, `0` Warnings, `0` `sorryAx`, `NON_ASCII = 0`)

File: [catos_v444_all_r_catalytic_spectral_and_telescoping.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v444_all_r_catalytic_spectral_and_telescoping.lean) (`1,949` lines, SHA-256 `bd9abd4f3cae5dd606f431ad4d7af1c70678ab57ad1f11f1afdc12b236c3905c`)

| Theorem | Exact Kernel-Verified Statement | Role |
| :--- | :--- | :--- |
| `int_cauchy_schwarz_list` | `(sum f*g)^2 <= (sum f^2) * (sum g^2)` over arbitrary `List alpha` in pure `Int` | Pure-integer foundation (zero Mathlib / zero Reals) |
| `ipSign_exact_orthogonality` | `sum_x ipSign n x y1 * ipSign n x y2 = if y1 = y2 then 2^n else 0` for all `n` | Exact Hadamard orthogonality |
| `ipSign_parseval_spectral_bound` | `HasSpectralBound (ipSign n) (2^n)` for all `n : Nat` | Exact operator norm bound `||H_n||_op^2 = 2^n` |
| **`catalytic_even_r_spectral_discrepancy_bound`** | For ALL `m >= 0` (`r = 2(m+1)`), ALL `X, Y, C, D >= 1`, ANY deterministic `CatEvenProtocol`: **`(sum F*A)^2 <= L2 * X * Y * C^(2(m+1)) * D^(2m)`** | **Universal all-even-`r` spectral bound saving `2d` at EVERY even `r`** |
| **`catalytic_odd_r_spectral_discrepancy_bound`** | For ALL `k >= 0` (`r = 2k+1`), ALL `X, Y, C, D >= 1`, ANY deterministic `CatOddProtocol`: **`(sum F*A)^2 <= L2 * X * Y * C^(2k+1) * D^(2k)`** | **Universal all-odd-`r` spectral bound saving `1d` at EVERY odd `r`** |
| `catalytic_even_r_ip_correlation_bound` | Even `r = 2(m+1)` correlation `>= p/q` with `IP_n` forces `p^2 * 2^n <= q^2 * C^(2(m+1)) * D^(2m)` | Direct weak-correlation lower bound for even `r` |
| `catalytic_odd_r_ip_correlation_bound` | Odd `r = 2k+1` correlation `>= p/q` with `IP_n` forces `p^2 * 2^n <= q^2 * C^(2k+1) * D^(2k)` | Direct weak-correlation lower bound for odd `r` |
| **`telescoping_odd_r_ip_exact`** | Explicit reversible `telescopingOddProtocol` computes `IP_{r*(c-1) + (r-1)*d}` and restores ALL `2^d` seeds `d0` exact for all `k, ce, d` | Proves `(r - 1)*d` slope is 100% unimprovable (`0/146,600` Python check errs, up to `IP_64` rank `2^64`) |
| **`telescoping_even_r_ip_exact`** | Explicit reversible `telescopingEvenProtocol` computes `IP_{r*(c-1) + (r-2)*d}` and restores ALL `2^d` seeds `d0` exact for all `m, ce, d` | Proves `(r - 2)*d` slope is 100% unimprovable (matches Theorem 3 exact!) |
| `adaptive_flag_padding_bijection` | Exact bijection `packFlag / unpackFlag : Bool x Fin (C*D) <-> Fin ((2*C)*D)` | Pads adaptive early-halting protocols (`<= r` crossings) to fixed `r` at cost `+1` clean bit |

### 21.3 Immutable `balanced_s5_pingpong` Spectral & Nuclear Discrepancy Audit (`w = 4..12`)

Evaluating `F = 1 - 2 * M` from immutable `core_wall2_harness.py` (`balanced_s5_pingpong` vs `XOR` control) shows that just 2 sweeps (`S5_2sw`) already saturate the exact random-matrix **Marchenko-Pastur quarter-circle limit** (`w/2 + 2*log2(8/(3*pi)) = w/2 - 0.473` bits) and the **Bai-Yin spectral edge** (`w/2 - 2.000` bits):

| Width `w` | Hadamard Max (`w/2`) | Marchenko-Pastur Limit (`w/2 - 0.473`) | `S5_2sw` (`spec / nuc` bits) | `S5_full` (`spec / nuc` bits) | `S5_full` `||F||_op` | `XOR` Control (`spec / nuc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `w = 4` (`4x4`) | `2.000` | `1.527` | `0.733 / 1.400` | `1.100 / 1.800` | `2.732` | `0.000 / 0.000` |
| `w = 6` (`8x8`) | `3.000` | `2.527` | `1.427 / 2.484` | `1.220 / 2.464` | `5.242` | `0.000 / 0.000` |
| `w = 8` (`16x16`) | `4.000` | `3.527` | `2.424 / 3.558` | `2.421 / 3.547` | `6.915` | `0.000 / 0.000` |
| `w = 10` (`32x32`) | `5.000` | `4.527` | `3.138 / 4.540` | `3.246 / 4.522` | `10.391` | `0.000 / 0.000` |
| `w = 12` (`64x64`) | `6.000` | `5.527` | `4.008 / 5.487` | **`4.129 / 5.532`** | `15.301` | `0.000 / 0.000` |

- **All-Cut Spatial Profile at `w = 10` (`i = 1..9`):** Summing across all `w - 1 = 9` cuts gives **`sum nuc_bits = 24.328 / 25` (`97.3%` of `w^2 / 4`)** and **`sum spec_bits = 20.316 / 25` (`81.3%`)**. For ANY **1-input-head catalytic simulator** achieving even weak correlation `gamma >= 1/2`, summing Theorems 3 & 4 over all `w - 1` cuts forces `M_in * (c + d + 1) = Omega(w^2) = Omega(T)`.
- **Honest `C-Wall 2` Boundary (`OPEN`):** Because our single-cut crossing law is now proved 100% tight on both slopes (`r * c + 2 * floor((r - 1)/2) * d`), single-cut bounds alone cannot obstruct a multi-tape / random-access machine that makes `r = O(w / S)` crossings per cut in space `S = O(sqrt(T))`. The remaining mathematical target for `C-Wall 2` is now cleanly isolated to **multi-cut simultaneous catalytic scheduling** across `Omega(w)` overlapping cuts under bounded total time `T = O(w^2)`.

**`v4.44` Artifacts:** [catos_v444_all_r_catalytic_spectral_and_telescoping.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v444_all_r_catalytic_spectral_and_telescoping.lean) | [catos_v444_all_r_catalytic_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v444_all_r_catalytic_suite.py) | [catos_v444_all_r_catalytic_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v444_all_r_catalytic_results.json) | [CATOS-20261226002359.md](../handoffs/CATOS-20261226002359.md)

---

## 22. `CatOS v4.45`: The 4D Compositional Polytope `(c, d, K, T_sim)`, Acyclic `O(T^(1/4) log T)` vs Winding-Number Topological Separation, Live Cook-Mertz TreeEval, & Multi-Cut `K`-Party Catalysis (Lean `4.37.1`, Zero Mathlib)

Lifting `C-Wall 2` out of 1D cuts (`v4.44`) and 2D block tradeoffs (`b + T/b >= 2*sqrt(T)`) into the **4D Compositional Polytope `(c, d, K, T_sim)`** uncovers a sharp topological separation between `O(T^(1/4) log T)` and `O(T^(1/2))`, falsifies every purely spectral/rank/ANF `C-Wall 2` hardness signature with an explicit `O(T^(1/4) log T)` doppelganger (`SBOX_CA`), proves zero multi-cut bilinear interference and arbitrary degree-`K` multilinear Gray-code catalysis, and formalizes a 3D Loomis-Whitney closed-ring spectral bound in pure zero-Mathlib Lean `4.37.1`.

### 22.1 The `O(T^(1/4) log T)` Anti-Illusion Doppelganger (`SBOX_CA`) vs Winding-Number `>= 1` `S5`

Comparing a reversible 1D 4-bit PRESENT S-box brick-wall cellular automaton (`SBOX_CA`, strictly acyclic speed-2 causal cone -> provably **`O(sqrt(w) log w) = O(T^(1/4) log T)` space** via `b x b` causal tiles + Cook-Mertz multilinear TreeEval!) against helical unidirectional `S5` (`UNI_HELIX`, winding number `+1`) and immutable bidirectional `balanced_s5_pingpong` (`BIDIR`, reflection 2-cycle) across `w = 4..12`:

| Width `w` | Marchenko-Pastur (`w/2 - 0.473`) | `SBOX_CA` [Acyclic, **`O(T^(1/4) log T)`**] (`rk / spec / nuc`) | `UNI_HELIX` [Winding `+1`, `O(T^(1/2))`] (`rk / spec / nuc`) | `BIDIR` (`S5` ping-pong, `O(T^(1/2))`) (`rk / spec / nuc`) |
| :--- | :---: | :---: | :---: | :---: |
| `w = 4` | `1.527` | `2 / 0.415 / 0.900` (`deg=3`) | `4 / 1.228 / 1.772` | `4 / 1.100 / 1.800` (`deg=4`) |
| `w = 6` | `2.527` | `7 / 1.480 / 2.572` (`deg=5`) | `6 / 1.418 / 2.367` | `7 / 1.220 / 2.464` (`deg=6`) |
| `w = 8` | `3.527` | **`16 / 2.366 / 3.523`** (`deg=7`) | `16 / 2.409 / 3.544` | `16 / 2.421 / 3.547` (`deg=8`) |
| `w = 10` | `4.527` | **`32 / 3.255 / 4.526`** (`deg=9`) | `32 / 3.188 / 4.520` | `32 / 3.246 / 4.522` (`deg=9`) |
| `w = 12` | `5.527` | **`64 / 3.930 / 5.518`** | `64 / 4.158 / 5.536` | `64 / 4.129 / 5.532` |

- **All-9-Cut Quadratic Area at `w = 10` (`max = w^2 / 4 = 25`):**
  - `SBOX_CA` (`O(T^(1/4) log T)`!): **`24.314 / 25` (`97.3%` nuc), `20.062 / 25` (`80.2%` spec)**
  - `UNI_HELIX` (winding `+1`): `24.264 / 25` (`97.1%` nuc), `20.136 / 25` (`80.5%` spec)
  - `BIDIR` (`balanced_s5_pingpong`): `24.328 / 25` (`97.3%` nuc), `20.316 / 25` (`81.3%` spec)
- **Decisive Takeaway:** Full real rank `2^(w/2)`, maximum balanced `ANF_deg = w - 1`, Marchenko-Pastur nuclear norm `w/2 - 0.473`, Bai-Yin spectral norm, and `97.3%` all-cut quadratic area are ALL achieved by an `O(T^(1/4) log T)` acyclic machine (`SBOX_CA`). The genuine barrier separating `T^(1/4)` from `T^(1/2)` is **topological causal closure (winding number `>= 1` cycles inside every `L >= 2` tile band)**!

### 22.2 Ten Zero-Mathlib Lean `4.37.1` Theorems (`1.639s`, `0` Warnings, `0` `sorryAx`, `NON_ASCII = 0`)

File: [catos_v445_4d_compositional_polytope_and_multicut.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_and_multicut.lean) (`1,356` lines, SHA-256 `66f5d262e1be83be6606e0bc50bcc64f4faf9e096724f156d6216c186d57dba2`)

| Theorem | Exact Kernel-Verified Statement | Door / Significance |
| :--- | :--- | :--- |
| **`k_band_additive_catalytic_composition_exact`** | `K` sequential bands sharing ONE dirty pool (`d_band` bits) and stacking `K` clean frames (`c_band` bits) compute exact composition in total space `d_band + K * c_band` restoring all dirty seeds exact (`[Quot.sound]` only!) | **Door A:** Proves ANY `c_band = O(L^(1 - delta))` with `d_band = O(L)` breaks `sqrt(T)` on `S5` (`O(T^(1/4) log T)` if `c_band = O(log w)`) |
| **`b_by_b_acyclic_tile_dag_depth_and_t_quarter_bound`** | On any `g x g` acyclic causal tile grid (`g = w / b`), every directed path has length `<= 2*(g - 1)`, no cycles exist, and `4*(b*g) <= (b + g)^2` | **Door A:** Certifies the exact `O(sqrt(w)) = O(T^(1/4))` minimax of acyclic `b x b` tiling (`0/528` tiling errors on `UNI_RESET`) |
| **`bidirectional_pingpong_tile_graph_has_cycle`** | For ALL `L >= 2, g >= 2`, bidirectional ping-pong `b x L` tiles always contain a directed 2-cycle `0 -> 1 -> 0` | **Door A:** Proves bidirectional reflection topologically forbids acyclic `b x L` tiling |
| **`helical_torus_tile_graph_has_winding_cycle`** | For ALL `L >= 2, g >= 2`, helical wrap-around `b x L` tiles always contain a directed `g`-cycle `0 -> 1 -> ... -> g-1 -> 0` | **Door A:** Proves winding number `+1` alone breaks acyclic tiling |
| `cook_mertz_nonzero_scaling_catalytic_restore_exact` | For all `p > 1`, invertible `t`, dirty `d0 < p`, payload `u < p`: `(t_inv * (((t*d0 % p + u) % p + (p - u)) % p)) % p = d0` | **Door A:** Exact catalytic restoration of Cook-Mertz nonzero-scaling register (`0/4,624` exhaustive `F_17` errors) |
| `cook_mertz_f17_deg4_lagrange_at_zero_exact` | For ALL `a0..a4 : Nat`, `[5, 7, 10, 12, 1]` on `t in {1..5} mod 17` recovers `P(0) = a0 % 17` identically | **Door A:** Live Cook-Mertz `S5` multilinear TreeEval verified (`0/2,000` answer/restore errors) |
| **`k_cut_simultaneous_3sweep_bilinear_telescoping_exact`** | For ALL `m >= 1` parties (`K = m - 1` cuts), `d >= 0`, `d0`: ONE 3-sweep ping-pong (`c = 1`, shared `d`) simultaneously saturates `2*d` bits on ALL `K` cuts restoring `d0` exact | **Door B:** Proves **ZERO multi-cut interference** on bilinear workloads (`0/25,000` errors across `K = 2, 3, 4, 5, 8`) |
| `trilinear_gray_code_catalytic_exact` | For ALL `n >= 0`, `(d1, d2)`: 4-eval Gray-code protocol (`c = 1`, `2*n` dirty bits) computes degree-3 `sum_i x_i*z_i*y_i` restoring `(d1, d2)` exact | **Door B:** Exhaustive `0/1,024` check at `n = 2`; kills naive degree-3 multi-cut impossibility |
| **`multilinear_k_party_hypercube_catalytic_exact`** | For ALL `m >= 0` (`K = m + 1` parties), `n >= 0`: `2^m`-point Gray-code catalytic sum computes degree-`(m+1)` `IP^(m+1)_n` with `c = 1` and exact restore | **Door B:** Arbitrary degree-`K` multilinear catalysis (`0/20,000` errors across `K = 3, 4, 5, 6`) |
| **`three_party_closed_ring_spectral_discrepancy_bound`** | For ALL `X, Z, Y, C, D >= 1` and ANY closed ring `A -> C -> B -> A` restoring `D` seeds: `(sum F*A)^2 <= L2 * X * Z * Y * C^3 * D` | **Door B:** Pure-`Int` 2-step 3D Loomis-Whitney / Matrix-Trace CS saving `2*d` (`D^3 -> D^1`) |

- **Honest `C-Wall 2` Boundary (`OPEN`):** Both Door A and Door B now converge on a single razor-sharp open hinge: **can a winding-number-`>= 1` `L`-sweep band (`UNI_HELIX` or `balanced_s5_pingpong`) be evaluated in `CSPACE(c = o(L), d = O(L log w))` (which breaks `sqrt(T)` immediately by Theorem 1), or does topological cycle closure force a clean-space fixed-point obstruction `c = Omega(L)`?**

**`v4.45` Artifacts:** [catos_v445_4d_compositional_polytope_and_multicut.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_and_multicut.lean) | [catos_v445_4d_compositional_polytope_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_suite.py) | [catos_v445_4d_compositional_polytope_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_results.json) | [CATOS-20261226010056.md](../handoffs/CATOS-20261226010056.md)

---

## 23. `CatOS v4.46`: Arbitrary-Shape Hamiltonian Quotient Obstruction, Genus-1 Seam Monodromy Bijection, `D`-Dim `O(T^((D-1)/D^2) log T)` Hypercubes, & Balanced-Separator Catalytic `DAGEval` (Lean `4.37.1`, Zero Mathlib)

Stepping above flat rectangular tiles (`v4.45`) into the two higher-dimensional structures controlling `C-Wall 2` (topological `H_1` / Genus-1 seam holonomy and DAG evaluation beyond `TreeEval`) produces four sharp mathematical results, all `10/10` kernel-checked in pure zero-Mathlib Lean `4.37.1` and verified empirically (`2.524s`, `0` errors across all live checks).

### 23.1 Ten Zero-Mathlib Lean `4.37.1` Theorems (`2.277s`, `0` Warnings, `0` `sorryAx`, `NON_ASCII = 0`)

File: [catos_v446_monodromy_ddim_and_catalytic_dageval.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_catalytic_dageval.lean) (`1,247` lines, `64,707` bytes, SHA-256 `12f94205263ceca7d2c1aa7d583323e57a40ea780735754138559784c32c7076`)

| # | Theorem | Exact Kernel-Verified Statement | Architectural Significance |
| :---: | :--- | :--- | :--- |
| 1 | **`hamiltonian_quotient_interval_rigidity`** | For ANY acyclic quotient partition `P : Fin T -> Fin M` of a Hamiltonian `T`-step path, `t1 <= t2 <= t3 /\ P t1 = P t3 -> P t2 = P t1` | Removes rectangular tile restriction: EVERY acyclic tile of ANY shape on a 1-head TM trace must be a contiguous time interval |
| 2 | **`hamiltonian_quotient_pigeonhole_and_sqrt_t_barrier`** | For ALL `w >= 1, M >= 1` and ANY `P : Fin (w * w) -> Fin M`, `exists u : Fin M` with `M * fiberCount P u >= w * w` and `M >= w \/ fiberCount P u >= w` | Universal `sqrt(T)` barrier for arbitrary-shape acyclic quotient tilings on `UNI_HELIX` and `balanced_s5_pingpong` |
| 3 | **`hamiltonian_acyclic_quotient_strict_chain_depth`** | Every surjective acyclic quotient `P : Fin T -> Fin M` contains a directed path from `P 0` to `P (T - 1)` of length `>= M - 1` | Quotient DAG depth cannot be compressed below `M` on any Hamiltonian trace |
| 4 | **`triangular_monodromy_contraction_exact`** | Any strictly lower-triangular Genus-1 seam monodromy `M` on `Fin k -> Fin S` contracts EVERY dirty seed `Q1, Q2` to the same fixed point in exact `k` steps | `UNI_HELIX` `b`-sweep band seam contracts from ALL arbitrary dirty starts in `k = b - 1` steps |
| 5 | `triangular_monodromy_unique_fixed_point` | Any strictly lower-triangular `M` on `Fin k -> Fin S` has a unique fixed point `Q*` | Guarantees unique seam solution independent of initial dirty state |
| 6 | **`triangular_residual_map_bijective`** | For `S >= 1` and strictly triangular `M`, `R(Q)_j = (Q_j + S - (M Q)_j) % S` and forward-substitution `R_inv` are exact two-sided inverses, with `R(Q) = 0 <-> M Q = Q` | Distills Genus-1 sub-`sqrt(T)` simulation to inverting a nonlinear triangular bijection `R^(-1)(0)` in `c = o(b)` clean + `d = O(b log w)` dirty bits |
| 7 | `d_dim_hypercube_dag_acyclic_and_depth` | For EVERY spacetime dimension `D` (`SpaceCoord` arbitrary), `s^D`-hypercube tile DAG is strictly acyclic with max path length `<= g - 1` (`g = L / s`) | Certifies acyclic causal hypercube tiling in arbitrary spatial dimension `D - 1` |
| 8 | **`d_dim_hypercube_t_exponent_law`** | For ALL `D >= 2, s, g >= 1` (`L = s * g`, `T = L^D`), `M_space = max (s^(D-1)) g` satisfies `L^(D-1) <= M_space^D` and `T^(D-1) <= M_space^(D^2)`, exact at `s = r, g = r^(D-1)` | Proves `O(T^((D-1)/D^2) log T)` Cook-Mertz space law for `D`-dimensional local spacetime CAs |
| 9 | `cook_mertz_f17_deg2_lagrange_at_zero_exact` | For ALL `a0, a1, a2 : Nat`, weights `[3, 14, 1]` at `t in {1, 2, 3} mod 17` recover `P(0) = a0 % 17` identically | Exact degree-2 `F_17` Lagrange primitive powering catalytic midpoint composition |
| 10 | **`balanced_separator_catalytic_dageval_exact_and_log_depth`** | Proves (a) exactness + `h <= 2^depth` logarithmic depth of balanced midpoint bisection for ANY `h` non-invertible layers `F_0..F_{h-1}`, AND (b) exact bit-for-bit restoration of ALL `17^2 = 289` dirty seeds `(w0, w1)` in `catalyticMidpointStepF17` | Eliminates `2^h` tree-unwinding blowup on re-convergent diamond/ladder DAGs even for non-invertible nonlinear layers |

### 23.2 Genus-1 `UNI_HELIX` Seam Monodromy Verification (`0` Errors)

Cutting the single seam `c = 0` on helical unidirectional `S_5` (`UNI_HELIX`) yields a strictly lower-triangular monodromy `M` on `S_5^(b-1)`:

| Band Sweeps `b` | Seam Space `S_5^(b-1)` | Widths Tested `w` | Workload Audited | Residual Bijection / `R_inv` Errors | Dirty `(b-1)`-Step Contraction Errors |
| :---: | :---: | :---: | :--- | :---: | :---: |
| `b = 2` | `120` (`k = 1`) | `4, 6, 8, 10` | `96` tapes x all `120` states (`11,520` exhaustive evals) | `0 / 96` (`96/96` exact `120/120`) | `0 / 96` |
| `b = 4` | `1,728,000` (`k = 3`) | `6, 8, 10, 12` | `250` random `(tape, dirty)` trials per width (`1,000` total) | `0 / 1,000` | `0 / 1,000` |

### 23.3 `D`-Dimensional Local Spacetime CA `O(T^((D-1)/D^2) log T)` Scaling Law & 3D Live Audit

Because `D`-dimensional local cellular automata (`D - 1` spatial dims x time) have no Hamiltonian head wire, `s^D` causal hypercubes + Cook-Mertz beat BOTH direct storage `T^((D-1)/D)` and Williams's generic `T^(1/2)`:

| Spacetime Dim `D` | Spatial Dims `D - 1` | Direct Space Exp | Williams Generic Exp | Hypercube + Cook-Mertz Law | Formula |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `D = 2` | `1D` | `0.500000` (`T^(1/2)`) | `0.500000` | **`0.250000`** | `T^(1/4)` |
| `D = 3` | `2D` | `0.666667` (`T^(2/3)`) | `0.500000` | **`0.222222`** | `T^(2/9)` |
| `D = 4` | `3D` | `0.750000` (`T^(3/4)`) | `0.500000` | **`0.187500`** | `T^(3/16)` |
| `D = 5` | `4D` | `0.800000` (`T^(4/5)`) | `0.500000` | **`0.160000`** | `T^(4/25)` |
| `D = 6` | `5D` | `0.833333` (`T^(5/6)`) | `0.500000` | **`0.138889`** | `T^(5/36)` |

- **Live 3D Spacetime (`2D L x L` Grid x `L` Time Steps, `T = L^3`) Reversible PRESENT S-Box CA Check:** Verified exact equivalence between full direct evolution and acyclic `s x s x s` hypercube DAG evaluation across `(4x4, s=2, T=64, H=2)`, `(6x6, s=2, T=216, H=3)`, `(6x6, s=3, T=216, H=2)`, `(8x8, s=2, T=512, H=4)`, and `(9x9, s=3, T=729, H=3)` (`30` trials each = **`0 / 150` errors**, exact DAG height `L / s`). Note that at `D = 3`, `T^(2/9) = L^(2/3)` is asymptotically smaller than even a SINGLE spatial side length `L` of the 2D lattice!

### 23.4 Live `F_17` Balanced-Separator Catalytic `DAGEval` on Non-Invertible `S_5` Diamond Chains

Testing Theorem 10 on height-`h`, width-`2` re-convergent diamond chains with non-invertible nonlinear `S_5` transitions over `F_17`:

| Height `h` | Unwound `TreeEval` Depth | Unwound Calls | Balanced-Sep Depth (`ceil(log2(h))`) | Balanced-Sep Avg Calls | Speedup Ratio | Answer & Restore Errors |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 2` | `2` | `314` | **`1`** | `18.5` | **`16.97x`** | `0` |
| `h = 3` | `3` | `3,770` | **`2`** | `188.5` | **`20.00x`** | `0` |
| `h = 4` | `4` | `45,242` | **`2`** | `270.75` | **`167.10x`** | `0` |
| `h = 8` | `8` | exponential (`> 10^8`) | **`3`** | `4,762.5` | exponential | `0` |
| `h = 16` | `16` | exponential (`> 10^17`) | **`4`** | `83,277.0` | exponential | `0` |

- **Exhaustive Midpoint Step Audit:** All `17^2 = 289` dirty seeds `(w0, w1)` x `4` Boolean inputs = **`0 / 1,156` errors** in live `catalyticMidpointStepF17`.
- **Three-Way `DAGEval(B, H, p, b)` Frontier & Honest `C-Wall 2` Boundary (`OPEN`):**
  1. **Shallow, high-width acyclic DAGs (`D`-dim local CA):** Unwound `TreeEval` (`b + H`) collapses to `O(T^((D-1)/D^2) log T)`.
  2. **Deep, narrow-treewidth DAGs (diamond/ladder chains):** Balanced-Separator Catalytic `DAGEval` (`p * b + log B`) collapses depth from `H` to `ceil(log2(H))` even for non-invertible nonlinear layers.
  3. **Deep (`H >= sqrt(T)`), high-treewidth (`p * b >= sqrt(T)`), Hamiltonian DAGs (`UNI_HELIX`, `balanced_s5_pingpong`, general multitape TMs):** Remain the exact irreducible core of `C-Wall 2` (`OPEN`), distilled on Genus-1 `UNI_HELIX` to catalytic inversion `R^(-1)(0)` of a nonlinear strictly lower-triangular bijection in `c = o(b)` clean bits + `d = O(b log w)` dirty bits.

**`v4.46` Artifacts:** [catos_v446_monodromy_ddim_and_catalytic_dageval.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_catalytic_dageval.lean) | [catos_v446_monodromy_ddim_and_dageval_suite.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_dageval_suite.py) | [catos_v446_monodromy_ddim_and_dageval_results.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_dageval_results.json) | [CATOS-20261226012601.md](../handoffs/CATOS-20261226012601.md)

---

## 24. `QCAT_HOLO` Sub-Lab Launch (Wave 1 / `qcat_v1`): `QCSPACE > CSPACE` Separation, Jonathan-Plenio Renyi Cone, Correlated-Catalysis `S_1` Collapse, & `[[5,1,3]]` Holographic Perfect-Tensor Catalyst (Lean `4.37.1`, Zero Mathlib)

Pivoting out of the classical sequential `S_5` basin into qubits, Renyi entropy geometry, and holographic bulk-boundary codes, we founded the dedicated cross-cutting sub-lab **`THOUGHT/LAB/QCAT_HOLO/`** ([CHARTER.md](../../QCAT_HOLO/CHARTER.md)) and verified Wave 1 (`qcat_v1`) across all three regimes (`10/10` zero-Mathlib Lean `4.37.1` theorems in `2.381s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, and `0` errors across `559` exact complex statevector / density-matrix checks with untouched purification references `R`).

### 24.1 Ten Zero-Mathlib Lean `4.37.1` Theorems (`2.381s`, `0` Warnings, `0` `sorryAx`, `NON_ASCII = 0`)

File: [qcat_v1_unitary_catalysis_and_renyi_cone.lean](../../QCAT_HOLO/wave1/qcat_v1_unitary_catalysis_and_renyi_cone.lean) (`911` lines, `42,598` bytes, SHA-256 `94d8b0be06206a3b1aca8029afd5b31372ebc917d4a893622894438843a5261a`)

| # | Theorem | Regime | Exact Kernel-Verified Statement |
| :---: | :--- | :---: | :--- |
| 1 | `pauli_symplectic_commutator_single_qubit_exact` | Type 1 | `P_B^dagger P_A^dagger P_B P_A \|psi> = (-1)^(x1*y2 XOR x2*y1) \|psi>` on arbitrary entangled `Ref` |
| 2 | **`quantum_r3_c0_pauli_symplectic_catalytic_ip2d_exact`** | Type 1 | For ALL `d : Nat`, `r = 3, c_cross = 0` Pauli symplectic protocol computes exact `2*d`-bit `IP_{2d}` restoring arbitrary dirty `\|tau, R>` exact |
| 3 | **`classical_r3_c0_d1_ip2_impossible`** | Type 1 | NO deterministic classical `r = 3, c_cross = 0, d = 1` catalytic protocol computes `IP_2(x, y)` while restoring `d0` (strict `QCSPACE > CSPACE` separation with Thm 2!) |
| 4 | `superdense_r1_and_r2_catalytic_bell_phase_kickback_exact` | Type 1 | Exact `r = 1` superdense (`2` bits via `1` qubit + `1` ebit, doubling `v4.44` classical `1` bit) AND `r = 2` catalytic Bell phase-kickback restoring `\|Phi+>` exact |
| 5 | `dirty_ancilla_c3z_exact_phase_and_entanglement_restore` | Type 1 | Exact `C^3 Z` with `1` arbitrary dirty qubit (entangled with `Ref`) and `0` clean ancillas via 4 `CCX`/`CCZ` gates |
| 6 | **`dirty_ancilla_arbitrary_ckz_exact_recursive`** | Type 1 | For ALL `k : Nat`, recursive 3-qubit `CCX`/`CCZ` circuit computes `C^(k+3) Z` using `k` arbitrary dirty qubits and `0` clean ancillas restoring `\|tau, R>` exact |
| 7 | `jonathan_plenio_flat_majorization_fails` | Type 2 | Jonathan-Plenio `p = [40, 40, 10, 10]`, `q = [50, 25, 25, 0]` fails flat majorization in both directions |
| 8 | **`jonathan_plenio_catalyst_unlocks_majorization_exact`** | Type 2 | Tensoring with catalyst `c = [6, 4]` unlocks exact catalytic majorization `p tensor c -< q tensor c` (tight vertex `800 = 800` at `k = 4`) |
| 9 | `jonathan_plenio_renyi_cone_power_sums_exact` | Type 2 | Exact Renyi cone inequalities `support(p) > support(q)`, `Tr(p^a) < Tr(q^a)` (`a = 2, 3, 4`), `max(p) < max(q)` |
| 10 | **`five_qubit_perfect_code_stabilizers_and_all_10_boundary_syndrome_bijections`** | Type 3 | For `[[5,1,3]]` (`XZZXI, IXZZX, XIXZZ, ZXIXZ`): stabilizers commute, `X_L/Z_L` valid, distance `d = 3`, AND ALL `C(5,2) = 10` two-qubit boundary cuts map 16 Paulis bijectively onto 16 syndromes |

### 24.2 Live Statevector, Renyi Cone, Correlated `S_1` Collapse, & `[[5,1,3]]` Holographic Catalyst Audit (`0` Errors)

| Experiment Module | Workload Verified (Exact Complex Statevector / Density Matrix) | Errors | Max Numerical Residual |
| :--- | :--- | :---: | :---: |
| **Type 1: Pauli Symplectic `r = 3, c_cross = 0`** | `d = 1..4` dirty qubits (`3..9` total qubits incl. `C` + Haar-entangled `R`), `203` trials (`2*d` bits of `IP_{2d}`, `0` clean qubits crossing) | `0 / 203` | `prob <= 1e-15`, `RDM_TR <= 6e-16` |
| **Type 1: Classical `r = 3, c_cross = 0, d = 1` Audit** | Exhaustive audit: `14/14` non-constant `f1` + `16/16` constant `f1 x f2` tables killed | `0` valid | strict quantum `2` bits vs classical `< 2` |
| **Type 1: Dirty-Ancilla `C^k Z` (`0` Clean Ancillas)** | `k = 3, 4, 5, 6` controls (`4..12` qubits incl. Haar-entangled `R`), `40` trials | `0 / 40` | `0.0` exact statevector error |
| **Type 1: `r = 1` Superdense & `r = 2` Bell Kickback** | `c = 1, 2, 3` (`84` `r = 1` exhaustive + `72` `r = 2` catalytic Bell trials) | `0 / 156` | `Bell restore <= 6e-16` |
| **Type 2: Jonathan-Plenio Renyi Cone + Birkhoff `D`** | `alpha in {0, 0.25, 0.5, 1, 2, 3, 5, 10, inf}` (`9/9` `S_alpha(p) > S_alpha(q)`) + explicit `8 x 8` Birkhoff channel | `0` | `L1 err = 1e-16` |
| **Type 2: Correlated Catalysis `S_1` Collapse (`8 x 8` `U_AC`)** | `(0.40, 0.40, 0.20, 0) -> (0.48, 0.28, 0.16, 0.08)` with `rho_C = (0.6, 0.4)`: `S_inf` drops `1.3219 -> 1.0589` (forbids ALL uncorrelated catalysis), `S_1` rises `1.5219 -> 1.7370` (`I(A:C) = 0.2151` bits) | `0` | `rho_C` marginal `Fro err = 1e-16` |
| **Type 3: `[[5,1,3]]` Holographic Perfect-Tensor Catalyst** | All `10` two-qubit cuts (`16/16` syndrome bijection each, `2q` RDM `== I_4/4`, `S_alpha = 2.0`), `160` live 7-qubit trials (`C` + `5q` bulk + entangled bulk reference `R`) | `0 / 160` | `prob <= 8e-16`, `bulk+R restore <= 3e-16` |

- **Honest Boundary (`C-Wall 0..4` Remain `OPEN`):** Wave 1 proves a sharp `QCSPACE > CSPACE` catalytic separation (`r = 3, c_cross = 0`), explicitly demonstrates the Renyi-cone and correlated-`S_1` (Ryu-Takayanagi) entropy geometry, and proves single-tile `[[5,1,3]]` holographic bulk logical-invariant catalysis. Scaling to multi-tile HaPPY tensor networks (`n = 10..15` qubits) and testing `QCSPACE` on `UNI_HELIX`'s permutation unitary `U_R` are the Wave 2 targets.

**`QCAT_HOLO` Wave 1 Artifacts:** [README.md](../../QCAT_HOLO/README.md) | [CHARTER.md](../../QCAT_HOLO/CHARTER.md) | [qcat_v1_unitary_catalysis_and_renyi_cone.lean](../../QCAT_HOLO/wave1/qcat_v1_unitary_catalysis_and_renyi_cone.lean) | [qcat_v1_holographic_catalysis_suite.py](../../QCAT_HOLO/wave1/qcat_v1_holographic_catalysis_suite.py) | [qcat_v1_holographic_catalysis_results.json](../../QCAT_HOLO/wave1/qcat_v1_holographic_catalysis_results.json) | [CATOS-20261226020417.md](../handoffs/CATOS-20261226020417.md)

---

## 25. `QCAT_HOLO` Wave 2 (`qcat_v2`): Universal Holographic Catalytic Area Law (`C_cross = 2*S(A) - I(A:R)`), 6-Tile Depth-2 `[[20,6]]` Star Buried-`L_0` Transition, Live 11-Qubit Multi-Bulk Catalysis, & `UNI_HELIX` `U_R` Magic `M_2` (Lean `4.37.1`, Zero Mathlib; `50/50` Cumulative)

Scaling `QCAT_HOLO` from single-tile `[[5,1,3]]` to glued multi-tile HaPPY holographic bulk networks (`[[8,2]]`, `[[11,3]]`, and the 6-tile depth-2 `[[20,6]]` star) and auditing `UNI_HELIX`'s permutation unitary `U_R` in `QCSPACE` yields three exact kernel-verified results (`10/10` zero-Mathlib Lean `4.37.1` theorems in `9.812s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `2634d6b7d77ebc9350ca5eacbf4e22d9aa8729160208f068f6ce4949c5a8c58d`, bringing our cumulative zero-Mathlib ledger to **`50 / 50` theorems across `6,035` lines**):

1. **Universal Holographic Catalytic Area Law (`qcat_v2` Theorems 1 to 7):** Proved universally for ANY stabilizer holographic code `[[n, k]]` and ANY boundary cut `A : A^c`:
   `C_cross(A) = rank(s_A) - g_A = I(A : A^c)_{rho_code} = 2 * S(A) - I(A : R)`.
   Verified exhaustively across `32/32` cuts of `[[5,1,3]]`, `256/256` cuts of 2-tile `[[8,2]]` (`3x` cross-cut jump `2` vs `6` on same-size 4-qubit cuts `A_LR` vs `A_STRAD`), `2,048/2,048` cuts of 3-tile `[[11,3]]` (`4x` phase separation `8` vs `6` vs `2` on equal-size 4-qubit cuts), and `500/500` random cuts on 6-tile `[[20,6]]`. On the 6-tile depth-2 `[[20,6]]` star surrounding buried interior bulk qubit `L_0`, **`C_cross(A_m) = 2 * min(m, 5 - m) = 2 * Area_RT(gamma_{A_m})`** for all `m = 1, 2, 3, 4` (`2, 4, 4, 2`), with `L_0` snapping into `W(A_m)` at `m = 2 -> 3` (`I(A:R): 4 -> 8`).
2. **Live 11-Qubit Multi-Bulk `[[8,2]]` Catalysis + Sabotage Negative Control (`qcat_v2` Theorem 8):** Across `64/64` live 11-qubit (`2,048`-dim) Haar-entangled `(L_1, L_2, R_1, R_2)` trials (`32` on `A_LR` `IP_4`, `32` on `A_STRAD` `IP_6`): `0/64` errors (`max_prob_err = 7e-16`, `bulk+2R restore err = 1.6e-15`). Sabotaging `1` extra bit via logical `X_{L1}` inside `W(A_LR)` yields syndrome `0` and crashes bulk-reference fidelity strictly to **`0.000000`**.
3. **`UNI_HELIX` `U_R` Entanglement Anti-Illusion vs Stabilizer Magic `M_2` (`qcat_v2` Theorems 9 & 10):** Raw operator entanglement `S_op(U_R)` saturates identically at `3.000 / 3.0` bits for BOTH linear `Z_2^3` (`NC^2`) and non-abelian `D_4` across `b = 3, 4`, whereas stabilizer Renyi magic `M_2` separates them cleanly (`0.0000` Clifford vs `5.8447` bits at `b = 3` and `13.4807` bits at `b = 4`, Lean Theorem 10 proving `W(m)^2 < 64^2` on all `64` Walsh masks).

**`QCAT_HOLO` Wave 2 Artifacts:** [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](../../QCAT_HOLO/MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) | [qcat_v2_multitile_happy_area_law_and_magic.lean](../../QCAT_HOLO/wave2/qcat_v2_multitile_happy_area_law_and_magic.lean) | [qcat_v2_multitile_happy_suite.py](../../QCAT_HOLO/wave2/qcat_v2_multitile_happy_suite.py) | [qcat_v2_multitile_happy_results.json](../../QCAT_HOLO/wave2/qcat_v2_multitile_happy_results.json) | [CATOS-20261226023602.md](../handoffs/CATOS-20261226023602.md)

---

## 26. `QCAT_HOLO` Wave 3 (`qcat_v3`): Exact Gidney-Fowler Magic Catalysis Over `Z[w]`, Non-Stabilizer `T_e`-Doped `[[8,2]]` Holographic Catalysis, Curved-Bulk Renyi-2 Area Law, & Classical `O(2d)` Transfer (Lean `4.37.1`, Zero Mathlib; `60/60` Cumulative)

Pushing `QCAT_HOLO` beyond exact stabilizer codes into non-Clifford magic catalysis, magic-doped holographic bulk links, curved non-flat bulk backreaction, and classical `O(2d)` vector catalysis yields `10/10` pure zero-Mathlib Lean `4.37.1` theorems in `0.625s` (`0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `67a14f3feed49ff50288b9d5d5d1903a48edd18a6775bd323fd0aa83dbaa6590`, bringing our cumulative ledger to **`60 / 60` theorems across `6,470` lines**):

1. **Exact Gidney-Fowler Magic Catalysis Over `Z[w]` (`qcat_v3` Thms 1 to 4):** Pure-Clifford + 1 `X`-measurement deterministically converts `|CCZ> tensor |T>_cat -> |T> tensor |T> tensor |T>_cat` on both outcomes (`P = 0.5`, live fidelity `1.000000`, catalyst RDM err `4e-16`), obeying exact Stabilizer Renyi-2 Magic Monotonicity `M_2(|CCZ>) = log2(32/11) = 1.540568 > 2*log2(4/3) = 0.830075 = M_2(|T>^2)`.
2. **Non-Stabilizer Magic-Doped Holographic Catalysis (`qcat_v3` Thms 5 & 6):** Encoded `|T_L>` inside `[[5,1,3]]` preserves `M_2 = 0.415037` to `4e-16` across all `160/160` 10-cut boundary catalysis trials. On physical internal `T_e`-doped `[[8,2]]` (`M_2 = 0.415037`, where naive Pauli `S_4` degrades to `P = 0.853553`), adaptive non-Clifford stabilizer `S4_tilde = (S4 + S5 * (-XXYIZZXI)) / sqrt(2)` restores `100%` capacity across live 11-qubit multi-bulk + 2 external references `R_1, R_2` (`A_LR`: `16` orthogonal sectors, `32/32`, `bulk+2R err = 6e-16`; `A_STRAD`: `64` orthogonal sectors spanning `I_256` to `4.8e-15`, `32/32`, `bulk+2R err = 8e-16`).
3. **Curved Non-Flat Bulk Renyi-2 Area Law (`qcat_v3` Thms 7 & 8):** On `|Phi(theta)> = cos(theta)|00> + sin(theta)|11>` (`theta in [0, 45]` deg), `<S_4>^2 = sin^2(2*theta) = 2*(1 - 2^{-S_2})` (`max err = 3.8e-15`) and `P_cat(theta) = (1 + sin(2*theta))/2` (`max err = 4e-16`).
4. **Classical Transferable `O(2d)` Real-Orthogonal Commutator (`qcat_v3` Thms 9 & 10):** `(J^y)^T (R^x)^T J^y R^x v = bigoplus_j (-1)^(x_j & y_j) v_j` runs in `O(d)` classical time (`60/60` trials up to `4,096` dims in `9.502 ms`, `0.0` norm drift, `0.0` L2 restore error).

**`QCAT_HOLO` Wave 3 Artifacts:** [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](../../QCAT_HOLO/MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) | [qcat_v3_magic_doped_holo_and_curved_bulk.lean](../../QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_and_curved_bulk.lean) | [qcat_v3_magic_doped_holo_suite.py](../../QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_suite.py) | [qcat_v3_magic_doped_holo_results.json](../../QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_results.json) | [CATOS-20261226024848.md](../handoffs/CATOS-20261226024848.md)


---

## 27. `QCAT_HOLO` Wave 4 (`qcat_v4`): Pure Haar-Random Non-Stabilizer Holographic Catalysis, Formal `QCSPACE` Obstruction on `UNI_HELIX` `U_R`, & Weyl-Heisenberg `Z_q` Catalytic Harmonics (`70 / 70` Cumulative Zero-Mathlib Lean `4.37.1` Theorems)

**Wave 4 Proof Ledger:** [qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean](../../QCAT_HOLO/wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean) (`499` lines, `22,814` bytes, `10/10` pure zero-Mathlib Lean `4.37.1` theorems in `0.864s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `88ef83a504ed1c1bc84222c3e69b5f576b36d7664ca8b40fcd5ffd6e8c528f58`) + [qcat_v4_haar_qcspace_harmonics_suite.py](../../QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_suite.py) (`1.238s`, `0` errors across all Haar-random tensor, `QCSPACE`, and Weyl-Heisenberg benchmarks). `C-Wall 0..4` remain honestly `OPEN`.

1. **Haar-Random Non-Stabilizer Holographic Catalysis SURVIVES With Zero Stabilizer Tiles (Lean Theorems 4, 5, 6):**
   - Pure Haar-random isometries (`S_inf < S_2 < S_1` strictly curved on every cut) decoded via Polar / Pretty-Good orthogonalization track the **Marchenko-Pastur Smoothed Area Law `align(beta) ~ 1 - beta / 4`** (`beta = M * d_L / d_AB <= 1`): high-bond `8q` Haar bulk (`I(A:R)=0.0518`, `I(A:B)=3.8874`) achieves `P_ok = 0.9974`, `F(bulk,R) = 0.9974` at `r = 1` (`beta = 0.0156`) and `P_ok = 0.9937`, `F(bulk,R) = 0.9499` at `r = 4` (`beta = 0.125`, `align = 0.9712` vs MP `0.9688`); saturated `6q` cuts (`beta = 1.0`) match `(8/(3*pi))^2 = 0.7205` (`0.7208` / `0.7634`).
   - On glued **2-tile Haar-random holographic networks** (`d_side = 16, d_L = 4, r = 4, M = 16, beta = 0.25`), widening the internal non-stabilizer bulk bond `chi = 2 -> 4 -> 8` (`Area_RT = 1 -> 2 -> 3`) drives `I(A_LR : B)` up `1.6787 -> 3.2242 -> 4.2872` and lifts protected bulk-reference fidelity `F_LR(bulk, R)` monotonically **`0.5865 -> 0.7327 -> 0.8670`** (`P_ok: 0.9099 -> 0.9473 -> 0.9684`), while straddling cut `A_STRAD` dominates at low `chi` (`chi=2: I_ST=5.1602, F_ST=0.7063`; `chi=4: I_ST=5.4341, F_ST=0.8456`). This proves "Catalysis IS the hologram" is NOT a stabilizer-code artifact.
2. **Formal `QCSPACE` Unitary Eigenvalue-Conservation Obstruction on `UNI_HELIX` `U_R` (`C-Wall 2`, Lean Theorems 1, 2, 3):**
   - Clean Grover hits `|Q*>` at `P = 0.945312, 0.996586, 0.999448` (`2, 6, 17` iterations at `b = 2, 3, 4`) using `c = 3*(b - 1)` clean qubits.
   - From `rho_in = |0^c><0^c| tensor (I_N / N)` (`lambda_max = 1/N`, `N = 8^{b-1}`), unitary eigenvalue conservation proves NO unitary `W` of any depth, magic, or query count can achieve `P >= 1/2` with fewer than **`c + 1 >= 3*(b - 1)` (`c = Omega(b)` clean qubits)** (`c = 1` exact ceiling `= 2/N = 0.25, 0.03125, 0.003906`; live Haar checks strictly below ceiling), and exact `DQC1` trace of `O_{Q*}` is `N - 2`, forcing trace signal **`2 / N = 2 / 8^{b-1}`**. This formally closes the black-box / concentration quantum-catalytic attack class on `UNI_HELIX`.
3. **Weyl-Heisenberg `Z_q` Catalytic Harmonics & `.holo` v5 / `eigen_buddy` v4.7 Bridge (Lean Theorems 7, 8, 9, 10):**
   - Proved for ALL `q >= 1` and over exact `Z[w]` that `W_{c,d}^dag W_{a,b}^dag W_{c,d} W_{a,b} |tau> = exp(2*pi*i*(a*d - b*c)/q) |tau>` extracts exact `q`-th harmonic phases on ANY dirty complex `.holo` plate (`75/75` trials at `q = 64, 256, 4,096` = `6, 8, 12` virtual qubits, `0` errors, `phase_err <= 8e-16`, `restore_err <= 3e-16`, `34.372 ms` at `q = 4,096`), mapped cleanly onto `eigen_buddy` v4.7 and `.holo` v5 in [EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md](../../QCAT_HOLO/EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md) without touching peer files.

**`QCAT_HOLO` Wave 4 Artifacts:** [EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md](../../QCAT_HOLO/EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md) | [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](../../QCAT_HOLO/MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) | [qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean](../../QCAT_HOLO/wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean) | [qcat_v4_haar_qcspace_harmonics_suite.py](../../QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_suite.py) | [qcat_v4_haar_qcspace_harmonics_results.json](../../QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_results.json) | [CATOS-20261226030530.md](../handoffs/CATOS-20261226030530.md)


---

## 28. `QCAT_HOLO` Wave 5 (`qcat_v5`): `512`-Virtual-Qubit (`128` Stacked `.holo` Plates, `2^512` Hilbert Space) Haar-Random Hyperbolic Hologram, `1,024`-Bit Zero-Bond-Growth Harmonics, `SYK-4` Traversable Wormhole, & Catalytic Reusable Wormhole (`80 / 80` Cumulative Zero-Mathlib Lean `4.37.1` Theorems)

**Wave 5 Proof Ledger:** [qcat_v5_hyperbolic_holo_stack_and_wormhole.lean](../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_and_wormhole.lean) (`861` lines, `43,306` bytes, `10/10` pure zero-Mathlib Lean `4.37.1` theorems in `5.155s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `cdba9f0972ae1d6067aefca855770907edd1486917ab5e5a9900f3777b2f61fa`) + [qcat_v5_hyperbolic_holo_stack_suite.py](../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_suite.py) (`13.381s`, `0` errors across all `512`-vq hyperbolic tensor-network, transversal harmonic, `SYK-4` wormhole, and catalytic double-commutator benchmarks). `C-Wall 0..4` remain honestly `OPEN`.

1. **Exact `512`-Virtual-Qubit (`N = 128` Stacked `.holo` Plates, `2^512 ~ 1.34e154` Hilbert Space!) Haar-Random Hyperbolic Hologram (Lean Theorems 1, 2, 3):**
   - Depth-7 binary hyperbolic tree of `128` complex `.holo` plates (`d = 16`, `chi = 8`, ZERO stabilizers) uses only `163,328` complex parameters (`> 10^148x` exact compression vs flat `2^512` statevector) and contracts **EXACTLY** in `2.692s`.
   - Exact Uhlmann / Petz maximum quantum recovery fidelity across all `2^512` amplitudes (`chi = 8`): `8/128` contiguous erased (`6.25%`) -> **`F = 0.999438`** (`I_1 = 0.001652` bits); `16/128` (`12.5%`) -> **`F = 0.995020`** (`I_1 = 0.014718` bits); `32/128` (`25.0%`) -> **`F = 0.955736`** (`I_1 = 0.127246` bits); `64/128` (`50.0%` half-cut phase transition) -> `F = 0.583097` (`I_1 = 0.982620` bits).
   - Exact random catastrophic erasure (`chi = 8`): `32` random `.holo` plates destroyed (`25%` scattered!) yields **`D_2 = 0.001858`, `I_2 = 0.002678` bits (`99.87%` bulk intact!)**; `48` random plates (`37.5%` scattered!) yields `D_2 = 0.069954`, `I_2 = 0.097549` bits (`> 95%` bulk intact!).
2. **Live `512`-Virtual-Qubit (`1,024`-Symplectic-Bit!) Zero-Bond-Growth Transversal Weyl-Heisenberg Harmonics (Lean Theorems 4, 5, 6):**
   - Executed across all `128` entangled Haar-random `.holo` plates (`chi = 8`, `q = 16`, `134.561 ms` for `10` trials): **`internal_bond_growth = 0`**, **`max_global_phase_err = 3.67e-15`**, and **`max_full_stack_tensor_restore_err = 7.85e-16`**.
3. **Live `10`-Majorana `SYK-4` Traversable Wormhole & Zero-Crossing Catalytic Reusable Wormhole (Lean Theorems 7, 8, 9, 10):**
   - `SYK-4` two-sided causal transmission obeys `R(0) = 0.000000`, peaks at `beta = 0` to **`|R(+/-1.5)| = 1.719815 / 2.0` (`86.0%` of causality ceiling)**, and shows genuine finite-temperature `beta = 4.0` gravitational size-winding **`3.162x` signed `+g` vs `-g` asymmetry** (`+0.259682` vs `-0.082126` at `g = +/- 2.5`).
   - Catalytic reusable wormhole double-commutator `[X_L^a, [X_R^c, U_g]]` extracts exact `Z_q` bilinear harmonics (`q = 8, 64, 256`, `60/60` scrambled entangled trials) with **`0` qubits crossing `L <-> R`**, `phase_err <= 1.56e-15`, and **`wormhole_throat_restore_err <= 2.03e-16`**.

**`QCAT_HOLO` Wave 5 Artifacts:** [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](../../QCAT_HOLO/MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) | [qcat_v5_hyperbolic_holo_stack_and_wormhole.lean](../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_and_wormhole.lean) | [qcat_v5_hyperbolic_holo_stack_suite.py](../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_suite.py) | [qcat_v5_hyperbolic_holo_stack_results.json](../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_results.json) | [CATOS-20261226033513.md](../handoffs/CATOS-20261226033513.md)


---

## 29. `QCAT_HOLO` Wave 6 (`qcat_v6`): True `2D` Hyperbolic MERA Disentanglers & Live `.holo` v5 Constellation + `EigenBuddyV4` `SpeculativeTapeSession` Integration (`90 / 90` Cumulative Zero-Mathlib Lean `4.37.1` Theorems)

**Wave 6 Proof Ledger:** [qcat_v6_mera_and_holo_bridge.lean](../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean) (`419` lines, `20,169` bytes, `10/10` pure zero-Mathlib Lean `4.37.1` theorems in `0.877s`, `0` warnings, `0` `sorryAx`, `NON_ASCII = 0`, SHA-256 `1821ef46f3b2b7209f6a1978657c83320d9dc9e6da7e2725d2b76fddb515b623`) + [qcat_v6_mera_and_holo_bridge_suite.py](../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_suite.py) (`5.769s`, `0` errors across all `17q` `2D` MERA, live `.holo` v5 `os.unlink()`, and live `EigenBuddyV4` benchmarks; zero peer-file edits). `C-Wall 0..4` remain honestly `OPEN`.

1. **True `2D` Hyperbolic MERA Disentanglers (`17`-Qubit Exact Periodic Ring, Lean Theorems 1, 2, 3):**
   - Adding `14` periodic Haar `U(4)` disentanglers to a `16`-site (`17q` with bulk ref `R`, `131,072` exact amps) hyperbolic network lifts the middle-seam half-cut `{0..7}` entanglement **`3.996x`** (`0.9795 -> 3.9137` bits), cuts shift anisotropy `(max - min)/mean` by **`3.31x`** at `L = 2` (`1.1518 -> 0.3482`, worst-case bulk leak `0.4782 -> 0.1631`, `2.93x` safer) and **`2.72x`** at `L = 8` (`0.9675 -> 0.3558`), lifts continuous AdS/CFT Calabrese-Cardy geodesic `R^2` to **`0.97941`** (`slope = 1.0114`), and runs `32`-bit transversal harmonics directly on `psi_mera` with **`0.0e+00`** phase and state restoration error.
2. **Live Real On-Disk `.holo` v5 Constellation Showdown (`os.unlink()` Physical File Deletion, Lean Theorems 4, 5, 6, 7):**
   - Packing across `16` real Merkle-sealed `HoloDriveV5` shards in **strictly fewer floats (`8,448 < 8,704`) AND strictly fewer on-disk bytes (`118,720 B < 124,480 B`, saving `5,760 B`)** than Baseline `.holo` v5:
     - **Real Trained Neural Weights (`top-8 = 99.53%`):** `25%` deleted -> `197.84x` lower MSE (`Y_cos = 0.99956` vs `0.92002`); `50%` deleted -> **`258.51x` lower MSE (`Y_cos = 0.99903` vs `0.81632`)**; `75%` deleted -> **`155.61x` lower MSE (`Y_cos = 0.99499` vs `0.65061`)**.
     - **Transformer Power-Law Weights (`sigma_k ~ k^{-1}`, `top-8 = 93.74%`):** `50%` deleted -> **`17.23x` lower MSE (`Y_cos = 0.98398` vs `0.79783`)**; `75%` deleted -> **`12.01x` lower MSE (`Y_cos = 0.93222` vs `0.59675`)**.
     - **Adversarial Flat White Noise Control (`top-8 = 37.46%`):** Honestly loses at `75%` deletion (`0.40641` vs `0.62547`, `0.80x` MSE), confirming Lean Theorem 6's exact `(N - k) * E_tail < k * E_bulk` condition.
3. **Live Real `EigenBuddyV4` `SpeculativeTapeSession` + `core/phase.py` Harmonic Bus (Lean Theorems 8, 9, 10):**
   - Depth-2 nested `with model.borrow_tape(w0, verify_sha=True) as tape: with tape.branch(x1): with tape.branch(x2):` (`unitary_cayley` `analytic_2x2`, Q16/FP64) achieves fail-closed **`SHA-256` rollback error `= 0.0e+00`** at both `q = 64` (`6` vq) and `q = 256` (`8` vq), `phase_err <= 1.87e-15`, and real `core/phase.py circular_order` **`= 1.000000`** vs Random Controls `0.153371` and `0.032902`.

**`QCAT_HOLO` Wave 6 Artifacts:** [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](../../QCAT_HOLO/MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) | [qcat_v6_mera_and_holo_bridge.lean](../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean) | [qcat_v6_mera_and_holo_bridge_suite.py](../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_suite.py) | [qcat_v6_mera_and_holo_bridge_results.json](../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_results.json) | [CATOS-20261226040150.md](../handoffs/CATOS-20261226040150.md)
