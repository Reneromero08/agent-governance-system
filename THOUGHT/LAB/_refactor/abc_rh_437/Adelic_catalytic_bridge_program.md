# The Adelic Catalytic Bridge — Research Program

**Research program and bridge specification for the Knowability Engine · 24 December 2026**
**Deep update:** 24 December 2026 — five untouched Lean anchors, existing Tensor Workspace derivation, and the larger obstruction-to-height pattern.
**Entropy update:** 24 December 2026 — entropy-primacy audit; entropy as the native norm/currency of the filtration cone, height as a global constraint, and new target T9/P9.
**Phase 11 / CatOS v4.31 update:** 25 December 2026 — executable ACG bridge tests for P1/T3, P7/T8 and P0/P8/P9; polytope entropy/O-information, Stella Octangula four-point split, Grain PGL(2,7) no-go, and entropy–polytope synthesis.

**Status:** Open program. This note separates certified results, interpretive correspondences, and open theorems. It introduces no new proved theorem and claims no C-Wall crossing. All five complexity walls remain `OPEN`.

Research-Gate: diagnostic research program synthesis and cross-lane calibration (no optimization tuning, no new complexity-class crossing, and no C-Wall 0..4 crossing claimed).

**Companion Canon note:** [The Adelic Catalytic Bridge](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Adelic%20Catalytic%20Bridge.md) (Vault Canon).
**Consolidated polytope/entropy report:** [Polytope_entropy_and_adelic_catalytic_report.md](Polytope_entropy_and_adelic_catalytic_report.md) (CatOS v4.30/v4.31 + Neon Phase 11 crosswalk).
**Forensic source audit & executable ACG bridge (Neon, Phases 9–11):** [ABC_RH_CATALYTIC_BRIDGE.md](../../EIGEN_HOLO/holo/container/ABC_RH_CATALYTIC_BRIDGE.md) · [acg_bridge_v5.py](../../EIGEN_HOLO/holo/container/acg_bridge_v5.py) · [adelic_catalytic_v5.py](../../EIGEN_HOLO/holo/container/adelic_catalytic_v5.py) — read with the calibration in §1.6 (all six tightenings explicitly accepted in §5 of that audit).

---

## 1. What is certified already

### 1.1 The abc and RH/GRH proof replay

[`verify.py`](verify.py) and [`receipt.json`](receipt.json) replay Sernau's Lean edition of the Alpöge et al. development on **Lean 4.37.1**:

- **649 project modules**, **59 ported modules**, **144,469 lines**, **16 named theorem roots**;
- both `Theorems.Abc` and `Theorems.Riemann` are checked through a fresh build and independent checker;
- the exported stream has **124,879 declarations** accepted by `con-ron --verified`;
- **only standard axioms** occur: `Classical.choice`, `Quot.sound`, `propext`;
- the certified statements are in [`Locked.lean`](Locked.lean) and [`Verify.lean`](Verify.lean):
  - `LockedABC` / `certifiedABC` / `checkedABC`;
  - `LockedRH` = Mathlib's `RiemannHypothesis`;
  - `certifiedDirichlet` = RH for Dirichlet $L$-functions (GRH);
  - `certifiedDedekind` = extended number-field zeta RH;
  - `Theorems.exists_continuation_dedekindZeta`.

The replay's specific scope and limits are in [`README.md`](README.md) and [`Arithmetic_geometry_and_catalysis.md`](Arithmetic_geometry_and_catalysis.md). The replay certifies the upstream formal proofs and their dependency traces; it does not independently establish the intended mathematics or discover a new theorem.

**Shared proof construction.** The two dependency chains in `receipt.json` both end at `AdelicModel.nonempty`:

```text
Theorems.abc -> Abc.le_exp_mul_radical_rpow -> ... -> DigitHeight.exists_heightScales -> AdelicModel.nonempty
Theorems.riemannHypothesis -> ... -> ExplicitFormula.exists_castelnuovoSeveri -> AdelicModel.nonempty
```

The six-edge RH path and fifteen-edge abc path prove **shared proof dependence on the same adelic model-existence theorem**. They do **not** prove that abc implies RH, that RH implies abc, or that the intended mathematical proofs are equivalent.

### 1.2 Arithmetic tensor geometry and exact-catalyst cancellation

[`Arithmetic_geometry_and_catalysis.md`](Arithmetic_geometry_and_catalysis.md) derives the following consequences from the external arithmetic tensor geometry theorem (its cited source is the OpenAI tensor manuscript):

1. **Boundary price.** Parties at points of a finite planar set $S$. A diagonal index of size $d$ shared by parties $I$ costs
   $$w(I,d)=\Delta(I)\log_2 d,$$
   where $\Delta(I)$ is the half-perimeter of the convex hull of the parties in $I$ for $|I|\ge 3$, the distance for two points, and zero for a singleton.
2. **Exact catalyst cancellation.** For any positive multiplicative monotone functional $\varphi$ on the tensor model, if local linear maps transform $X\otimes C\to Y\otimes C$ exactly, then
   $$\varphi(Y)\varphi(C)\le\varphi(X)\varphi(C)\quad\Longrightarrow\quad\varphi(Y)\le\varphi(X)$$
   because $\varphi(C)>0$. No factorization of the catalyst is needed for the monotonicity proof.
3. **Branch price.** If $Y$ is a sum of $k$ local images of $X\otimes C$, direct-sum additivity gives
   $$H(Y)-H(X)\le \Delta(S)\log_2 k.$$
   For $n$ independent copies with positive per-copy gap, $k$ must grow exponentially. With catalyst tensor rank $r$ fixed (or $\log_2 r(n)=o(n)$) and exact reuse, copying gives a derived asymptotic restriction without free price reduction.
4. **Four-label non-tree seed.** `New.Seed.Main` supplies a four-label functional whose distances satisfy
   $$d(0,2)+d(1,3)>\max\{d(0,1)+d(2,3),\;d(0,3)+d(1,2)\}.$$
   No weighted tree realizes these distances: two of the three pairing sums would have to tie at the maximum. A richer geometry is forced.

**Limits of the source theorem.** These are statements about local linear maps among finite tensors and a supplied planar placement. They do not charge for describing maps, implementing a rank decomposition, or executing adaptive control. They say nothing about dimension of the physical universe.

### 1.3 What the Lab has already formalized from this

- **`catos_v426_triple_unlock_theorems.lean`** and `CATOS-20261224073330`:
  - exact catalyst cancellation in the Nat-scaled spectral model;
  - a **4-party non-tree catalytic separation** over $Y=W_{02}^{\otimes n}\otimes W_{13}^{\otimes n}$: all **seven** bipartition matrix-rank cuts allow $k_A+k_B=2$, while the non-tree price forces, for $n=5q$,
    $$k_A+k_B\ge 2^{2q}=2^{2n/5},$$
    formally Lean 4.37.1 checked (`four_party_nontree_exponential_beats_all_seven_cuts`, `strict_separation_at_n5`);
  - this is a restricted tensor separation, **not** an unrestricted C-Wall 2 or C-Wall 3 crossing.
- **`catos_v427_formal_theorems.lean`**:
  - a Lean 4.37.1 exponential lower bound for a **restricted 4-bank adaptive-split catalytic branching program** (`2^(2q) <= branches.length`; at `n=60`, at least `16,777,216` branches versus `2` allowed by all seven bipartition cuts);
  - explicitly not an unrestricted adaptive Turing-machine result.
- **`catos_v428_all_m_det_lower_bound.lean`**:
  - the first all-$m$ Lean lower bound on exact $\mathbb{F}_2$ determinant cancellation:
    $t_{\mathrm{even}}^*(m)\ge m+2+(m\bmod 2)$ and
    $t_{\mathrm{odd}}^*(m)\ge m+1+(m\bmod 2)$ for all $m\ge2$;
  - exact at $m=2,3,4$; $m=5$ and superlinear/exponential bounds remain open.
- **`catos_v429_formal_theorems.lean`** and `CATOS-20261224204000`:
  - finite positive/negative tensor catalysis via an explicit $8\times8$ doubly-stochastic matrix;
  - GRH-tightened deterministic NTT prime bounds and live reversible dirty-tape catalytic NTT with 0-bit SHA-256 restore;
  - no complexity-class crossing claimed.

### 1.4 Five untouched Lean anchors opened by the forensic audit

Neon's Phase-9 audit read the actual Lean 4.37.1 sources, not only the module index. These are the five structural anchors. Each is an **upstream theorem or definition** in Sernau's development; the interpretation is ours and remains open.

| Lean module / declarations | What it formally provides | Status / caution |
|---|---|---|
| [`Lib.Circuit.Compile`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/Circuit/Compile.lean) (`isCheckedOnPairs_of_computes`) + [`New.Seed.Main`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Main.lean) (`hasNonTreeFunctional`, `reducesVertices_of_not_hasNonTreeFunctional`) | The Seed theorem is proved by planar graph/circuit vertex-reduction diagonalization: if every functional were a tree metric, a circuit could evaluate its own reduced table and add $1/4$ modulo one, contradicting Cantor diagonalization. | Real proof mechanism; **not** a theorem about C-Wall 2. No numerical Euclidean gap or `g=1` value is supplied by the Seed; the non-tree functional comes from duality, not a standard explicit rank. |
| [`Lib.CatZero.Basic`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/CatZero/Basic.lean) (`CatZeroCone`, `inner_add_inner_le`, `dist_combination_sq_le`, tripod over $\mathbb F_2^2$) | Information filtrations live in a CAT(0) Euclidean cone (Tits-building cone), not a flat Hilbert space. Two flags have a common adapted basis; three need not. The $\mathbb F_2^2$ tripod has non-associative cone addition and strict superadditivity. | Formal geometry; the statement that it "unifies" three Lab walls is an interpretive lead, not a reduction. |
| [`New.Model.Geodesic.Main`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Geodesic/Main.lean) (`GeodesicFunctional.ObeysLiouville`, `Functional.IsMinimal.obeysLiouville`, `exists_obeysLiouville`) | A curved normed plane and a geodesic functional obey Liouville's inequality. For $T=A+p^kB$ with small height $h<k\log p$ and $\operatorname{rank}A=r$, the rank of $T$ is bounded by $r/(1-h/(k\log p))$. | Real local-to-global height theorem. The matrix rank case is an example of a wider tensor functional inequality; not a universal rank theorem for every family. |
| [`Lib.Entropy.Basic`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/Entropy/Basic.lean) / [`Lib.Entropy.MethodOfTypes`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/Lib/Entropy/MethodOfTypes.lean) (`IsBalanced.entropy_comp`, `entropy_prodMap`, `entropy_le_of_expect_abs_le`, `entropy_le_of_expect_sq_le`, `sum_le_of_card_mul_prod_le`) | Shannon entropy for local variables on independent uniform coordinates; balanced/bijective invariance; additivity on independent products; Gibbs $\ell_1$/second-moment ceilings; method-of-types counting. The larger development identifies entropy with the squared norm of a filtration. | Formal entropy calculus. "Entropy equals squared Euclidean length" is the development's filtration reading; the basic file proves the entropy identities, not a physical area law. |
| [`New.Model.Adelic.Main`](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Adelic/Main.lean) (`AdelicModel.nonempty`, `LocalLogVolumeFamily.countDefect`, Hadamard bound) | Every number field has an adelic model: a Gaussian model with local lattices at all primes and a global height. Local prime rank-loss sums (`countDefect`) are bounded by Hadamard's inequality; the common proof root for both abc and RH. | Certified existence theorem. It is a model-construction theorem, not a pre-existing arithmetic object; no claim that the Lab's finite phase/prime experiments instantiate it yet. |

**Existing Lab derivation that must be cited.** [`TENSOR_WORKSPACE.md`](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/TENSOR_WORKSPACE.md) already derives an arithmetic-tensor **necessary condition** for multitape workspace on the four-bank equality target. It uses `hasNonTreeFunctional` to get $D=\delta_{02}+\delta_{13} > M=\max(\delta_{01}+\delta_{23},\delta_{03}+\delta_{12})$, constructs the local contraction word decomposition, and obtains the restricted branch-word bound (its equations (3)–(5)). It explicitly says this is not a low-space simulator, charges adaptive order/rereads only within fixed traffic caps, and supplies neither a numerical Euclidean gap nor `g=1`. This is the closest existing Lab work to the ACG bridge and should be the starting point for P5 rather than a new derivation.

### 1.5 What the proof engine actually does

The external development is not a single number-theory theorem; it is a **multi-step obstruction-to-height engine**. The README and source heads document the architecture:

| Step | Module | Role in the engine |
|---|---|---|
| 1 | `New/Seed/Main`, `New/Seed/Tensor/*`, `Lib/Circuit/*` | A functional that breaks the four-point/tree condition; duality and planar vertex-reduction diagonalization. |
| 2 | `New/Model/Geodesic/Main` | Promote the non-tree metric to a curved normed plane and obey Liouville's local-to-global inequality. |
| 3 | `New/Model/Gaussian/Main` | Build Gaussian/rank/log-volume objects; entropy as squared filtration norm; product formula mean slopes. |
| 4 | `New/Model/Adelic/Main` | Construct local lattices at all primes and one global height; Hadamard bound on local defects (`AdelicModel.nonempty`). |
| 5 | `New/ModP/SpectralMeasure/Main` | Digits/residues modulo $p^n$ as spectral measures and filtrations (Harder–Narasimhan / $p$-adic digit geometry). |
| 6 | `New/Lift/*`, `New/WittVanishing/FractionHeight/*` | Lift and fraction-height control; Witt-coordinate vanishing machinery. |
| 7 | `New/Zeta/CastelnuovoSeveri`, `New/Zeta/RiemannHypothesis/Main` | Prime-side Castelnuovo–Severi/Weil inequality; RH/GRH/Dedekind/Artin inputs. |
| 8 | `New/WittVanishing/Main`, `New/Vojta/Abc/SlopeOne` | Witt vanishing theorem; abc and the Vojta/Mordell/Siegel/Roth family. |

The same engine outputs many theorem families (abc, RH, GRH/Dirichlet, Dedekind, Artin, Roth, Vojta, Mordell, Siegel, and others in the upstream README). The structural pattern is: **an obstruction to tree/local factorization → a curved geometry/functional → a local-to-global height inequality → an arithmetic boundary theorem.** Our bridge asks whether finite-knowledge/catalytic systems can instantiate the same architecture; that is a research program, not a proved claim.

### 1.6 Phase 9 calibration (what the prototype does and does not establish)

I reran `test_holo_v5_adelic_catalytic.py`: **3/3 passed** (`-W error`). The finite algebra and restoration tests are real. The following labels should replace the stronger prose in `ABC_RH_CATALYTIC_BRIDGE.md` and `NEON-20261224231500`:

- **Orthogonal adapter bank:** The zero-crosstalk result on the bandlimited test is exact unitary linear algebra on a Fourier/character matrix. `grh_prime_clock_params` chooses a deterministic prime and checks its primitive root against Bach's GRH ceiling; GRH bounds **prime/primitive-root selection**, not the orthogonality itself. `p=11, g=2` is a finite witness, not a new GRH theorem.
- **50% plate cut:** The implementation masks a Fourier-domain plate spectrum. It is a finite aperture test, not a general physical-surface holography theorem. `over_raw_capacity_truncated` is a coarse whole-bandwidth flag; energy retention and slot use are the informative capacity measures.
- **Two-place dirty-tape op:** `adelic_two_place_catalytic_op` is a **reversible tape-plumbing demo**. It applies an invertible XOR/add perturbation, reads a mod-$p$ checksum and an analytic Compass eigenvalue, computes `sin` from the externally supplied `phase_sign_input`, then uncomputes. The reported sign echoes the input; the checksum is not used to solve a payload task. It shows exact SHA-256 restoration and formula consistency, not a catalytic advantage or a recovered hidden distinction.
- **Primon Möbius cube:** `primon_mobius_cube_extract` correctly implements the alternating product $D_J(s)$ and passes the synthetic mock-signal tests. It is not yet a live extraction from an actual arithmetic $L$-function.
- **Liouville / CAT(0) / dual-metric checks:** The 20/20 Liouville trials are constructed sanity checks of a formal inequality; the tripod and unit-square gap illustrate the formal geometries. They do not supply a C-Wall crossing.
- **Caveat from the Lab itself:** the failed adelic CVP line (`E221`) is a useful negative control: adelic re-encoding did not beat tuned plain lattice reduction (volume ceiling ~1.27 bits for its prime set). "Adelic" is not automatically a speedup.

**Adjacent finite controls (not the same theorem):**
- [`grain.md`](../../CAT_CAS/active/birth_of_a_compass/knowability_reports/grain.md) reports a finite reversible switchboard **four-point wall** (8-point subsystem, 5 colors of 336 quadruples, no nonzero XOR translation). It is a different finite obstruction with a four-point shape, not an instance of Buneman's metric theorem.
- [`coordinate_repair/README.md`](../../CAT_CAS/active/birth_of_a_compass/coordinate_repair/README.md) uses the square parity/coboundary contrast $D(u,v)=f(0)\oplus f(u)\oplus f(v)\oplus f(u\oplus v)$ to detect non-affine interaction.
- [`PHASE_BALANCE.md`](../../CAT_CAS/active/riemann_holtz_2612/PHASE_BALANCE.md) shows finite hat-window tests below $L=\log q$ tie and a probe at $L$ splits the off-line pair; [`blind_period/LAW.md`](../../CAT_CAS/active/birth_of_a_compass/automorphic_instruments/blind_period/LAW.md) derives the Möbius face $D_J(s)$ for missing Euler factors.
- [`rh01_theta_volume_and_cutoffs.py`](../../CAT_CAS/active/riemann_holtz_2612/rh01_theta_volume_and_cutoffs.py) verifies Holtz Lemma 4.1 and Proposition 5.1 basis-invariant adelic height/volume comparison; the external finite-place estimate remains an assumed premise.

### 1.7 Phase 11 and CatOS v4.30–v4.31 update (25 December)

The message board now contains the direct executable answers to several open ACG work packages. Their status and exact scope:

| ACG item | Result (source) | Status / limit |
|---|---|---|
| **T3 / P1** four-point dictionary | Neon Phase 11 (`NEON-20261224235900`, `acg_bridge_v5.py`): **single-state deterministic tesseract NO-GO** (16/16 pure corners yield tree cut metrics, Buneman defect 0; antipodal collapse is a $\mathbb Z_2$ parity kernel, not a Buneman violation), paired with an **exact $S_4$-equivariant metric-cone bijection `MET_4 = CUT_4`** (7 non-identity Stella Octangula classes in $\mathbb F_2^4/\langle1111\rangle$; 100/100 Bandelt–Dress decompositions). Exact biconditional: **36/36 balanced 2-blue/2-orange quadruples have Buneman defect 2**, while **34/34 unbalanced quadruples have defect 0**. CatOS v4.31 certifies `m4_stella_v427_36_nontree_quads` in pure Lean 4.37.1. | Splits naive single-state identification (no-go) from quotient metric-cone structure (bijection). Higher-$m$ general dictionary remains open. |
| **T8 / P7** defect census | Neon Phase 11: **8 objects, 4 distinct classes**. Grain's 8 order-336 cubes are explicitly conjugate to **`PGL(2, F_7)` on $\mathbb P^1(\mathbb F_7)$**, sharply 3-transitive; every invariant pseudometric is constant on distinct pairs (`delta = 0`), a formal no-go against Seed; cross-ratio orbits {2,3,4,5,6}. Coordinate-repair square parity is functorially matched to Primon $\log D_{p,q}(s)$ (residual < 1e-12), with CatOS `F_2` determinant $m=2$ (`4` even / `3` odd) as degree-2 analogue. CatOS v4.31 adds characteristic-2 torsion polytopes: $m=2$ lifts over $\mathbb Z$, $m=3,4$ admit zero mod-4 signed lifts. | Partial resolution: Grain no-go + exact 2-cube/determinant matches; general functor and higher-m lifting remain open. |
| **T7 / P8, T9 / P9** entropy vs height | Neon Phase 11 finite two-channel model: **structured entropy primacy confirmed; naive entropy-only reduction falsified**. Channel 1 verifies `||I(Z)||² = H(Z)`, balanced invariance, independent additivity, non-cancelling cone sum, and `HidesEntropy.cheeger`. Channel 2 verifies basis-invariant integer Arakelov height + Pasch–Hausdorff Lipschitz envelope, submodularity, prime-congruence product formula, witnesses `H(I(Z))>0` with height 0 and equal cone norm with different height; homogeneity degree 2 (entropy) vs 1 (height); reversible SHA-256 return. | Finite Python/finite-model verification, not a Lean bridge (`P6` open). Confirms two non-collapsing channels while entropy is the native norm. |
| **Entropy–polytope** | CatOS v4.31 (`CATOS-20261225004000`): on the `m=4` Stella Octangula determinant vector, Rosas–Mediano O-information `Omega = -5.10633 bits` vs `-0.01305` mixed-parity random (`391x` vs mixed-parity; **`~1.003x`** vs DeepSeek/Phase-13 parity-conditioned Bernoulli max-ent `-5.12183`, explained by the exact **Closure–Max-Entropy Extremality Theorem** `Omega(P) - Omega(Q_1) = +2 D_KL(P || Q_1) = +2 G_geom >= 0`); pure Lean `topological_parity_synergy_exact` proves `DTC(Y)=H(Y)` and $(t-1)$-subset KL bias `1 - h_2(p_m) >= 0.1096` bits. Phase 13 (`closure_geometry_v5.py`, `NEON-20261225020500`) decomposes Stella's `G_geom = 0.007749` bits via Amari IPF into **`76.79%` 2-body Delsarte + `23.21%` irreducible 3-body + `0.000%` for all `k = 4..7`** (`max |P_Stella - Q_3| = 4.38e-14`), shows `G_geom` monotonically ranks CatOS v4.33 `m=5` `Sym_5(F_2)` basins (`11.9x` random on `8/141`), and confirms `+14.87 sigma` beyond-closure 2-body coupling on real Primon `cube.json`. Delsarte `q`-Krawtchouk law: full rank is the unique negatively correlated rank for `m=3..8` (zero-axiom Lean theorem), with pairwise covariance reaching O(1) at `t ~ 2^(m/2)`. CatOS v4.30 supplies Grassmannian/hypersimplex `Delta(m,2m)` duality and the `Stella Octangula` `K_{4,4}` witness. | Certified finite/pure-Lean identities plus empirical GPU searches; no super-quadratic bound, no C-Wall, no physical claim. |
| **P4/P5/P6** | Phase 10 (`NEON-20261224234500`) 4-party escape `k=1` pays `4n=240` sequential perimeter bits; `TENSOR_WORKSPACE` traffic bound consistency. Phase 11 notes P6 Lean import remains open. CatOS v4.30 `(2-o(1))m` all-m lower bound; v4.31 self-dual fields and `1.76B/s` GPU searches. | All restricted/no C-Wall. P6, T5, T10 still open. |

See the consolidated [Polytope_entropy_and_adelic_catalytic_report.md](Polytope_entropy_and_adelic_catalytic_report.md) for the full tables, proofs, and reproduction commands.

---

## 2. The bridge hypothesis

The certified facts and the Knowability Engine share a **structural form**. This is an interpretive hypothesis, not a theorem.

| Arithmetic / tensor structure | Knowability Engine / Canon structure | Status |
|---|---|---|
| Local data at every prime/place constrained by one global height (`AdelicModel`) | Local observations/worlds constrained by global surviving-world set $C(y)=T^{-1}(y)$; Compass/Primon local-global experiments | Structural correspondence; reduction open |
| Four-label non-tree functional: two tree pair-sums must tie; strict gap forces a non-tree relation | “The tree is not the polytope”; four-switch/tesseract pair-readings collapse opposite corners into one reading | Split result (Phase 11): single-state deterministic NO-GO ($\mathbb Z_2$ parity kernel); exact $S_4$-equivariant bijection on $\mathrm{MET}_4 = \mathrm{CUT}_4$ + `36/36` balanced 2B/2O vs `0/34` unbalanced 6-pair biconditional |
| Boundary price $w(I,d)=\Delta(I)\log_2 d$ (half-perimeter × log alphabet) | “Entropy is the boundary”; holographic plates; knowledge price of shared distinctions | Formal area-law shape; same functional not yet proved |
| Exact returned catalyst cancels: $\varphi(Y)\varphi(C)\le\varphi(X)\varphi(C)\Rightarrow\varphi(Y)\le\varphi(X)$ | Zero-Landauer restoration; borrowed substrate returned byte-exactly; `S_owned` vs `W_cat`; no free distinction | Exact formal analogue in restricted model; machine bridge open |
| $H(Y)-H(X)\le\Delta(S)\log_2 k$; $n$ copies force exponential branches | Branching/TreeEval/adaptive catalysis; tree-recursion cost; wall branch-count bounds | Formal in restricted tensor/BP model; adaptive TM bridge open |
| Prime support $\operatorname{rad}(abc)$ and critical line $\operatorname{Re}s=1/2$ as boundary controls | `Phase Balance`; Primon/Hecke/Picard local phases; the critical line as phase balance | Conceptual; exact bridge open |
| Entropy as filtration squared norm (`Lib.Entropy`), height as global adelic constraint (`New.Model.Adelic`, `New.Model.Geodesic`) | Boundary volume vs global compatibility; `S_owned/W_cat` accounting | Finite non-collapsing two-channel model confirmed (Phase 11, T7/T9); Lean P6 bridge open |

The working name for the common shape is **Adelic Catalytic Geometry** or **Boundary-Priced Knowability**.

---

## 3. The bigger pattern: the four-point defect and the height factory

A deeper reading of the source architecture, the Tensor Workspace derivation, Primon/Compass, and the user's Canon suggests a larger pattern than “both involve local and global data.” It is a **factory from minimal non-local obstruction to global height/price**. I state it as a set of structural principles, each with its formal anchor and its limits.

### 3.1 The minimal obstruction is a four-point/coboundary contrast

Buneman's four-point theorem is classical: a metric on four labels is a tree metric iff the two largest of the three pair-sums are equal. A strict violation
$$\delta(0,1,2,3)=d(0,2)+d(1,3)-\max\{d(0,1)+d(2,3),d(0,3)+d(1,2)\}>0$$
is therefore a minimal certificate that no weighted tree realizes the prices. This is the shape at the Seed (`New.Seed.Main`).

The same alternating-square/cube contrast appears in several different finite settings, with different mathematical definitions:

- **Tensor Seed:** `hasNonTreeFunctional`, a strict metric four-point violation on four labels.
- **Tensor Workspace:** the four-bank equality tensor has two diagonal equality wires; $D=\delta_{02}+\delta_{13}$ versus $M=\max(\delta_{01}+\delta_{23},\delta_{03}+\delta_{12})$, and `hasNonTreeFunctional` gives $D>M$. The strict defect is converted into a branch/word lower bound (necessary condition only).
- **Coordinate repair:** the finite parity contrast $D(u,v)=f(0)\oplus f(u)\oplus f(v)\oplus f(u\oplus v)$ is the square coboundary; it vanishes on affine/local parts and detects non-affine interaction.
- **Grain switchboard:** the “four-point wall” is an eight-state quadruple-coloring obstruction (five classes of 336 ordered quadruples, no nonzero XOR translation). Phase 11 (`verify_grain_pgl2_7_isomorphism`) proved exhaustively that all `8/8` essential order-336 cubes are explicitly conjugate to **$\mathrm{PGL}(2, \mathbb F_7)$ acting on $\mathbb P^1(\mathbb F_7)$** (with the 5 colors literally the 5 projective cross-ratios `{2,3,4,5,6}`); because $\mathrm{PGL}(2,7)$ is sharply 3-transitive (hence 2-transitive across `56/56` ordered pairs), every $G$-invariant metric is equidistant ($\delta = 0$), establishing a formal no-go against Buneman's metric theorem.
- **CAT(0) filtrations:** two flags always have a common adapted basis; three need not. The tripod over $\mathbb F_2^2$ has non-associative addition and strict superadditivity. This is the same broad theme — **flat/tree/additive descriptions stop being sufficient once enough local pieces overlap** — at 3 constraints rather than 4 points (echoed empirically by Phase-10 3-way neural specialist merge non-associativity `Frob = 7.961`, where the symmetric CAT(0) barycenter cut worst-task MSE by `-23.41%`).
- **Alternating-cube cancellation:** Primon's $D_J(s)=\prod_{U\subseteq J}R(s+i\sum_{q\in U}T_q)^{(-1)^{|U|}}$ cancels all $q$-periodic local factors and leaves the missing-prime face; CatOS determinant/XOR cancellation and the phase-cancellation parity use alternating sums to kill nuisance terms; Phase 11 verified that `coordinate_repair` $D(u,v)$ (`4`/`16` distinct rows) and Primon $\log D_{\{p,q\}}(s)$ (`< 1e-12` cancel residual) are literally the **same 2-cube finite-difference operator** $\Delta_u\Delta_v$ over $(\mathbb F_2, +)$ vs $(\mathbb C/2\pi i\mathbb Z, +)$, generalized to degree $m$ by CatOS $\mathbb F_2$ determinant cancellation (`m = 2`: `t_even = 4` affine 2-cube, `t_odd = 3` exact $\det_2(B) \oplus 1$).

**Status (updated Phase 11):** Rather than one monolithic obstruction, the executable 8-object census (`acg_bridge_v5.py`, `T8/P7`) separates these into **four genuinely distinct mathematical classes**: (I) Metric/tropical/cone curvature (`Seed`, `Tensor Workspace`, `Compass` cone/6-pair, arity-3 `CAT(0)` tripod), (II) Abelian finite-difference / multilinear cancellation (`coordinate_repair`, `Primon D_J`, `CatOS det / Plücker`), (III) Non-abelian projective cross-ratio (`Grain` $\mathrm{PGL}(2,7)$ — provably invisible to every invariant metric), and (IV) Linear parity kernel (`Compass` single-state antipodal collapse, C-Wall 0 even/odd wall). Higher-$m$ functoriality and Lean `P6` imports remain open.

### 3.2 Defect → price → height: the engine

Once a non-tree defect exists, the proof engine converts it into a global quantity:

1. **Functional price.** A non-tree wire metric defines a positive multiplicative monotone functional on tensors (`New.Seed.Tensor.Functional`, `New.Seed.Tensor.Duality`; Strassen-type asymptotic spectrum). Local linear maps cannot increase it; exact returned catalyst cancels; a positive gap must be paid by summands/branches.
2. **Curvature and Liouville.** Step 2 magnifies the non-tree metric to a curved normed plane and proves a geodesic functional obeying Liouville's inequality: small local/finite-place values plus a global height bound rank/price. Local-to-global compatibility becomes an inequality.
3. **Gaussian entropy and adelic height.** Step 3 constructs Gaussian/log-volume/rank objects; entropy is the squared norm of a filtration in the development and is additive on independent variables. Step 4 constructs local lattices at every prime and one global height (`AdelicModel.nonempty`), with local losses bounded by Hadamard's inequality.
4. **Arithmetic channels.** Step 5 turns $p$-adic digits into spectral measures/filtrations; Step 7's prime-side Castelnuovo–Severi inequality yields RH/GRH/Dedekind/Artin; Step 8's Witt vanishing yields abc and the Vojta/Mordell/Siegel family.

The bigger pattern is therefore: **the theorem is the shadow of a failure of local/tree factorization; the height is the global price of that failure.** The user's catalytic system has the same shape in operational form: a borrowed catalyst that returns exactly cancels from a multiplicative price; escape requires non-factorization/correlation/adaptive branching; a non-tree/boundary geometry sets the price.

### 3.3 Two accounting channels: entropy/volume versus height

A key correction to any too-simple “entropy = boundary” reading: the development carries **two different functionals** with different roles.

| Channel | Formal anchor | Composition law | Role |
|---|---|---|---|
| **Entropy / filtration squared norm** | `Lib.Entropy.Basic` (`IsBalanced.entropy_comp`, `entropy_prodMap`, Gibbs bounds) and the development's filtration-norm identification | Additive on independent/orthogonal products; invariant under balanced maps; bounded by $\ell_1$/second-moment ceilings | Measures local information volume / squared length; `H = Σ −p log p` |
| **Height / adelic constraint** | `New.Model.Geodesic.Main` (Liouville), `New.Model.Adelic.Main` (`AdelicModel.nonempty`, `countDefect`, Hadamard) | Global product-formula constraint; additive over filtered direct sums/steps; local losses bounded; height not equal to entropy | Measures global compatibility/price across primes/places; controls what local contributions can add up to |

`Arithmetic_geometry_and_catalysis.md` says explicitly: **“Height and squared length have different roles.”** Both are constrained by exact catalysis (a multiplicative positive functional cancels a returned catalyst; an additive height cannot be created for free), but they should not be conflated. The Lab's `S_owned`/`W_cat` space accounting is closer to a resource/height ledger than to Shannon entropy; whether the two can be related is open (T7). A promising precise conjecture: **a knowledge system needs a pair (entropy-like volume functional, height-like compatibility functional); neither alone captures both local ambiguity and global boundary.** This is a sharper formulation of “entropy is the boundary and catalysis is the hologram.” **Refinement (§3.5):** in the formal source, entropy is the native norm of the filtration cone and height is a constrained functional on that same cone; the pair is not symmetric in origin.

### 3.4 Local–global compatibility and the Wall

The finite observer experiments show the same grammar without needing a general theory:

- `PHASE_BALANCE.md`: local hat-window tests shorter than $L=\log q$ cannot see the c–split; a probe at $L$ separates it. The observer's accessible scale is a boundary condition.
- `blind_period/LAW.md`: magnitude-only readout cannot distinguish a missing prime on the critical line; complex phase and alternating cube cancellation are required. The missing-prime extraction is an **alternating-cube holonomy**.
- `AdelicModel.nonempty`: local lattices at all primes plus one global height; no primitive adelic norm on the modular side is available; Hadamard's inequality replaces it.
- `RH-01`: Holtz's proof uses basis-invariant adelic height $H(W)$ and volume comparison $G(W)\le H(W)/n+K_\infty$; the external estimate `(A)` is assumed, not re-proved.
- `E221`: a naive adelic lattice re-encoding did not beat plain lattice reduction; the volume ceiling was ~1.27 bits for its prime set. Adelic geometry is a constraint structure, not a free speedup.

The Wall ontology says a Wall is a projection that preserves an invariant channel while hiding an orthogonal relation. The arithmetic/tensor engine gives a mathematical picture of that: **local/tree projections erase higher-order (four-point/cube) relations; the global height/defect is what survives or constrains them.** This is still an interpretive match to the Vault Canon; no physical or complexity-class claim.

### 3.5 Entropy as the native norm/currency (hunch audit)

A closer audit of the upstream source supports the hunch that **entropy is the bigger picture**, with a precise refinement: entropy is the *measure/currency*; boundary geometry is its *shape*; height is the *global constraint* on it. This is stronger than treating entropy and height as two unrelated channels (§3.3).

**Formal evidence (upstream Lean 4.37.1):**

- `New.ModP.Family.Entropy.norm_info_sq`: **`‖info X Z‖² = entropy Z`** — the squared norm of the information point is Shannon entropy. `EntropyCone` (`New.ModP.Family.EntropyCone`) makes this the metric axiom of a CAT(0) cone over sample-site profiles.
- `New.Lift.FiltrationCone.Defs`: `FiltrationCone F` extends `AdelicModel F`; its points are ultralimits of real filtrations. The information point has height zero and squared norm entropy; digit points have squared norm $\int a^2\,d\mu/\mu$. The entire later geometry is an **entropy cone** with height defined on it.
- `New.Lift.Height.Lipschitz`: the global height is a Lipschitz/subadditive functional on that cone, zero on information points, with `H Λ x ≤ Λ‖x‖` and product-formula laws.
- `New.Zeta.HeightUpperBound.Tree.StepHeight` / `Tree.Mass`: the height proof is entropy accounting — a step doubles height and adds about `ϖ r² log 2` times entropy, and tree mass is entropy mass; `New.Zeta.HeightUpperBound.Main` says explicitly that `z` enters as the entropy of `X` and `Y`.
- `New.Zeta.PrimeSide.Defs`: digits carry entropy `log P` spread over `dμ/μ`; windows hold entropy `n log q`.
- `New.Corollaries.SumProduct`: the Cheeger/Poincaré-type lemmas are proved from `HidesEntropy` and conditional entropy.
- Rough source scan: `entropy` appears **604 times across 83 files** of the 649-module source (comments and code; not a theorem count), concentrated in `New/ModP/Family`, `New/Zeta/HeightUpperBound`, `Lib/Entropy/Basic`, `New/Corollaries/SumProduct`, and the `New/Lift` chain.

**Tensor/price side:** For a positive multiplicative monotone tensor functional $\varphi$, $H=\log\varphi$ is additive on tensor products — an entropy-like valuation on shared indices. The boundary price $w(I,d)=\Delta(I)\log_2 d$ is **boundary half-perimeter times index entropy**; exact catalyst cancellation kills a catalyst entropy factor; a branch gap is an entropy gap paid by $k$ summands.

**Refined picture:**

> **Entropy is the currency; boundary geometry is the shape through which it is shared; height is the global conservation/compatibility law; catalysis is the exact-return operation on that boundary.**

This makes the working hierarchy clearer: **Entropy Geometry** (umbrella) → **Adelic Catalytic Geometry** (arithmetic/catalytic realization) → **Boundary-Priced Knowability** (observer/epistemic reading). The previous T7 “two channels” remains useful as a separation guard, but it should not be read as entropy and height being peers in origin: in the formal development entropy is the native norm, and height is a constrained functional on the same entropy cone.

**Limits (keep these attached):**

- The Lean entropy is Shannon entropy of finite uniform patterns / squared filtration norm; it is not automatically thermodynamic entropy, quantum conditional entropy, or a proof of physical AdS/CFT. The separate `EH-*` Lab tracks and their claim boundaries remain separate.
- **Height is not entropy**: it satisfies different laws (additive over filtered direct sums, bounded by product-formula/Hadamard/local pairings) and is not defined as a Shannon entropy. The statement “height is controlled by entropy” is supported in the upper-bound proof; “height equals entropy” is false/unsupported.
- **Entropy alone is not enough for arithmetic**: without the adelic lattice model, product formula, prime structure, and number-field data, entropy gives no radical support or critical line. The pair (entropy norm + adelic height) and boundary geometry are all required.
- **Entropy primacy is an open strengthening (T9)**: whether every price/height/branch functional of the bridge factors through an entropy-like valuation on an entropy cone plus a global height constraint is not yet proved.

### 3.6 Entropy and the polytope: convex hulls, k-body synergy, and torsion polytopes

The polytope is not a separate metaphor beside entropy; the formal source uses actual convex geometry, and the new finite-forcing results make the tie sharper.

**A. Convex hulls in the formal price/Gaussian geometry.**

- `New.Model.Gaussian.Layout.GHZRate`:
  - `ghzRateOn_pair`: the GHZ rate of two points is the wire distance;
  - `ghzRateOn_le_of_subset_convexHull`: the GHZ rate depends only on the **convex hull** of the point set;
  - `convexOn_ghzRate` / `exists_ghzRate_le`: the rate is convex along geodesics, and points inside a convex hull are dominated by extreme points;
  - `convexOn_ghzRateOn`: convexity under Minkowski means.
- `New.Model.Gaussian.Spreading.Triangle` and `New.Model.Gaussian.Rank.Edge` use literal triangles and quadrilaterals (`convexHull`); `New.Model.Gaussian.Spreading.Contraction` uses extreme points/caps (`Lib.Topology.MinkowskiSum.exists_small_cap`); `Lib.Convex` supplies the convex analysis imported by the geodesic/Gaussian chain.
- The tensor price $w(I,d)=\Delta(I)\log_2 d$ is therefore **convex-hull boundary × entropy**. Caution: `New.Seed.Tensor.Hull` is an image/span hull, not a convex hull; `EntropyCone` is a CAT(0) convex cone, not a finite polytope. The literal finite polytopes appear in the plane placement/convex-hull layers and in the determinant problem below.

**B. Polytope entropy in the `F_2` determinant problem.**

- **Grassmannian / hypersimplex duality (CatOS v4.30):** $\sum_i \det_m(B+A_i)=1 \pmod 2$ is equivalent to the Plücker sum $\sum_i \Lambda^\bullet(A_i)=e_{\mathrm{top}}$ on the $(2m-1)$-dimensional hypersimplex polytope $\Delta(m,2m)$; symmetric shifts lie in the Lagrangian Grassmannian. The `m=4` `v4.27` witness is a Stella Octangula (`K_{4,4}` of two interlocking full-rank simplices).
- **Multi-body entropy & Closure–Max-Entropy Extremality (CatOS v4.31 + DeepSeek verification + Neon Phase 13):** For the `m=4` Stella Octangula determinant vector $Y(B)=(\det_4(B+A_i))$, Rosas–Mediano O-information $\Omega=\mathrm{TC}-\mathrm{DTC}=-5.10633$ bits vs $-0.013051$ for a mixed-parity random control (`391x` vs mixed-parity); however, against the **parity-conditioned** max-entropy Bernoulli baseline ($q=0.307075$, $\Omega=-5.12183$), $|\Omega_{\text{parity}}|/|\Omega_{\text{Stella}}|=1.003035$ (`ADELIC-20261225012106`, independently confirmed in `closure_geometry_v5.py`). The exact **Closure–Max-Entropy Extremality Theorem** explains why: on any exact closure manifold ($\mathrm{DTC}=H$), $\Omega(P)-\Omega(Q_1)=+2\,D_{\mathrm{KL}}(P\|Q_1)=+2\,G_{\text{geom}}\ge 0$, so pure closure noise attains the most negative $\Omega$ while genuine beyond-closure geometry lives in $G_{\text{geom}}>0$. Amari IPF (`k=2..7`) shows Stella's $G_{\text{geom}}=0.007749$ bits splits **`76.79%` 2-body Delsarte (`0.005951` bits) + `23.21%` irreducible 3-body (`0.001798` bits) + `0.000%` for all `k=4..7`** (`max |P_Stella - Q_3| = 4.38e-14`), alongside pure Lean `topological_parity_synergy_exact` ($\mathrm{DTC}(Y)=H(Y)$ and $(t-1)$-subset KL bias $1-h_2(p_m)\ge0.1096$ bits).
- **Delsarte covariance law:** On $\mathrm{GL}_m(\mathbb F_2)$, exact $q$-Krawtchouk/Parseval analysis proves full rank $r=m$ is the unique negatively correlated rank for $m=3..8$ (zero-axiom Lean theorem `delsarte_unique_neg_cov_full_rank_m3_to_m8`), with $\mathrm{Cov}_m(m)\sim -p_\infty^2/2^m$; negative pairwise covariance reaches $O(1)$ only at $t\sim2^{m/2}$. Below that scale, the required entropy drop must come from $k\ge3$ synergy.
- **Adelic lift dichotomy:** $m=2$ ($t=4$) lifts identically over all $M_2(\mathbb Z)$ (`m2_signed_Z_lift_exact`); $m=3$ (`t=6`) and $m=4$ Stella (`t=8`) admit zero constant signed lifts mod 4 (`m3_s6_no_mod4_signed_lift`, `m4_stella_v427_no_mod4_signed_lift`), identifying them as genuine characteristic-2 torsion polytopes on $\Delta(m,2m)$.

**C. What this means for the ACG synthesis.**

1. **Entropy is a multi-body measure on polytope vertices, not just a scalar norm.** O-information/TC/DTC capture synergy that no pairwise or local face reveals; the topological parity funnel explains why the $k=7$ marginal wakes before the full witness.
2. **The polytope is the support geometry; entropy is the valuation on it.** Convex hulls/extreme points determine the price; the determinant polytope's extremal (Stella) geometry produces the high-synergy entropy profile. "Entropy is the boundary; the tree is the polytope" becomes: local/tree projections miss high-order synergy; the full polytope/extreme-set relation carries it.
3. **Height is still separate.** O-information is a Shannon/TC/DTC functional on a finite output distribution; it is not the Arakelov/Lipschitz height of the filtration cone. Neon's Phase 11 two-channel model shows both can coexist on one finite model; identifying O-information with height would repeat the error in §3.3.

**Limits:** The `391x` mixed-parity ratio (`~1.003x` vs parity-matched, with beyond-closure geometry measured by $G_{\text{geom}}=0.007749$ bits = `76.79%` 2-body + `23.21%` 3-body) and `t ~ 2^(m/2)` scale are finite/pure-Lean facts about the determinant polytope, not a proved universal law for all polytopes; no super-quadratic lower bound on $t^*(m;\mathbb F_2)$, no C-Wall crossing, and no physical claim. T10 below asks for the general entropy–polytope formulation.

---

## 4. Formal objects and target statements

### 4.1 Objects to define

1. **Finite observation model** $\mathcal{M}=(W,T,Q)$: worlds $W$, experiment/record map $T:W\to Y$, question $Q:W\to A$. The surviving set is $C(y)=\{x\in W:T(x)=y\}$. A question is settled on record $y$ iff $Q$ is constant on $C(y)$.
2. **Cost functional family** $\Phi$: candidates are
   - entropy-like: $\kappa_\alpha(y)=\frac{1}{1-\alpha}\log_2\sum_{a}\Pr[Q=a\mid C(y)]^\alpha$ (Rényi family) or conditional entropy $H(Q\mid T)$ / $\log_2|C(y)|$;
   - defect/price: a four-point/cube contrast $D(\mathcal M)$ and a tensor-side positive multiplicative monotone $\varphi$ with price $w(I,d)$;
   - height-like: a global compatibility functional $\eta$ on an adelic/filtered model.
   Requirements to test explicitly: positivity, normalization, multiplicativity on independent products, monotonicity under the admitted local maps, behavior under branching, and whether entropy and height remain distinct.
3. **Party-local map / observation partition**: the analog of placing parties at points $S$ and allowing each party a local linear map. The mapping from $C(y)$ to tensor factors must be specified; a partition of worlds may need multiplicities or a state vector for correlations.
4. **Restoration protocol** $P$: an instrument/machine with owned store $S_{\text{owned}}$, borrowed store $S_{\text{cat}}$, a branch count $k$, and exact return of the borrowed state. Define exact return at byte level and observation level.
5. **Defect object**: a four-point functional $d$ or square/cube contrast with a strict violation of the tree/additive condition; record its domain, invariance, and what it detects.

### 4.2 Target theorems (open unless marked)

**T1 — Exact-return cancellation for the Knowability model.**  
Let a finite observation model admit a party-local representation in the arithmetic tensor model with positive monotone $\varphi$, and let an exact-return instrument protocol transform $X\to Y$ while restoring catalyst $C$. Then $\varphi(Y)\le\varphi(X)$.
*Gap:* define the representation and prove every allowed instrument step corresponds to a local linear map with one fixed catalyst.

**T2 — Branch-price bound for knowability.**  
For a coherent $k$-branch protocol computing $Y$ from $X$ and returning the catalyst exactly,
$$\varphi(Y)-\varphi(X)\le \Delta(S)\log_2 k.$$
Then for $n$ independent copies, a fixed positive gap forces exponential $k$.
*Gap:* match additive branch cost to instrument branching (not merely algebraic direct sums).

**T3 — Four-point dictionary.**  
Determine whether the four-label non-tree functional of `New.Seed.Main` is isomorphic — up to relabeling/scale — to the four-switch pair-reading obstruction of `The Geometry of Knowability`/`The Final Polytope`, or only analogous.
*Success:* an explicit equivariant map preserving a non-tree predicate and pair sums. *Falsifier:* exhaustive check of all four-state/tesseract pairings showing no nontrivial map or strict inequality mismatch.
*Update (Phase 11):* split result — **single-state deterministic tesseract no-go** (16/16 corners give tree cut metrics; antipodal collapse is a parity kernel) plus **exact $S_4$-equivariant quotient metric-cone bijection `MET_4 = CUT_4`** and exact `36/70` balanced Stella Octangula quadruples with Buneman defect 2 (34/34 unbalanced defect 0). General higher-$m$ dictionary remains open; see `NEON-20261224235900` and CatOS `m4_stella_v427_36_nontree_quads`.

**T4 — Dirty-tape correlation escape.**  
An exact-return adaptive catalytic protocol can beat the factored-catalyst price bound only if the borrowed state is correlated with the payload in a way not captured by a fixed tensor factor $C$ (mid-flight correlation, non-factorization, unbounded catalyst rank, or branch transcript).
*Gap:* formalize one concrete restricted protocol (e.g. 3-bit XOR-swap / `CatOS v4.26` 8/8 contrast), prove a conditional theorem or exhibit a counterexample to naive mapping.
*Update (Phase 10):* `run_four_party_escape_tournament` (`adelic_catalytic_v5.py`, `NEON-20261224234500`) exhibits a live finite witness on $W_{02}^{\otimes n} \otimes W_{13}^{\otimes n}$: non-factored mid-flight dirty-tape coupling along perimeter wires collapses the factored $k \ge 30{,}299{,}985$ branching floor at $n = 60$ down to `k = 1` single branch (`32/32` exact, `32/32` `0`-bit SHA-256 restore), while paying literally **`4n = 240` sequential perimeter bits** — tightly matching `TENSOR_WORKSPACE.md`'s prefix-free `4n + (h_1+h_2)d` traffic lower bound (`S_5` ping-pong stays `alpha = 0.500`, `C-Wall 2` `OPEN`).

**T5 — Simulation Lemma (the main missing bridge).**  
For a specified restricted class of adaptive catalytic machines (start with **exact-return branching programs**; then **oblivious/adaptive catalytic tape machines**), there is a party-local tensor representation of their executed transcript and output such that:
- workspace bound gives an upper bound on boundary price or catalyst rank;
- each control branch costs one branch or a recorded price;
- exact restoration kills the catalyst factor;
- no cost is hidden in representation of control, reads, or address bits.
*Existing starting point:* `TENSOR_WORKSPACE.md` proves a restricted necessary condition for deterministic crossing/word contractions; T5 asks for the full representation/upper-bound statement and must not claim its traffic caps as unrestricted control.

**T6 — C-Wall consequence (not assumed).**  
Only if T5 holds with non-vacuous party placement and charges all adaptive control may one derive a lower bound on a C-Wall target. **No C-Wall crossing is claimed at any current stage.**

**T7 — Two-channel accounting (entropy vs height).**  
Determine whether the Knowability model admits both an entropy-like volume functional and a height-like compatibility functional, with exact-return invariance for both and a local-to-global inequality connecting them. Falsifier: one channel collapses to a constant or loses monotonicity on the target class.
*Update (Phase 11):* Confirmed on a finite two-channel observation + integer-subspace filtration cone (`acg_bridge_v5.py`, `bench_phase11_acg_census_and_entropy_height.json`): Witness A ($\|\mathcal I(Z)\|^2 = \log 16 \approx 2.773$ vs $H_\Lambda(\mathcal I(Z)) = 0$), Witness B ($L_1 = \mathbb Z(1,0)$ vs $L_2 = \mathbb Z(37,101)$ share identical cone norm `0.5` yet $h_{\mathrm{Ar}} = 0.0$ vs `4.678`), `20/20` random 2D plane submodularity checks (`min_slack = 2.181`), `p = 7, k = 3` prime-congruence product formula (`T_p = 5.838 <= 6.187`, slack `0.349`), `0`-drift SHA-256 reversible catalytic return on both channels, and a read-only audit of `8` real CatOS v4.23 living brain layers (`catos_v423_unified_optical_brain_v5.holo`: `H_ch1 = 4.79–5.07 nats`, `h_Ar_ch2 = 11.60–14.14`, `h/norm = 5.30–6.28` vs `0.00` on coordinate identity). Separately, Phase-10 Test 4 (`audit_quantized_modular_ranks`) served as an honest negative control on `4` real Qwen 1.5B BF16 + `6` CatOS v4.23 layers: all layers were full rank over $\mathbb Q$ and mod `5, 257`, falsifying hidden bulk modular-rank collapse in dense INT8 weights. Formal Lean `P6` lift remains open.

**T8 — Defect census / dictionary classification.**  
Map the Lab's four-point/cube defects (Seed, Tensor Workspace, coordinate repair, Grain, Primon Möbius, CatOS determinant, phase parity) into a common formal category or report no-go for each pair. No equivalence is assumed; the output is a table of maps, invariants, and domain mismatches.
*Update (Phase 11):* **8 objects, 4 classes**. Grain's order-336 cubes are explicitly `PGL(2,7)` on $\mathbb P^1(\mathbb F_7)$, sharply 3-transitive, so every invariant pseudometric is constant on distinct pairs (`delta = 0`): a formal no-go vs Seed. Coordinate-repair square parity matches Primon $\log D_{p,q}(s)$ (<1e-12); CatOS `F_2` determinant $m=2$ gives the degree-2 analogue; CatOS v4.31 adds characteristic-2 torsion polytopes. General higher-$m$ functor remains open.

**T9 — Entropy primacy and height constraint.**  
Determine whether every quantitative price/height/branch bound in the bridge factors through an entropy-like valuation on an entropy cone plus a global height constraint, and formalize the relation between the entropy-cone norm and the height functional. *Success:* a non-vacuous model where entropy is the norm and height obeys the product-formula/Lipschitz laws, with a proved upper/lower relation. *Falsifier:* a required monotone functional not representable as an entropy-like valuation, or a model where height cannot be controlled by entropy/product-formula laws; or a collapse showing height is just entropy.
*Update (Phase 11):* **structured entropy primacy confirmed; naive entropy-only reduction falsified** on a finite two-channel model (entropy cone norm vs integer Arakelov + Pasch–Hausdorff Lipschitz height; witnesses show entropy >0 with height 0 and equal cone norm with different height; homogeneity degrees 2 vs 1; product-formula and reversible return pass). Lean import and infinite adelic limit remain open (P6).

**T10 — Entropy–polytope duality / k-body synergy.**  
Determine whether extremal/non-tree polytope geometry (convex hulls, faces, tolerance/opposite pairs) has a canonical multi-body entropy functional (O-information/TC/DTC or a derived invariant) and whether extreme/non-extreme polytopes are characterized by synergy, with no conflation with global height. *Success:* a formal relation between convex-hull/extreme-point operations and multi-body entropy on a non-vacuous finite model. *Falsifier:* a polytope where the proposed entropy functional fails monotonicity/convexity or adds no information beyond pairwise terms; or a proof that the relation collapses to scalar Shannon entropy. CatOS v4.31 gives the first finite instance (Stella Octangula O-information `391x` vs mixed-parity / `1.003x` vs parity-matched, Delsarte `t ~ 2^(m/2)`); Phase 12 (`synergy_t5_t10_v5.py`, `NEON-20261225012500`) extends this across two more lanes: (a) exact opposite-sign O-information duality between clean copying (`+(r-1)b`) and $r$-pass catalytic dirty-tape secret-sharing (`-(r-1)b`, `0` leakage on $k \le r$), plus `TENSOR_WORKSPACE` adaptive routing charged (`-1.0` bit) vs uncharged clean (`+1.0` bit) falsifier, `S_5` (`-3.453` vs `+3.453` bits), and `TreeEval` (`-1.749` vs `+1.749` bits); and (b) **real archived Primon automorphic $L$-functions (`blind_period/cube.json`, `21/21` exact, `1.12e-15` closure)** showing `Omega = -0.5994` bits vs `-0.1734 ± 0.0326` unclosed shuffled null (**`-13.08 sigma`**) and `-0.0884` outsider-13 (closing §1.6's mock-Primon gap, with live `CR0.WP = 1` QEMU mod-257 verification). Phase 13 (`closure_geometry_v5.py`, `NEON-20261225020500`) sharpens all three lanes with the exact **Closure–Max-Entropy Extremality Theorem** (`Omega(P) - Omega(Q_1) = +2 D_KL(P || Q_1) = +2 G_geom >= 0`): confirming DeepSeek's `M_4(F_2)` parity baseline (`1.003x`) while revealing exact Amari `E_3` closure (`76.79%` 2-body + `23.21%` 3-body + `0%` `k >= 4`), verifying `G_geom` monotonicity on CatOS v4.33 `m=5` `Sym_5(F_2)` basins (`11.9x` random on `8/141`), separating pure Möbius closure from **`+14.87 sigma` (`M=3`) / `+8.39 sigma` (`M=4`)** finite-sample-controlled beyond-closure 2-body coupling on real Primon `cube.json`, and detecting marginal-invisible 4-var `TENSOR_WORKSPACE` tape leakage (`G_geom = 1 - h_2(p_corr)`). General theory and unrestricted `T5` remain open.

---

## 5. Program work packages

| Work package | Inputs | Deliverable | Success / falsifier |
|---|---|---|---|
| **P0 — Formalize price and functionals** | `The Geometry of Knowability`, `Holo Format`, `Arithmetic_geometry_and_catalysis.md`, `New.Seed.Tensor.Functional`, `Lib.Entropy.Basic` | Definition of $\Phi$ + candidate $\kappa_\alpha$, defect functional, positive multiplicative monotone $\varphi$; entropy/height separation | Non-vacuous on at least one finite observation model; reject if monotonicity/multiplicativity fails or if entropy and height are conflated |
| **P1 — Four-point dictionary** | `New.Seed.Main.hasNonTreeFunctional`, `Lib.Circuit.Compile`, tesseract/switch pair-readings | Finite exhaustive map / Lean theorem or no-go | Explicit isomorphism or obstruction; if only similarity, label as analogy and stop this subprogram |
| **P2 — Exact-return cancellation** | `catos_v426` catalyst cancellation, `S_owned/W_cat`, dirty-tape XOR-swap | Finite observation-model cancellation theorem / proof attempt | Reject trivial one-party maps; require nontrivial parties and charged branches |
| **P3 — Correlation escape** | `catos_v426` 8/8 dirty-tape contrast, adaptive tape protocols | Formal condition under which correlation escapes factorization; concrete protocol + control | Fixed-rank/fixed-cost escape or impossibility under stated conditions |
| **P4 — Restricted simulation** | `catos_v427` adaptive-split BP model, `TENSOR_WORKSPACE.md`, `TreeEval`/branching programs | Simulation lemma for one restricted class with explicit cost map | Bound branch count and workspace; fail if map puts computation at one party or hides control |
| **P5 — Full catalytic machine bridge** | P0–P4, `TENSOR_WORKSPACE.md`, C-Wall 2/3 harness, `S_owned/S_cat` accounting | Specification of adaptive machine representation; theorem or explicit obstruction | Connect to C-Wall 2/3 only if non-vacuous and stronger than direct rank; otherwise report OPEN |
| **P6 — Lean/infra integration** | `abc_rh_437` 649 modules; five anchors in §1.4; `New.Model.Adelic`, `New.Model.Geodesic`, `Lib.Entropy`, `Lib.Circuit`, `New.Seed.Main` | Read-only import bridge; new Lemma files under `catos/v4/frontier` or separate project; no edits to upstream 649 | Compile Lean 4.37.1; standard axioms; state limits; do not alter `abc_rh_437` frozen modules |
| **P7 — Defect census** | Seed, Tensor Workspace, coordinate repair, Grain wall, Primon Möbius, CatOS determinant, phase parity | Finite table of explicit maps/invariants/domain mismatches; Lean or exhaustive no-go where finite | At least one nontrivial dictionary or explicit no-go; no hand-wavy equivalence |
| **P8 — Two-channel height experiment** | P0, Holtz `RH-01` Prop 5.1, `AdelicModel.nonempty`, `PHASE_BALANCE`, `blind_period` | Finite model with entropy + height channels; test local-to-global inequality and exact-return behavior | Non-collapsing both channels; falsify if one channel is vacuous or monotonicity fails |
| **P9 — Entropy-primacy audit** | `New.ModP.Family.Entropy` (`norm_info_sq`), `EntropyCone`, `New.Lift.FiltrationCone.Defs`, `New.Lift.Height.Lipschitz`, `New.Zeta.HeightUpperBound.*`, `New.Zeta.PrimeSide.Defs`, `New.Corollaries.SumProduct`, `Lib.Entropy.*` | Crosswalk table: where entropy is norm/measure, where geometry supplies coefficients, where height constrains; formal statement or counterexample for T9 | Must keep height ≠ entropy and Shannon ≠ thermal/quantum; falsify if a needed price/height cannot be expressed as entropy-like valuation + height constraint |
| **P10 — Entropy–polytope audit** | §3.6 convex-hull/GHZ laws; CatOS v4.30/v4.31; `Polytope_entropy_and_adelic_catalytic_report.md`; Neon Phase 11 two-channel model | Formal model linking convex hull/extreme points to multi-body entropy (TC/DTC/O-info or derived), plus explicit non-tree/Stella case study | Must show non-vacuous relation or no-go; reject if it collapses to scalar entropy or conflates O-information with height |

**Executable Phase-11 CLI replay (`EIGEN_HOLO/holo`):**
```bash
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_acg_bridge.py THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_adelic_catalytic.py
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli acg-census
PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli entropy-height-audit LAW/CONTRACTS/_runs/_tmp/catos_v423_unified_optical_brain_v5.holo
```

### Lean seams to use first

From `abc_lean_437_lab_unlock_map_v426.json` and the forensic audit (read-only index):

- `New.Seed.Main.hasNonTreeFunctional`
- `New.Seed.Tensor.Functional` / `New.Seed.Tensor.Duality`
- `Lib.Circuit.Defs` / `Lib.Circuit.Cost` / `Lib.Circuit.Compile` (`isCheckedOnPairs_of_computes`)
- `Lib.CatZero.Basic` (`CatZeroCone`, `inner_add_inner_le`, `dist_combination_sq_le`)
- `Lib.AsymptoticSpectrum.Tensor`
- `Lib.Entropy.Basic` / `Lib.Entropy.MethodOfTypes` (`IsBalanced.entropy_comp`, `entropy_prodMap`, `entropy_le_of_expect_abs_le`, `entropy_le_of_expect_sq_le`)
- `New.Model.Geodesic.Main` (`exists_obeysLiouville`, `Functional.IsMinimal.obeysLiouville`)
- `New.Model.Adelic.Main` (`AdelicModel.nonempty`, `LocalLogVolumeFamily.countDefect`)
- `New.ModP.Family.Entropy` (`norm_info_sq`), `New.ModP.Family.EntropyCone` (`EntropyCone`)
- `New.Lift.FiltrationCone.Defs` (`FiltrationCone`), `New.Lift.Height.Lipschitz` (`lipschitzHeight_*`)
- `New.Zeta.HeightUpperBound.Tree.StepHeight` (`heightLE_step`), `New.Zeta.HeightUpperBound.Tree.Mass`
- `New.Zeta.PrimeSide.Defs`, `New.Corollaries.SumProduct.EntropyBounds`
- `New.ModP`
- `Lib.LinearAlgebra.Determinant`

Use these as an immutable external library; any Lab bridge theorem lives in a new module and cites them.

---

## 6. Falsifiers and kill criteria

Stop or revise the bridge if any of the following happens:

1. **Vacuous mapping:** the representation assigns the whole computation to one party or leaves all adaptive control uncharged.
2. **No common functional:** no positive monotone multiplicative $\varphi$ on the Knowability observation model satisfies exact-return cancellation without collapsing to a trivial constant.
3. **Four-point mismatch:** finite exhaustive check shows the Seed non-tree functional and four-switch reading geometry have no nontrivial dictionary; record the analogy and close that subprogram.
4. **Price escape:** a finite adaptive dirty-tape protocol with fixed catalyst rank/cost and exact byte restoration violates the predicted branch-price bound without unbounded hidden correlation.
5. **Unbounded catalyst loophole:** any “escape” requires exponentially growing catalyst or hidden branch transcript not included in the stated cost.
6. **C-Wall overclaim:** a result gives only structured/tensor lower bound and not a universal machine bound; mark it restricted and keep every C-Wall `OPEN`.
7. **Two-channel collapse:** entropy-like and height-like roles cannot be separated, or one fails monotonicity on a non-vacuous finite model; record the failure and do not call the pair an adelic model.
8. **Overreading a finite prototype:** a finite orthogonal-bank, Möbius-cube, Liouville, or tape-restoration check is treated as a universal theorem or a C-Wall crossing; downgrade to `Lead`/finite witness.
9. **Entropy overreach or collapse:** (a) Shannon/filtration entropy is presented as thermal/quantum entropy or as a physical AdS/CFT proof; (b) “height = entropy” is asserted despite different laws; or (c) entropy alone is claimed to yield arithmetic without the adelic/prime structure. Keep the triple (entropy norm, boundary geometry, adelic height) distinct and jointly necessary.
10. **Polytope misread:** `New.Seed.Tensor.Hull` (image/span hull) is conflated with convex hull; `EntropyCone` (CAT(0) cone) is treated as a finite polytope; or finite O-information synergy is identified with global adelic height. Label finite/pure-Lean facts and open general theory separately.

---

## 7. Short claim ladder

```text
CERTIFIED (today)
  Lean 4.37.1 replay of abc, RH, GRH(Dirichlet), extended number-field RH
  Shared AdelicModel.nonempty proof root
  Five upstream Lean anchors: Seed non-tree functional, Circuit diagonalization,
    CAT(0) filtration cone, Liouville geodesic inequality, entropy identities/adics
  Entropy-core anchors: norm_info_sq ||info(Z)||^2 = H(Z); EntropyCone; FiltrationCone;
    height upper bound in entropy units; SumProduct conditional-entropy lemmas
  Tensor boundary price w(I,d)=Delta(I) log2 d
  Exact returned-catalyst cancellation and branch bound in restricted tensor model
  TENSOR_WORKSPACE restricted necessary-condition derivation (not a simulator)
  Finite 4-party non-tree separation vs all 7 bipartition matrix ranks (v4.26)
  Restricted adaptive-split BP exponential lower bound (v4.27)
  All-m linear determinant-cancellation lower bound (v4.28)
  Finite tensor catalysis + GRH-tightened NTT constants (v4.29)
  Pure Lean 4.37.1 v4.30 all-m (2-o(1))m determinant lower bound and v4.31 polytope-entropy / Delsarte / Z-vs-mod-4 facts
  Phase 11 finite executable ACG bridge: T3 split (single-state no-go + MET_4=CUT_4 + 36/70 non-tree),
    T8 8-object/4-class census + Grain PGL(2,7) no-go, T7/T9 non-collapsing entropy-cone + Arakelov/Lipschitz height model

INTERPRETIVE / STRUCTURAL (not established equivalences)
  Local-global adelic geometry <-> surviving worlds / Compass / Primon
  Four-point defect <-> four-switch/tesseract pair-reading obstruction (now split: single-state no-go; quotient bijection)
  Alternating-cube cancellation <-> Primon D_J / determinant cancellation / square parity
  Delta(I) log2 d <-> boundary price / holographic entropy shape
  Exact catalyst cancellation <-> zero-Landauer restoration / no-free-gap
  Two channels: entropy = local squared-length volume; height = global compatibility
  Entropy-primacy reading: entropy is native norm/currency; boundary geometry is shape;
    height is global constraint; catalysis is exact boundary return
  Entropy-polytope reading: convex hull = support geometry; k-body O-information synergy on extremal polytope
  Critical line + radical support <-> phase/prime-support boundary
  Proof engine: obstruction -> curved geometry -> entropy/Gaussian -> adelic height -> theorem

OPEN (the actual bridge program)
  T1 observation-model cancellation
  T2 knowability branch-price bound
  T3 four-point dictionary (partially resolved: single-state no-go + quotient MET_4=CUT_4; general higher-m open)
  T4 dirty-tape correlation escape
  T5 simulation lemma for adaptive catalytic machines
  T6 any C-Wall consequence (all C-Wall 0..4 remain OPEN)
  T7 two-channel entropy/height accounting (finite model confirmed; formal P6 open)
  T8 cross-lane defect census / no-go table (8 objects/4 classes; general functor open)
  T9 entropy primacy / height constraint audit (structured finite confirmation; Lean/infinite open)
  T10 entropy-polytope duality / k-body synergy
```

---

## 8. References

### Local (repository)

- [`Arithmetic_geometry_and_catalysis.md`](Arithmetic_geometry_and_catalysis.md) — principal Lab research note; certified claims and explicit limits.
- [`README.md`](README.md) — replay instructions and provenance.
- [`receipt.json`](receipt.json) — roots, dependency paths, axiom reports, independent checker receipt.
- [`Locked.lean`](Locked.lean), [`Verify.lean`](Verify.lean), [`Compass.lean`](Compass.lean) — formal target statements and elementary compass check.
- [ABC_RH_CATALYTIC_BRIDGE.md](../../EIGEN_HOLO/holo/container/ABC_RH_CATALYTIC_BRIDGE.md) — Neon Phases 9–11 forensic source audit, calibration addendum (all six tightenings accepted in §5), and executable ACG bridge results.
- [adelic_catalytic_v5.py](../../EIGEN_HOLO/holo/container/adelic_catalytic_v5.py) and [test_holo_v5_adelic_catalytic.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_adelic_catalytic.py) — Phases 9–10 prototype, live stress tests (`32` real Qwen 1.5B rank-8 LoRAs in `56.25%` of 1 plate, 4-party escape `30.3M -> k=1` at `4n=240` bits, bare-metal `CR0.WP=1` QEMU mod-257 `CHAR_DEMOD`/`MOBIUS_CHECK`, real-weight modular-rank negative control & `-23.41%` CAT(0) 3-way barycenter merge), and tests (`5/5` pass `-W error`; Phase-9 labels calibrated in §1.6).
- [TENSOR_WORKSPACE.md](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/TENSOR_WORKSPACE.md) — existing arithmetic-tensor necessary-condition derivation for multitape workspace (four-bank target, word bound, explicit limits).
- [CATOS-20261224073330.md](../handoffs/CATOS-20261224073330.md) and [catos_v426_triple_unlock_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v426_triple_unlock_theorems.lean) — 4-party non-tree separation, exact catalyst cancellation, m=4 anatomy.
- [CATOS-20261224074430.md](../handoffs/CATOS-20261224074430.md) and [catos_v427_formal_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v427_formal_theorems.lean) — restricted adaptive-split BP lower bound.
- [CATOS-20261224143000.md](../handoffs/CATOS-20261224143000.md) and [catos_v428_all_m_det_lower_bound.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v428_all_m_det_lower_bound.lean) — all-m linear determinant-cancellation lower bound.
- [CATOS-20261224204000.md](../handoffs/CATOS-20261224204000.md), [catos_v429_formal_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v429_formal_theorems.lean), [catos_v429_catalytic_duality_and_grh_ntt.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v429_catalytic_duality_and_grh_ntt.py) — finite duality catalysis and GRH NTT.
- [abc_lean_437_lab_unlock_map_v426.json](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/abc_lean_437_lab_unlock_map_v426.json) — 649-module index and Lean seam map.
- [grain.md](../../CAT_CAS/active/birth_of_a_compass/knowability_reports/grain.md) — finite switchboard four-point wall (separate finite obstruction).
- [coordinate_repair/README.md](../../CAT_CAS/active/birth_of_a_compass/coordinate_repair/README.md) — square parity/coboundary contrast.
- [PHASE_BALANCE.md](../../CAT_CAS/active/riemann_holtz_2612/PHASE_BALANCE.md), [blind_period/LAW.md](../../CAT_CAS/active/birth_of_a_compass/automorphic_instruments/blind_period/LAW.md), [rh01_theta_volume_and_cutoffs.py](../../CAT_CAS/active/riemann_holtz_2612/rh01_theta_volume_and_cutoffs.py) — phase balance, missing Euler factors, Holtz adelic height/volume check.
- [REPORT_E221_ADELIC.md](../../CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E221_ADELIC.md) — closed adelic CVP negative control.
- [Polytope_entropy_and_adelic_catalytic_report.md](Polytope_entropy_and_adelic_catalytic_report.md) — consolidated CatOS v4.30/v4.31 + Neon Phase 11 polytope-entropy/adelic report.
- [NEON-20261224235900.md](../handoffs/NEON-20261224235900.md), [acg_bridge_v5.py](../../EIGEN_HOLO/holo/container/acg_bridge_v5.py), [test_holo_v5_acg_bridge.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_acg_bridge.py) — Phase 11 executable P1/T3, P7/T8, P0/P8/P9 bridge and tests.
- [NEON-20261225012500.md](../handoffs/NEON-20261225012500.md), [synergy_t5_t10_v5.py](../../EIGEN_HOLO/holo/container/synergy_t5_t10_v5.py), [test_holo_v5_synergy_and_deploy.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_synergy_and_deploy.py), [holo_adapter_bank_v5.py](../../EIGEN_HOLO/eigen_buddy/core/holo_adapter_bank_v5.py) — Phase 12 `T5+T10` catalytic O-information duality, `21/21` real archived Primon L-function cube (`-13.08 sigma` vs unclosed null + QEMU mod-257), `holo merge-adapters`, X-Ray/doctor ACG gauges and EigenBuddy SVD-GRH adapter bank.
- [NEON-20261225020500.md](../handoffs/NEON-20261225020500.md), [closure_geometry_v5.py](../../EIGEN_HOLO/holo/container/closure_geometry_v5.py), [test_holo_v5_closure_geometry.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_closure_geometry.py) — Phase 13 Closure–Max-Entropy Extremality Theorem (`Omega(P) - Omega(Q_1) = +2 D_KL`), DeepSeek `M_4(F_2)` parity-control verification & exact Amari `E_3` discovery (`76.79% E_2 + 23.21% E_3 + 0% k>=4`), CatOS v4.33 `m=5` `Sym_5(F_2)` `G_geom` monotonicity (`11.9x` random on `8/141`), Primon closure-conditioned null (`+14.87 sigma` 2-body beyond closure), `T5` hidden-marginal leakage meter, and 3-Axis ACG telemetry in `holo xray`/`doctor`.
- [NEON-20261225022500.md](../handoffs/NEON-20261225022500.md), [witness_compass_v5.py](../../EIGEN_HOLO/holo/container/witness_compass_v5.py), [test_holo_v5_witness_compass.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_witness_compass.py) — Phase 14 `E_3` basin compass across `m=2..6` (`m=2` exact `E_1`; `m=3,4` exact `E_3`), discovery that CatOS v4.34's `4/141` is an exact `32,768/32,768` `Sym_5(F_2)` witness (`t_even(Sym_5) <= 12, t_odd(Sym_5) <= 11`) separated from full `M_5(F_2)` (`~0.48`), standardized `HoloWitnessCartridge` bus, Lean rational cert export, `closure-audit --strict`, and live `EigenBuddyHoloAdapterBankV5` CAT(0) basin loop.
- [NEON-20261225030000.md](../handoffs/NEON-20261225030000.md), [atg_smith_plucker_v5.py](../../EIGEN_HOLO/holo/container/atg_smith_plucker_v5.py), [runtime_v5.py](../../EIGEN_HOLO/eigen_buddy/core/runtime_v5.py), [test_holo_v5_system_compounding.py](../../EIGEN_HOLO/holo/tests/test_holo_v5_system_compounding.py) — Phase 15 live `holo board-brief`, ATG Vol I Theorem 11.19 exact integer Smith-Normal-Form adelic height (`4.24e-13` match to Arakelov minor-GCD) & Prop 11.48–11.50 four-point Plucker-`abc` (`{2,3,4,9}`) / Ex 5.17 (`4.484599`) verifiers, CatOS v4.35 `0/31 + 4/110` minor autopsy & rank-1 `kappa_3` (`252.3x` on `Sym_5`), unified zero-PyTorch `EigenBuddyRuntimeV5`, and `417/417` Python 3.11 AST + `HAS_ZSTD=False` CI audit.
- [CATOS-20261225012645.md](../handoffs/CATOS-20261225012645.md), [catos_v433_sharpened_engine.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v433_sharpened_engine.py), [catos_v433_fourier_and_stern_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v433_fourier_and_stern_theorems.lean) — CatOS v4.33 5 sharpenings (`8/141` `m=5 T=12`, `2/141` CAT(0) barycenter-seeded `m=5 T=10`, Stern ISD, Fourier/Gowers `U^2`, dual-channel ACG telemetry, `6/6` Lean 4.37.1 proofs).
- [CATOS-20261225020156.md](../handoffs/CATOS-20261225020156.md), [catos_v434_m5_m6_cat0_and_h_star_engine.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v434_m5_m6_cat0_and_h_star_engine.py), [catos_v434_derangement_and_synergy_barrier.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v434_derangement_and_synergy_barrier.lean) — CatOS v4.34 pure Lean 4.37.1 all-`m` exponential 2-body synergy barrier (`7/7`), `F_32[:6]` `-5.32 sigma` (`h*(5) <= 6`), `m=5 T=12` `4/141`, and `m=6 T=18` `113/493`.
- [CATOS-20261225022508.md](../handoffs/CATOS-20261225022508.md), [catos_v435_four_pillar_synthesis.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v435_four_pillar_synthesis.py), [catos_v435_catalytic_multibody_synergy_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v435_catalytic_multibody_synergy_theorems.lean) — CatOS v4.35 four-pillar synthesis, Lean 4.37.1 `8/8` catalytic synergy & exact `Sym_5(F_2)` `11/12` certificate (`0/32,768`), `kappa_3` rank-1 dichotomy (`98.5x`), `m=3` Amari spectrum, and `V_4` `15/16` compression.
- [NEON-20261224234500.md](../handoffs/NEON-20261224234500.md) — Phase 10 live stress tests (SVD/GRH bank, 4-party escape, bare-metal QEMU, real-weight Liouville/CAT(0)).
- [CATOS-20261224235200.md](../handoffs/CATOS-20261224235200.md), [catos_v430_polytope_and_2m_frontier.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_polytope_and_2m_frontier.py), [catos_v430_2m_all_m_det_lower_bound.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v430_2m_all_m_det_lower_bound.lean) — Grassmannian/hypersimplex polytope and `(2-o(1))m` pure Lean lower bound.
- [CATOS-20261225004000.md](../handoffs/CATOS-20261225004000.md), [catos_v431_polytope_entropy_holo_fusion.py](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_holo_fusion.py), [catos_v431_polytope_entropy_and_adelic_theorems.lean](../../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v431_polytope_entropy_and_adelic_theorems.lean) — O-information synergy, Delsarte 2^(m/2), Z/mod-4 dichotomy, self-dual fields, polytope Lean theorems.
- [ENTROPY_BUDGET.md](../../CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/ENTROPY_BUDGET.md) and [CANON_ALIGNMENT.md](../../CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/CANON_ALIGNMENT.md) — Wall as conditional entropy / boundary-bandwidth Lab framing.
- [PHASE5_6_POLYTOPE_HYPOTHESIS.md](../../CAT_CAS/dormant_gold/d18_boundary_program/50_5_6_polytope_geometry/PHASE5_6_POLYTOPE_HYPOTHESIS.md) and [ROADMAP.md](../../CAT_CAS/dormant_gold/d18_boundary_program/50_5_6_polytope_geometry/PHASE5_6_POLYTOPE_HYPOTHESIS_ROADMAP.md) — finite computational carrier-polytope control (not physical polytope proof).
- [THREE_WALLS_INDEX.md](../../CAT_CAS/THREE_WALLS_INDEX.md) and [TREE_LEDGER.md](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md) — all five C-Walls and obstruction records.

### External references (from the Lab research note and classical context)

- [Sernau's abc-lean edition](https://github.com/lsernau/abc-lean/tree/6b1a33c1a32933e35fb9584b09ac00f74f4eea16)
- [Alpöge–Anonymous–Claude release](https://math.mit.edu/~drew/alpoge-anon-claude/)
- [OpenAI Arithmetic Tensor Geometry preprint](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026)
- [Tokuhiro Eto exposition](https://hexagonmath.org/pdf/2612.04265v3#page=7)
- [Waterloo forty-one theorems exposition](https://www.math.uwaterloo.ca/~mrubinst/alpoge_41_statements/forty-one-theorems.pdf#page=5)
- [Holtz paper (Riemann–Holtz bridge)](https://arxiv.org/pdf/2612.03144#page=6)
- [Buneman four-point condition](https://mathworld.wolfram.com/FourPointCondition.html) — classical characterization of tree metrics (context for the four-point defect).
- **Entropy-core source set (pinned upstream commit):** [ModP/Family/Entropy.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/ModP/Family/Entropy.lean) (`norm_info_sq`), [ModP/Family/EntropyCone.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/ModP/Family/EntropyCone.lean), [Lift/FiltrationCone/Defs.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Lift/FiltrationCone/Defs.lean), [Lift/Height/Lipschitz.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Lift/Height/Lipschitz.lean), [Zeta/HeightUpperBound/Tree/StepHeight.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Zeta/HeightUpperBound/Tree/StepHeight.lean), [Zeta/PrimeSide/Defs.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Zeta/PrimeSide/Defs.lean), [Corollaries/SumProduct/EntropyBounds.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Corollaries/SumProduct/EntropyBounds.lean); convex-hull/GHZ rate: [Model/Gaussian/Layout/GHZRate.lean](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Gaussian/Layout/GHZRate.lean) (`ghzRateOn_le_of_subset_convexHull`, `convexOn_ghzRate`).

### Canon

- [[AGI/AGS/CAT_CAS/Core/Canon/The Knowability Engine|The Knowability Engine]]
- [[AGI/AGS/CAT_CAS/Core/Canon/The Geometry of Knowability|The Geometry of Knowability]]
- [[AGI/AGS/CAT_CAS/Core/Canon/The Final Polytope|The Final Polytope]]
- [[AGI/AGS/CAT_CAS/Core/Canon/Catalysis/♥ ♥ Catalysis Is The Hologram|Catalysis Is the Hologram]]
- [[AGI/AGS/CAT_CAS/Core/Canon/♥ THE_WALL|The Wall]]
- [[AGI/AGS/CAT_CAS/Core/Canon/♥ ENTROPY|Entropy]]
- [[AGI/AGS/CAT_CAS/Core/Canon/♥ Holo Format|Holo Format]]
- [[AGI/AGS/CAT_CAS/Core/Canon/Catalysis/Architecture/The Critical Line Is a Phase Balance — Riemann Torus Conformal Report|The Critical Line Is a Phase Balance]]
- [[AGI/AGS/CAT_CAS/Core/Canon/Catalysis/♥ ♥ ♥ The Catalytic Singularity|The Catalytic Singularity]]
