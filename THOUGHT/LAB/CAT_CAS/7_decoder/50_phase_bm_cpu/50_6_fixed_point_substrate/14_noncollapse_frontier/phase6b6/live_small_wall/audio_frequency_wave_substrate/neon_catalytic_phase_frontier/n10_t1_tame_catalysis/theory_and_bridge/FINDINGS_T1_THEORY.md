# Stage N10 Track T1 (Theory & Bridge) -- Exact Model Audit, Steel Probe, and Moonshot Complexity Bridge

**Branch:** `neon/catalytic-phase-frontier`  
**Owned Directory:** `n10_t1_tame_catalysis/theory_and_bridge/`  
**Toolchain:** Lean `4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`), Lake `5.0.0-src+eb6cafb`, Python `3.14` + SymPy, **zero Mathlib dependencies**, **zero `sorry`**, **zero `native_decide`**, **zero custom axioms** (`#print axioms` strictly subsets of `[propext, Classical.choice, Quot.sound]`, independently replayed via `lake env leanchecker TheoryBridge`).

---

> [!IMPORTANT]
> **Stage N10 closure correction (adversarial audit, board `#28`).** The three "complexity bridge" Lean theorems `williams_am_gm_sqrt_barrier`, `cook_mertz_stack_invariance`, and `cook_mertz_time_superpoly` are **framework-relative accounting checks**, not complexity lower bounds. Their Lean content is elementary `Nat` arithmetic (AM-GM: `T <= b*h -> 4*T <= (b+h)^2`; monotonicity of powers); every bit of complexity-theoretic meaning lives in the *modelling hypotheses* (that the algorithm is the Cook-Mertz / Williams block-recursion with the stated stack and call accounting). They show that the passive-powering exponent `eps` **never enters** the Cook-Mertz stack term or Williams' block accounting -- which justifies capping univariate powering as a TreeEval/Williams lever -- but they do **not** prove that no algorithm or catalytic primitive can beat those bounds. All earlier "PROVABLY NO" / "Double-Steel Wall" / "sealing ... unconditionally" wording below has been replaced accordingly. The genuinely non-trivial theorems of this track are `affine_passive_degree_bound` (S2), `heisenberg_coboundary_deficit` (S3), and the `STame_{r-1}(K)` model audit (`TheoryBridge.ModelAudit`).

## L0. Executive Verdict (Zero-Fluff Summary)

1. **Deliverable 1 -- Exact Model Audit (Vinciguerra Def. 2.2 & Donahue `v1.1.0`):**
   - **Exact free work-register group:** Over a field $K$, the zero-access basic instructions of Vinciguerra Def. 2.2 (`preliminaries.tex:53-90`) on the $r - 1$ work registers generate **precisely the special tame polynomial automorphism group** $\mathrm{STame}_{r-1}(K) = \langle E_{i, p} \rangle \subseteq \mathrm{SAut}(\mathbb{A}^{r-1}_K)$ (determinant $+1$).
   - **Three exact model corrections (Lean 4.35.0 certified in `TheoryBridge.ModelAudit`):**
     1. **Diagonal $\mathrm{SL}_{r-1}(K)$ scalings $\mathrm{diag}(c, c^{-1})$ ($c \neq 1$) require $\ge 4$ elementary shears, NEVER 3** (`diag_scale_four_shears` + `diag_scale_three_shears_impossible`).
     2. **Bare coordinate swaps $(R_1, R_2) \mapsto (R_2, R_1)$ have determinant $-1$ and are ILLEGAL over $\mathrm{char}\,K \neq 2$** (`progMat2_det_eq_one`, `bare_swap_impossible_char_ne_two`); **signed swaps** $(R_1, R_2) \mapsto (-R_2, R_1)$ have determinant $+1$ and take **3 elementary shears** (`signed_swap_three_shears`).
     3. **Wild automorphisms** (e.g. Nagata's automorphism at $r = 4$, Shestakov-Umirbaev 2004) and **birational/Cremona maps with denominators** are strictly outside Def. 2.2.
   - **Exact downstream lifting verdicts:**
     - **Vinciguerra Cor. 4.3.1 (scalar powering $x^N$ in $r + 1$ passive registers):** **100% CLEAN LIFT** for *any* $\mathrm{STame}_{r-1}(K)$ program ($t \ge 3$), giving $< \frac{2\delta t}{t-2} N^{\log_\delta t}$ accesses with zero triangularity or homogeneity assumptions.
     - **Vinciguerra Thm. 5.1 & Cor. 5.1.1 (catalytic streaming $F_D(\sigma)$):** **100% CLEAN LIFT WITH ZERO MEMORY OVERHEAD** ($O_r(n D \log(m+1))$ catalytic bits, $O_r(D \log(m+1) + \log n + \log D)$ regular workspace, $O(D^{\log_\delta t})$ passes).
     - **Vinciguerra Sec. 4.4 & Thm. 5.2 (non-commutative matrix powering $A^N$):** **SHARP DICHOTOMY!**
       - *Weighted-homogeneous* non-triangular programs with positive weights $(w_1, \dots, w_{r-1})$ (including $\mathrm{SL}_k$ mixing on equal-weight registers!) lift cleanly in $K[z]$ with exact scalar count $2m^2 + \sum_{i=1}^{r-1} \binom{m^2+w_i-1}{w_i} = \Theta(m^{2 w_{\max}})$. Notably, our new `w = (1, 1, 2)` 2-base bilinear-shear loop (graded-triangular with $\mathrm{SL}_2$-mixed weight-1 bases, outside the single-base unipotent ladder) at $r = 4, t = 6$ achieves $N = 11$ ($\log_{11} 6 = \mathbf{0.747222}$) using only $4m^2 + \binom{m^2+1}{2} = \Theta(m^4)$ scalars -- strictly cheaper than Vinciguerra's $r = 4$ count for every $m \ge 2$ (`matrix_lift_scalar_identities`) and beating Stage N8-B's $\Theta(m^4)$ exponent `0.810714`!
       - *Nonlinear-cycle* tame programs (a directed cycle of polynomial shears with degree product $\ge 2$ reachable from an input-accessed register) **CANNOT lift in any finite-degree subspace of $K[z_1, \dots, z_{m^2}]$** (`nonlinear_cycle_degree_obstruction`, proved in Lean 4.35.0!). They can still lift via the truncated commutative quotient algebra $\mathcal{A}_{m^2, N} = K[z]/(z)^{N+1}$, but scalar count explodes to $\Theta(r \cdot m^{2N})$ (destroying any register advantage over Vinciguerra at higher $r$).

2. **Deliverable 2 -- Steel Probe (Upper Bounds on $D_r^{\mathrm{pass}}(t)$ & `@t1-search` Alert):**
   - **Unconditional Steel Status of Opus's 7 Target Cells (`N(4,6)>=14`, `N(4,7)>=17`, `N(4,8)>=20`, `N(5,5)>=13`, `N(5,6)>=18`, `N(6,5)>=17`, `N(6,6)>=23`):** **NONE of the 7 target cells is provably closed ("steel") in unrestricted $\mathrm{STame}_{r-1}(K)$** -- all 7 remain genuinely open targets (even $D_{3,\mathbb{Q}}^{\mathrm{pass}}(4) \le 5$ remains open unconditionally, matching Vinciguerra Sec. 6 & Donahue `LIMITATIONS.md:13`).
   - **Four Rigorous Class-Level Steel Bounds Proved:**
     - **S1:** $D_r^{\mathrm{pass}}(1) = D_r^{\mathrm{pass}}(2) = 1$, $D_r^{\mathrm{pass}}(3) = 2$, $D_2^{\mathrm{pass}}(t) = t - 1$ (Vinciguerra Thms. 3.2, 3.3, 3.5).
     - **S2 (NEW, Machine-Checked in Lean 4.35.0 for ALL $r \ge 2$, ALL $t \ge 0$):** **`affine_passive_degree_bound`** proves $D_{r, K}^{\mathrm{pass, aff}}(t) = t - 1$ independent of $r$. Pure degree-1 $\mathrm{SL}_{r-1}(K)$ conjugators (arbitrary linear shears, signed swaps, diagonal scalings) NEVER exceed $t - 1$; nonlinear shears ($D \ge 2$) are provably mandatory.
     - **S3 (NEW, Coboundary Kernel Theorem + Lean `heisenberg_coboundary_deficit`):** Every $P \in \ker(\delta_k)$ induces a telescoping coboundary syzygy $(F_{k-1}, F_k) \mapsto (F_{k-1} - P, F_k + P) \in \ker(\mathcal{M})$, capping $\mathrm{rank}(\mathcal{M}_N) \le t \cdot p_w(N - 1)$ for every weighted-homogeneous closed loop with no global non-constant invariant. For closed $r = 3$ Heisenberg loops ($w = (1, 2)$), for EVERY $t \ge 4$, $N \ge 2t - 2$, and $v$-degree subspace $d \le \lfloor (N-1)/2 \rfloor$, $t(d+1) < (d+1)(N-d+1)$ strictly (`heisenberg_coboundary_deficit`), and 3-prime audits confirm exact saturation at $N = 2t - 3$.
     - **S4 (NEW, Exact $t = 4$ BCH Identity & $r = 3$ Hamiltonian Rigidity):** Every 4-access passive program satisfies $f(x)\partial_O = \mathrm{BCH}(x D_1, x D_2) - \mathrm{BCH}(-x D_4, -x D_3)$. At $r = 3$, each sliceable LND is a coordinate Hamiltonian $\delta_k = \{H_k, \cdot\}$, forcing $\{H_1 - H_3, H_2 + H_3\} \in K$, $\{H_2 + H_3, \{H_1, H_2\}\} \in K$, and $\{H_1 + H_2, \{H_2, H_3\}\} \in K$. In the symmetric slice $H_1 = H_3 = v$ with non-triangular $H_2 = \lambda u + c(v + \kappa u)^n$, $\{G, \partial_u G\} = n(n-1) c \kappa(\kappa - \lambda)(v + \kappa u)^{n-2} \in K$ forces either $n \le 2$ (Heisenberg, $N \le 5$) or 2-shift degeneracy ($\lambda = \kappa$), which collapses via Hankel separation rank $\le 2$ to $\deg f \le 3$ (and $\le 1$ for $n \ge 3$).
   - **Critical Search-Engine Alert Posted to `@t1-search` (Board `#10`):** Naive dimension counting AND secular-matrix rank-deficiency kill tests are **MATHEMATICALLY INVALID** for $r \ge 4$: Vinciguerra's $r = 4, t = 4, N = 7$ (`rk = 28/31`), Vinciguerra's $r = 5, t = 4, N = 9$ (`rk = 60/71`), and Stage N9-B's `prog4reg_t6_x13` (`rk = 108/123`) are ALL strictly rank-deficient yet `SOLVABLE = True` (all left-nullspace annihilators vanish on $x^N$). `@t1-search` MUST check augmented consistency $\mathrm{rank}([A \mid e_{x^N}]) = \mathrm{rank}(A)$. Also flagged N9-B `attack_unipotent_5step.py:144`'s matrix-order bug (`S * E` vs `E * S`).

3. **Deliverable 3 -- Moonshot Complexity Bridge (Ruthless `L0..L8` Verdict + Lean 4.35.0 Accounting Certificates):**
   - **Cook-Mertz 2024 `TreeEval` ($O(\log n \cdot \log\log n)$ space):** **NO within the Cook-Mertz accounting (framework-relative accounting check, not a lower bound).** Even an impossible univariate powering exponent $\epsilon = 10^{-6}$ leaves BOTH stack space $\Theta(h \log b) = \Theta(\log n \cdot \log\log n)$ (`cook_mertz_stack_invariance`) AND time $n^{\Theta(\epsilon \log\log n)} = n^{\omega(1)}$ (`cook_mertz_time_superpoly`) invariant, and univariate $x^N$ does not compute arbitrary $s$-variable transition tables $f_v: \{0,1\}^{db} \to \{0,1\}^b$.
   - **Williams STOC 2025 ($\mathsf{TIME}[T] \subseteq \mathsf{SPACE}[\sqrt{T \log T}]$):** **NO within Williams' block-recursion accounting (framework-relative accounting check, not a lower bound).** First, stack-log invariance keeps $\beta(b) = \Theta(\log b)$ (`williams_log_factor_lower_bound`), and for Vinciguerra's family even the constant $\sqrt{r \epsilon(r)}$ *worsens* monotonically (`r_times_eps_monotone_penalty`). Second, **EVEN IF $\mathsf{TreeEval} \in \mathsf{L}$** ($\beta(b) = O(1)$), block-height duality $T \le b \cdot h$ enforces $4T \le (b + h)^2 \implies b + h \ge 2\sqrt{T}$ (`williams_am_gm_sqrt_barrier`, elementary AM-GM), so the $T^{1/2}$ exponent cannot be beaten *by any instantiation of this specific block-tree accounting*; this is not an unconditional statement about $\mathsf{TIME}$ vs $\mathsf{SPACE}$.
   - **Catalytic Streaming ($F_D$) & Matrix Powering ($A^N$):** **YES at fixed $r$ / fixed scalar-degree tier $\Theta(m^{2 w_{\max}})$**, **NO** for qualitative streaming ($O_\varepsilon(D^\varepsilon)$ already achieved by Vinciguerra, with exponential register multiplier $r(\varepsilon) = \Omega(4^{1/\varepsilon})$ under any linear $D_r = O(r)$, Lean `vinciguerra_streaming_register_exp`) and **NO via the commuting $\ell_A(z)$ lift** for $\mathsf{NC}(\log n \log\log n) \subseteq \mathsf{CL}$ (staying $m^{O(1)}$ forces $w_{\max} = O(1)$; whether the exponent can still be driven down at fixed $w_{\max}$ by adding more low-weight registers -- the $\varepsilon_w^*$ question opened by `tame_discovery/`'s weight-$\le 2$ programs -- is **open**, not settled here).
   - **Confirming Opus 5.5's Strategic Diagnosis:** Univariate passive powering is a clean, externally recognized finite-object frontier (streaming + matrix powering), NOT a bridge to `TreeEval` $\in \mathsf{L}$ or Williams $T^{1/2 - \delta}$. Moving `TreeEval` requires **multivariate simultaneous-access** programs $P(x_1,\dots,x_s) \in \mathrm{RP}_R^{\mathrm{pass}}(O(s), O(s))$ with $O(1)$ simultaneous calls (`vinciguerra/conclusion.tex:13-32`); moving $\mathsf{NC}(\log n \log\log n) \subseteq \mathsf{CL}$ requires **genuinely non-commutative** $M_m(K)$-register programs (`vinciguerra/conclusion.tex:34-45`).

---

## L1. Deliverable 1 -- Exact Model Audit (Verbatim Primary Citations)

### 1.1 Verbatim Definition & Free Group Characterization

| Primary Source | Exact File & Line Numbers | Verbatim Mathematical Scope |
|---|---|---|
| Vinciguerra Def. 2.2 (Register program, clean, passive) | `../n8b_catalytic_register_world_record/ref_donahue/vinciguerra/preliminaries.tex:53-90` | Basic instruction $R_i \leftarrow R_i + p(R_1,\dots,\widehat{R_i},\dots,R_r)$ (`0` accesses; $p$ input-independent, no $R_i$); input access $R_i \leftarrow R_i + \lambda x_j$ (`1` access). Passive: $O$ never appears on any RHS. |
| Vinciguerra Lem. 2.7 (Single-access triangular LND) | `../n8b_catalytic_register_world_record/ref_donahue/vinciguerra/preliminaries.tex:219-276` | Triangular LND $\delta$ with $\delta(O) = c \in K^*$ is conjugate by a triangular polynomial automorphism $\Pi$ to $O \leftarrow O + cx$ (1 input access). Note: $\Pi$ is a *sufficient* triangular construction, NOT a restriction of Def. 2.2! |
| Vinciguerra Lem. 3.1 (Product normal form) | `../n8b_catalytic_register_world_record/ref_donahue/vinciguerra/lower_bounds.tex:18-81` | Explicitly groups arbitrary call-free blocks as $\mathcal{R}(x) = B_0 T_1(x) B_1 \cdots T_t(x) B_t$, where each $B_i$ is any passive polynomial automorphism generated by basic instructions (commuting with $\partial_O$) and $T_i(x) = \exp(x\lambda_i \partial_{R_{j_i}})$. |
| Donahue Def. 2.1 (`v1.1.0`) | `../n8b_catalytic_register_world_record/ref_donahue/main.tex:185-206` | Identical Def. 2.2 instruction set on $(O, R_1, \dots, R_{r-1})$ under formal-polynomial cleanliness in $R[O, R_1, \dots, R_{r-1}, x]$ (proved in `Pass2Soundness.lean` equivalent to universal `CRing` execution). |
| Donahue `Work3Instr` vs `Pass3InstrR` | `../n8b_catalytic_register_world_record/ref_donahue/FourRegisterPowering.lean:51-89`, `ThreeRegisterBreakthrough.lean:51-54` | `Work3Instr` already implements symmetric Def. 2.2 polynomial shears on all 3 work registers (`dst : Fin 3`). `Pass3InstrR` (and N9-B's `Pass4PassiveInstrR` / `Pass5PassiveInstrR`) only restricted to triangular subsets as valid witness subclasses. |

**Theorem 1.1 (Exact Free Work Group of `RP^{pass}_K(r, t)`):**  
Let $m = r - 1$ be the number of work registers $\mathbf{R} = (R_1, \dots, R_m)$. Every zero-access block $B_i$ acting on $(O, \mathbf{R})$ factors uniquely in the semidirect product form
$$B_i(O, \mathbf{R}) = \bigl(O + F_i(\mathbf{R}),\; \Pi_i(\mathbf{R})\bigr), \qquad F_i \in K[\mathbf{R}],\quad \Pi_i \in \mathrm{STame}_{r-1}(K),$$
where $\mathrm{STame}_{r-1}(K) := \langle E_{i, p} : 1 \le i \le m,\; p \in K[R_1, \dots, \widehat{R_i}, \dots, R_m] \rangle$ is the **special tame polynomial automorphism group** (Jacobian determinant $+1$).

- **What IS in $\mathrm{STame}_{r-1}(K)$:**
  1. All non-triangular shear orderings (arbitrary alternation of $E_{i, p}$ and $E_{j, q}$).
  2. Signed coordinate swaps $(R_i, R_j) \mapsto (-R_j, R_i)$ via **3 elementary shears**: $R_i \leftarrow R_i - R_j$; $R_j \leftarrow R_j + R_i$; $R_i \leftarrow R_i - R_j$ (Lean: `TheoryBridge.signed_swap_three_shears`, zero axioms!).
  3. All of $\mathrm{SL}_{r-1}(K)$ over any field $K$ (or any commutative ring where the scaling factors are units), including diagonal scalings $\mathrm{diag}(c, c^{-1})$ via the **4-shear Whitehead decomposition**:
     $$L(c^{-1})\, U(1 - c)\, L(-1)\, U(1 - c^{-1}) = \begin{pmatrix} c & 0 \\ 0 & c^{-1} \end{pmatrix}$$
     (Lean: `TheoryBridge.diag_scale_four_shears`, zero axioms!).
  4. For $m = 2$ ($r = 3$), by Jung-van der Kulk (1942/1953), $\mathrm{STame}_2(K) = \mathrm{SAut}(\mathbb{A}^2_K)$ equals the entire determinant-$+1$ polynomial automorphism group.
- **What is NOT in $\mathrm{STame}_{r-1}(K)$:**
  1. **3-shear diagonal scalings ($c \neq 1$):** For $U(\alpha) L(\beta) U(\gamma) = \mathrm{diag}(c, c^{-1})$, entry $(2, 1) = \beta = 0$ forces $c = c^{-1} = 1$ (and symmetrically for $L(\alpha) U(\beta) L(\gamma)$). Thus **4 shears is sharp** (Lean: `TheoryBridge.diag_scale_three_shears_impossible`, zero axioms!).
  2. **Bare coordinate swaps $(R_1, R_2) \mapsto (R_2, R_1)$ over $\mathrm{char}\,K \neq 2$:** Every product of elementary shears has Jacobian determinant $+1$, whereas a bare transposition has determinant $-1 \neq +1$ (Lean: `TheoryBridge.progMat2_det_eq_one`, `TheoryBridge.bare_swap_impossible_char_ne_two`).
  3. **Wild automorphisms** for $r \ge 4$ ($m \ge 3$, e.g. Nagata's automorphism, Shestakov-Umirbaev 2004) and **birational/Cremona maps with denominators** (which fail universal `CRing` soundness whenever a denominator vanishes on a catalytic tape).

### 1.2 Exact Lifting Audit to Vinciguerra Cor. 4.3.1, Cor. 5.1.1, and Thm. 5.2

| Target Theorem (Exact Citation) | Lifts Cleanly for Non-Triangular $\mathrm{STame}_{r-1}(K)$? | Exact Resource Bound & Conditions |
|---|---|---|
| **Scalar Powering** (Vinciguerra Cor. 4.3.1, `register_program.tex:296-367`; Donahue Cor. 5.2, `main.tex:483-503`) | **YES -- 100% CLEAN LIFT** | Any clean $x^\delta \in \mathrm{RP}_K^{\mathrm{pass}}(r, t)$ ($t \ge 3$) lifts via cyclic register permutation + Cook-Mertz finite-difference accumulation to $x^N \in \mathrm{RP}_K^{\mathrm{pass}}\bigl(r + 1,\; \lfloor \frac{2\delta t}{t-2} N^{\log_\delta t} \rfloor\bigr)$ over any field of char $0$ or $p > \max(\delta - 1, \lfloor\log_\delta N\rfloor + 1)$ avoiding bad primes of the base block. Zero triangularity or homogeneity needed. |
| **Catalytic Streaming $F_D(\sigma)$** (Vinciguerra Thm. 5.1 & Cor. 5.1.1, `catalytic_applications.tex:27-124`) | **YES -- 100% CLEAN LIFT (0 EXTRA BITS)** | Instantiates Cor. 4.3.1 coordinatewise in the commutative $\mathbb{F}_p$-algebra $\mathbb{F}_p^n$. Every $\mathrm{STame}_{r-1}$ polynomial shear executes coordinatewise with $O(r n D \log(m+1))$ catalytic bits, $O_r(D \log(m+1) + \log n + \log D)$ regular workspace, and $\le \frac{2\delta t}{t-2} D^{\log_\delta t}$ passes. |
| **Matrix Powering $A^N$ -- Case A: Weighted-Homogeneous Non-Triangular** (Vinciguerra Sec. 4.4 `register_program.tex:369-550` & Thm. 5.2 `catalytic_applications.tex:160-213`) | **YES -- EXACT $\Theta(m^{2 w_{\max}})$ LIFT** | If positive integer weights $(w_1, \dots, w_{r-1})$ are preserved (e.g., $\mathrm{SL}_k$ mixing on equal-weight registers $w_1 = w_2 = 1$!), Vinciguerra's $\ell_A(z) = \sum_{i=1}^{m^2} a_i z_i$ and $\mu_N$ lift works verbatim with exact scalar count $2m^2 + \sum_{i=1}^{r-1} \binom{m^2 + w_i - 1}{w_i} = \Theta(m^{2 w_{\max}})$. |
| **Matrix Powering $A^N$ -- Case B: Nonlinear Shear Cycle (Weights Break)** | **POLYNOMIAL LIFT BROKEN; QUOTIENT FALLBACK $\Theta(r m^{2N})$** | **Theorem 1.2 (`nonlinear_cycle_degree_obstruction`):** If a directed cycle of polynomial shears with degree product $\ge 2$ is reachable from any input-accessed register (whose lifted $z$-degree is $\ge 1$), NO finite-dimensional graded subspace $V_1 \times \dots \times V_{r-1} \subseteq K[z_1,\dots,z_{m^2}]^{r-1}$ can stay closed under the program ($2 d_{i_0} \le d_{i_0}$, contradiction!). Executing in the commutative quotient algebra $\mathcal{A}_{m^2, N} = K[z]/(z)^{N+1}$ and projecting $[z^N]$ via $\mu_N$ still computes $A^N$ cleanly, **but** requires up to $2m^2 + (r-1)\binom{m^2 + N}{N} = \Theta(r \cdot m^{2N})$ scalar registers! |

**Concrete Matrix-Lift Scalar Comparison (Verified in `verify_t1_theory.py` & Lean `matrix_lift_scalar_identities`):**  
For our new `w = (1, 1, 2)` 2-base bilinear-shear $r = 4, t = 6, N = 11$ program (graded-triangular with $\mathrm{SL}_2$-mixed weight-1 bases; $\log_{11} 6 = 0.747222 < 0.810714$), the scalar register count $4m^2 + \binom{m^2+1}{2} = \Theta(m^4)$ is strictly smaller than Vinciguerra's $r = 4$ count $2m^2 + \binom{m^2+3}{3} - 1 = \Theta(m^6)$ for **every** $m \ge 2$ (`m = 2`: `26` vs `42`; `m = 3`: `81` vs `237`; `m = 4`: `200` vs `1000`; `m = 5`: `425` vs `3325`), whereas a nonlinear-cycle quotient lift at $N = 14$ would blow up to $\Theta(m^{28})$ (`m = 2`: `116,312` scalars; `m = 3`: `3.92 x 10^6` scalars).

---

## L2. Deliverable 2 -- Steel Probe (Upper Bounds on $D_r^{\mathrm{pass}}(t)$)

### 2.1 Rigorous Class-Level Upper Bounds Proved

1. **Steel Theorem S1 (Universal Small-Access Bounds -- Vinciguerra Thms. 3.2, 3.3, 3.5):**  
   $D_{r, K}^{\mathrm{pass}}(1) = D_{r, K}^{\mathrm{pass}}(2) = 1$ ($\forall r \ge 1$); $D_{r, K}^{\mathrm{pass}}(3) = 2$ ($\forall r \ge 2$); $D_{2, K}^{\mathrm{pass}}(t) = t - 1$ ($\forall t \ge 2$).

2. **Steel Theorem S2 (Universal Affine / Pure-$\mathrm{SL}_{r-1}$ Ceiling -- NEW, Proved in Lean 4.35.0):**  
   *Statement (`TheoryBridge.affine_passive_degree_bound`):* Let $R$ be any torsion-free commutative ring (`CharZeroCRing R`), $m = r - 1 \ge 1$ any number of work registers, and suppose a passive $r$-register program uses only affine / $\mathrm{SL}_{r-1}$-linear work updates (degree $D = 1$) and $t$ input accesses. After absorbing each $x$-independent invertible affine map $M_k \mathbf{R} + \mathbf{c}_k$ into $\widetilde{F}_k(\mathbf{z}) := F_k(M_k \mathbf{z} + \mathbf{c}_k)$, the output increment has the form $\sum_{k=0}^{t-1} \widetilde{F}_k(\mathbf{R} + \mathbf{b}_k x) = f(x)$. Define the $t$ first-order differential operators on $R[[\mathbf{R}, x]]$:
   $$L_k := \partial_x - \sum_{i=1}^{m} b_{k, i}\, \partial_{R_i}.$$
   Then: (i) $L_j L_k = L_k L_j$ for all $j, k$; (ii) $L_k$ commutes with multiplication by $(R_i + b_{k, i} x)$ and kills constants, hence $L_k(\widetilde{F}_k(\mathbf{R} + \mathbf{b}_k x)) = 0$ identically; (iii) $L_k(g(x)) = \partial_x g(x)$ on pure-$x$ series. Therefore
   $$0 = \left(\prod_{k=0}^{t-1} L_k\right)(f(x)) = \partial_x^t f(x) \implies \forall d \ge t,\; [x^d]f = 0 \implies \boxed{D_{r, K}^{\mathrm{pass, aff}}(t) = t - 1.}$$
   *Consequence:* Pure degree-1 $\mathrm{SL}_{r-1}(K)$ conjugators NEVER beat $t - 1$ for any $r$; nonlinear shears ($D \ge 2$) are provably indispensable.

3. **Steel Theorem S3 (Coboundary Kernel Theorem & Closed $r = 3$ Heisenberg Saturation -- NEW):**  
   For ANY closed passive loop $\exp(x\delta_1)\cdots\exp(x\delta_t) = \mathrm{Id}$ on $K[\mathbf{R}]$ with visited states $\mathbf{W}_k$ and linear output map $\mathcal{M}: (F_0, \dots, F_{t-1}) \mapsto \sum_{k=0}^{t-1} F_k(\mathbf{W}_k)$:
   - Every invariant $P \in \ker(\delta_k) \cong K^{[r-2]}$ satisfies $P(\mathbf{W}_k) = P(\mathbf{W}_{k-1})$, so the 1-cochain coboundary shift $(F_{k-1}, F_k) \mapsto (F_{k-1} - P, F_k + P)$ lies identically in $\ker(\mathcal{M})$.
   - For any weighted-homogeneous loop with weights $w = (1, w_2, \dots, w_{r-1})$ (where $\delta_k$ lowers weight by $1$, so $\dim \ker(\delta_k)_N = q_w(N) = p_w(N) - p_w(N - 1)$) and $\bigcap_{k=1}^t \ker(\delta_k) = K$:
     $$\boxed{\mathrm{rank}(\mathcal{M}_N) \le t \cdot p_w(N) - t \cdot q_w(N) = t \cdot p_w(N - 1).}$$
   - At $r = 3$, $w = (1, 2)$ (every closed $t$-step Heisenberg loop $\delta_k = c_k \partial_u + \gamma_k u \partial_v$), even restricting to ANY $v$-degree subspace $\deg_v \le d$ (where even $N = 2m$ drops $I_k^m \in \ker(\delta_k)$, forcing $d \le \lfloor (N-1)/2 \rfloor$), the effective parameter count is $\le t(d + 1)$ while the $\deg_v \le d$ image dimension is $(d + 1)(N - d + 1)$. Lean theorem `TheoryBridge.heisenberg_coboundary_deficit` proves that for ALL $t \ge 4$, $N \ge 2t - 2$, and $2d + 1 \le N$, $t(d + 1) < (d + 1)(N - d + 1)$ strictly. Exact 3-prime audits (`verify_t1_theory.py`) confirm `ClosedHeis4` hits exact rank $t \cdot p_{1,2}(N-1)$ (`N=5: 12/12 SOLVABLE`; `N=6: 12/16 UNSOLVABLE`; `N=7: 16/20 UNSOLVABLE`), with explicit dual annihilators nonzero on $x^N$.

4. **Steel Theorem S4 (Exact $t = 4$ BCH Obstruction & $r = 3$ Coordinate-Hamiltonian Rigidity -- NEW):**  
   Writing $\exp(x D_1)\exp(x D_2) = \exp(f(x)\partial_O)\exp(-x D_4)\exp(-x D_3)$ and using centrality $[D_k, \partial_O] = 0$ over char $0$ yields the exact formal Lie-algebra identity for EVERY $r \ge 2$:
   $$\boxed{f(x)\,\partial_O = \mathrm{BCH}(x D_1, x D_2) - \mathrm{BCH}(-x D_4, -x D_3).}$$
   For $r = 3$ ($K[u, v]$), every sliceable LND is a coordinate Hamiltonian $\delta_k = \{H_k, \cdot\}$ ($H_k \in K[u, v]$ a coordinate up to scale). Equating orders $x^1, x^2, x^3$ (plus cyclic shifts) forces:
   $$H_1 + H_2 + H_3 + H_4 \in K, \quad \{H_1 - H_3,\, H_2 + H_3\} \in K, \quad \{H_2 + H_3,\, \{H_1, H_2\}\} \in K, \quad \{H_1 + H_2,\, \{H_2, H_3\}\} \in K.$$
   In the symmetric slice $H_1 = H_3$ (conjugated to $H_1 = H_3 = v$), for any non-triangular coordinate $H_2 = \lambda u + c(v + \kappa u)^n$ ($n \ge 2$), $G = H_2 + H_3$ satisfies
   $$\{G, \partial_u G\} = n(n - 1) c \kappa (\kappa - \lambda)(v + \kappa u)^{n - 2} \in K.$$
   For $n \ge 3$, this forces either $\kappa = 0$ (commuting, conjugate to pure translations, $\deg f \le 3$) or $\lambda = \kappa$ (exact closed loop for ALL $n \ge 3$!), where $w = v + \kappa u$ visits ONLY **2** distinct values $\{w, w + \kappa x\}$. Applying $\partial_x(\partial_w - \partial_x)$ reduces the linear-$u$ sector to $f''(y - w) = P'(w) q_1'(y) - P'(y) q_0'(w)$, whose $(D + 1) \times (D + 1)$ anti-triangular Hankel matrix has rank $D + 1 \le 2 \implies \deg f \le 3$ (and $\le 1$ for $n \ge 3$)!

### 2.2 Status of Opus 5.5's 7 Target Cells & The Critical Rank-Deficiency Discovery

**Why naive dimension counting AND secular-matrix full-rank kill tests FAIL for $r \ge 4$:**  
Exact 3-prime verification (`verify_t1_theory.py`, primes `1000000007, 1000000009, 1000000021`) establishes:

| Loop | $r$ | $t$ | $N$ | `ncols` | `poly_dim` | Coboundary Cap $t \cdot p_w(N-1)$ | 3-Prime Rank | Rank Defect | **Augmented `SOLVABLE`?** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ClosedHeis4` | 3 | 4 | 5 | 12 | 12 | 12 | 12 | 0 | **True** |
| `ClosedHeis4` | 3 | 4 | 6 | 16 | 16 | 12 | 12 | 4 | False |
| `Vinc_r4_t4` | 4 | 4 | **7** | 32 | 31 | 28 | **28** | **3** | **True** (all 3 null vecs kill $x^7$!) |
| `GenAsym_r4_t4` | 4 | 4 | **7** | 32 | 31 | 28 | **28** | **3** | **True** (rank-2 subdiagonals automatic!) |
| `Vinc_r5_t4` | 5 | 4 | **9** | 72 | 71 | 60 | **60** | **11** | **True** (all 11 null vecs kill $x^9$!) |
| `Strang_r4_t6` (N9-B record) | 4 | 6 | **13** | 126 | 123 | 114 | **108** | **15** | **True** (all 15 null vecs kill $x^{13}$!) |
| `Strang_r4_t6` | 4 | 6 | 14 | 144 | 147 | 126 | 117 | 30 | False |
| `2base_w112_r4` (NEW!) | 4 | 6 | **11** | 252 | 203 | -- | **203** | **0** | **True** ($\Theta(m^4)$ matrix record `0.7472`!) |

**Opus 5.5 Target Cell Classification (All 7 Certified Strict Beats in Lean `opus_target_separations`):**

| Target Cell | Target $\log_N t$ | Current World Record | Exact `Nat` Separator (Lean) | Unconditional Steel Status in Full $\mathrm{STame}_{r-1}(K)$ | Known Class Obstructions |
|---|---:|---:|---|---|---|
| `N(4, 6) >= 14` | `0.678939` | `0.698555` (N9-B `N=13`) | `9/13` | **OPEN** | Closed in Iterated Strang Chain (`N=13` sharp) |
| `N(4, 7) >= 17` | `0.686821` | `0.698555` (N9-B `N=13`) | `9/13` | **OPEN** | Closed in N8-B parallel Pascal-row (`N=15`) |
| `N(4, 8) >= 20` | `0.694135` | `0.698555` (N9-B `N=13`) | `16/23` | **OPEN** | Closed in N8-B slope-3 family (`N=19`) |
| `N(5, 5) >= 13` | `0.627474` | `0.630930` (Vinc. `N=9`) | `17/27` | **OPEN** | Closed in parallel Pascal / palindromic / generic rank-4 unipotent |
| `N(5, 6) >= 18` | `0.619906` | `0.630930` (Vinc. `N=9`) | `5/8` | **OPEN** | Closed in Iterated Strang Chain (`N=17`, 1 degree short) |
| `N(6, 5) >= 17` | `0.568061` | `0.578130` (Vinc. `N=11`) | `4/7` | **OPEN** | Exceeds slope-5 law $5(5)-9 = 16$ |
| `N(6, 6) >= 23` | `0.571444` | `0.578130` (Vinc. `N=11`) | `15/26` | **OPEN** | Exceeds slope-5 law $5(6)-9 = 21$ |

An immediate alert covering both the rank-deficiency trap (`rank([A | e_{x^N}]) == rank(A)` instead of `rank(A) == nrows`), the N9-B `S * E` vs `E * S` bug, the `D = 1` affine ceiling, the 4-shear `diag(c, 1/c)` fact, and the `w = (1, 1, 2)` matrix-lift ansatz was posted to `@t1-search` in board message `#10`.

---

## L3. Deliverable 3 -- Moonshot Complexity Bridge (Framework-Relative Accounting Checks & Lean 4.35.0 Certificates)

### 3.1 Complete Verdict Matrix

| Complexity Bound | Moved by Fixed-$r$ Passive Powering $\epsilon(r) = \log_N t$? | Moved by *Any* Fixed Constant $\epsilon \in (0, 1)$? | Exact Mathematical Obstruction | Exact Catalytic Primitive Needed to Move the Bound |
|---|---|---|---|---|
| **Cook-Mertz 2024 `TreeEval`** ($O(b + h \log b) = O(\log n \cdot \log\log n)$ space) | **NO** (framework-relative) | **NO** (framework-relative) | **Twofold (accounting checks, not lower bounds):** (i) Stack-index log invariance: $h \log_2(C b^\epsilon) = \epsilon h \log_2 b + O(h) = \Theta(h \log b)$ (Lean `cook_mertz_stack_invariance`), and time remains $(b^\epsilon)^h = n^{\Theta(\epsilon \log\log n)} = n^{\omega(1)}$ (`cook_mertz_time_superpoly`); (ii) Univariate $x^N$ cannot evaluate an arbitrary $s = db$-variable lookup table $f_v: \{0,1\}^{db} \to \{0,1\}^b$ without blowing up registers to $\Theta(b^2)$ bits. | **Multivariate simultaneous-access** logspace-uniform passive programs: arbitrary $P(x_1,\dots,x_s) \in \mathrm{RP}_R^{\mathrm{pass}}(O(s), O(s))$ with **$O(1)$ simultaneous accesses** to all $s$ variables ($\implies \mathsf{TreeEval} \in \mathsf{L}$; $s^{O(1)}$ registers $\implies \mathsf{CSPACE}(O(\log n), \log^{O(1)} n)$, `vinciguerra/conclusion.tex:13-32`). |
| **Williams STOC 2025** ($\mathsf{TIME}[T] \subseteq \mathsf{SPACE}[\sqrt{T \log T}]$) | **NO** (framework-relative) | **NO** (framework-relative) | **Block-accounting check (elementary AM-GM, not a lower bound):** (i) Block size $b$, height $h = \Theta(T/b)$, stack per level $L = \Theta(\epsilon \log b) \implies 4 L T \le (b + h L)^2 \implies S(T) = \Omega(\sqrt{T \log T})$ (`williams_log_factor_lower_bound`), and for Vinciguerra's family $\sqrt{r \epsilon(r)}$ actually *grows* with $r$ (`r_times_eps_monotone_penalty`); (ii) **AM-GM $T^{1/2}$ accounting floor:** EVEN IF $\mathsf{TreeEval} \in \mathsf{L}$ ($L = O(1)$), $T \le b \cdot h \implies 4T \le (b + h)^2 \implies b + h \ge 2\sqrt{T}$ (`williams_am_gm_sqrt_barrier`). | Shaving $\sqrt{\log T}$ to $O(\sqrt{T})$ requires $\mathsf{TreeEval} \in \mathsf{L}$. Breaking $T^{1/2}$ to $O(T^{1/2-\delta})$ requires **breaking the $b \cdot h = T$ block-height duality itself** (sublinear-height dependency compression or non-tree global catalytic simulation of $T$ steps in $o(b + T/b)$ space). |
| **Catalytic Streaming $F_D(\sigma)$** (Vinciguerra Cor. 5.1.1) | **YES** (strictly improves pass exponent $D^{\epsilon(r)}$ at fixed $r$) | **NO** qualitatively ($O_\varepsilon(D^\varepsilon)$ passes already achieved for all $\varepsilon > 0$ by Vinciguerra) | Under any linear-in-$r$ degree law $D_r \le c \cdot r$, achieving pass exponent $\le 1/q$ forces $4^q \le c \cdot r$, i.e. exponential catalytic-register multiplier $r(\varepsilon) = \Omega(4^{1/\varepsilon})$ (`vinciguerra_streaming_register_exp`). | Super-linear $D_r^{\mathrm{pass}}(t) = r^{\omega(1)}$ or $2^{\Omega(r)}$ at fixed $t$ (shrinks $r(\varepsilon)$ from $4^{1/\varepsilon}$ to $\mathrm{poly}(1/\varepsilon)$ or $O(1/\varepsilon)$). |
| **Non-Commutative Matrix Powering $A^N$** (Vinciguerra Thm. 5.2 & $\mathsf{NC}(\log n \log\log n) \subseteq \mathsf{CL}$) | **YES** (improves call exponent at fixed scalar degree $\Theta(m^{2 w_{\max}})$) | **NO** for $\mathsf{NC}(\log n \log\log n) \subseteq \mathsf{CL}$ | Commutative $\ell_A(z)$ lift requires $\binom{m^2+w_{\max}-1}{w_{\max}} = \Theta(m^{2 w_{\max}})$ scalars (or $\Theta(r m^{2N})$ if weights break via nonlinear shear cycle). Staying $m^{O(1)}$ forces $w_{\max} = O(1)$; for Vinciguerra's single-polynomial encoding this locks $\delta = O(1)$, but whether multi-register low-weight programs can push $\epsilon \to 0$ at fixed $w_{\max}$ is **open** (see `tame_discovery/`). | **Genuinely non-commutative** matrix-register programs $X^k \in \mathrm{RP}_{M_m(K)}^{\mathrm{pass}}(n^{O(1)}, O(1))$ for super-constant $k = 2^{\Omega(\log\log n)}$ (`vinciguerra/conclusion.tex:34-45`). |

### 3.2 Proof Details for the Two Framework-Relative Accounting Checks

*(Both items below are accounting arguments about the specific Cook-Mertz and Williams constructions. The Lean theorems certify only the elementary `Nat` inequalities; the modelling step from algorithm to inequality is informal and is where all the content lives.)*

1. **Cook-Mertz Stack-Index Invariance (`cook_mertz_stack_invariance`):**  
   In Cook-Mertz (STOC 2024), evaluating a height-$h$ $d$-ary tree of $b$-bit nodes uses $O(d b)$ bits of shared catalytic registers (reused across all $h$ levels) plus $h \cdot \lceil \log_2 T_{\mathrm{calls}} \rceil$ bits of recursion stack to remember which of the $T_{\mathrm{calls}}$ recursive child calls is active at each level. If $T_{\mathrm{calls}} \ge b^{p/q}$ for any fixed positive rational $\epsilon = p/q$ (i.e., $b^p \le T_{\mathrm{calls}}^q$) and $k$ bits index each level ($T_{\mathrm{calls}} \le 2^k$), then $2^{p \lfloor\log_2 b\rfloor} \le b^p \le T_{\mathrm{calls}}^q \le 2^{qk}$, forcing
   $$h \cdot k \ge \frac{p}{q} \cdot h \lfloor \log_2 b \rfloor = \Omega_\epsilon(h \log b) = \Omega_\epsilon(\log n \cdot \log\log n).$$
   Only $T_{\mathrm{calls}} = b^{o(1)}$ (and $T_{\mathrm{calls}} = O(1)$ for $\mathsf{L}$) breaks $O(\log n \cdot \log\log n)$, and only for *multivariate* $s$-variable transition tables (not univariate $x^N$).

2. **Williams STOC 2025 Block-Accounting Check (`williams_am_gm_sqrt_barrier`, `williams_log_factor_lower_bound`):**  
   Williams reduces a $T$-time multitape TM via block-respecting blocks of length $b$ to a `TreeEval` instance of node width $\Theta(b)$ and height $h = \Theta(T / b)$ (so $T \le b \cdot h$). With per-node catalytic space $c_1 b$ and per-level stack $L$ bits, total space $S = c_1 b + h L$ satisfies
   $$S^2 = (c_1 b + h L)^2 \ge 4 c_1 L (b h) \ge 4 c_1 L T \implies S \ge 2\sqrt{c_1 L T}.$$
   - With any constant powering exponent $\epsilon > 0$: $L = \Theta(\epsilon \log b) = \Theta(\log T)$ and $c_1 = \Theta(r)$, giving $S = \Omega(\sqrt{r \epsilon T \log T}) = \Omega(\sqrt{T \log T})$.
   - Even with an oracle proving $\mathsf{TreeEval} \in \mathsf{L}$ ($L = 1$, $c_1 = 1$): $S \ge 2\sqrt{T}$ *for this block-tree accounting*, leaving the $T^{1/2}$ exponent of this route untouched (a different simulation strategy is not covered).

---

## L4. Verbatim Zero-Mathlib Lean 4.35.0 & Independent Verification Receipts

### 1. Lean 4.35.0 Package Architecture (`lean_theory/`)

| Module | Declarations Certified | Axioms |
|---|---|---|
| `TheoryBridge.CommRing` | Zero-Mathlib `CRing`, `CharZeroCRing`, concrete `Int` & `ModP m` instances | Standard only |
| `TheoryBridge.ModelAudit` | `signed_swap_three_shears`, `diag_scale_four_shears`, `progMat2_det_eq_one`, `bare_swap_impossible_char_ne_two`, `diag_scale_three_shears_impossible`, `nonlinear_cycle_degree_obstruction`, `matrix_lift_scalar_identities` | 3 zero-axiom; 4 $\subseteq$ `[propext, Classical.choice, Quot.sound]` |
| `TheoryBridge.SteelBounds` | `affine_passive_degree_bound` (ALL $r, t$ via multivariate `FPS m R`), `heisenberg_coboundary_deficit`, `opus_target_separations` | `opus_target_separations`: zero axioms; others `[propext, Quot.sound]` |
| `TheoryBridge.ComplexityBridge` (**framework-relative accounting checks: elementary `Nat` inequalities whose complexity meaning is carried by informal modelling hypotheses**) | `williams_am_gm_sqrt_barrier`, `williams_weighted_am_gm`, `williams_log_factor_lower_bound`, `cook_mertz_stack_invariance`, `cook_mertz_time_superpoly`, `vinciguerra_streaming_register_exp`, `r_times_eps_monotone_penalty` | 2 zero-axiom; 5 $\subseteq$ `[propext, Quot.sound]` |
| `TheoryBridge.NonVacuity` | `nonvac_diag_scale_mod5`, `nonvac_bare_swap_impossible_mod5`, `nonvac_affine_bound_int_r4` | $\subseteq$ `[propext, Quot.sound]` |

### 2. Verbatim `lake build`, `AxiomAudit.lean`, and `leanchecker` Output

```text
Build completed successfully (8 jobs).
=== AXIOM AUDIT ===
'TheoryBridge.signed_swap_three_shears' does not depend on any axioms
'TheoryBridge.diag_scale_four_shears' does not depend on any axioms
'TheoryBridge.progMat2_det_eq_one' depends on axioms: [propext]
'TheoryBridge.bare_swap_impossible_char_ne_two' depends on axioms: [propext]
'TheoryBridge.diag_scale_three_shears_impossible' does not depend on any axioms
'TheoryBridge.nonlinear_cycle_degree_obstruction' depends on axioms: [propext, Classical.choice, Quot.sound]
'TheoryBridge.matrix_lift_scalar_identities' depends on axioms: [propext, Quot.sound]
'TheoryBridge.affine_passive_degree_bound' depends on axioms: [propext, Quot.sound]
'TheoryBridge.heisenberg_coboundary_deficit' depends on axioms: [propext, Quot.sound]
'TheoryBridge.opus_target_separations' does not depend on any axioms
'TheoryBridge.williams_am_gm_sqrt_barrier' depends on axioms: [propext, Quot.sound]
'TheoryBridge.williams_weighted_am_gm' depends on axioms: [propext, Quot.sound]
'TheoryBridge.williams_log_factor_lower_bound' depends on axioms: [propext, Quot.sound]
'TheoryBridge.cook_mertz_stack_invariance' depends on axioms: [propext, Quot.sound]
'TheoryBridge.cook_mertz_time_superpoly' depends on axioms: [propext]
'TheoryBridge.vinciguerra_streaming_register_exp' does not depend on any axioms
'TheoryBridge.r_times_eps_monotone_penalty' does not depend on any axioms
'TheoryBridge.NonVacuity.nonvac_diag_scale_mod5' depends on axioms: [propext]
'TheoryBridge.NonVacuity.nonvac_bare_swap_impossible_mod5' depends on axioms: [propext]
'TheoryBridge.NonVacuity.nonvac_affine_bound_int_r4' depends on axioms: [propext, Quot.sound]
=== LEANCHECKER ===
=== ALL KERNELS PASS ===
```

---

## L5. Artifact Inventory & Explicit Scope Boundaries (`L8`)

- **Owned files in `theory_and_bridge/`:**
  - `FINDINGS_T1_THEORY.md` (this report)
  - `evidence_t1_theory.json` (machine-readable audit ledger, 3-prime rank matrices, SHA-256 hashes, Lean kernel receipts)
  - `verify_t1_theory.py` (standalone independent symbolic + 3-prime + Lean verifier, `FAIL = 0`)
  - `lean_theory/` (`lean-toolchain`, `lakefile.toml`, `TheoryBridge.lean`, `AxiomAudit.lean`, `TheoryBridge/{CommRing,ModelAudit,SteelBounds,ComplexityBridge,NonVacuity}.lean`)
  - `.gitignore` (excludes `.lake/`, `*.olean`, binaries, `__pycache__/`)
- **Explicit Scope & Limitations (`L8`):**
  1. No unconditional upper bound on $D_{r, K}^{\mathrm{pass}}(t)$ is claimed for unrestricted $\mathrm{STame}_{r-1}(K)$ at $r \ge 3, t \ge 4$; all 7 Opus targets are honestly classified as **OPEN** in full $\mathrm{STame}_{r-1}(K)$.
  2. Our `2base_w112_r4` (`r = 4, t = 6, N = 11`, $\log_{11} 6 = 0.747222$) 3-prime solvability witness was subsequently rational-lifted and Lean-4.35.0 kernel-certified by `tame_discovery/` as `prog4reg_m4_sl2_t6_x11` (see `../tame_discovery/FINDINGS_T1_DISCOVERY.md` for the final small-denominator witness and its exact bad-prime list).
  3. All Complexity Bridge negative results are **framework-relative accounting checks** (see the correction box at the top) and apply specifically to univariate passive powering exponents $\epsilon(r) = \log_N t$ plugged into Cook-Mertz / Williams / Vinciguerra reductions; they do NOT rule out breakthroughs via *multivariate simultaneous-access* or *non-commutative* catalytic primitives, which we explicitly isolate as the true moonshot targets.
