# Stage N9-B Findings — Zero-Mathlib Lean 4.35.0 Kernel Proofs, New All-Time `r = 4` World Record (`< 0.70`), and the General `r >= 5` Obstruction Frontier

**Branch:** `neon/catalytic-phase-frontier`  
**Scope Directory:** `n9b_lean_kernel_and_r5_ladder/`  
**Toolchain:** Lean `4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`), Lake `5.0.0-src+eb6cafb`, **zero Mathlib dependencies**, **zero `sorry`**, **zero `native_decide`**, **zero custom axioms** (`#print axioms` strictly subsets of `[propext, Classical.choice, Quot.sound]`).

---

## L0. Executive Verdict

Stage N9-B delivers **three major verified advances** and **one rigorously characterized mathematical boundary**:

1. **Full Zero-Mathlib Lean 4.35.0 Kernel Proofs (Part 1 — Complete + Bonus):**
   Every Stage N8-B world-record program (`prog6_d2_x9`, `prog7_d2_x11`, `prog8_d2_x13`, `prog4reg_t7_x15`, `prog4reg_t8_x19`) PLUS our two new Stage N9-B Iterated Strang-Chain programs (`prog4reg_t6_x13`, `prog5reg_t6_x17`) — **7 complete register programs in total** — are now proved **inside the pure Lean 4.35.0 kernel** over an arbitrary commutative ring `CRing R` with `invD * CRing.intCast D = 1`, alongside concrete `0 ≠ 1` `ModP` non-vacuity witnesses and exact `Nat` exponent-separation / optimality / obstruction theorems (`lake build`: **16/16 jobs, exit 0, 0 warnings**; `AxiomAudit.lean`: **26/26 declarations cleanly audited**, zero `sorryAx`, zero `Lean.ofReduceBool`).
2. **NEW ALL-TIME `r = 4` WORLD RECORD BELOW `0.70` (`prog4reg_t6_x13`, Part 2):**
   Using a new **Iterated Strang-Chain** construction ($\exp(x A_2)\exp(x B)\exp(x A_{-4})\exp(x B)\exp(x A_2)\exp(x B) = \mathrm{Id}$), we prove inside the Lean 4.35.0 kernel (`CatalyticN9B.four_reg_6call_x13`, compiled in `14.37 s`) that:
   $$x^{13} \in \mathrm{RP}_R^{\mathrm{pass}}(4, 6), \qquad \log_{13} 6 = \mathbf{0.6985554955} < \frac{7}{10} < \log_{19} 8 = 0.7062267401 < \log_7 4 = 0.7124143742.$$
   - Strictly beats **both** Vinciguerra (`arXiv:2609.18692`, Thm. 2.3 / Cor. 4.3.1 / Cor. 5.1.1) **and** Stage N8-B (`prog4reg_t8_x19`).
   - **Literally resolves A. S. Donahue Open Problem 6.2 (`op:r4`: "$D_{4,\mathbb{Q}}^{\mathrm{pass}}(6) \ge 13$")** in the affirmative — and does so with a **strictly triangular** program!
   - Achieves a remarkably clean denominator $D = 2451645281953125000 = 2^3 \cdot 3^{22} \cdot 5^{10}$ (**bad primes ONLY `{2, 3, 5}`**, valid over **every** field of characteristic $0$ or prime $p \ge 7$, requiring zero extra prime exclusions beyond `12!`).
   - Because its register weights are $(1, 2, 3)$, it lifts to $\Theta(m^6)$-scalar non-commutative $m \times m$ matrix powering with **exact scalar register count $2m^2 + \binom{m^2+3}{3} - 1$** — **zero overhead** over Vinciguerra Thm. 5.2 at $r = 4$, lowering the $\Theta(m^6)$ matrix-powering exponent from `0.712414` to **`0.698555`**.
   - **Global integer optimality:** `CatalyticN9B.r4_slope3_global_optimality` proves in Lean 4.35.0 that $t = 6$ is the **unique global integer minimizer** of $\log_{3t-5} t$ across all $t \ge 4$.
3. **Universal Iterated Strang-Chain Law (`x^{(r-1)(t-2)+1} ∈ RP^{pass}_Q(r, t)` for all even `t >= 4`):**
   Synthesized and verified by exact SymPy symbolic replay + 5-prime × 1000-trial modular audits (`verify_n9b.py`, `FAIL = 0`) at $r = 4, 5, 6$:
   - `prog4reg_t6_x13`: $x^{13} \in \mathrm{RP}_{\mathbb{Q}}^{\mathrm{pass}}(4, 6)$, $D = 2^3 \cdot 3^{22} \cdot 5^{10}$, bad primes `{2, 3, 5}` (Lean 4.35.0 kernel proved).
   - `prog5reg_t6_x17`: $x^{17} \in \mathrm{RP}_{\mathbb{Q}}^{\mathrm{pass}}(5, 6)$, $D = 2^{37} \cdot 3^{13} \cdot 5^{13} \cdot 7$, bad primes `{2, 3, 5, 7}` (**Lean 4.35.0 kernel proved**, first machine-checked 5-register slope-4 passive program).
   - `prog6reg_t6_x21`: $x^{21} \in \mathrm{RP}_{\mathbb{Q}}^{\mathrm{pass}}(6, 6)$, $D = 2^4 \cdot 3^{19} \cdot 5^{37}$, bad primes `{2, 3, 5}` (SymPy exact + 5000/5000).
4. **Honest `r >= 5` & `r >= 6` Obstruction Characterization (`O5a–O5c`):**
   Neither $r = 5$ nor $r = 6$ beats Vinciguerra's published $\log_{2r-1} 4$ (`0.6309297536` at $r = 5$; `0.5781296526` at $r = 6$) within any parallel Pascal-row, slope-$(r-1)$ even-$t$, triangular nested, or 5-step unipotent loop ansatz. We prove the exact arithmetic phase-transition barriers inside Lean 4.35.0 (`r5_slope4_ge6_obstruction` and `r6_slope5_ge5_obstruction`) and document the exact algebraic obstructions `O5a–O5c` below.

---

## L1. Exact Published Baselines (Local Primary Citations)

All baseline exponents are cited verbatim from the local copies in `../n8b_catalytic_register_world_record/ref_donahue/vinciguerra/` (`arXiv:2609.18692`) and `../n8b_catalytic_register_world_record/ref_donahue/main.tex` (A. S. Donahue `v1.1.0`):

- **Vinciguerra Theorem 2.3** (`preliminaries.tex:110-117`) & **Eq. (4.1)** (`register_program.tex:5-9`): For every $r \ge 2$ and field $K$ of characteristic $0$ or $p > 2r - 1$, $x^{2r-1} \in \mathrm{RP}_K^{\mathrm{pass}}(r, 4)$.
- **Vinciguerra Corollary 4.3.1** (`register_program.tex:296-303`): For $r \ge 2$, $\delta = 2r - 1$, $\epsilon(r) = \log_{2r-1} 4$, $x^N \in \mathrm{RP}_K^{\mathrm{pass}}(r + 1, 4\delta N^{\epsilon(r)})$.
- **Vinciguerra Corollary 4.3.2** (`register_program.tex:526-536`) & **Theorem 5.2** (`catalytic_applications.tex:166-191`): Non-commutative $m \times m$ matrix powering $A^N$ in $\le 4\delta N^{\log_{2r-1} 4}$ calls and $2m^2 + \binom{m^2+r-1}{r-1} - 1$ scalar registers ($p > \max(\delta, \ell+1)$).
- **Vinciguerra Theorem 5.1 & Corollary 5.1.1** (`catalytic_applications.tex:27-51, 106-124`): Catalytic streaming $F_D(\sigma)$ in $\le 4(2r-1) D^{\log_{2r-1} 4}$ passes and $O_r(n D \log(m+1))$ catalytic bits.
- **Donahue Remark 5.5** (`main.tex:531-534`) & **Open Problem 6.2** (`main.tex:650-653`, `\label{op:r4}`): Observed that the $r = 4$ triangular ansatz $(d_1, d_2) = (2, 4)$ gave only $N = 9$ ($t = 5$) and $N = 11$ ($t = 6$), posing as Open Problem 6.2 whether any $4$-register program achieves $D_{4,\mathbb{Q}}^{\mathrm{pass}}(5) \ge 10$ or $D_{4,\mathbb{Q}}^{\mathrm{pass}}(6) \ge 13$ to beat $\log_7 4 \approx 0.712414$.

---

## L2. Complete `r = 3, 4, 5, 6` Frontier Comparison Table

| $r$ | Vinciguerra (`t=4`) | Donahue `v1.1.0` | Stage N8-B | **Stage N9-B (This Work)** | Beats Vinciguerra? | Verification |
|---:|---|---|---|---|---|---|
| **3** | `x^5`, `t=4`, `0.8613531161` ($\Theta(m^4)$) | `x^13`, `t=8`, `0.8107144633` ($d=3$, $\Theta(m^6)$) | `x^13`, `t=8`, `0.8107144633` ($d=2$, $\Theta(m^4)$) | **Full Lean 4.35.0 kernel proofs** of `prog6_d2_x9`, `prog7_d2_x11`, `prog8_d2_x13` | **YES** (`-0.05064`) | Lean 4.35.0 kernel + `leanchecker` |
| **4** | `x^7`, `t=4`, `0.7124143742` ($\Theta(m^6)$) | Open Problem 6.2 (`op:r4`) | `x^19`, `t=8`, `0.7062267401` ($d=(3,4)$, $\Theta(m^8)$) | **`prog4reg_t6_x13`: `x^13`, `t=6`, `0.6985554955`** (`< 0.70`, bad primes `{2,3,5}`, **exact $\Theta(m^6)$ lift**) + kernel proofs of `t=6,7,8` | **YES — NEW ALL-TIME RECORD** (`-0.01386` vs Vinc., `-0.00767` vs N8-B) | Lean 4.35.0 kernel + `leanchecker` + SymPy + 5000/5000 |
| **5** | `x^9`, `t=4`, `0.6309297536` ($\Theta(m^8)$) | — | — | **`prog5reg_t6_x17`: `x^17`, `t=6`, `0.6324124772`** (bad primes `{2,3,5,7}`) + proved obstructions `O5a–O5c` | **NO** (`+0.00148`; ALL $t \ge 6$ on slope-4 proved $> \log_9 4$) | Lean 4.35.0 kernel + SymPy + 5000/5000 |
| **6** | `x^11`, `t=4`, `0.5781296526` ($\Theta(m^{10})$) | — | — | **`prog6reg_t6_x21`: `x^21`, `t=6`, `0.5885190554`** (bad primes `{2,3,5}`) + proved global slope-5 obstruction `r6_slope5_ge5_obstruction` | **NO** (`+0.01039`; ALL $t \ge 5$ on slope-5 proved $> \log_{11} 4$) | SymPy + 5000/5000 + Lean 4.35.0 obstruction proof |

---

## L3. Architecture of the Zero-Mathlib Lean 4.35.0 Kernel Package (`lean_proofs/`)

All proofs live in `n9b_lean_kernel_and_r5_ladder/lean_proofs/` (`lean-toolchain` pinned to `leanprover/lean4:v4.35.0`, `lakefile.toml` with zero external packages):

| Module | Role | Exact Theorems Exported | Compile Time (`REAL`) |
|---|---|---|---:|
| `CatalyticN9B.CommRing` | Zero-Mathlib `CRing` (verbatim match to Donahue `CommRing.lean`) + `ModP` concrete non-vacuity ring | `CRing.*`, `ModP.zero_ne_one`, `ModP.mul_intCast_lit_eq_one` | ~2 s |
| `CatalyticN9B.Poly3` | Literal `Pass3InstrR` / `Pass3Prog.exec` + verified sparse `Poly3` reducer with precomputed `powList` | `exec3Poly_certifies_monic`, `Pass3Prog.scaleOut_accesses` | ~2 s |
| `CatalyticN9B.Poly4` | Literal `Pass4PassiveInstrR` / `Pass4PassiveProg.exec` (parallel + triangular `addWorkWUV`) + verified sparse `Poly4` reducer | `exec4Poly_certifies_monic`, `Pass4PassiveProg.scaleOut_accesses` | 13.68 s (with `Poly5`) |
| `CatalyticN9B.Poly5` | Literal `Pass5PassiveInstrR` / `Pass5PassiveProg.exec` (triangular `addWorkR2/R3/R4`) + verified sparse `Poly5` reducer | `exec5Poly_certifies_monic`, `Pass5PassiveProg.scaleOut_accesses` | (included above) |
| `CatalyticN9B.Separations` | Exact pure-`Nat` exponent separations, global optimality, & slope obstructions | `r4_t6_world_record_beat`, `r4_slope3_global_optimality`, `r4_world_record_beat`, `r4_slope3_ge8_optimality`, `matrix_pow_m4_world_record_beat`, `r5_slope4_ge6_obstruction`, `r6_slope5_ge5_obstruction` | ~1 s |
| `CatalyticN9B.ThreeRegRecords` | Full `CRing R` soundness proofs of all three Stage N8-B `d = 2` programs | `three_reg_6call_d2_x9`, `three_reg_7call_d2_x11`, `three_reg_8call_d2_x13` + `*_accesses` | **9.95 s** |
| `CatalyticN9B.FourRegT6X13` | Full `CRing R` soundness proof of Stage N9-B ALL-TIME `r = 4` world record (`x^13`, `t = 6`, `< 0.70`) | `four_reg_6call_x13`, `prog4reg_t6_x13_accesses` | **14.37 s** |
| `CatalyticN9B.FourRegT7X15` | Full `CRing R` soundness proof of Stage N8-B Donahue Remark 5.5 refutation (`x^15`, `t = 7`, 95-digit `D`) | `four_reg_7call_x15`, `prog4reg_t7_x15_accesses` | **43.19 s** |
| `CatalyticN9B.FourRegT8X19` | Full `CRing R` soundness proof of Stage N8-B World Record #1 (`x^19`, `t = 8`, 141-digit `D`) | `four_reg_8call_x19`, `prog4reg_t8_x19_accesses` | **73.34 s** |
| `CatalyticN9B.FiveRegT6X17` | Full `CRing R` soundness proof of Stage N9-B 5-register Iterated Strang Chain (`x^17`, `t = 6`, 28-digit `D`) | `five_reg_6call_x17`, `prog5reg_t6_x17_accesses` | **164.77 s** |
| `CatalyticN9B.NonVacuity` | Concrete `0 ≠ 1` `ModP` instantiations of `invD * CRing.intCast D = 1` for all 7 certified programs | `nonvac_prog6_d2_x9` .. `nonvac_prog5reg_t6_x17` | **6.61 s** |
| `AxiomAudit.lean` | Standalone `#print axioms` audit on all 26 exported theorems | Verified zero `sorryAx`, zero `Lean.ofReduceBool` | < 1 s |

---

## L4. The Universal Iterated Strang-Chain Construction (Part 2 Breakthrough)

Acting on the monic polynomial $P(u) = u^{r-1} + y_1 u^{r-2} + \dots + y_{r-1}$, consider the two commuting-free nilpotent differential operators from Vinciguerra's Lie-algebraic framework:
$$A_\lambda(P) := \partial_u P + \lambda\,\partial_u(u^{r-1}), \qquad B(P) := -\partial_u P.$$
Because $A_\lambda(P) + B(P) = \lambda\,\partial_u(u^{r-1})$ depends only on $u$ (and is annihilated by $\partial_u^r$), for **any** $r \ge 2$, **any** even $t = 2m \ge 4$, and **any** scalars $\lambda_1, \dots, \lambda_m$ with $\lambda_j \ne -1$ and $\sum_{j=1}^m \lambda_j \ne -1$, the exact closed-loop identity
$$\exp(x A_{\lambda_1})\exp(x B)\exp(x A_{\lambda_2})\exp(x B)\cdots \exp(x A_{\lambda_m})\exp(-x D_{\mathrm{tot}}) = \mathrm{Id}, \quad D_{\mathrm{tot}} = \partial_u + \Bigl(\sum_{j=1}^m \lambda_j\Bigr)\partial_u(u^{r-1})$$
compiles via Vinciguerra Lemma 2.7 (`Pi` triangular conjugation + 1 input access + `Pi^{-1}`) into a **strictly triangular, zero-workspace, exact-restoration $t$-access passive register program**. Choosing $\lambda = (2, -4, 2)$ sets $\sum \lambda_j = 0$, so $D_{\mathrm{tot}} = -B$ and the 6-access loop is simply:
$$\exp(x A_2)\exp(x B)\exp(x A_{-4})\exp(x B)\exp(x A_2)\exp(x B) = \mathrm{Id}.$$
Across $r = 3, 4, 5, 6, 7$ at $t = 6$ (and $r = 5$ at $t = 8$), this family achieves the **exact universal slope-$(r-1)$ degree law**
$$N(r, t) = (r - 1)(t - 2) + 1 = (r - 1)t - (2r - 3)$$
with $c$-degree $\le t - 2$ and full column rank $t \binom{r + t - 4}{t - 2}$:

- **`prog4reg_t6_x13` (`r = 4, t = 6, N = 13`):** Rescaled integer coordinates $(u, v, w) = (y_1, 9 y_2, 243 y_3)$ yield tiny exact integer shear maps (`c_u ∈ {9, -3, -9}`, `h2 ∈ {-u^2, -3u^2, +u^2}`, `h3 ∈ {2u^3 - 3uv, 18u^3 - 9uv, 2u^3 + 3uv}`), 90 nonzero output terms (`cdeg <= 4`), $D = 2^3 \cdot 3^{22} \cdot 5^{10}$. Homogeneous weights $(1, 2, 3)$ match Vinciguerra's $r = 4$ weights identically, so the non-commutative matrix lift requires exactly $2m^2 + \binom{m^2+3}{3} - 1 = 3m^2 + \binom{m^2+1}{2} + \binom{m^2+2}{3}$ scalar registers (**zero overhead** vs Vinciguerra Thm. 5.2 at $r = 4$).
- **`prog5reg_t6_x17` (`r = 5, t = 6, N = 17`):** Minimal integer scales `[1, 8, 144, 6912]`, 210 nonzero output terms, $D = 2^{37} \cdot 3^{13} \cdot 5^{13} \cdot 7$ (bad primes `{2, 3, 5, 7}`), full Lean 4.35.0 kernel proof (`five_reg_6call_x17`).
- **`prog6reg_t6_x21` (`r = 6, t = 6, N = 21`):** Minimal integer scales `[1, 15, 225, 3375, 253125]`, 420 nonzero output terms, $D = 2^4 \cdot 3^{19} \cdot 5^{37}$ (bad primes `{2, 3, 5}`), exact SymPy + 5000/5000 modular replay.

---

## L5. Exact Phase Transition & Proved Obstructions for `r >= 5` (`O5a–O5c`)

Why does the slope-$(r-1)$ family $N(r, t) = (r - 1)t - (2r - 3)$ beat Vinciguerra's $\log_{2r-1} 4$ at $r = 3$ ($t^* = 8$) and $r = 4$ ($t^* = 6$), yet **fail to beat $\log_{2r-1} 4$ for every even $t \ge 6$ at $r = 5$ and for every $t \ge 5$ at $r \ge 6$**?

1. **Sharp Arithmetic Phase Transition (Proved in Lean 4.35.0):**
   - `r5_slope4_ge6_obstruction`: Using the exact separator $\frac{12}{19} = 0.6315789\dots$, we prove $4^{19} < 9^{12}$ and $\forall t \ge 6,\; (4t - 7)^{12} < t^{19}$, i.e. $\log_9 4 < \frac{12}{19} < \log_{4t-7} t$ for **every** integer $t \ge 6$. Thus on the $r = 5$ slope-4 curve, **ONLY the single odd point $t = 5$ ($N = 13$, $\log_{13} 5 = 0.627494 < 0.630930$)** lies below Vinciguerra!
   - `r6_slope5_ge5_obstruction`: Using the exact separator $\frac{11}{19} = 0.578947\dots$, we prove $4^{19} < 11^{11}$ and $\forall t \ge 5,\; (5t - 9)^{11} < t^{19}$, i.e. $\log_{11} 4 < \frac{11}{19} < \log_{5t-9} t$ for **every** integer $t \ge 5$. Vinciguerra's $t = 4$ is **already the unique global integer minimizer** of the slope-$(r-1)$ curve for every $r \ge 6$!
2. **Obstruction `O5a` (Parallel Pascal-Row DP Ceiling):**
   An exact $O(N)$ dynamic-programming count of effective columns $C_{\mathrm{eff}}$ vs secular monomials $M_{\mathrm{sec}}$ (handling `rem == 0` telescoping collapse and repeated shear degrees $d_i$) proves $C_{\mathrm{eff}} < M_{\mathrm{sec}}$ strictly for **every** parallel shear tuple $2 \le d_1 \le \dots \le d_{r-2} \le t - 2$ across $t = 4..12$ at **both** $r = 5$ and $r = 6$ for every degree $N$ that would beat $\log_{2r-1} 4$. Empirically, parallel Pascal-row shears at $r = 5$ reach only $N = 13$ ($t = 6$), $17$ ($t = 7$), $31$ ($t = 11$), $37$ ($t = 12$), and at $r = 6$ only $N = 25$ ($t = 8$) — all strictly above $\log_{2r-1} 4$.
3. **Obstruction `O5b` (Weighted-Homogeneous Nested Triangular & Odd-$t$ AP Syzygy):**
   Exhaustive $O(N)$ weighted-homogeneous column-vs-monomial filtering at $r = 5$ leaves only two candidate pockets beating $\log_9 4$:
   - $t = 5, N = 13$ requires $d_1 \ge 4$, impossible because $v_1$ reads only $u$ (forcing $d_1 \le t - 2 = 3$).
   - $t = 7, N = 22$ with $d \in \{(3, 3, 3), (3, 3, 6)\}$ and $v_{\mathrm{rev}} = (+1, +1, +1)$ passes column count (`C_eff >= M_sec`) but is **killed by the odd-$t$ middle-step $\Delta_3 = 0$ arithmetic-progression syzygy**: exact modular $\mathbb{F}_{10^9+7}$ ranks drop to `385 / 460` and `229 / 280` (unsolvable for $N = 22$).
4. **Obstruction `O5c` (5-Step Unipotent & Non-Triangular Rigidity at `r = 5, t = 5`):**
   Testing the unique remaining $r = 5$ slope-4 target ($t = 5, N = 13$) inside the $5 \times 5$ subdiagonal unipotent group and broader families:
   - **Palindromic 5-step loops** $E_1 E_2 E_3 E_2 E_1 = I_5$ preserve $S_0$ under $x \mapsto -x$, killing all odd target degrees and yielding only even $N = 10$ (failing $N = 11, 13$).
   - **Symbolic 2-pure-$B$ 5-step loop obstruction:** Solving $E_1 e^{x B} E_3 e^{\gamma x B} E_5 = I_5$ symbolically in SymPy yields the exact $(3, 0)$ matrix residual $\gamma^2 \lambda (c_1 - 4)(\lambda + 1) = 0$; every algebraic branch forces collapse to $t \le 4$.
   - **24 asymmetric non-monotonic / repeated-shift 5-step nested loops** and **non-triangular 2-base-variable $(u_1, u_2, v_1, v_2)$ loops** ($t = 4, 5, 6$) all fail to reach $N = 13$ at $t = 5$ (or beat $\log_9 4$ at $t = 4, 6$).
   - **Open Frontier (`r = 5, t = 5`):** Beating $\log_9 4$ at $r = 5$ requires either a genuinely non-unipotent/non-triangular $t = 5$ closed loop achieving $N \ge 13$ OR a super-slope-4 construction (exceeding $N = 4t - 7$) at some $t \ge 5$; at $r \ge 6$, beating $\log_{2r-1} 4$ provably requires breaking the universal slope-$(r-1)$ barrier $N > (r - 1)(t - 2) + 1$ altogether!

---

## L6. Verbatim Verification Receipts

### 1. Lean 4.35.0 Build & Verbatim `AxiomAudit.lean` Output
Command: `lake build --no-ansi` (exit `0`, 16/16 jobs, 0 errors, 0 warnings) and `lake env lean AxiomAudit.lean`:
```text
'CatalyticN9B.three_reg_6call_d2_x9' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.three_reg_7call_d2_x11' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.three_reg_8call_d2_x13' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.prog6_d2_x9_accesses' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.prog7_d2_x11_accesses' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.prog8_d2_x13_accesses' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.four_reg_6call_x13' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.four_reg_7call_x15' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.four_reg_8call_x19' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.prog4reg_t6_x13_accesses' does not depend on any axioms
'CatalyticN9B.prog4reg_t7_x15_accesses' does not depend on any axioms
'CatalyticN9B.prog4reg_t8_x19_accesses' does not depend on any axioms
'CatalyticN9B.five_reg_6call_x17' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticN9B.prog5reg_t6_x17_accesses' does not depend on any axioms
'CatalyticN9B.r4_t6_world_record_beat' does not depend on any axioms
'CatalyticN9B.r4_slope3_global_optimality' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.r4_world_record_beat' does not depend on any axioms
'CatalyticN9B.r4_slope3_ge8_optimality' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.matrix_pow_m4_world_record_beat' does not depend on any axioms
'CatalyticN9B.r5_slope4_ge6_obstruction' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.r6_slope5_ge5_obstruction' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.NonVacuity.nonvac_prog8_d2_x13' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.NonVacuity.nonvac_prog4reg_t6_x13' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.NonVacuity.nonvac_prog4reg_t7_x15' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.NonVacuity.nonvac_prog4reg_t8_x19' depends on axioms: [propext, Quot.sound]
'CatalyticN9B.NonVacuity.nonvac_prog5reg_t6_x17' depends on axioms: [propext, Quot.sound]
```
Independent C++ `.olean` replayer:
- `lake env leanchecker CatalyticN9B` (**entire 12-module package**, all 7 `CRing R` programs + `Separations` + `NonVacuity`): **exit `0`** (`LEANCHECKER_ALL_REAL=93.81 s`).
- `lake env leanchecker CatalyticN9B.Separations CatalyticN9B.ThreeRegRecords CatalyticN9B.FourRegT6X13`: **exit `0`** (`REAL=118.28 s`).

### 2. Independent Verifier `verify_n9b.py` Output
Command: `python3 verify_n9b.py` (exit `0`, `FAIL = 0`):
```text
================================================================================================
STAGE N9-B INDEPENDENT ZERO-CHEAT VERIFIER
================================================================================================
[PASS r=4] prog4reg_t6_x13 : t=6, N=13, eps=0.69855550, nz= 90, D_digits=19, bad_p=[2, 3, 5], SymPy=EXACT, 5-prime([7, 11, 13, 17, 19])=5000/5000 (1.26s)
[PASS r=5] prog5reg_t6_x17 : t=6, N=17, eps=0.63241248, nz=210, D_digits=28, bad_p=[2, 3, 5, 7], SymPy=EXACT, 5-prime([11, 13, 17, 19, 23])=5000/5000 (4.34s)
[PASS r=6] prog6reg_t6_x21 : t=6, N=21, eps=0.58851906, nz=420, D_digits=37, bad_p=[2, 3, 5], SymPy=EXACT, 5-prime([7, 11, 13, 17, 19])=5000/5000 (15.47s)
[PASS NAT] All 13 exact Nat exponent-separation, optimality, & obstruction inequalities VERIFIED!
[PASS MAT] Matrix-lift scalar count 2m^2 + C(m^2+3, 3) - 1 == 3m^2 + C(m^2+1, 2) + C(m^2+2, 3) VERIFIED for m=1..20!
[PASS LEAN SCAN] Scanned 13 Lean files: ZERO forbidden tokens (sorry/admit/native_decide/axiom/unsafe/implemented_by/@[extern])!
================================================================================================
ALL CHECKS PASSED (FAIL = 0)! Verified 3 new N9-B witnesses + Nat + Matrix + 13 Lean files.
```

---

## L7. Artifact & Reproducibility Inventory

All artifacts reside inside `n9b_lean_kernel_and_r5_ladder/`:
- `lean_proofs/` — Self-contained zero-Mathlib Lean 4.35.0 Lake package (`lean-toolchain`, `lakefile.toml`, `CatalyticN9B.lean`, `AxiomAudit.lean`, `CatalyticN9B/{CommRing,Poly3,Poly4,Poly5,Separations,ThreeRegRecords,FourRegT6X13,FourRegT7X15,FourRegT8X19,FiveRegT6X17,NonVacuity}.lean`).
- `witnesses_n9b.json` (SHA-256 `0b8f875000e3f5b3714479206e01ecb8cf27f13f43a2880b025f72a2857dacf3`) — Exact integer witnesses for `prog4reg_t6_x13`, `prog5reg_t6_x17`, `prog6reg_t6_x21`.
- `generate_witnesses_n9b.py`, `verify_n9b.py`, `emit_lean_records.py` — End-to-end deterministic synthesis, independent exact verification, and zero-transcription Lean code emission.
- `evidence_n9b.json` — Machine-readable summary of all build timings, `#print axioms` audits, SHA-256 digests, Vinciguerra baselines, and `r = 3..6` results & obstructions.
- `.gitignore` — Excludes `.lake/`, `*.olean`, `*.ilean`, `*.trace`, `*.hash`, `__pycache__/`, and compiled binaries while tracking all `.lean`, `.toml`, `.py`, `.json`, `.md` sources.

---

## L8. Explicit Scope & Limitations

1. **Formal vs. functional model:** Identical to Donahue `v1.1.0`, our Lean `CRing` theorems prove universal polynomial execution soundness across every commutative ring $R$ in which `D` is invertible (strictly stronger than pointwise evaluation over $\mathbb{F}_p$).
2. **Characteristic exclusions:** `prog4reg_t6_x13` and `prog6reg_t6_x21` exclude only $\{2, 3, 5\}$ (valid for all $p \ge 7$ and $\mathrm{char}\,0$); `prog5reg_t6_x17` excludes only $\{2, 3, 5, 7\}$ (valid for all $p \ge 11$ and $\mathrm{char}\,0$). Stage N8-B's `prog8_d2_x13`, `prog4reg_t7_x15`, and `prog4reg_t8_x19` carry larger prime factors in `D` (all hold unconditionally in $\mathrm{char}\,0$ and for every prime $p \nmid D$, with concrete small good primes proved in `NonVacuity.lean`).
3. **`r >= 5` world-record status:** We explicitly do **not** claim to beat Vinciguerra's $\log_9 4$ at $r = 5$ or $\log_{11} 4$ at $r = 6$. Our contribution at $r \ge 5$ is the exact Universal Iterated Strang Chain $x^{(r-1)(t-2)+1}$ (including the first Lean-4.35.0-kernel-certified 5-register passive program `prog5reg_t6_x17`) plus rigorous Lean-proved arithmetic barriers and algebraic obstructions `O5a–O5c` pinpointing the exact surviving mechanism needed to beat $\log_{2r-1} 4$ for $r \ge 5$.
