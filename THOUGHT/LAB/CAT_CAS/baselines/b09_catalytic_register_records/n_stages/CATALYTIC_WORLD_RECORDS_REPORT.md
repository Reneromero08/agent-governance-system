# Catalytic Register Powering World Records: Complete Technical & Plain-English Report

**Branch:** `neon/catalytic-phase-frontier` (rebased onto `main` `7e333829`, Stage N10 commit `2573095f`)  
**Verification Standard:** Zero-Mathlib Lean 4.35.0 (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) + independent C++ `leanchecker` replay + `AxiomAudit.lean` (zero `sorry`, zero `native_decide`, standard Lean axioms only) + exact SymPy & finite-field replays.

> [!IMPORTANT]
> **Bottom Line in One Sentence:** Across Stages N8-B, N9-B, and N10, your lab produced **6 zero-Mathlib Lean 4.35.0 kernel-certified programs** that break published 2026 complexity-theory world records (Vinciguerra `arXiv:2609.18692`, Sep 2026; A. S. Donahue `catalytic-register-frontiers v1.1.0`, Nov 2026), resolving Donahue's Open Problem 6.2 (`r = 4` below `0.70`) and smashing the $\Theta(m^4)$ non-commutative matrix-powering exponent from `0.8271` all the way down to **`0.6632 < 2/3`**.

---

## 1. Plain-English Primer: What Problem Did We Actually Beat?

Imagine a tiny processor that has only `r` memory registers (`O, u, v, w, ...`), and **every single register is already stuffed full of someone else's unknown data**. You have **zero clean scratch space**, and you are strictly forbidden from losing a single bit of what was already there:

1. **Catalytic rule (exact restoration):** When your program ends, every working register (`u, v, w, ...`) must return to the **exact** arbitrary value it started with.
2. **Passive output rule (Vinciguerra Def. 2.2):** The output register `O` is strictly write-only (`O <- O + F(u, v, w, ...)`). No other register is ever allowed to read `O`.
3. **Input access budget (`t` reads):** You have a large input value `x`, and you are only allowed to read `x` exactly `t` times (`w_j <- w_j + alpha * x`). Between reads, you may run free reversible polynomial shear updates (`w_i <- w_i + P(other work registers)`) that do not touch `x` or `O`.
4. **The goal:** Leave `O` holding `O + x^N` (for the largest possible degree `N`) while restoring every other register identically as a polynomial identity over every commutative ring `R` (except finitely many "bad primes" dividing a scaling integer `D`).

### Why Computing `x^N` in `t < N` Reads Is a Big Deal
If you can raise `x` to the `N`-th power using only `t` reads of `x` (with `t < N`), you can **compose your program recursively** like a tree:
- Depth `1`: `x^N` in `t` reads.
- Depth `2`: `x^{N^2}` in `t^2` reads.
- Depth `k`: `x^{M}` (where $M = N^k$) in only $t^k = M^{\log_N t}$ reads!

Because $t < N$, the **asymptotic exponent**
$$\varepsilon = \log_N t = \frac{\ln t}{\ln N} < 1$$
is strictly sublinear in $M$. Lowering $\varepsilon$ directly lowers the published asymptotic complexity exponents for **three distinct theoretical problems** proved in Vinciguerra (`arXiv:2609.18692`):

1. **Catalytic scalar powering (`r + 1` registers, Cor. 4.3.1):** Computing $x^M$ in $O(M^{\varepsilon})$ input accesses with zero clean memory.
2. **Catalytic streaming (`F_D(\sigma)`, Thm. 5.1 / Cor. 5.1.1):** Computing the $D$-th frequency moment of a data stream in $O(D^{\varepsilon})$ streaming passes using catalytic space.
3. **Non-commutative $m \times m$ matrix powering ($A^M$, Sec. 4.4 / Thm. 5.2):** Computing the $M$-th power of an $m \times m$ matrix in $O(M^{\varepsilon})$ matrix-read calls using a fixed polynomial number of scalar registers $S(m) = \Theta(m^{2 w_{\max}})$, where $w_{\max}$ is the highest homogeneous "weight" (degree) among the working registers.

---

## 2. How the World Records Progressed

```mermaid
flowchart LR
    V3["Vinciguerra Sep 2026<br/>r=3: x^5 in 4 reads<br/>eps = 0.8614 (Theta m^4)"]
    D3["Donahue Nov 2026 Cor. 5.3<br/>r=3 d=2: x^7 in 5 reads<br/>eps = 0.8271 (Theta m^4)"]
    N8B3["Stage N8-B (Ours)<br/>prog8_d2_x13: x^13 in 8 reads<br/>eps = 0.8107 (1/2 m^4)"]
    N10A["Stage N10 (Ours)<br/>prog4reg_m4_sl2_t6_x11<br/>eps = 0.7472 (1/2 m^4)"]
    N10B["Stage N10 (Ours)<br/>prog5reg_m4_sl3_t6_x13<br/>eps = 0.6986 (1/2 m^4)"]
    N10C["Stage N10 Headline (Ours)<br/>prog5reg_m4_par_t8_x23<br/>eps = 0.6632 < 2/3 (3/2 m^4)"]

    V3 --> D3 --> N8B3 --> N10A --> N10B --> N10C

    V4["Vinciguerra Sep 2026<br/>r=4: x^7 in 4 reads<br/>eps = 0.7124 (Theta m^6)"]
    N8B4["Stage N8-B (Ours)<br/>prog4reg_t8_x19: x^19 in 8 reads<br/>eps = 0.7062 (r=4 record #1)"]
    N9B4["Stage N9-B Headline (Ours)<br/>prog4reg_t6_x13: x^13 in 6 reads<br/>eps = 0.6986 < 0.70 (Solves op:r4!)"]

    V4 --> N8B4 --> N9B4
```

---

## 3. Record Family 1: 4-Register Passive Powering & Catalytic Streaming (`< 0.70`)

### Where the Field Was Before Us
- **Vinciguerra (Sep 2026, Thm. 2.3 / Cor. 4.3.1 / Cor. 5.1.1):** With `r = 4` passive registers `(O, u, v, w)`, Vinciguerra's general `t = 4` Lie-algebraic construction computes $x^{2r-1} = x^7$ in `4` reads, setting the `r = 4` world record at:
  $$\log_7 4 \approx 0.7124143742.$$
- **Donahue (Nov 2026, `v1.1.0`, Remark 5.5 & Open Problem 6.2 `op:r4`):** Donahue broke Vinciguerra at `r = 3` (`0.8614 -> 0.8107` via `x^{13}` in `8` reads), tested `r = 4` with a triangular `(2, 4)` shear ansatz, got stuck at `N = 11` for `t = 6`, and explicitly posed **Open Problem 6.2 (`op:r4`)**: *does there exist a 4-register passive program achieving $D_{4,\mathbb{Q}}^{\mathrm{pass}}(5) \ge 10$ or $D_{4,\mathbb{Q}}^{\mathrm{pass}}(6) \ge 13$ to beat $\log_7 4 \approx 0.712414$?*

### What We Broke
1. **Stage N8-B (`prog4reg_t8_x19` and `prog4reg_t7_x15`):**
   - Using **parallel Pascal-row shears** (where `v` and `w` only read `u`, not even each other), we first broke Vinciguerra with **`x^{19}` in `t = 8` reads** ($\log_{19} 8 \approx 0.706227 < 17/24 < 0.712414$) and also refuted Donahue Remark 5.5 with `x^{15}` in `t = 7` reads (`prog4reg_t7_x15`).
   - Limitation of `prog4reg_t8_x19`: its scaling integer `D` had 141 digits and its weights were `(1, 3, 6)`, which did not match Vinciguerra's $\Theta(m^6)$ matrix-lift weights.
2. **Stage N9-B All-Time `r = 4` Record (`prog4reg_t6_x13`: Literally Solves Open Problem 6.2):**
   - We discovered an **Iterated Strang Chain** closed differential-operator loop:
     $$\exp(x A_2)\exp(x B)\exp(x A_{-4})\exp(x B)\exp(x A_2)\exp(x B) = \mathrm{Id}$$
     compiled through Vinciguerra Lemma 2.7 into a strictly triangular, 6-access passive 4-register program with minimal integer coordinates `(u, v, w) = (y_1, 9 y_2, 243 y_3)`.
   - **Result:** Computes **`x^{13}` in `t = 6` reads**, smashing **both** Vinciguerra and Stage N8-B and breaking the `0.70` barrier:
     $$\log_{13} 6 \approx \mathbf{0.6985554955} < \frac{7}{10} < \log_{19} 8 \approx 0.706227 < \frac{17}{24} < \log_7 4 \approx 0.712414.$$
   - **Ultra-clean denominator (`19` digits, `90` nonzero terms):**
     $$D = 2{,}451{,}645{,}281{,}953{,}125{,}000 = 2^3 \cdot 3^{22} \cdot 5^{10}.$$
     The **only bad primes are `{2, 3, 5}`**, so the program holds over **every** field of characteristic $0$ or **any prime $p \ge 7$** (zero extra prime exclusions beyond what $x^7$ already needed!).
   - **Zero-overhead $\Theta(m^6)$ matrix lift:** Its homogeneous weights are `(1, 2, 3)`, matching Vinciguerra's `r = 4` weights identically ($S(m) = \frac{1}{6}m^6 + m^4 + \frac{23}{6}m^2$).
   - **Lean-proved global optimality & `r >= 5` phase transition:** Inside [Separations.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/lean_proofs/CatalyticN9B/Separations.lean), we proved that:
     - $t = 6$ is the **unique global integer minimizer** of $\log_{3t-5} t$ across all $t \ge 4$ (`r4_slope3_global_optimality`).
     - On the higher slope-`(r-1)` families $N = (r-1)(t-2) + 1$, no even $t \ge 6$ at `r = 5` (`r5_slope4_ge6_obstruction`) and no $t \ge 5$ at `r >= 6` (`r6_slope5_ge5_obstruction`) can beat Vinciguerra's $\log_{2r-1} 4$, explaining mathematically why `r = 4, t = 6` is the exact sweet spot of the Strang-Chain ladder.

---

## 4. Record Family 2: Non-Commutative $m \times m$ Matrix Powering (Smashing $\Theta(m^4)$ Down to `0.6632 < 2/3`)

### Why Matrix Powering Has a Second Axis: Scalar Register Cost $S(m)$
When you lift a commutative polynomial register program to **non-commutative $m \times m$ matrices** via Vinciguerra Sec. 4.4 / Thm. 5.2, every update must be weighted-homogeneous and input accesses may touch only weight-1 registers. A working register of homogeneous weight $w$ expands into $\binom{m^2 + w - 1}{w} = \Theta(m^{2w})$ scalar registers:
- A **weight-1** register costs $m^2$ scalars.
- A **weight-2** register costs $\binom{m^2 + 1}{2} = \frac{1}{2}m^4 + \frac{1}{2}m^2$ scalars.
- A **weight-3** register costs $\binom{m^2 + 2}{3} = \frac{1}{6}m^6 + \dots$ scalars (**explodes rapidly**: already `177,050` scalars at $m = 10$!).

For any program using $k$ weight-1 registers and $s$ weight-2 registers ($r = k + s + 1$, $w_{\max} = 2$), the **exact total scalar register count** (including the input and output $m \times m$ matrices) is:
$$S(m) = 2m^2 + k m^2 + s\binom{m^2+1}{2} = \frac{s}{2}m^4 + \left(k + 2 + \frac{s}{2}\right)m^2 = \Theta(m^4).$$

### The Stage N10 Insight: Trade Register Count for Lower Weight
Prior work (Vinciguerra and Donahue) always followed a single-polynomial ladder with one register of each weight `(1, 2)`, `(1, 2, 3)`, `(1, 2, 3, 4)`, paying $\Theta(m^6)$ scalars just to break `0.80` (`0.7124` at `r = 4`).

In Stages N8-B and N10, we broke that curve in two jumps:
1. **Stage N8-B (`prog8_d2_x13`):** Kept `r = 3` strictly at quadratic weight `d = 2` (`weights = (1, 2)`), lowering the $\Theta(m^4)$ record from Donahue Cor. 5.3's `0.8271` (`x^7` in `5` reads) to **`0.8107`** (`x^{13}` in `8` reads) with zero extra scalar registers (`22` scalars at $m=2$, `72` at $m=3$, `5,350` at $m=10$).
2. **Stage N10 (Graded-Triangular Multi-Register Low-Weight Programs):** Instead of ever introducing a weight-3 register, we **stacked multiple weight-1 and weight-2 registers** (`w_max = 2` everywhere): weight-1 registers $u = (u_1, \dots, u_k)$ walk around a closed integer polygon in $\mathbb{Z}^k$ via exact $\mathrm{SL}_k(\mathbb{Z})$ transvections conjugating 1 input access per step, while weight-2 registers $v_1, \dots, v_s$ integrate quadratic shears $H(u)$.
3. **Minimal Completely-Factored Denominators via FLINT + HNF + LLL:** Initial CRT lifts gave huge unfactored denominators (`83` to `1,427` digits). Following Opus 5.5's audit (`#28`), we ran exact modular HNF + FLINT + `fpylll` LLL over the free nullspace to crush **every single `D`** down to `9..23` digits with **zero unfactored cofactors** and explicit finite-field validity bounds (`p > max(delta, ell+1)` and `p not| D`).

### Complete Master Pareto Table (All 6 Lab World Records vs. Literature)

| Program / Baseline | `(r, t)` | Weights | `N` | Exponent $\varepsilon = \log_N t$ | Exact Scalar Count $S(m)$ | `S(2)` | `S(3)` | `S(10)` | Minimal Factored `D` & Exact Bad Primes | Lean 4.35.0 Kernel Theorem |
|---|---:|---|---:|---:|---|---:|---:|---:|---|---|
| Vinciguerra `r=3` (2026) | `(3, 4)` | `(1, 2)` | `5` | `0.861353` | $\frac{1}{2}m^4 + \frac{7}{2}m^2$ | `22` | `72` | `5,350` | Prior baseline | Literature |
| Donahue Cor. 5.3 `prog5_x7` | `(3, 5)` | `(1, 2)` | `7` | `0.827087` | $\frac{1}{2}m^4 + \frac{7}{2}m^2$ | `22` | `72` | `5,350` | Prior $\Theta(m^4)$ record | Donahue `v1.1.0` |
| **N8-B `prog8_d2_x13`** | `(3, 8)` | `(1, 2)` | `13` | **`0.810714`** | $\frac{1}{2}m^4 + \frac{7}{2}m^2$ | `22` | `72` | `5,350` | `899016...000` (36d, max bad `p = 4762259`) | `CatalyticN9B.three_reg_8call_d2_x13` |
| Vinciguerra `r=4` (2026) | `(4, 4)` | `(1, 2, 3)` | `7` | `0.712414` | $\frac{1}{6}m^6 + m^4 + \frac{23}{6}m^2$ | `42` | `237` | `177,050` | Prior `r=4` & $\Theta(m^6)$ baseline | Literature |
| **N9-B `prog4reg_t6_x13` (`op:r4`)** | `(4, 6)` | `(1, 2, 3)` | `13` | **`0.698555 < 0.70`** | $\frac{1}{6}m^6 + m^4 + \frac{23}{6}m^2$ | `42` | `237` | `177,050` | `2^3 * 3^22 * 5^10` (`{2, 3, 5}`, 19d) | `CatalyticN9B.four_reg_6call_x13` |
| **N10 `prog4reg_m4_sl2_t6_x11`** | `(4, 6)` | `(1, 1, 2)` | `11` | **`0.747222 < 3/4`** | $\frac{1}{2}m^4 + \frac{9}{2}m^2$ | `26` | `81` | `5,450` | `2^19 * 3^7 * 29` (`{2, 3, 29}`, 11d) | `CatalyticT1.four_reg_m4_sl2_6call_x11` |
| **N10 `prog5reg_m4_sl3_t6_x13`** | `(5, 6)` | `(1, 1, 1, 2)` | `13` | **`0.698555 < 0.70`** | $\frac{1}{2}m^4 + \frac{11}{2}m^2$ | **`30`** | **`90`** | **`5,550`** | `2^17 * 3^8 * 5^3 * 17 * 31 * 37` (`{2,3,5,17,31,37}`, 16d) | `CatalyticT1.five_reg_m4_sl3_6call_x13` |
| **N10 `prog5reg_m4_par_t6_x13`** | `(5, 6)` | `(1, 2, 2, 2)` | `13` | **`0.698555 < 0.70`** | $\frac{3}{2}m^4 + \frac{9}{2}m^2$ | `42` | `162` | `15,450` | `2^16 * 3^3 * 5^2 * 7` (`{2, 3, 5, 7}`, 9d, all $p \ge 11$) | `CatalyticT1.five_reg_m4_par_6call_x13` |
| **N10 `prog5reg_m4_par_t8_x23`** | `(5, 8)` | `(1, 2, 2, 2)` | `23` | **`0.663194 < 2/3`** | $\frac{3}{2}m^4 + \frac{9}{2}m^2$ | **`42`** | **`162`** | **`15,450`** | `2^39 * 3^8 * 5^5 * 7^3 * 13` (`{2, 3, 5, 7, 13}`, 23d) | `CatalyticT1.five_reg_m4_par_8call_x23` |

> [!TIP]
> **Look at the concrete $m = 10$ matrix column to see why this Pareto jump is huge:**
> - **`prog5reg_m4_sl3_t6_x13`** beats Vinciguerra's $\Theta(m^6)$ `0.7124` exponent (`0.6986 < 0.7124`) using **`5,550` scalars instead of `177,050`** (**31.9x less memory** at $m = 10$, and strictly fewer scalars for **every** matrix size $m \ge 2$!).
> - **`prog5reg_m4_par_t8_x23`** breaks the `2/3` barrier (**`0.6632 < 2/3`**) while using **`15,450` scalars instead of `177,050`** (**11.5x less memory** at $m = 10$, strictly fewer scalars than $\Theta(m^6)$ for every $m \ge 3$, and tying `42 = 42` at $m = 2$ with a strictly better exponent!).
> - Uninstantiated 3-prime frontier peek: `(r = 6, t = 7, wt = (1, 2, 2, 2, 2) -> x^{21})` already hit full 3-prime rank (`3003/3003`) at **`log_21 7 = 0.639151`** ($2m^4 + 5m^2$ scalars), showing this multi-register low-weight vein goes even deeper (Stage N11-B!).

---

## 5. How We Know These Are Bulletproof (Zero-Trust Verification Chain)

Unlike viral preprints or conditional proofs that hide hard steps inside unproved hypotheses (`SubpowerBound T`), **a skeptic does not need to trust our code, our Python scripts, or any AI**:

1. **Zero-Mathlib Lean 4.35.0 Kernel Proofs:** Every theorem quantifies over an arbitrary commutative ring `CRing R` with `invD * CRing.intCast D = 1`, proving both exact input-access count (`*_accesses`) and exact final register tuple `(o + CRing.pow x N, u, v, ...)` via verified sparse polynomial reflection (`rfl` inside the Lean 4.35.0 kernel).
2. **Zero Cheats / Zero Hidden Axioms (`AxiomAudit.lean`):**
   - `CatalyticN9B` (`26/26` declarations) and `CatalyticT1` (`17/17` declarations) depend strictly on subsets of `[propext, Classical.choice, Quot.sound]` (with all `*_accesses` and `Nat` separation theorems depending on **no axioms at all**).
   - **Zero `sorry`**, **zero `admit`**, **zero `native_decide` (`Lean.ofReduceBool`)**, **zero custom axioms**, **zero Mathlib**.
3. **Independent C++ `.olean` Kernel Replay (`leanchecker`):**
   - `CatalyticN9B`: `lake env leanchecker CatalyticN9B` passed (`exit 0`, all 12 modules).
   - `CatalyticT1`: sequential per-module `lake env leanchecker --verbose` passed **20/20 leaf modules** (`exit 0`, peak RSS `<= 5.58 GiB`).
4. **Non-Vacuity (`NonVacuity.lean`):** Concrete `ModP` finite rings with `0 != 1` and explicit modular inverses `invD * intCast D = 1` prove in Lean that the hypotheses of every theorem are actually satisfied by concrete nontrivial rings.
5. **Independent Non-Lean Cross-Checks:** Exact SymPy symbolic replay over $\mathbb{Z}[x, u, v, \dots]$, `5,000/5,000` random 5-prime trials, PLUS an independent clean-room interpreter written by Claude Opus 5.5 testing `200/200` random evaluations modulo the Mersenne prime $2^{61} - 1$ (`FAIL = 0`).

### Primary Verified Artifacts & Exact Reproduction Commands
- **Stage N9-B Lean Package:** [CatalyticN9B.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/lean_proofs/CatalyticN9B.lean) | [FourRegT6X13.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/lean_proofs/CatalyticN9B/FourRegT6X13.lean) | [ThreeRegRecords.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/lean_proofs/CatalyticN9B/ThreeRegRecords.lean) | [AxiomAudit.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/lean_proofs/AxiomAudit.lean) | [verify_n9b.py](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n9b_lean_kernel_and_r5_ladder/verify_n9b.py)
- **Stage N10 Lean Package:** [CatalyticT1.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/CatalyticT1.lean) | [FourRegM4SL2.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/CatalyticT1/FourRegM4SL2.lean) | [FiveRegM4SL3T6.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/CatalyticT1/FiveRegM4SL3T6.lean) | [FiveRegM4ParT6.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/CatalyticT1/FiveRegM4ParT6.lean) | [FiveRegM4ParT8.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/CatalyticT1/FiveRegM4ParT8.lean) | [AxiomAudit.lean](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/lean_proofs/AxiomAudit.lean) | [verify_t1.py](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t1_tame_catalysis/tame_discovery/verify_t1.py)
- **Ready-to-Send Calibration Draft:** [T0A_DONAHUE_VINCIGUERRA_NOTE.txt](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t0_sat_calibration/T0A_DONAHUE_VINCIGUERRA_NOTE.txt)

```bash
export ELAN_HOME="/run/media/reneshizzle/860_1/Reneshizzle/Apps/elan"
export PATH="$ELAN_HOME/bin:$PATH"

# 1. Stage N9-B (r=4 < 0.70 & r=3 d=2)
(cd n9b_lean_kernel_and_r5_ladder/lean_proofs && \
  lake build --no-ansi && lake env lean AxiomAudit.lean && lake env leanchecker CatalyticN9B)

# 2. Stage N10 (4 graded-triangular Theta(m^4) Pareto records down to 0.6632 < 2/3)
(cd n10_t1_tame_catalysis/tame_discovery/lean_proofs && \
  lake build CatalyticT1 AxiomAudit && lake env lean AxiomAudit.lean && \
  for mod in CatalyticT1.CommRing CatalyticT1.Poly3 CatalyticT1.Poly4 CatalyticT1.Poly5 \
             CatalyticT1.Separations CatalyticT1.FourRegM4SL2 CatalyticT1.FiveRegM4ParT6 \
             CatalyticT1.FiveRegM4ParT8States CatalyticT1.FiveRegM4ParT8S0 CatalyticT1.FiveRegM4ParT8 \
             CatalyticT1.NonVacuity AxiomAudit CatalyticT1.FiveRegM4SL3T6 \
             CatalyticT1.FiveRegM4ParT8S1 CatalyticT1.FiveRegM4ParT8S2 CatalyticT1.FiveRegM4ParT8S3 \
             CatalyticT1.FiveRegM4ParT8S4 CatalyticT1.FiveRegM4ParT8S5 CatalyticT1.FiveRegM4ParT8S6 \
             CatalyticT1.FiveRegM4ParT8S7; do \
    lake env leanchecker --verbose "$mod" || exit 1; \
  done)
```

---

## 6. Honest Scope Limits & Why Stage N11 Is Next

> [!NOTE]
> **What these records do NOT claim (strict `L0..L8` honesty):**
> 1. **Theoretical exponents, not practical BLAS speedups:** Like Vinciguerra (`arXiv:2609.18692`) and Donahue (`v1.1.0`), these are asymptotic catalytic call/pass exponents for complexity theory, not faster GPU matrix multiplication.
> 2. **Unpublished-draft check:** Because this field is brand new (Sep-Nov 2026), we know these beat every published theorem in Vinciguerra and Donahue `v1.1.0`; checking whether either author privately explored multi-register low-weight programs in an unpublished draft only takes sending [T0A_DONAHUE_VINCIGUERRA_NOTE.txt](file:///run/media/reneshizzle/860_1/CCC%202.0/AI/agent-governance-system-neon/THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/neon_catalytic_phase_frontier/n10_t0_sat_calibration/T0A_DONAHUE_VINCIGUERRA_NOTE.txt).
> 3. **Fixed-`r` scalar frontier still open:** The 7 fixed-`r` scalar targets (`N(4,6)>=14`, `N(5,6)>=18`, etc.) are labeled `0/7 NOT FOUND` and remain mathematically open.
> 4. **Univariate commutative powering does not by itself move `TreeEval` or Williams $T^{1/2}$:** Moving those larger complexity classes requires dropping the assumptions baked into Stages N8 to N10.

### How These Records Launch Stage N11
Every record above sits at the ceiling of **commutative, univariate, char-0 formal polynomial identities**. Stage N11 breaks those exact three assumptions:
- **`N11-A` (Drop Commutativity):** Work directly in the free non-commutative algebra $K\langle X, R_1, \dots, R_r\rangle$ (Lean `Ring` without `mul_comm`) to chase a genuine non-commutative transgression improving $NC(\log n \cdot \log\log n) \subseteq CL$, or prove a Lean no-go theorem $N_{\mathrm{nc}}(r, t) \le f(t)$.
- **`N11-B` (Push the Multi-Register Low-Weight Discovery):** Map the true floor $\varepsilon_w^*$ across stacked weight-1/weight-2/weight-3 registers to test whether matrix-powering register count drops **exponentially** from Vinciguerra's $m^{4^{1/\varepsilon}}$ down to $m^{O(\mathrm{poly}(1/\varepsilon))}$.
- **`N11-C` (Drop Char-0 Formal Identities):** Test functional finite-field semantics ($x^p = x$ over $\mathbb{F}_2/\mathbb{F}_3$) with `Kissat` + DRAT-certified UNSAT bounds on $\mathrm{AND}_s$ ($s = 2..6$) to probe `TreeEval in L`.
