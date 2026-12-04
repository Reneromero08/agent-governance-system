# Stage N10 Track T1 -- Graded-Triangular Low-Weight Matrix-Powering Records & Fixed-$r$ Scalar Search Audit

- **Branch:** `neon/catalytic-phase-frontier`
- **Scope:** `n10_t1_tame_catalysis/tame_discovery/`
- **Model (Zero Drift):** Strictly inside Vinciguerra Def. 2.2 passive-output register programs $\mathrm{RP}^{\mathrm{pass}}_K(r, t)$:
  - Output register $O$ is strictly passive (`O <- O + F(w_1..w_{r-1})`, never read).
  - Every free (0-access) work update is a polynomial elementary shear `w_i <- w_i + P(w_{j != i})`, so every free conjugator lies in the special tame group $\mathrm{STame}_{r-1}(K)$ ($\det J = +1$). Zero denominators / Cremona maps, zero active $O$-feedback, zero hidden registers.
  - Exact input access count $t$ (`w_j <- w_j + \alpha x`), exact polynomial restoration of $(w_1, \dots, w_{r-1})$, and final output $O + D x^N$ ($D > 0$ over $\mathbb{Z}$, monic $O + x^N$ over any commutative ring $R$ with $D \in R^\times$).

> [!NOTE]
> **Post-Audit Closure (`#28` / `#33`):** This report incorporates all adversarial audit corrections:
> 1. The 7 fixed-$r$ scalar target cells are explicitly labeled **`0 / 7 NOT FOUND` (all 7 remain OPEN)** -- NOT "killed". Suite 2 (`probe_n10_jacobian.c:814-1014`) is **retracted as an obstruction** because it linearizes off the restoration variety $R(\theta)=0$, caps raw output degree at $\le 4$ ($r=4$) or $\le 3$ ($r=5,6$) (excluding known $N=13$ programs), and lacked a positive control. Only **Suite 1** (1st-order local rigidity around exact closed Strang & parallel loops, verified on 5/5 positive controls) stands.
> 2. The 4 matrix-powering records are accurately classified as **graded-triangular multi-register low-weight programs** (NOT "tame-group dissolutions"), trading register count $r$ for maximum weight $w_{\max} = 2$.
> 3. All 4 minimal denominators $D$ were solved via FLINT + deterministic modular HNF + `fpylll` LLL (`minimize_d_t1.py`) and are **100% completely factored** (zero unfactored cofactors), giving exact Vinciguerra Thm. 5.2 characteristic bounds (`p > max(delta, ell + 1)` and `p not| D`) and exact `(exponent, exact scalar count, exact D & bad primes)` Pareto pairs.

---

## 1. Graded-Triangular Multi-Register Low-Weight Pareto Frontier (Strictly inside Vinciguerra Def. 2.2 & Thm. 5.2)

### Construction Mechanism
Each program uses $k$ weight-1 work registers $u = (u_1, \dots, u_k)$ and $s$ weight-2 work registers $v = (v_1, \dots, v_s)$ ($r = k + s + 1$):
- The weight-1 registers $u$ translate around a closed integer polygon in $\mathbb{Z}^k$ via exact $\mathrm{SL}_k(\mathbb{Z})$ transvections conjugating a single input access per step (`u_1 <- u_1 + alpha * x`).
- Each weight-2 register $v_j$ integrates symmetric-gauge quadratic half-shears `v_j <- v_j + H_{k,j}(u)` before and after the passive output accumulation `O <- O + F_k(u, v)`, restoring identically over $\mathbb{Z}[x, u, v]$.
- Every update is weighted-homogeneous with input accesses touching only weight-1 registers, satisfying Vinciguerra Sec. 4.4 / Thm. 5.2 homogeneous matrix lifting (`register_program.tex:369-536`, `catalytic_applications.tex:166-213`) with exact scalar register count:
  $$S(m) = 2 m^2 + k m^2 + s \binom{m^2 + 1}{2} = \frac{s}{2} m^4 + \left(k + 2 + \frac{s}{2}\right) m^2$$
  valid over any field of characteristic $p > \max(\delta, \ell + 1)$ with $p \nmid D$.

### Exact Pareto Table (`(exponent, exact scalar count, exact D & bad primes)`)

| Program / Baseline | $(r, t)$ | Weights | $N$ | Exponent $\varepsilon = \log_N t$ | Exact Scalar Count $S(m)$ | $S(2)$ / $S(3)$ | Minimal $D$ (100% Factored) & Exact Bad Primes | Certification |
|---|---|---|---|---|---|---|---|---|
| Vinciguerra (2025) $r=3$ | $(3, 4)$ | $(1, 2)$ | $5$ | $0.861353$ | $\frac{1}{2} m^4 + \frac{7}{2} m^2$ | 22 / 72 | Prior baseline | Literature |
| Donahue `prog5_x7` | $(3, 5)$ | $(1, 2)$ | $7$ | $0.827087$ | $\frac{1}{2} m^4 + \frac{7}{2} m^2$ | 22 / 72 | Prior baseline | Lean (Donahue) |
| Stage N8-B `prog8_d2_x13` | $(3, 8)$ | $(1, 2)$ | $13$ | $0.810714$ | $\frac{1}{2} m^4 + \frac{7}{2} m^2$ | 22 / 72 | Prior $\frac{1}{2}m^4$ record | Lean 4.35.0 (N9-B) |
| Vinciguerra (2025) $r=4$ | $(4, 4)$ | $(1, 2, 3)$ | $7$ | $0.712414$ | $\frac{1}{6} m^6 + m^4 + \frac{23}{6} m^2$ | 42 / 252 | Prior $\Theta(m^6)$ baseline | Literature |
| Stage N9-B `prog4reg_t6_x13` | $(4, 6)$ | $(1, 2, 3)$ | $13$ | $0.698555$ | $\frac{1}{6} m^6 + m^4 + \frac{23}{6} m^2$ | 42 / 252 | `2^3 * 3^22 * 5^10` (`{2,3,5}`) | Lean 4.35.0 (N9-B) |
| **N10-T1 `prog4reg_m4_sl2_t6_x11`** | $(4, 6)$ | $(1, 1, 2)$ | $11$ | **$0.747222 < 3/4$** | **$\frac{1}{2} m^4 + \frac{9}{2} m^2$** | 26 / 81 | **`33251917824 = 2^19 * 3^7 * 29`** (`{2, 3, 29}`) | **SymPy + 5200/5200 $\mathbb{F}_p,M_{61}$ + Lean 4.35.0 + `leanchecker`** |
| **N10-T1 `prog5reg_m4_sl3_t6_x13`** | $(5, 6)$ | $(1, 1, 1, 2)$ | $13$ | **$0.698555 < 0.70$** | **$\frac{1}{2} m^4 + \frac{11}{2} m^2$** | **30 / 90** | **`2096053272576000 = 2^17 * 3^8 * 5^3 * 17 * 31 * 37`** (`{2, 3, 5, 17, 31, 37}`) | **SymPy + 5200/5200 $\mathbb{F}_p,M_{61}$ + Lean 4.35.0 + `leanchecker`** |
| **N10-T1 `prog5reg_m4_par_t6_x13`** | $(5, 6)$ | $(1, 2, 2, 2)$ | $13$ | **$0.698555 < 0.70$** | **$\frac{3}{2} m^4 + \frac{9}{2} m^2$** | 42 / 162 | **`309657600 = 2^16 * 3^3 * 5^2 * 7`** (`{2, 3, 5, 7}`) | **SymPy + 5200/5200 $\mathbb{F}_p,M_{61}$ + Lean 4.35.0 + `leanchecker`** |
| **N10-T1 `prog5reg_m4_par_t8_x23`** | $(5, 8)$ | $(1, 2, 2, 2)$ | $23$ | **$0.663194 < 2/3$** | **$\frac{3}{2} m^4 + \frac{9}{2} m^2$** | **42 / 162** | **`50260564573264281600000 = 2^39 * 3^8 * 5^5 * 7^3 * 13`** (`{2, 3, 5, 7, 13}`) | **SymPy + 5200/5200 $\mathbb{F}_p,M_{61}$ + Lean 4.35.0 + `leanchecker`** |
| *Uninstantiated 3-prime frontier* | $(6, 7)$ | $(1, 2, 2, 2, 2)$ | $21$ | *$0.639151$* | *$2 m^4 + 5 m^2$* | *52 / 207* | *3-prime $\mathbb{F}_p$ rank `3003/3003` (`probe_odd_m4.c`)* | *3-prime probe only (not lifted)* |

**Pareto Dominance Facts (Proved in `CatalyticT1.Separations`):**
1. **`prog4reg_m4_sl2_t6_x11`** ($\frac{1}{2} m^4 + \frac{9}{2} m^2$, $\log_{11} 6 \approx 0.747222 < 3/4$): dominates Donahue `prog5_x7` (`0.8271`) and Stage N8-B `prog8_d2_x13` (`0.8107`) at the identical $\frac{1}{2} m^4$ leading scalar coefficient (`p not in {2, 3, 29}`).
2. **`prog5reg_m4_sl3_t6_x13`** ($\frac{1}{2} m^4 + \frac{11}{2} m^2$, $\log_{13} 6 \approx 0.698555 < 0.70$): identical $\frac{1}{2} m^4$ leading scalar cost, breaks `0.70`, and uses **strictly fewer scalars than Vinciguerra's $\Theta(m^6)$ `r=4` program for ALL $m \ge 2$** (`30 < 42` at $m=2$, `90 < 252` at $m=3$; `p not in {2, 3, 5, 17, 31, 37}`).
3. **`prog5reg_m4_par_t6_x13`** ($\frac{3}{2} m^4 + \frac{9}{2} m^2$, $\log_{13} 6 \approx 0.698555 < 0.70$): ultra-clean bad-prime set **`{2, 3, 5, 7}`** (valid for ALL $\operatorname{char} R \ge 11$), max integer coefficient only 12 digits!
4. **`prog5reg_m4_par_t8_x23`** ($\frac{3}{2} m^4 + \frac{9}{2} m^2$, **$\log_{23} 8 \approx 0.663194 < 2/3$**): breaks the $2/3$ barrier at $\Theta(m^4)$ scalars, **strictly dominating BOTH Vinciguerra's (`0.7124`) and Stage N9-B's (`0.6986`) $\Theta(m^6)$ records for ALL $m \ge 3$** (and tying scalar count at $m=2$, `42 = 42`, with strictly smaller exponent; `p not in {2, 3, 5, 7, 13}`, valid at $p=11$ and all $p \ge 17$).

---

## 2. Opus 5.5's Seven Fixed-$r$ Scalar Target Cells: **0 / 7 NOT FOUND (All 7 Remain OPEN)**

| Target Cell | Target $N$ ($\log_N t$) | Baseline | Suite 1 Local Rigidity (`div=0` 1st-Order Def.) | Finite Search Families | Status |
|---|---|---|---|---|---|
| `(4, 6)` | $N \ge 14$ ($0.6789$) | N9-B `prog4reg_t6_x13` ($0.6986$) | `D=1..4` unsat (`rk1=1096, sat=0`), `HIT1=[0,0,0]` | All 0 hits | **NOT FOUND (OPEN)** |
| `(4, 7)` | $N \ge 17$ ($0.6868$) | N9-B `prog4reg_t6_x13` ($0.6986$) | `D=1..3` rigid (`rk0=rk1=175`), `HIT1=[0,0,0]` | All 0 hits | **NOT FOUND (OPEN)** |
| `(4, 8)` | $N \ge 20$ ($0.6941$) | N9-B `prog4reg_t6_x13` ($0.6986$) | `D=1..3` rigid (`rk0=rk1=128`), `HIT1=[0,0,0]` | All 0 hits | **NOT FOUND (OPEN)** |
| `(5, 5)` | $N \ge 13$ ($0.6275$) | Vinciguerra $(5,4) \to x^9$ ($0.6309$) | N/A (no odd-$t$ Strang base) | All 0 hits | **NOT FOUND (OPEN)** |
| `(5, 6)` | $N \ge 18$ ($0.6199$) | Vinciguerra $(5,4) \to x^9$; N9-B $(5,6) \to x^{17}$ | `D=1..3` unsat (`rk1=2438, sat=0`), `HIT1=[0,0,0]` | All 0 hits | **NOT FOUND (OPEN)** |
| `(6, 5)` | $N \ge 17$ ($0.5681$) | Vinciguerra $(6,4) \to x^{11}$ ($0.5781$) | N/A (no odd-$t$ Strang base) | All 0 hits | **NOT FOUND (OPEN)** |
| `(6, 6)` | $N \ge 23$ ($0.5713$) | Vinciguerra $(6,4) \to x^{11}$ ($0.5781$) | `cdeg<=6` sat; `cdeg<=5` NL twist `rk=734/744, hits=[]` | All 0 hits | **NOT FOUND (OPEN)** |

### Audit Retraction of Suite 2 & Scope of Suite 1
- **Suite 2 (`probe_n10_jacobian.c:814-1014`) -- RETRACTED as an obstruction:** As caught in Opus's adversarial audit (`#28`), Suite 2: (1) linearizes at a single random $\theta$ **off** the restoration variety $R(\theta)=0$ ($B_t = (B_{t-1}\cdots B_0)^{-1}$ only restores at $x=0$, leaving $R(\theta)\neq 0$ for $x\neq 0$), so $x^N \notin \mathrm{Im}(J)$ at a non-solution proves nothing about existence; (2) caps raw output degree at $\le 4$ ($r=4$) or $\le 3$ ($r=5,6$), which cannot even represent known $N=13$ programs; and (3) was never checked on a positive control. Suite 2 is therefore excluded from obstruction claims and retained in `probe_n10_jacobian.c` only for audit provenance.
- **Suite 1 (1st-order local rigidity around exact closed loops -- STANDS):** Verified on 5/5 positive controls (`Strang_t6_r4 N=13`, `Par_t7_r4 N=15`, `Par_t8_r4 N=19`, `Strang_t6_r5 N=17`, `Strang_t6_r6 N=21`, all `HIT0=[1,1,1]`), Suite 1 computes exact unsaturated (`sat=[0,0,0]`) 1st-order reachability along all genuine `div=0` $\mathrm{STame}_{r-1}$ tangent deformations (mod individual centralizers $\mathcal{Z}(E_k)$):
  - `Strang_t6_r4 N=14`: `D=1..4` (`gen_dim=29..106`, `nontri=18..85`, `rk0=117 -> rk1=292..1096`, `sat=[0,0,0]`, `HIT1=[0,0,0]`).
  - `Par_t7_r4 N=17`: `D=1..3` (`gen_dim=26..75`, `rk0=rk1=175`, `sat=[0,0,0]`, `HIT1=[0,0,0]`).
  - `Par_t8_r4 N=20`: `D=1..3` (`gen_dim=26..58`, `rk0=rk1=128`, `sat=[0,0,0]`, `HIT1=[0,0,0]`).
  - `Strang_t6_r5 N=18`: `D=1` all (`rk0=396 -> rk1=1716`) & `D=1..3` `cdeg<=5` (`gen_dim=49..188`, `rk0=301 -> rk1=701..2438`, `sat=[0,0,0]`, `HIT1=[0,0,0]`).
  This establishes **1st-order local rigidity** of the Strang and parallel families, NOT a global impossibility proof; all 7 cells remain **OPEN** (consistent with `t1-theory` `#13`).
- **Additional finite search families with 0 hits on the 7 targets:** Multi-axis $\mathrm{SL}$-rotated loops (M1, 17 configs), $\mathrm{SL}_2$-mixed equal-weight loops (M2, 7 configs), centralizer-twisted $3+3$ nonlinear cuts, $\mathrm{SL}_{r-1}$ pair loops (`diag/upper/swap/dense/Z3`), symmetric-gauge coupled $v^2/v^3$ shears at $r=4$ (sanity `15, 19` passed 3/3), and fixed-order (`S = E @ S`) subdiagonal unipotent & Heisenberg 5-gons.

---

## 3. Verbatim Mechanical Verification Receipts

### 3.1 Minimal-Denominator Synthesis (`minimize_d_t1.py`)
```text
  [MINIMAL-D VERIFIED!] prog4reg_m4_sl2_t6_x11: D=33251917824 (11 digits), fac={'2': 19, '3': 7, '29': 1}, nz_sym=125, max_coef_digits=46 (0.1s)
  [MINIMAL-D VERIFIED!] prog5reg_m4_par_t6_x13: D=309657600 (9 digits), fac={'2': 16, '3': 3, '5': 2, '7': 1}, nz_sym=252, max_coef_digits=12 (0.4s)
  [MINIMAL-D VERIFIED!] prog5reg_m4_sl3_t6_x13: D=2096053272576000 (16 digits), fac={'2': 17, '3': 8, '5': 3, '17': 1, '31': 1, '37': 1}, nz_sym=923, max_coef_digits=32 (115.7s)
  [MINIMAL-D VERIFIED!] prog5reg_m4_par_t8_x23: D=50260564573264281600000 (23 digits), fac={'2': 39, '3': 8, '5': 5, '7': 3, '13': 1}, nz_sym=1456, max_coef_digits=162 (75.9s)
Updated witnesses_t1.json (1175146 bytes, SHA-256=fd38b9bfc5cbbc5e8a1c8882265b1feee161ee40ab610382974a2389c1b61578)
```

### 3.2 Standalone Zero-Cheat Verifier (`verify_t1.py`: SymPy + 5 Primes + Mersenne $2^{61}-1$)
```text
=== Stage N10 Track T1: Standalone Zero-Cheat Verifier (`verify_t1.py`) ===
  [PASS] prog4reg_m4_sl2_t6_x11: r=4 t=6 wt=[1, 1, 2] N=11 eps=0.7472217363 | D=33251917824 (fac={2: 19, 3: 7, 29: 1}) | SymPy Z-replay EXACT | F_p+M61 replay 5200/5200 (0.87s)
  [PASS] prog5reg_m4_par_t6_x13: r=5 t=6 wt=[1, 2, 2, 2] N=13 eps=0.6985554955 | D=309657600 (fac={2: 16, 3: 3, 5: 2, 7: 1}) | SymPy Z-replay EXACT | F_p+M61 replay 5200/5200 (2.06s)
  [PASS] prog5reg_m4_sl3_t6_x13: r=5 t=6 wt=[1, 1, 1, 2] N=13 eps=0.6985554955 | D=2096053272576000 (fac={2: 17, 3: 8, 5: 3, 17: 1, 31: 1, 37: 1}) | SymPy Z-replay EXACT | F_p+M61 replay 5200/5200 (12.89s)
  [PASS] prog5reg_m4_par_t8_x23: r=5 t=8 wt=[1, 2, 2, 2] N=23 eps=0.6631941884 | D=50260564573264281600000 (fac={2: 39, 3: 8, 5: 5, 7: 3, 13: 1}) | SymPy Z-replay EXACT | F_p+M61 replay 5200/5200 (37.29s)
  [PASS] All Nat exponent-separation & Vinciguerra Thm. 5.2 scalar-count inequalities verified.
  [PASS] Lean hygiene audit: 21 .lean files scanned, 0 forbidden tokens.

SUMMARY: PASS=4/4 witnesses, FAIL=0
```

### 3.3 Zero-Mathlib Lean 4.35.0 Kernel Certification (`lake build`, `AxiomAudit.lean`, Sequential `leanchecker`)

All 21 `.lean` source files (`CommRing`, `Poly3`, `Poly4`, `Poly5`, `Separations`, `FourRegM4SL2`, `FiveRegM4ParT6`, `FiveRegM4SL3T6`, `FiveRegM4ParT8States`, `FiveRegM4ParT8S0..S7`, `FiveRegM4ParT8`, `NonVacuity`, `CatalyticT1`, `AxiomAudit`) built with **zero errors, zero warnings, zero Mathlib, zero `sorry`, and zero `native_decide` / `Lean.ofReduceBool`**.

**Reproducible build & audit commands** (from `tame_discovery/lean_proofs/` with Lean 4.35.0 / Lake 5.0.0 on `PATH`):
```bash
lake build CatalyticT1 AxiomAudit
lake env lean AxiomAudit.lean
# Sequential per-module leanchecker (avoids directory-expansion parallel OOM; replays 100% of all constants):
for mod in \
  CatalyticT1.CommRing CatalyticT1.Poly3 CatalyticT1.Poly4 CatalyticT1.Poly5 \
  CatalyticT1.Separations CatalyticT1.FourRegM4SL2 CatalyticT1.FiveRegM4ParT6 \
  CatalyticT1.FiveRegM4ParT8States CatalyticT1.FiveRegM4ParT8S0 CatalyticT1.FiveRegM4ParT8 \
  CatalyticT1.NonVacuity AxiomAudit CatalyticT1.FiveRegM4SL3T6 \
  CatalyticT1.FiveRegM4ParT8S1 CatalyticT1.FiveRegM4ParT8S2 CatalyticT1.FiveRegM4ParT8S3 \
  CatalyticT1.FiveRegM4ParT8S4 CatalyticT1.FiveRegM4ParT8S5 CatalyticT1.FiveRegM4ParT8S6 \
  CatalyticT1.FiveRegM4ParT8S7; do
  lake env leanchecker --verbose "$mod" || exit 1
done
```

**Verbatim `lake build` + `lake env lean AxiomAudit.lean` receipt (23/23 jobs, 17/17 declarations clean):**
```text
? [21/22] Built CatalyticT1 (2.6s)
Build completed successfully (22 jobs).
INFO [22/23] Built AxiomAudit (1.5s)
Build completed successfully (23 jobs).
=== AXIOM AUDIT ===
'CatalyticT1.four_reg_m4_sl2_6call_x11' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticT1.prog4reg_m4_sl2_t6_x11_accesses' does not depend on any axioms
'CatalyticT1.five_reg_m4_par_6call_x13' depends on axioms: [propext, Quot.sound]
'CatalyticT1.prog5reg_m4_par_t6_x13_accesses' does not depend on any axioms
'CatalyticT1.five_reg_m4_sl3_6call_x13' depends on axioms: [propext, Quot.sound]
'CatalyticT1.prog5reg_m4_sl3_t6_x13_accesses' does not depend on any axioms
'CatalyticT1.five_reg_m4_par_8call_x23' depends on axioms: [propext, Quot.sound]
'CatalyticT1.prog5reg_m4_par_t8_x23_accesses' does not depend on any axioms
'CatalyticT1.m4_r4_sl2_beats_n8b' does not depend on any axioms
'CatalyticT1.m4_r5_beats_vinc_m6_and_n8b' does not depend on any axioms
'CatalyticT1.m4_r5_par_t8_world_record' does not depend on any axioms
'CatalyticT1.m4_r6_par_t7_separation' does not depend on any axioms
'CatalyticT1.m4_scalar_count_beats_vinc_m6' depends on axioms: [propext, Quot.sound]
'CatalyticT1.NonVacuity.nonvac_prog4reg_m4_sl2_t6_x11' depends on axioms: [propext, Quot.sound]
'CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t6_x13' depends on axioms: [propext, Quot.sound]
'CatalyticT1.NonVacuity.nonvac_prog5reg_m4_sl3_t6_x13' depends on axioms: [propext, Quot.sound]
'CatalyticT1.NonVacuity.nonvac_prog5reg_m4_par_t8_x23' depends on axioms: [propext, Quot.sound]
```

**Verbatim sequential `lake env leanchecker --verbose` receipt (20/20 leaf modules passed, exit 0; note `CatalyticT1.lean` contains imports only, 0 declarations):**
```text
=== leanchecker CatalyticT1.CommRing (avail_mem=26344MB) ===
replaying CatalyticT1.CommRing
[leanchecker CatalyticT1.CommRing] elapsed=26.15s peak_rss=433580KB
=== leanchecker CatalyticT1.Poly3 (avail_mem=26492MB) ===
replaying CatalyticT1.Poly3
[leanchecker CatalyticT1.Poly3] elapsed=25.91s peak_rss=434648KB
=== leanchecker CatalyticT1.Poly4 (avail_mem=26422MB) ===
replaying CatalyticT1.Poly4
[leanchecker CatalyticT1.Poly4] elapsed=24.47s peak_rss=461008KB
=== leanchecker CatalyticT1.Poly5 (avail_mem=26281MB) ===
replaying CatalyticT1.Poly5
[leanchecker CatalyticT1.Poly5] elapsed=25.26s peak_rss=460672KB
=== leanchecker CatalyticT1.Separations (avail_mem=26380MB) ===
replaying CatalyticT1.Separations
[leanchecker CatalyticT1.Separations] elapsed=25.51s peak_rss=433048KB
=== leanchecker CatalyticT1.FourRegM4SL2 (avail_mem=25861MB) ===
replaying CatalyticT1.FourRegM4SL2
[leanchecker CatalyticT1.FourRegM4SL2] elapsed=65.99s peak_rss=5504572KB
=== leanchecker CatalyticT1.FiveRegM4ParT6 (avail_mem=25383MB) ===
replaying CatalyticT1.FiveRegM4ParT6
[leanchecker CatalyticT1.FiveRegM4ParT6] elapsed=38.04s peak_rss=2914196KB
=== leanchecker CatalyticT1.FiveRegM4ParT8States (avail_mem=23101MB) ===
replaying CatalyticT1.FiveRegM4ParT8States
[leanchecker CatalyticT1.FiveRegM4ParT8States] elapsed=26.60s peak_rss=442540KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S0 (avail_mem=21353MB) ===
replaying CatalyticT1.FiveRegM4ParT8S0
[leanchecker CatalyticT1.FiveRegM4ParT8S0] elapsed=36.05s peak_rss=666308KB
=== leanchecker CatalyticT1.FiveRegM4ParT8 (avail_mem=19088MB) ===
replaying CatalyticT1.FiveRegM4ParT8
[leanchecker CatalyticT1.FiveRegM4ParT8] elapsed=30.24s peak_rss=500476KB
=== leanchecker CatalyticT1.NonVacuity (avail_mem=25163MB) ===
replaying CatalyticT1.NonVacuity
[leanchecker CatalyticT1.NonVacuity] elapsed=38.59s peak_rss=501108KB
=== leanchecker AxiomAudit (avail_mem=21179MB) ===
replaying AxiomAudit
[leanchecker AxiomAudit] elapsed=33.44s peak_rss=501100KB
=== leanchecker CatalyticT1.FiveRegM4SL3T6 (avail_mem=20344MB) ===
replaying CatalyticT1.FiveRegM4SL3T6
[leanchecker CatalyticT1.FiveRegM4SL3T6] elapsed=132.57s peak_rss=4136840KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S1 (avail_mem=23395MB) ===
replaying CatalyticT1.FiveRegM4ParT8S1
[leanchecker CatalyticT1.FiveRegM4ParT8S1] elapsed=82.13s peak_rss=5207276KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S2 (avail_mem=23260MB) ===
replaying CatalyticT1.FiveRegM4ParT8S2
[leanchecker CatalyticT1.FiveRegM4ParT8S2] elapsed=95.39s peak_rss=4571352KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S3 (avail_mem=23433MB) ===
replaying CatalyticT1.FiveRegM4ParT8S3
[leanchecker CatalyticT1.FiveRegM4ParT8S3] elapsed=134.50s peak_rss=5441884KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S4 (avail_mem=18999MB) ===
replaying CatalyticT1.FiveRegM4ParT8S4
[leanchecker CatalyticT1.FiveRegM4ParT8S4] elapsed=132.39s peak_rss=5553804KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S5 (avail_mem=23000MB) ===
replaying CatalyticT1.FiveRegM4ParT8S5
[leanchecker CatalyticT1.FiveRegM4ParT8S5] elapsed=93.86s peak_rss=5583132KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S6 (avail_mem=23015MB) ===
replaying CatalyticT1.FiveRegM4ParT8S6
[leanchecker CatalyticT1.FiveRegM4ParT8S6] elapsed=90.84s peak_rss=5582464KB
=== leanchecker CatalyticT1.FiveRegM4ParT8S7 (avail_mem=23253MB) ===
replaying CatalyticT1.FiveRegM4ParT8S7
[leanchecker CatalyticT1.FiveRegM4ParT8S7] elapsed=56.10s peak_rss=3427236KB
=== ALL 20/20 LEAF MODULES PASSED LEANCHECKER ===
```

---

## 4. Artifact Inventory (`n10_t1_tame_catalysis/tame_discovery/`)

- `FINDINGS_T1_DISCOVERY.md` -- this report.
- `evidence_t1_discovery.json` -- machine-readable Pareto table, Suite 1 local-rigidity matrix, and retracted Suite 2 audit record.
- `witnesses_t1.json` -- all 4 minimal-denominator exact $\mathbb{Z}/\mathbb{Q}$ witnesses (`SHA-256: fd38b9bfc5cbbc5e8a1c8882265b1feee161ee40ab610382974a2389c1b61578`).
- `synthesize_t1_witnesses.py`, `minimize_d_t1.py`, `gf_crt_solve.c`, `fast_gf_linalg.h` -- CRT synthesizer & exact FLINT + modular-HNF + `fpylll` LLL minimal-$D$ solver.
- `verify_t1.py` -- standalone SymPy + 5-prime + Mersenne $2^{61}-1$ (`5200/5200` each) + Lean hygiene verifier (`FAIL=0`).
- `emit_lean_t1.py` & `lean_proofs/` -- zero-Mathlib Lean 4.35.0 kernel proof package certifying ALL 4 records (`FourRegM4SL2`, `FiveRegM4ParT6`, `FiveRegM4SL3T6`, `FiveRegM4ParT8` via modular `States` + `S0..S7`), `Separations`, and `NonVacuity`.
- Search & local-rigidity probes: `probe_n10_jacobian.c`, `probe_n10_topologies.c`, `probe_sym_and_m4.c`, `probe_m4_breakthrough_and_gaps.c`, `probe_m4_frontier2.c`, `probe_odd_m4.c`, `probe_unipotent_fixed.py`, `probe_coupled_and_nilpotent.py`, `probe_nl_3plus3_and_z3.py`, `probe_sl_pair_loops.py`, `probe_diag_sl_weighted.py`, `probe_genuine_deformations.py`, `probe_tangent_stame.py`, `probe_tame_proto.py`.
- `.gitignore` -- ignores `.lake/`, `*.olean`, `*.ilean`, `*.trace`, `*.hash`, `__pycache__/`, `*.pyc`, `*.so`, `*.o`, and compiled binaries (`*_bin`).
