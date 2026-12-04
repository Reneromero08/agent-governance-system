# Stage N8-C Findings — Real External Algebraic Cryptanalysis on Exp 51 Poseidon1 (`CICO-1` & Official 2026 `Zero-Test` over KoalaBear)

**Branch:** `neon/catalytic-phase-frontier`  
**Assigned Directory:** `n8c_poseidon_algebraic_cryptanalysis/`  
**Frozen Specification:** `khovratovich/poseidon-tools` commit `60075da7c0521d9493749a035b1f30d4eda37138`  
**Canonical Specification Digest:** `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648`  
**Base Field:** KoalaBear prime $\mathbb{F}_p$, $p = 2^{31} - 2^{24} + 1 = 2130706433$ ($p - 1 = 2^{24} \cdot 127$, primitive root $g = 3$, cubic S-box bijection $\alpha = 3$ with $\alpha^{-1} = (2p - 1)/3 = 1420470955$)  
**Extension Field:** $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 - 3)$ ($\beta = 3$), state width $t = 16$, Cauchy MDS $M_{i,j} = (i - 16 - j)^{-1} \bmod p$, compression mode $H(x) = \Pi(x) + x \pmod p$.  
**Hardware / Compiler:** AMD Ryzen 9 5900X (12 cores / 24 threads), 30 GiB RAM, `gcc 15.2.0` (`-O3 -march=native -fopenmp -Wall -Wextra -Werror`), Python 3.14.4.

---

## 1. Executive Summary & Honest Claim Ceiling

We extracted the exact frozen Exp 51 Poseidon1 + Zero-Test specification, built a zero-division Montgomery-accelerated `-O3` C algebraic cryptanalysis suite (`poseidon_c.h`, `poseidon_attack.c`) equipped with radix-2 KoalaBear NTT (up to $N = 2^{22}$), Newton polynomial division, Knuth–Schönhage Half-GCD, Cantor–Zassenhaus root-finding, and OpenMP-parallel evaluation–interpolation bivariate & nested-trivariate resultant solvers, and executed a full algebraic attack ladder across both **Poseidon1 CICO-1** ($x_{15} = 0,\; \Pi(x)_0 = 0$) and the **Official 2026 Ethereum Foundation Poseidon Zero-Test** ($P(a_0) = 0$ in $\mathbb{F}_{p^2}$, $1 \le \deg(P) \le 7$, $a_0 = (H(x)_0, H(x)_1)$).

**Headline Verified Results (51/51 witnesses triple-verified bit-exact across three independent verifiers):**

| Problem | Full Rounds $R_F$ | Highest Broken $R_P$ | Total Rounds | Exact Attack Technique | Measured Degree(s) | Wall Time |
|---|---:|---:|---:|---|---|---:|
| **CICO-1** | 2 (`1+1`) | **25** | **27** | R0-skip + 14-PR affine linearization + NTT-CZ | $D = 531{,}441$ | 12.309 s |
| **CICO-1** | 4 (`2+2`) | **13** | **17** | R0+R1 ray-skip + 3-PR cubic bypass + NTT-CZ | $D = 531{,}441$ | 12.591 s |
| **CICO-1** | **6 (`3+3`)** | **11** | **17** | R0+R1 ray-skip + **Level-2 Degree Annihilation** + NTT-CZ | $D = 1{,}594{,}323$ | 89.889 s |
| **Official Zero-Test** | 2 (`1+1`) | **19** | **21** | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass + 2D Resultant | $d_2 = 6{,}561,\; D_{\text{Res}} = 19{,}683$ | 97.543 s |
| **Official Zero-Test** | 4 (`2+2`) | **8** | **12** | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass + 2D Resultant | $d_2 = 2{,}187,\; D_{\text{Res}} = 19{,}683$ | 24.021 s |
| **Official Zero-Test** | **6 (`3+3`)** | **4** | **10** | $x_0=x_1=0$ + R0+R1 disjoint rays + **Mode-B 2D PR0 Annihilation** + 2D Resultant | $d_2 = 2{,}187,\; D_{\text{Res}} = 177{,}147$ | 182.099 s |

**Strict Scientific Honesty Ceiling:**
- **NOT solved on this workstation:** `RF=6, RP=8` Official Zero-Test (June 2026 public record) and `RF=6, RP=9` Official Zero-Test (money-bearing bounty target).
- Under our exact Mode-B 2D PR0 Degree-Annihilated Bivariate Resultant, `RF=6, RP=8` has exact inner degree $d_2 = 177{,}147$ and exact resultant degree $D_{\text{Res}} = 3^{15} = 14{,}348{,}907 < 2^{24}$ (sitting right inside KoalaBear's maximum $2$-adic NTT size $2^{24} = 16{,}777{,}216$, requiring $\sim 4.4 \times 10^{12}$ Poseidon evaluations and $\sim 2^{48}$ field ops — $14{,}000\times$ below generic $2^{62}$ search, matching cluster/GPU scale), while `RF=6, RP=9` crosses KoalaBear's $2^{24}$ power-of-2 NTT boundary at $D_{\text{Res}} = 3^{16} = 43{,}046{,}721$ ($\sim 2^{51.5}$ field ops).
- We **prove** two exact structural obstructions (Section 3): (i) the Cauchy MDS branch-number obstruction ($17 - s > 16 - s$) prohibiting any disjoint-support affine skip of Full Round 2, and (ii) the Mode-C parameter-counting obstruction ($14 > 8$) proving that annihilating 2 partial rounds in 2D is strictly overdetermined on any disjoint-support plane at $S^{(2)}$.

---

## 2. Frozen Reference Verification & C Engine Benchmarks

Both `poseidon_koalabear_ref.py` (exact Python) and `poseidon_c.h` (`-O3` C Montgomery engine) match all four frozen official Exp 51 / `poseidon-tools` vectors bit-exact:

| Frozen Test Vector | Parameters | Expected Check | Python Ref | `-O3` C Engine | Clean-Room 3rd Verifier |
|---|---|---|---|---|---|
| Zero-state permutation | `RF=8, RP=20`, `[0]*16` | `perm[0] == 1393439926` | **PASS** | **PASS** | **PASS** |
| Official `range(16)` RP6 | `RF=6, RP=6`, `range(16)` | `comp[0..15] == [1377421126, ..., 1954271645]` | **PASS** | **PASS** | **PASS** |
| Official `range(16)` RP8 | `RF=6, RP=8`, `range(16)` | `comp[0..15] == [215111973, ..., 258334384]` | **PASS** | **PASS** | **PASS** |
| Exp 51 RP9 smoke vector 0 | `RF=6, RP=9`, deterministic SHA-256 vector 0 | `comp[0..15] == [1899237966, ..., 18224848]`, `res == (1559729859, 2128645459)` | **PASS** | **PASS** | **PASS** |

**Measured Engine Performance (AMD Ryzen 9 5900X, 24 threads):**
- Full `RF=6, RP=9` Poseidon1 permutation: **5.71M perms/sec** (`0.350 s` for 2,000,000 permutations) — **4,543× faster** than Exp 51's reference Python rate (`1,256.81 evals/sec`).
- Exact Montgomery-twiddle NTT + Newton division + Knuth–Schönhage Half-GCD Cantor–Zassenhaus root-finder: **0.861 s** for a random degree-65,536 polynomial over KoalaBear; **~30 s/attempt** for degree **1,594,323** (`CICO-1 RF=6, RP=11`).

---

## 3. Exact Algebraic Theorems & Proven Obstructions

### Theorem 1 — Exact Partial-Round Affine Linearization (`RF = 2`)
Since $\gcd(3, p-1) = 1$ over KoalaBear, $u_i = (x_i + c^{(0)}_i)^3$ is a bijection with exact inverse $x_i = u_i^{(2p-1)/3} - c^{(0)}_i$. Full Round 0 becomes linear: $S^{(1)} = M u$. Imposing $m$ input constraints ($x_i = 0 \iff u_i = (c^{(0)}_i)^3$) and sequentially fixing the lane-0 S-box inputs of the first $k$ partial rounds to constants $\gamma_0, \dots, \gamma_{k-1} \in \mathbb{F}_p$ adds $k$ linearly independent linear equations in $u$, collapsing all $k$ partial rounds to an exact degree-1 affine map $S^{(1+k)}(u) = A_k u + b_k$ on a $(16 - m - k)$-dimensional affine subspace:
- **CICO-1 ($m = 1$):** $k = \min(R_P, 14)$ partial rounds collapse to degree 1, leaving a 1D line with univariate output degree $D = 3^{\max(0, R_P - 14) + 1}$.
- **Official Zero-Test ($m = 2$ via $x_0 = x_1 = 0$):** $k = \min(R_P, 12)$ partial rounds collapse to degree 1, leaving a 2D plane with inner degree $d_2 = 3^{\max(0, R_P - 12) + 1}$ and resultant degree $D_{\text{Res}} = 3^{\max(0, R_P - 12) + 2}$.

### Theorem 2 — Exact `Zero-Test -> CICO-2` Reduction (`x_0 = x_1 = 0`)
Setting $x_0 = x_1 = 0$ forces $c_0 = (0, 0) \in \mathbb{F}_{p^2}$ so $P(0) = 0$ identically, leaves $(x_2, \dots, x_{15})$ completely free (satisfying $1 \le \deg(P) \le 7$ whenever non-zero), and cancels the feedforward in $a_0 = (\Pi(x)_0 + x_0) + u(\Pi(x)_1 + x_1) = \Pi(x)_0 + u\Pi(x)_1$. Hence any non-zero Poseidon1 CICO-2 witness ($x_0 = x_1 = 0,\; \Pi(x)_0 = \Pi(x)_1 = 0$) is an **exact official Zero-Test witness**. Moreover, $r = 0$ is the unique root choice $r \in \mathbb{F}_{p^2}$ for which $P(r) = 0$ does not couple $x_2, \dots, x_{15}$ linearly in $x$-coordinates (which would introduce cube roots in $u = (x + c^{(0)})^{\circ 3}$ and block skipping Full Rounds 0 and 1).

### Theorem 3 — Disjoint-Support Homogeneous Ray Skip (Full Round 1) & Exact MDS Obstruction at Full Round 2
Parameterize $S^{(1)} + c^{(1)} = \sum_{\ell=1}^d t_\ell d^{(\ell)} + a$ with pairwise disjoint supports $J_1, \dots, J_d, J_0 \subset \{0,\dots,15\}$ satisfying $(M^{-1} d^{(\ell)})_i = 0$ and $(M^{-1}(a - c^{(1)}))_i = u_i^*$ for the $m$ fixed input lanes. Because the supports are disjoint, coordinatewise cubing produces zero cross terms:
$$S^{(2)}(\tau_1, \dots, \tau_d) = \sum_{\ell=1}^d \tau_\ell M (d^{(\ell)})^{\circ 3} + M a^{\circ 3}, \qquad \tau_\ell = t_\ell^3.$$
Full Round 1 is **100% skipped at degree 1**.
- For **`RF = 4 (2 + 2)`**, $S^{(2)}$ directly feeds the partial rounds. Imposing $e_0^T (M P_{\ne 0})^j M (d^{(\ell)})^{\circ 3} = 0$ for $j = 0, \dots, r_b - 1$ (where $P_{\ne 0} = \text{diag}(0, 1, \dots, 1)$) bypasses $r_b = 3$ partial rounds on both rays ($|J_1| = |J_2| = 6$, solved via nested trivariate resultants in milliseconds), dropping degrees by $3^3 = 27\times$.
- **Exact MDS Branch-Number Obstruction at Full Round 2 (`RF = 6`):** Because the $16 \times 16$ Cauchy matrix $M$ is MDS (branch number $17$), any nonzero $d^{(1)}$ with $|J_1| = s$ has $\text{wt}(v^{(1)}) = \text{wt}(M (d^{(1)})^{\circ 3}) \ge 17 - s$, while $a$ has support size $\le 16 - s$ and can cancel at most $16 - s$ coordinates of $b = M a^{\circ 3} + c^{(2)}$. Since $17 - s > 16 - s$ for all $s$, **no non-trivial disjoint-support affine subspace can stay linear across two consecutive full rounds ($S^{(1)} \to S^{(2)} \to S^{(3)}$)**.

### Theorem 4 — Exact Bivariate Resultant Degree Drop ($D_{\text{Res}} = 3^{2 r_{\text{init}} + R_P + 2 r_{\text{final}}}$)
On a generic 2D affine plane at $S^{(k)}$ traversing $r_{\text{init}}$ remaining initial full rounds, $R_P$ remaining partial rounds, and $r_{\text{final}}$ terminal full rounds:
- Individual coordinate degree: $d_2 = 3^{r_{\text{init}} + R_P + r_{\text{final}}}$.
- Naive Bézout bound: $d_2^2 = 3^{2 r_{\text{init}} + 2 R_P + 2 r_{\text{final}}}$.
- **Exact resultant degree** $\deg_{\tau_1} \text{Res}_{\tau_2}(\Pi_0, \Pi_1)$:
  $$D_{\text{Res}} = 3^{2 r_{\text{init}} + R_P + 2 r_{\text{final}}}.$$
Because each partial round injects only a single rank-1 cubic $M_{:,0} z_j^3$, lifting each partial round to one auxiliary variable $z_j$ multiplies the affine solution count by $3^1$ (not $3^2 = 9$). Verified bit-exact across all measured `(RF, RP)` pairs (`RF=2`: $9, 27, 81, 243, \dots, 19683$; `RF=4`: $81, 243, 729, 2187, \dots, 19683$; `RF=6`: $6561, 19683, 59049, 177147$).

### Theorem 5 — Mode-B Full 2D Partial-Round-0 Degree Annihilation (`RF = 6` Zero-Test), Level-2 1D Annihilation (`RF = 6` CICO-1), and Exact Mode-C Obstruction (`14 > 8`)
At $S^{(2)}(\tau_1, \tau_2) + c^{(2)} = \tau_1 v^{(1)} + \tau_2 v^{(2)} + b$ for `RF = 6` Zero-Test (`x_0 = x_1 = 0`):
- Lane 0 of $S^{(3)}(\tau_1, \tau_2)$ is a bivariate cubic $\sum_{i+j \le 3} A_{i,j} \tau_1^i \tau_2^j$.
- **Mode-B Annihilation (7 equations):**
  1. Four cubic equations $A_{3,0} = A_{2,1} = A_{1,2} = A_{0,3} = 0$ depend **only on the fixed Cauchy MDS $M$** (independent of `RP` and Grain round constants!). Using $|J_1| = 4$ (univariate deg 9, `<0.1 ms`) and $|J_2| = 6$ (nested trivariate resultant of degrees $(3, 6, 9)$, `deg(U) = 486`, solved **once** in `48 ms`), we obtain a universal pair $(d^{(1)}, d^{(2)})$ killing all degree-3 terms.
  2. Three quadratic equations $A_{2,0} = A_{1,1} = A_{0,2} = 0$ are linear in $a^{\circ 3}$ (cubic in $a$) on $|J_0| = 6$ (4 affine degrees of freedom $\implies$ fix `c_fix`, solve 3 cubics in 3 variables via nested resultant `deg(U) = 81` in `9 ms`).
  3. **Verified result:** Lane 0 of $S^{(3)}(\tau_1, \tau_2)$ collapses from total degree 3 to **total degree 1**, so $(S^{(3)}_0 + c^{(3)}_0)^3$ stays total degree 3 and **Partial Round 0 is 100% annihilated in both variables simultaneously**. Both $d_2$ and $D_{\text{Res}}$ drop by $3\times$ ($d_2 = 3^{3+R_P}$, $D_{\text{Res}} = 3^{7+R_P}$), yielding a **$27\times$ speedup** in evaluation–interpolation resultant work.
- **Exact Mode-C Parameter-Counting Obstruction:** Any disjoint-support 2D plane $(J_1, J_2, J_0)$ with $x_0 = x_1 = 0$ has exactly
  $$(|J_1| - 3) + (|J_2| - 3) + (|J_0| - 2) = 16 - 8 = 8$$
  degrees of freedom. Mode-B uses $7$ of $8$ (leaving 1 free resampling coordinate `c_fix`). Annihilating Partial Round 1 as well in 2D (Mode C) requires $7 + 7 = 14 > 8$ equations — **strictly overdetermined**.
- **Contrast with 1D CICO-1 (`RF = 6`):** A single disjoint ray $(J_1, J_0)$ with $x_{15} = 0$ has $(|J_1| - 2) + (|J_0| - 1) = 16 - 3 = 13$ degrees of freedom. **Level-2 Degree Annihilation** enforces $e_0^T w_3 = e_0^T M P_{\ne 0} w_3 = 0$ on $d$ (2 deg-9 eqs, `<5 ms`) and $e_0^T w_2 = e_0^T M P_{\ne 0} w_2 = e_0^T w_1 = 0$ on $a$ (deg $(3,3,6)$ nested resultant, `<15 ms`), collapsing lane 0 of $S^{(3)}$ to **degree 0 (constant)** and lane 0 of $S^{(4)}$ to **degree $\le 1$** — annihilating **two full partial rounds** ($9\times$ degree drop to $D = 3^{R_P + 2}$) and breaking **`RF=6, RP=11` (17 rounds, $D = 1{,}594{,}323$)** in `89.9 s`!

---

## 4. Complete Triple-Verified Solved Ladder (51 / 51 Exact Witnesses)

Every witness below passed: (1) `-O3` C verifier, (2) independent frozen Python verifier `verify_n8c.py` (`poseidon_koalabear_ref.py`), and (3) a third clean-room Python verifier written directly from the Poseidon1 paper spec. Full 16-element witness vectors and SHA-256 digests are stored in [`evidence_n8c.json`](evidence_n8c.json).

### 4.1 Poseidon1 CICO-1 (`x[15] == 0`, `perm(x)[0] == 0`) — 27/27 Verified

| $R_F$ | $R_P$ | Total | Technique | Exact Degree $D$ | Attempts | Time (s) | Verifier |
|---:|---:|---:|---|---:|---:|---:|---|
| 2 | 0 | 2 | R0-skip + 0-PR affine bypass | 3 | 1 | 0.000 | PASS |
| 2 | 7 | 9 | R0-skip + 7-PR affine bypass | 3 | 1 | 0.000 | PASS |
| 2 | 14 | 16 | R0-skip + 14-PR affine bypass | 3 | 2 | 0.000 | PASS |
| 2 | 15 | 17 | R0-skip + 14-PR affine bypass | 9 | 3 | 0.000 | PASS |
| 2 | 16 | 18 | R0-skip + 14-PR affine bypass | 27 | 2 | 0.000 | PASS |
| 2 | 18 | 20 | R0-skip + 14-PR affine bypass | 243 | 1 | 0.011 | PASS |
| 2 | 20 | 22 | R0-skip + 14-PR affine bypass | 2,187 | 4 | 0.124 | PASS |
| 2 | 22 | 24 | R0-skip + 14-PR affine bypass | 19,683 | 1 | 0.307 | PASS |
| 2 | 24 | 26 | R0-skip + 14-PR affine bypass | 177,147 | 1 | 3.095 | PASS |
| **2** | **25** | **27** | R0-skip + 14-PR affine bypass | **531,441** | 1 | **12.309** | **PASS** |
| 4 | 0 | 4 | R0+R1 ray-skip + 0-PR bypass | 9 | 2 | 0.000 | PASS |
| 4 | 3 | 7 | R0+R1 ray-skip + 3-PR cubic bypass | 9 | 2 | 0.033 | PASS |
| 4 | 4 | 8 | R0+R1 ray-skip + 3-PR cubic bypass | 27 | 1 | 0.032 | PASS |
| 4 | 6 | 10 | R0+R1 ray-skip + 3-PR cubic bypass | 243 | 2 | 0.040 | PASS |
| 4 | 8 | 12 | R0+R1 ray-skip + 3-PR cubic bypass | 2,187 | 1 | 0.057 | PASS |
| 4 | 10 | 14 | R0+R1 ray-skip + 3-PR cubic bypass | 19,683 | 2 | 0.610 | PASS |
| 4 | 12 | 16 | R0+R1 ray-skip + 3-PR cubic bypass | 177,147 | 1 | 2.960 | PASS |
| **4** | **13** | **17** | R0+R1 ray-skip + 3-PR cubic bypass | **531,441** | 1 | **12.591** | **PASS** |
| 6 | 0 | 6 | R0+R1 ray-skip | 81 | 1 | 0.001 | PASS |
| 6 | 1 | 7 | R0+R1 ray-skip + Level-1 Annih. | 81 | 1 | 0.001 | PASS |
| 6 | 2 | 8 | R0+R1 ray-skip + Level-2 Annih. | 81 | 3 | 0.046 | PASS |
| 6 | 4 | 10 | R0+R1 ray-skip + Level-2 Annih. | 729 | 2 | 0.038 | PASS |
| 6 | 6 | 12 | R0+R1 ray-skip + Level-2 Annih. | 6,561 | 2 | 0.107 | PASS |
| 6 | 8 | 14 | R0+R1 ray-skip + Level-2 Annih. | 59,049 | 1 | 0.855 | PASS |
| 6 | 9 | 15 | R0+R1 ray-skip + Level-2 Annih. | 177,147 | 3 | 8.978 | PASS |
| 6 | 10 | 16 | R0+R1 ray-skip + Level-2 Annih. | 531,441 | 3 | 25.049 | PASS |
| **6** | **11** | **17** | R0+R1 ray-skip + **Level-2 Annih.** | **1,594,323** | 3 | **89.889** | **PASS** |

### 4.2 Official 2026 Ethereum Foundation Poseidon Zero-Test (`P(a_0) == (0, 0)`, `deg(P) == 7`) — 24/24 Verified

| $R_F$ | $R_P$ | Total | Technique | Inner $d_2$ | Resultant $D_{\text{Res}}$ | Attempts | Time (s) | Verifier |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 2 | 0 | 2 | $x_0=x_1=0$ + R0-skip + 0-PR affine bypass | 3 | 9 | 2 | 0.000 | PASS |
| 2 | 6 | 8 | $x_0=x_1=0$ + R0-skip + 6-PR affine bypass | 3 | 9 | 1 | 0.000 | PASS |
| 2 | 12 | 14 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 3 | 9 | 1 | 0.000 | PASS |
| 2 | 13 | 15 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 9 | 27 | 1 | 0.000 | PASS |
| 2 | 14 | 16 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 27 | 81 | 1 | 0.009 | PASS |
| 2 | 15 | 17 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 81 | 243 | 1 | 0.014 | PASS |
| 2 | 16 | 18 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 243 | 729 | 1 | 0.041 | PASS |
| 2 | 17 | 19 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 729 | 2,187 | 1 | 0.477 | PASS |
| 2 | 18 | 20 | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | 2,187 | 6,561 | 3 | 14.743 | PASS |
| **2** | **19** | **21** | $x_0=x_1=0$ + R0-skip + 12-PR affine bypass | **6,561** | **19,683** | 1 | **97.543** | **PASS** |
| 4 | 0 | 4 | $x_0=x_1=0$ + R0+R1 disjoint rays + 0-PR bypass | 9 | 81 | 2 | 0.020 | PASS |
| 4 | 1 | 5 | $x_0=x_1=0$ + R0+R1 disjoint rays + 1-PR bypass | 9 | 81 | 2 | 0.018 | PASS |
| 4 | 2 | 6 | $x_0=x_1=0$ + R0+R1 disjoint rays + 2-PR bypass | 9 | 81 | 1 | 0.010 | PASS |
| 4 | 3 | 7 | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | 9 | 81 | 1 | 0.359 | PASS |
| 4 | 4 | 8 | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | 27 | 243 | 2 | 0.018 | PASS |
| 4 | 5 | 9 | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | 81 | 729 | 1 | 0.026 | PASS |
| 4 | 6 | 10 | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | 243 | 2,187 | 1 | 0.172 | PASS |
| 4 | 7 | 11 | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | 729 | 6,561 | 2 | 2.592 | PASS |
| **4** | **8** | **12** | $x_0=x_1=0$ + R0+R1 disjoint rays + 3-PR bypass | **2,187** | **19,683** | 1 | **24.021** | **PASS** |
| 6 | 0 | 6 | $x_0=x_1=0$ + R0+R1 disjoint rays | 81 | 6,561 | 1 | 0.142 | PASS |
| 6 | 1 | 7 | $x_0=x_1=0$ + R0+R1 + **Mode-B 2D PR0 Annih.** | 81 | 6,561 | 2 | 0.384 | PASS |
| 6 | 2 | 8 | $x_0=x_1=0$ + R0+R1 + **Mode-B 2D PR0 Annih.** | 243 | 19,683 | 1 | 1.132 | PASS |
| 6 | 3 | 9 | $x_0=x_1=0$ + R0+R1 + **Mode-B 2D PR0 Annih.** | 729 | 59,049 | 1 | 8.443 | PASS |
| **6** | **4** | **10** | $x_0=x_1=0$ + R0+R1 + **Mode-B 2D PR0 Annih.** | **2,187** | **177,147** | 1 | **182.099** | **PASS** |

### 4.3 Verbatim Frontier Witnesses (Production `RF = 6`)

- **CICO-1 `RF=6, RP=11` (17 total rounds, `x[15]=0`, `perm(x)[0]=0`):**
  ```json
  [158202150, 592937440, 661809163, 610511904, 318406065, 663339539, 1110068427, 1326299273, 519518300, 1753725646, 2017668835, 498893625, 1751158992, 1064437272, 1721212715, 0]
  ```
- **Official Zero-Test `RF=6, RP=4` (10 total rounds, `deg(P)=7`, `a_0=(0,0)`, `P(a_0)=(0,0)`):**
  ```json
  [0, 0, 865022057, 299425396, 1473809001, 651926759, 498893010, 1526420343, 204040540, 652298235, 645512640, 874367192, 1087301439, 97512154, 1953570640, 59832330]
  ```
- **Official Zero-Test `RF=6, RP=3` (9 total rounds, `deg(P)=7`, `a_0=(0,0)`, `P(a_0)=(0,0)`):**
  ```json
  [0, 0, 828961576, 729209331, 763772707, 809686274, 1521487399, 39026028, 695117947, 1031996195, 854905936, 1948565465, 1977576900, 1158175014, 1241874812, 112627554]
  ```

---

## 5. Exact Complexity Wall & Gap to `RF = 6, RP = 8` and `RF = 6, RP = 9`

Under Mode-B 2D PR0 Degree-Annihilated Bivariate Resultant (the optimal disjoint-support 2D attack given the Mode-C obstruction $14 > 8$), every additional partial round $R_P \to R_P + 1$ multiplies $d_2$ by $3\times$ and $D_{\text{Res}}$ by $3\times$ (multiplying evaluation–interpolation cost by $\sim 9\times$ with Half-GCD scalar resultants, or $\sim 27\times$ with quadratic Euclidean scalar resultants):

| `RF=6` Zero-Test $R_P$ | Inner $d_2 = 3^{3+R_P}$ | Resultant $D_{\text{Res}} = 3^{7+R_P}$ | NTT Grid $N_1 \times N_2$ | Poseidon Evals | Status / Exact Cost |
|---:|---:|---:|---|---:|---|
| 0 | 81 | 6,561 | $2^{13} \times 2^7$ | $1.05 \times 10^6$ | **SOLVED & VERIFIED (0.142 s)** |
| 1 | 81 | 6,561 | $2^{13} \times 2^7$ | $1.05 \times 10^6$ | **SOLVED & VERIFIED (0.384 s)** |
| 2 | 243 | 19,683 | $2^{15} \times 2^9$ | $1.68 \times 10^7$ | **SOLVED & VERIFIED (1.132 s)** |
| 3 | 729 | 59,049 | $2^{16} \times 2^{10}$ | $6.71 \times 10^7$ | **SOLVED & VERIFIED (8.443 s)** |
| 4 | 2,187 | 177,147 | $2^{18} \times 2^{12}$ | $1.07 \times 10^9$ | **SOLVED & VERIFIED (182.099 s)** |
| 5 | 6,561 | 531,441 | $2^{20} \times 2^{13}$ | $8.59 \times 10^9$ | Wall (~25 min on 24 threads w/ Half-GCD res.) |
| 6 | 19,683 | 1,594,323 | $2^{21} \times 2^{15}$ | $6.87 \times 10^{10}$ | Wall (~3 hrs on 24 threads w/ Half-GCD res.) |
| 7 | 59,049 | 4,782,969 | $2^{23} \times 2^{16}$ | $5.50 \times 10^{11}$ | Wall (~1 day CPU / minutes multi-GPU) |
| **8 (Public Record)** | **177,147** | **14,348,907** | **$2^{24} \times 2^{18}$** | **$4.40 \times 10^{12}$** | **Exact KoalaBear $2^{24}$ NTT limit ($\sim 2^{48}$ ops; multi-GPU/cluster)** |
| **9 (Bounty Target)** | **531,441** | **43,046,721** | **$> 2^{24}$ (needs $2^{24}\!\cdot\!127$)** | **$3.52 \times 10^{13}$** | **Exceeds $2^{24}$ NTT; $\sim 2^{51.5}$ ops under Mode B** |

**Comparison to Multivariate Macaulay / Gröbner Modeling (`RF = 6, RP = r`):**
- In the reduced $(2 + R_P)$-variable system $(\tau_1, \tau_2, z_0, \dots, z_{R_P-1})$ ($R_P$ degree-3 partial-round equations + 2 degree-81 terminal equations), the Macaulay degree-of-regularity upper bound is $D_{\text{reg}} = 1 + 2 R_P + 160 = 161 + 2 R_P$, giving $\binom{163 + 3 R_P}{2 + R_P}$ columns (over $10^{12}$ columns already at $R_P = 6$).
- Direct evaluation–interpolation bivariate resultants avoid constructing any multivariate Macaulay matrix and run in $O(D_{\text{Res}})$ memory, reaching `RF=6, RP=4` in 3 minutes on a single CPU. Closing the remaining gap from `RP=4` to `RP=9` requires either (a) breaking out of disjoint-support planes via multi-round non-disjoint algebraic degree annihilation (e.g., overlapping-support Groebner / Bak–Hostettler / Sanso–Vitto control ideals to lower $D_{\text{Res}}$ by another $3^2$–$3^4\times$), or (b) GPU-accelerated Half-GCD resultant + mixed-radix $2^{24}\cdot 127$ NTT cluster execution.

---

## 6. Deliverables & Reproduction Commands

Files inside `n8c_poseidon_algebraic_cryptanalysis/` (zero compiled binaries in repo):
- `poseidon_koalabear_ref.py` — standalone exact frozen Python reference + 4 official frozen vector checks
- `poseidon_c.h` — zero-division Montgomery KoalaBear Poseidon1 + precomputed radix-2 NTT + Newton division + Knuth–Schönhage Half-GCD + Cantor–Zassenhaus root finder
- `poseidon_attack.c` — complete algebraic attack suite (`self-test`, `cico1`, `zerotest`, `ladder`)
- `verify_n8c.py` — independent pure-Python exact fail-closed verifier
- `evidence_n8c.json` — full machine-readable verification receipts and all 51 exact witnesses
- `FINDINGS_N8C.md` — this report
- `.gitignore` — excludes compiled binaries and scratch outputs

**Exact Reproduction:**
```bash
# 1. Verify frozen official vectors in Python
python3 poseidon_koalabear_ref.py

# 2. Compile C solver into /tmp/opencode/ (zero warnings under -Werror)
mkdir -p /tmp/opencode
gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror poseidon_attack.c -o /tmp/opencode/poseidon_attack -lm

# 3. Verify frozen vectors in C + run individual frontier attacks
/tmp/opencode/poseidon_attack self-test
/tmp/opencode/poseidon_attack cico1 6 11
/tmp/opencode/poseidon_attack zerotest 6 4

# 4. Independently verify all 51 witnesses in evidence_n8c.json
python3 verify_n8c.py evidence_n8c.json
```
