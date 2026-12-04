# Stage N9-C Findings — Non-Disjoint, Pair-Linearized, and Mode-B+ Algebraic Cryptanalysis of Poseidon1 (`CICO-1` & Official 2026 `Zero-Test` over KoalaBear)

**Branch:** `neon/catalytic-phase-frontier`  
**Assigned Directory:** `n9c_poseidon_non_disjoint_attack/`  
**Frozen Specification (Unaltered):** Exp 51 Poseidon1 (`khovratovich/poseidon-tools` commit `60075da7c0521d9493749a035b1f30d4eda37138`, canonical digest `d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648` from `../n8c_poseidon_algebraic_cryptanalysis/poseidon_koalabear_ref.py`).  
**Field & Cipher Parameters:** KoalaBear prime $p = 2^{31} - 2^{24} + 1 = 2130706433$ ($p - 1 = 2^{24} \cdot 127$, $g = 3$), extension $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 - 3)$, width $t = 16$, cubic S-box $\alpha = 3$, Cauchy MDS $M_{i,j} = (i - 16 - j)^{-1} \bmod p$ in every round, compression hash $H(x) = \Pi(x) + x \pmod p$.  
**Hardware / Concurrency Budget:** AMD Ryzen 9 5900X, strictly capped to **`OMP_NUM_THREADS=8`** and `< 6 GiB` peak RAM; `gcc 15.2.0` (`-O3 -march=native -fopenmp -Wall -Wextra -Werror`).

---

## 1. Executive Summary & Honest Claim Ceiling (`L0..L8`)

Stage N9-C broke past Stage N8-C's frontier across **all six `(Problem, R_F)` families** (all 17/17 new witnesses triple-verified bit-exact across C solver, frozen reference `poseidon_koalabear_ref.py`, and an independent clean-room Python verifier, with `0` failures) while strictly respecting `OMP_NUM_THREADS=8`:

| Problem | Full Rounds $R_F$ | Stage N8-C Record (24 thr) | **Stage N9-C Record (8 thr)** | Gain | Exact Stage N9-C Technique | Measured Degree(s) | Wall Time (8 thr) |
|---|---:|---:|---:|---:|---|---:|---:|
| **CICO-1** | 2 (`1+1`) | `RP=25` (27r) | **`RP=27` (29r)** | **+2r** | 14-PR affine + AVX2 Split-NTT CZ | $D = 4{,}782{,}969$ | `50.303 s` |
| **CICO-1** | 4 (`2+2`) | `RP=13` (17r) | **`RP=20` (24r)** | **+7r** | **Pair-Linearized $r_b=8$ Bypass ($243\times$ drop)** | $D = 4{,}782{,}969$ | `96.804 s` |
| **CICO-1** | **6 (`3+3`)** | `RP=11` (17r) | **`RP=14` (20r)** | **+3r** | **Pair-Linearized Level-3.5 ($D = 2\cdot 3^{R_P}$, $4.5\times$ drop)** | **$D = 9{,}565{,}938$** | `382.942 s` |
| **Official Zero-Test** | 2 (`1+1`) | `RP=19` (21r) | **`RP=20` (22r)** | **+1r** | 12-PR affine + AVX2 Split-NTT + 12-NTT HGCD Res | $d_2 = 19{,}683,\; D_{\text{Res}} = 59{,}049$ | `326.466 s` |
| **Official Zero-Test** | 4 (`2+2`) | `RP=8` (12r) | **`RP=10` (14r)** | **+2r** | **Symmetric $r_b=(4,4)$ C-Macaulay ($9\times$–$27\times$ speedup)** | $d_2 = 6{,}561,\; D_{\text{Res}} = 59{,}049$ | `78.207 s` |
| **Official Zero-Test** | **6 (`3+3`)** | `RP=4` (10r) | **`RP=5` (11r)** | **+1r** | **Mode-B+ 8th-DoF Macaulay + Closed-Form $\ell(\tau_1)^K$ Deflation** | **$d_2 = 4{,}374,\; D_{\text{aff}} = 531{,}441$** | **`320.736 s`** |

**Honest Verification & Claim Ceiling:**
- **L5 Live-Broken & Triple-Verified (`17/17 PASS, 0 FAIL`):** Production `RF=6` Official Zero-Test up to **`RP=5` (11 total rounds)**; production `RF=6` CICO-1 up to **`RP=14` (20 total rounds)**; `RF=4` Official Zero-Test up to **`RP=10` (14r)**; `RF=4` CICO-1 up to **`RP=20` (24r)**; `RF=2` Official Zero-Test up to **`RP=20` (22r)**; `RF=2` CICO-1 up to **`RP=27` (29r)**.
- **L4 Proven Obstructions & Unsolved Workstation Wall:** Official 2026 `Zero-Test` at `RF=6, RP=6` (12r) through `RP=9` (15r, bounty target) and full production `RP=20` are **NOT** solved on this workstation. Under Mode-B+, we empirically benchmarked `RF=6, RP=6` (`256` slices at $d_2 = 13{,}122, N_y = 16{,}384$) at `5.088 ms/slice` on 8 threads $\implies$ `~138.9 min` (`2.3 hrs`) per attempt on 8 threads (`~46 min` on 24 threads). `RP=8` (2026 public record) sits at $d_2 = 118{,}098 < 2^{17}$ and $D_{\text{aff}} = 3^{15} = 14{,}348{,}907 < 2^{24}$ ($\sim 2^{47.9}$ field ops, multi-GPU/cluster scale), while `RP=9` crosses KoalaBear's $2^{24}$ radix-2 NTT ceiling at $D_{\text{aff}} = 3^{16} = 43{,}046{,}721$ ($\sim 2^{51.1}$ ops).
- **No-Cheating Note on Target Spec:** The frozen target in `../n8c_poseidon_algebraic_cryptanalysis/poseidon_koalabear_ref.py` is **Poseidon1** (Cauchy MDS $M$ in all rounds, not Poseidon2's diagonal $M_I$). Per strict frozen-spec rules, we attacked the exact unaltered specification bit-for-bit.

---

## 2. New Algebraic Breakthroughs (Theorems 1–4)

### Theorem 1 — Pair-Linearization & Level-3.5 Degree Annihilation (`RF = 6` CICO-1, $D = 2 \cdot 3^{R_P}$)
For CICO-1 ($x_{15} = 0$), the input constraint on $S^{(1)} + c^{(1)} = t d + a$ is a single linear condition $\sum_j \alpha_j d_j = 0$ and $\sum_j \alpha_j a_j = \text{rhs}_{15}$ where $\alpha_j = (M^{-1})_{15, j}$. Grouping $2k$ lanes of $J_0$ into pairs $(p_m, q_m)$ satisfying $\alpha_{p_m} a_{p_m} + \alpha_{q_m} a_{q_m} = 0$ makes $a_{q_m}^3 = -(\alpha_{p_m}/\alpha_{q_m})^3 a_{p_m}^3$, so $b = M a^{\circ 3} + c^{(2)}$ becomes **strictly affine-linear** in $z_m = a_{p_m}^3$.
- Using $|J_1| = 5$ (one-time universal ray $d$ solving $e_0^T (M P_{\ne 0})^j M v^{\circ 3} = 0$ for $j = 0, 1, 2$, cached in `2.15 s`) and $|J_0| = 11$ partitioned into **4 pairs + 3 unpaired lanes** (4 linear vars $z_0..z_3$ + 2 cubic vars $t_0, t_1$):
  1. Three linear equations $W_2^{(0..2)} b = 0$ eliminate $z_0, z_1, z_2$ linearly in $(z_3, t_0, t_1)$.
  2. Three quadratic equations $W_1^{(0)} b^{\circ 2} = 0$, $W_1^{(1)} b^{\circ 2} = 0$, and $3 W_1^{(2)} b^{\circ 2} = \gamma_1^*$ — where $\gamma_1^* = (-M_{0,0}^{-1} e_0^T (M P_{\ne 0})^3 w_3)^{1/3}$ cancels the $\tau^3$ term of $S^{(6)}_0(\tau)$ without forcing $S^{(5)}_0$ to be constant — have degree $2$ in $z_3$ and degree $6$ in $(t_0, t_1)$, solving via a tiny `(4, 16, 256)` nested resultant in **`~2 ms`** per `RP`.
- **Verified Exact Degree Drop:** Lane-0 degrees at $(S^{(3)}_0, S^{(4)}_0, S^{(5)}_0, S^{(6)}_0)$ drop to **`(0, 0, 1, 2)`**, collapsing $\deg(\Pi_0(\tau))$ to
  $$D = 2 \cdot 3^{R_P} \qquad (R_P \ge 4)$$
  — an exact **$4.5\times$ degree reduction** below Stage N8-C Level-2 ($3^{R_P + 2}$). Verified bit-exact from `RP=4` ($162$) through `RP=14` ($9{,}565{,}938$).
- **Theoretical Chained Degree-1 Ceiling:** By requiring only $\deg(S^{(3+k)}_0) \le 1$ (instead of $0$) at each partial round, each $\tau^2$-equation expresses the constant term $\alpha_0^{(k)}$ linearly in $b$ on the variety, keeping every subsequent $\tau^3$-equation quadratic and $\tau^2$-equation cubic in $b$, reducing equation cost from $3$ to $2$ per partial round (theoretical 1D ceiling $L = 6$ partial rounds: $2 \cdot 6 = 12 \le 13$ DoF).

### Theorem 2 — Pair-Linearized $r_b = 8$ Partial-Round Bypass (`RF = 4` CICO-1, $243\times$ Drop)
On `RF = 4` CICO-1, partitioning $|J_1| = 15$ into **5 pairs + 5 unpaired lanes** ($|J_0| = 1$, resampled across $j_0 \in \{0,\dots,15\}$) eliminates 5 linear pair variables using the first 5 partial-round equations $e_0^T (M P_{\ne 0})^j v = 0$ ($j = 0..4$), reducing the remaining 3 bypasses ($j = 5, 6, 7$) to **3 pure cubics in 3 variables** (solved in `< 50 ms`). This bypasses **$r_b = 8$ partial rounds** (vs N8-C's $r_b = 3$, a **$243\times$ degree drop** to $D = 3^{2 + \max(0, R_P - 8)}$), jumping `RF = 4` CICO-1 by **+7 rounds** from `RP=13` (17r) to **`RP=20` (24r)**.

### Theorem 3 — Symmetric $r_b = (4, 4)$ Macaulay Bypass (`RF = 4` Zero-Test, $9\times$–$27\times$ Speedup)
On `RF = 4` Zero-Test ($x_0 = x_1 = 0$), partitioning $16 = 7 + 7 + 2$ ($|J_1| = |J_2| = 7$, $|J_0| = 2$) gives 4 projective variables per ray for 4 cubic bypass equations. Our AVX2 4-variable sparse Macaulay + multiplication-matrix Krylov solver ($D = 9$, `715` columns, quotient dim `81`) solves each ray in **`~10 ms`**, cutting both $d_2$ and $D_{\text{Res}}$ by $3\times$ ($d_2 = 3^{2 + R_P - 4}$, $D_{\text{Res}} = 3^{4 + R_P - 4}$), jumping `RF = 4` Zero-Test from `RP=8` (12r) to **`RP=10` (14r)** in `78.2 s`. (Asymmetric bypasses $(4, 3)$ and $(5, 3)$ were also tested and proved to yield zero reduction in $(d_2, D_{\text{Res}})$ because $\min(r_{b1}, r_{b2})$ governs both degrees.)

### Theorem 4 — Mode-B+ 8th-DoF Corner Annihilation + Closed-Form $\ell(\tau_1)^K$ Deflation (`RF = 6` Zero-Test)
On any disjoint-support 2D plane $(|J_1| = 4, |J_2| = 6, |J_0| = 6)$ for `RF = 6` Zero-Test (`8` total DoF), Stage N8-C's Mode-B spent `7` DoF to collapse $\deg(S^{(3)}_0) \le 1$, leaving `1` unused DoF (`c_fix`).
- **8th-DoF Corner Annihilation ($B_{0,3} = 0$):** Enforcing $[\tau_2^3] S^{(4)}_0(\tau_1, \tau_2) = 0$ fixes $A_{0,1} = (-M_{0,0}^{-1} \sum_{k=1}^{15} M_{0,k} (M (v^{(2)})^{\circ 3})_k)^{1/3}$, adding one degree-6 equation on $a$ (4 variables, degrees `(3, 3, 3, 6)`, $D_{\text{reg}} = 12$, `1,820` Macaulay columns, Bézout `162`). Our C AVX2 4-variable Macaulay solver solves this in **`0.11 s`**, dropping $\deg_{\tau_2}(S^{(4)}_0)$ from $3$ to $2$ and cutting the final inner degree by an **exact $1.5\times$** across all $R_P \ge 2$:
  $$d_2 = 2 \cdot 3^{2 + R_P} \qquad (\text{vs. Mode-B } 3^{3 + R_P}).$$
- **Closed-Form Resultant Deflation:** Killing only the $(0, 3)$ corner makes the leading $\tau_2$-term of $S^{(4)}_0$ equal to $\ell(\tau_1)\tau_2^2$ where $\ell(\tau_1) = B_{1,2}\tau_1 + B_{0,2}$ is a known linear form, inflating the raw Sylvester resultant by roots at $\tau_2 = \infty$ to degree $2 \cdot 3^{R_P + 2 n_{\text{fr}}}(3^{R_P - 2} + 1)$. We discovered and verified bit-exact across `(RP, n_fr) = (2,0), (3,0), (4,0), (2,1), (3,1)` and full `RF = 6` `(2,3), (3,3), (4,3), (5,3)` that the **entire** extraneous factor is identically $\ell(\tau_1)^K$ with exact closed-form multiplicity:
  $$K(R_P, n_{\text{fr}}) = 3^{R_P + 2 n_{\text{fr}}} \cdot \left(2 \cdot 3^{R_P - 2} - 1\right) \qquad (R_P \ge 2).$$
  For full `RF = 6` ($n_{\text{fr}} = 3$), $K(2,3) = 6{,}561$, $K(3,3) = 98{,}415$, $K(4,3) = 1{,}003{,}833$, and $K(5,3) = 9{,}388{,}791$. Dividing $\text{Res}_{\tau_2}(f_0, f_1)$ pointwise by $\ell(\tau_1)^K$ at every outer point $\tau_1$ recovers the exact affine resultant $\widetilde{R}(\tau_1)$ of degree $D_{\text{aff}} = 3^{7 + R_P}$ with zero aliasing, cutting `RF = 6, RP = 5` grid evaluations from `8.59B` (N8-C Mode-B) to **`2.45B`** (`3.50×` fewer evals) and solving **`RF = 6, RP = 5` (11 rounds)** in **`320.736 s`** on 8 threads.

---

## 3. Proven Mathematical Obstructions (`L4`)

1. **Overlapping-Support Invertibility & Coupled Affine Line Obstruction:**
   - Because the Cauchy MDS $M$ is invertible, $S^{(2)}(t_1, t_2) = M((t_1 d^{(1)} + t_2 d^{(2)} + a)^{\circ 3})$ reduces to a degree-1 affine plane in $(t_1^3, t_2^3)$ **if and only if** $(J_1, J_2, J_0)$ are pairwise disjoint (all cross terms must vanish coordinatewise).
   - For a coupled overlapping affine line $S^{(1)}(t) + c^{(1)} = a t + b$ under `Zero-Test` (14 free input directions $\implies$ 28 parameters, 26 projective DoF), exact finite-field Jacobian rank measurements over KoalaBear confirm **full rank $2k$** for dropping $k$ lanes of $S^{(2)}(t)$ to degree $\le 1$ for every $k \le 13$ (affine dim $28 - 2k$, collapsing to trivial $a = 0$ at $k \ge 14$). Because at least $3$ lanes of $S^{(2)}(t)$ must remain cubic in $t$, $S^{(3)}(t)$ retains degree $9$ in $t$ (strictly worse than disjoint $\tau = t^3$ which achieves degree $3$ in $\tau$). The same full-rank obstruction (`rank = 2k` for $k \le 7$, trivial at $k \ge 8$) holds for 8 free inputs $x_0..x_7$.
2. **Tightness of the $\gamma_1$-Shift MDS Bound at Full Round 2:**
   - Allowing a translation $\gamma_1 v^{(1)}$ in $b$ at $S^{(2)}$ (yielding $S^{(2)} + c^{(2)} = (\tilde{\tau} - \gamma_1)v^{(1)} + b$ with disjoint $v^{(1)}, b$) beats Stage N8-C's naive $17 - s > 16 - s$ count by $+1$, giving an exact $s$-equation / $s$-unknown linear system that **does** skip 3 consecutive full rounds (`R0+R1+R2`) in 1D when $m = 0$ (unconstrained inputs). However, with $m \ge 1$ input constraints (`CICO-1`: $m=1$; `Zero-Test`: $m=2$), $v^{(1)}$ can have at most $z \le s - 1 - m$ zeros, leaving $z + 1 \le s - m < s + m$ unknowns for $s + m$ equations on $(b, \gamma_1)$ — **strictly overdetermined by $2m$ equations**.
3. **2D Mode-C Obstruction ($14 > 8$) & Gröbner / FreeLunch / FGLM Suboptimality:**
   - Even with Chained Degree-1 annihilation, 2D `Zero-Test` still requires $7 + 7 = 14 > 8$ equations to annihilate both `PR0` and `PR1` on a disjoint plane.
   - Exact Hilbert-series degrees of regularity $D_{\text{reg}}$ (Section 5 below) show all four Macaulay/FreeLunch polynomial modelings (`M1` reduced $1+R_P$ vars, `M2` $17+R_P$ vars, `M3` $33+R_P$ vars, `M4` $49+R_P$ vars) require $\ge 2^{70}$ ops already at `RP = 5` and $\ge 2^{97}$ ops at `RP = 8` — **$2^{31}\times$ to $2^{49}\times$ worse** than Mode-B+ Resultant. Moreover, even a hypothetical **zero-cost DRL Gröbner oracle** followed by Wiedemann-FGLM costs $\ge D_{\text{sol}}^2 = 3^{14 + 2 R_P}$, which is **$3^4 = 81\times$ worse** than Mode-B+ Evaluation–Interpolation Resultant's $O(D_{\text{aff}} \cdot d_2) = O(3^{10 + 2 R_P})$.

---

## 4. High-Performance C Engine Benchmarks (`OMP_NUM_THREADS=8`)

Every low-level primitive in `poseidon_n9c.h` passed bit-exact fuzzing (`150/150` Half-GCD vs schoolbook scalar resultants including forced degree drops and common roots; bit-exact AVX2 Sparse-PR vs dense scalar across all `RF`, `RP`, and `start_round`; bit-exact `split_ntt_interpolate`):

- **Exact Grassi et al. Sparse Partial-Round Equivalence + AVX2 8-wide Montgomery Poseidon1** (`RF=6, RP=5, start_round=2, n_out=2`): **`49.51M perms/sec`** on 8 threads (`~26×` per-thread speedup over N8-C's `5.71M` on 24 threads).
- **Fused-Dot2 AVX2 Schoolbook Scalar Resultant:** `0.553 ms` at $d=1{,}458$; `2.712 ms` at $d=4{,}374$ (`6.1×` faster than scalar); **12-NTT Half-GCD Resultant** crosses over at $d \approx 15{,}000$ (`38.2 ms` at $d = 19{,}683$).
- **AVX2 4-Variable Sparse Macaulay + Krylov Solver:** `0.01 s` (`715` cols, $B=81$) and `0.11 s` (`1,820` cols, $B=162$).
- **Head-to-Head on N8-C's Headline `RF=6, RP=4` Zero-Test:** N8-C took `182.099 s` on 24 threads; Stage N9-C Mode-B+ solved it in **`32.081 s` on 8 threads** (**`5.68×` wall-clock / `17.0×` per-thread speedup**).

---

## 5. Complete Triple-Verified Stage N9-C Witness Ladder (`17 / 17 PASS, 0 FAIL`)

Every witness below passed: (1) C solver check, (2) frozen Python reference `poseidon_koalabear_ref.py`, and (3) clean-room Python verifier (`verify_n9c.py evidence_n9c.json`). Full 16-element witness vectors and SHA-256 receipts are in [`evidence_n9c.json`](evidence_n9c.json).

| Problem | $R_F$ | $R_P$ | Total | Exact Method | Inner $d_2$ | Uni / Aff Deg | Att | Time (8t) | Triple-Verify |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| **CICO-1** | 2 | 26 | 28 | 14-PR affine + AVX2 Split-NTT CZ | 1,594,323 | 1,594,323 | 2 | 19.437 s | **PASS** |
| **CICO-1** | **2** | **27** | **29** | 14-PR affine + AVX2 Split-NTT CZ | **4,782,969** | **4,782,969** | 1 | **50.303 s** | **PASS** |
| **CICO-1** | 4 | 17 | 21 | Pair-Linearized $r_b=8$ + AVX2 Split-NTT CZ | 177,147 | 177,147 | 1 | 1.012 s | **PASS** |
| **CICO-1** | 4 | 18 | 22 | Pair-Linearized $r_b=8$ + AVX2 Split-NTT CZ | 531,441 | 531,441 | 1 | 5.893 s | **PASS** |
| **CICO-1** | 4 | 19 | 23 | Pair-Linearized $r_b=8$ + AVX2 Split-NTT CZ | 1,594,323 | 1,594,323 | 1 | 12.563 s | **PASS** |
| **CICO-1** | **4** | **20** | **24** | Pair-Linearized $r_b=8$ + AVX2 Split-NTT CZ | **4,782,969** | **4,782,969** | 2 | **96.804 s** | **PASS** |
| **CICO-1** | 6 | 11 | 17 | Pair-Linearized Level-3.5 ($D = 2\cdot 3^{R_P}$) | 354,294 | 354,294 | 6 | 13.942 s | **PASS** |
| **CICO-1** | 6 | 12 | 18 | Pair-Linearized Level-3.5 ($D = 2\cdot 3^{R_P}$) | 1,062,882 | 1,062,882 | 3 | 63.305 s | **PASS** |
| **CICO-1** | 6 | 13 | 19 | Pair-Linearized Level-3.5 ($D = 2\cdot 3^{R_P}$) | 3,188,646 | 3,188,646 | 2 | 44.304 s | **PASS** |
| **CICO-1** | **6** | **14** | **20** | Pair-Linearized Level-3.5 + Karatsuba-NTT CZ | **9,565,938** | **9,565,938** | 3 | **382.942 s** | **PASS** |
| **Zero-Test** | **2** | **20** | **22** | 12-PR affine + AVX2 Split-NTT + HGCD Res | **19,683** | **59,049** | 1 | **326.466 s** | **PASS** |
| **Zero-Test** | 4 | 9 | 13 | Symmetric $r_b=(4,4)$ Macaulay + AVX2 Res | 2,187 | 19,683 | 1 | 3.163 s | **PASS** |
| **Zero-Test** | **4** | **10** | **14** | Symmetric $r_b=(4,4)$ Macaulay + AVX2 Res | **6,561** | **59,049** | 1 | **78.207 s** | **PASS** |
| **Zero-Test** | 6 | 2 | 8 | Mode-B+ 8th-DoF + Deflation ($K=6{,}561$) | 162 | 19,683 | 1 | 0.970 s | **PASS** |
| **Zero-Test** | 6 | 3 | 9 | Mode-B+ 8th-DoF + Deflation ($K=98{,}415$) | 486 | 59,049 | 1 | 3.304 s | **PASS** |
| **Zero-Test** | 6 | 4 | 10 | Mode-B+ 8th-DoF + Deflation ($K=1{,}003{,}833$) | 1,458 | 177,147 | 1 | 32.081 s | **PASS** |
| **Zero-Test** | **6** | **5** | **11** | **Mode-B+ 8th-DoF + Deflation ($K=9{,}388{,}791$)** | **4,374** | **531,441** | **1** | **320.736 s** | **PASS** |

### Verbatim New Production `RF = 6` Frontier Witnesses
- **Official Zero-Test `RF=6, RP=5` (11 total rounds, `deg(P)=7`, `a_0=[0,0]`, `P(a_0)=[0,0]`):**
  ```json
  [0, 0, 172068608, 2120562702, 1504169651, 1163174507, 1249719293, 1356218537, 819266417, 1933744939, 732758798, 408780817, 1497801240, 2122416756, 1308818130, 421631003]
  ```
- **CICO-1 `RF=6, RP=14` (20 total rounds, `x[15]=0`, `perm(x)[0]=0`):**
  ```json
  [1819474709, 919547061, 275542980, 309614549, 682400416, 1432576658, 898294250, 861905359, 1952586241, 779776471, 576292377, 762557098, 869630750, 617263049, 1727049359, 0]
  ```
- **CICO-1 `RF=4, RP=20` (24 total rounds, `x[15]=0`, `perm(x)[0]=0`):**
  ```json
  [852662370, 168844291, 697966032, 942021424, 14918842, 1445005412, 2095538998, 995398704, 1233985737, 786156429, 694823725, 584037996, 1352337401, 1425080161, 1423811926, 0]
  ```
- **Official Zero-Test `RF=4, RP=10` (14 total rounds, `deg(P)=7`, `a_0=[0,0]`, `P(a_0)=[0,0]`):**
  ```json
  [0, 0, 1625457387, 2103893259, 851797068, 227793166, 98186072, 284664237, 308161952, 1991631731, 1650729622, 1823079018, 164155861, 406395137, 1793539939, 1743620272]
  ```

---

## 6. Production `RF = 6` Security Margin & Complexity Curve (Mode-B+ vs Gröbner/Macaulay)

| `RF=6` Zero-Test $R_P$ | Mode-B+ $d_2$ | Mode-B+ $D_{\text{aff}}$ | Mode-B+ Field Ops | Post-GB Wiedemann-FGLM LB | Macaulay M1 ($1+R_P$ vars, $D_{\text{reg}}$, BW ops) | Status |
|---:|---:|---:|---:|---:|---:|---|
| 2 (8r) | 162 | 19,683 | $2^{32.5}$ | $2^{28.5}$ | $D=163,\; 2^{39.0}$ | **L5 SOLVED (`0.97 s`)** |
| 3 (9r) | 486 | 59,049 | $2^{35.9}$ | $2^{31.7}$ | $D=165,\; 2^{49.9}$ | **L5 SOLVED (`3.30 s`)** |
| 4 (10r) | 1,458 | 177,147 | $2^{39.4}$ | $2^{34.9}$ | $D=167,\; 2^{60.3}$ | **L5 SOLVED (`32.08 s`)** |
| **5 (11r)** | **4,374** | **531,441** | **$2^{42.7}$** | **$2^{38.0}$** | **$D=169,\; 2^{70.2}$** | **L5 SOLVED (`320.74 s`, NEW RECORD)** |
| 6 (12r) | 13,122 | 1,594,323 | $2^{46.1}$ | $2^{41.2}$ | $D=171,\; 2^{79.7}$ | L4 Benchmarked (`138.9 min` on 8t / `~46 min` on 24t) |
| 7 (13r) | 39,366 | 4,782,969 | $2^{49.5}$ | $2^{44.4}$ | $D=173,\; 2^{88.9}$ | L4 Multi-GPU / ~14h CPU |
| **8 (Public Rec)** | **118,098** | **14,348,907** | **$2^{52.8}$** | **$2^{47.5}$** | **$D=175,\; 2^{97.9}$** | **L4 Inside $2^{24}$ NTT; multi-GPU cluster** |
| **9 (Bounty)** | **354,294** | **43,046,721** | **$2^{56.1}$** | **$2^{50.7}$** | **$D=177,\; 2^{106.6}$** | **L4 Exceeds $2^{24}$ NTT ($2^{24}\cdot 127$ needed)** |
| 12 (18r) | 9,565,938 | 1,162,261,467 | $2^{66.1}$ | $2^{60.2}$ | $D=183,\; 2^{131.7}$ | L4 Exceeds generic $2^{62}$ Zero-Test search |
| 20 (Prod) | $6.3\times 10^{10}$ | $7.6\times 10^{12}$ | $2^{92.4}$ | $2^{85.6}$ | $D=199,\; 2^{190.7}$ | L4 Full production security margin intact |

*(Note: Mode-B+ Field Ops column counts exact unvectorized scalar field multiplications `D_aff * (955*d2 + 18*d2*log2(d2)^2)`; Post-GB Wiedemann-FGLM LB lists `D_aff^2` alone ignoring the exponential Gröbner computation itself and the large row-weight factor.)*

---

## 7. Deliverables & Exact Reproduction Commands

Files inside `n9c_poseidon_non_disjoint_attack/` (zero compiled binaries):
- `poseidon_n9c.h` — KoalaBear Montgomery field, exact Grassi et al. Sparse Partial-Round Equivalence, AVX2 8-wide Poseidon1, OpenMP-AVX2 NTT (`<= 2^24`), Split-NTT exact interpolation, Fused-Dot2 AVX2 + 12-NTT Half-GCD exact scalar resultant, Karatsuba-NTT Cantor–Zassenhaus
- `poseidon_n9c.c` — complete Stage N9-C solver suite (`self-test`, `cico1`, `zerotest`, `bench-rp6`) with built-in C AVX2 4-variable sparse Macaulay solver
- `algebraic_analysis_n9c.py`, `verify_theorems_n9c.py`, `prep_subspaces_n9c.py`, `find_universal_rays_n9c.py` — exact KoalaBear symbolic/finite-field theorem verifiers, Jacobian rank obstruction scripts, and Hilbert/Macaulay calculators
- `build_evidence_n9c.py` — machine-readable evidence generator
- `verify_n9c.py` — standalone fail-closed pure-Python triple-verifier
- `evidence_n9c.json` — all 17 triple-verified witnesses, timings, theorems, benchmarks, and complexity curves
- `FINDINGS_N9C.md` — this report
- `.gitignore` — excludes compiled binaries, `__pycache__/`, and scratch files

```bash
# 1. Compile with strict -Werror into /tmp/opencode/
mkdir -p /tmp/opencode
gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror poseidon_n9c.c -o /tmp/opencode/poseidon_n9c -lm

# 2. Verify frozen vectors & reproduce headline production RF=6 records (8 threads)
OMP_NUM_THREADS=8 /tmp/opencode/poseidon_n9c self-test
OMP_NUM_THREADS=8 /tmp/opencode/poseidon_n9c zerotest 6 5 -v
OMP_NUM_THREADS=8 /tmp/opencode/poseidon_n9c cico1 6 14 -v
OMP_NUM_THREADS=8 /tmp/opencode/poseidon_n9c cico1 4 20

# 3. Independently triple-verify all 17 witnesses in evidence_n9c.json
python3 verify_n9c.py evidence_n9c.json
```
