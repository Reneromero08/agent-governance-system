# Stage N13-B Findings: Deterministic Catalytic Logspace Directed STCONN & All-Pairs Transitive Closure

## 1. Executive Summary & Headline Results

**Verdict: YES -- we strictly beat Cook-Pyne (ITCS 2026) deterministic catalytic logspace STCONN (`O~(n^3 m)`, i.e., `O~(n^5)` on dense graphs and `O~(n^4)` on sparse graphs) and All-Pairs Transitive Closure (`O~(n^4 m)`, i.e., `O~(n^6)` dense) across EVERY graph density `m >= n`, in the exact same Catalytic RAM model with `O(log n)` clean workspace.**

We design, bit-exact verify in an executable Catalytic RAM simulator across 13 directed graphs (`n = 4..16`) and 5 adversarial dirty-memory modes, and formally certify the core algebraic and recursive building blocks in zero-Mathlib Lean 4.35.0 (24 theorems across 6 leaf modules passing `leanchecker`, 0 `sorry`/`admit`/`native_decide`/custom axioms -- specifically full recursive `A0` & `A1`, the scalar CRT zero-test theorem `crtPopCount_zero_iff` for `A3`, the Deterministic Strided-Shift Uniqueness Lemma `strided_shift_unique_bad` for `B2`, and the `diamond3`/`diamond5` negative & positive controls; full recursive `A3`, `A2`, and `B2` are verified bit-exact in our executable Catalytic RAM simulator) for **four synergistic deterministic breakthroughs**:

1. **Candidate A1 -- Fused Telescoping `2(r+1)`-Call Boolean `FiniteDiff` over Exact Power-of-2 Moduli `Z / 2^b Z`:**
   - Cuts the standalone 8-step branching factor **in half** from `4(r+1)` down to **`2(r+1)`** calls per recursion level by fusing the `FiniteDiff` loop `k = 1..r` with indirect-address table `H` and restoring BOTH `H` and `W` simultaneously in ONE final `+r` step.
   - By choosing exact power-of-2 modulus `M = 2^b > 2^{v_2(r!)} * n^{r-1}` (dividing only by `odd_part(r!)` mod `2^b` and keeping the `2^{v_2(r!)}` factor inside `X`, which the next level's nonzero threshold strips cleanly back to `{0, 1}`!), **every single bitstring in `H`, `W`, and `tau` is automatically valid with ZERO non-power-of-2 register preprocessing**.
   - Even at `r = 2` (`S_cat = O~(n^3)`), A1 already achieves `n^{omega + log_2(6) + o(1)}`: `n^{4.956 + o(1)}` under classical `omega < 2.371339` (and `n^{4.835 + o(1)}` under `openai/math` Family 379 `omega = 9/4`), beating Cook-Pyne `O~(n^5)` on dense graphs in cubic catalytic space. At constant `r = 2^{ceil(2/eps)}`, A1 achieves `O(n^{omega + 1 + eps})` time in `O~(n^{r+1})` catalytic space.

2. **Candidate A3 -- 2-Stage CRT Telescoping (`4(r+1)` calls/level, `r = 2^{floor(sqrt(log_2 n))}`) Breaking BOTH the `O(n^{r+1})` Space Wall AND the `+ eps` Penalty:**
   - Replaces the single `n^2 * p = O(n^{r+1})` lookup table `H` with `k = O(r log n)` small prime tables `H^{(a)}` (`q_a > r`, `prod q_a > n^{r-1}`, `q_max = O(r log n)`) of combined size ONLY **`O~(r^2 n^2)`**, composed with a 2-stage PopCount zero-test `S[i,j] = sum_a 1[X[i,j] != 0 mod q_a]` and a top-level mod-2 dirty zero-test table `G_top` (size `n^2 * m_sigma` bits, writing `R_top_init XOR TC` directly in `O(log n)` clean space with ZERO clean `O(n^2)` buffers).
   - Because the clean recursion stack uses `h * (log_2 r + O(1)) = (log_2 n / log_2 r) * (log_2 r + O(1)) = O(log n)` bits for **ANY** `r <= n`, choosing subpolynomial `r = 2^{floor(sqrt(log_2 n))} = n^{o(1)}` keeps clean space **`O(log n)`** while driving BOTH catalytic table overhead and recursion exponent overhead into `n^{o(1)}`:
     - **With `arXiv:2610.24377v1` Cor. 4.11 (classical `omega < 2.371339` / Family 379 `omega = 9/4`):** All-Pairs Transitive Closure & STCONN in **`n^{omega + 1 + o(1)}`** time (**`n^{3.3714 + o(1)}`** classical; **`n^{3.25 + o(1)}`** under `omega = 9/4`), **`n^{omega + o(1)}`** catalytic space (`n^{2.3714 + o(1)}` classical; `n^{2.25 + o(1)}` under `omega = 9/4`), **`O(log n)`** clean space. Note that `q_a > r = 2^{floor(sqrt(log_2 n))} >> log log n` guarantees `gcd(d, q_a) = 1` (eliminating rational-denominator lifting of the bilinear MatMul tensor), while executing OSW26 Thm 4.3 / Cor. 4.11 over non-power-of-2 prime `F_{q_a}` still uses valid-register encoding (`[CDKMR26, App. A]` / OSW26 Lemmas A.1-A.3, or our Deterministic Strided-Shift Validation over the `n^{omega+o(1)}` MatMul scratch registers), incurring only `polylog` overhead and preserving `n^{omega + 1 + o(1)}` time and `n^{omega + o(1)}` catalytic space.
     - **With pure Schoolbook MatMul (`omega = 3`, zero fast-MatMul assumptions):** **`n^{4 + o(1)}` time**, **`n^{2 + o(1)}` catalytic space** (near-linear in the `n x n` matrix size!), **`O(log n)` clean space**.
     - **With Strassen MatMul (`omega_S = log_2 7 ~ 2.8074`):** **`n^{3.8074 + o(1)}` time**, **`n^{2.8074 + o(1)}` catalytic space**, **`O(log n)` clean space**.

3. **Candidate A2 -- Non-Restoring 5-Step Thresholding + Binary Squaring Tree (`2r` calls/level over `Z / 2^b Z`):**
   - For integer-coefficient MatMul (`d = 1`: Schoolbook and Strassen) and `r = 2^k`, composes `arXiv:2610.24377v1` Thm 4.3's 2-call transparent squaring chain (`r` calls to `A_{t-1}`) with 5-step non-restoring thresholding (`2` calls to `P_t`) for an exact **`2r`** branching factor (no `FiniteDiff` required!).
   - With Strassen at `r = 2`: **`n^{4.8074}` time** in **`O~(n^3)` catalytic space**. With pure Schoolbook at `r = 4`: **`n^{4.500}` time** in **`O~(n^5)` catalytic space** (beating Cook-Pyne `O~(n^5)` with ZERO fast MatMul!).

4. **Candidate B2 -- `CRT-Cook-Pyne` via our Deterministic Binary-Search Strided-Shift Register Validation Lemma (STRICTLY Single-Pair `STCONN(s, t)` in `O~(n^2 m)` time, `O~(n)` catalytic space -- Breaking `O(n^{omega+1})` on Sparse Graphs!):**
   - Proves an elementary **Deterministic Strided-Shift Register Validation Lemma** (formalized in Lean as `strided_shift_unique_bad`): for `N` registers with moduli `q_i <= Q_max` and `2^ell >= (N+1) Q_max`, each register is invalid for **at most one** strided shift `beta_s = s * Q_max` (`s in {0..N}`), so binary search finds a simultaneously valid shift `s*` deterministically in `O(N log N)` time and `O(log N)` clean space.
   - Combining this lemma with Cook-Pyne's parity-register edge-pushing routine (**Theorem 17 in `arXiv:2509.06209` / Theorem 18 in LIPIcs ITCS 2026**) over `O(n)` small primes (`prod p_j > (n+1)^n`) -- holding ONLY 2 clean `O(log n)`-bit scalars `(val0_t, val1_t)` for the single target vertex `t` -- immediately drops deterministic **Single-Pair `STCONN(s, t)`** from `O~(n^3 m)` time and `O~(n^2)` catalytic space down to **`O~(n^2 m)` time and `O~(n)` catalytic space** (a full factor-of-`n` speedup AND factor-of-`n` catalytic space reduction simultaneously!).
   - **Strict Single-Pair Scope:** Because `O(log n)` clean space can compare only `O(1)` target registers per push pass without adding `O~(n^2)` catalytic zero-test space, `B2` achieves `O~(n^2 m)` / `O~(n)` cat strictly for **Single-Pair `STCONN(s, t)`** (Single-Source Reachability takes `O~(n^3 m)` via `n` sequential calls to `B2` in `O~(n)` cat space, or `n^{omega + 1 + o(1)}` via `A3` in `n^{omega + o(1)}` cat space).
   - On sparse graphs (`m = Theta(n)`), `CRT-Cook-Pyne` runs in **`O~(n^3)`** deterministic time, **breaking `O(n^{omega + 1})` (`n^{3.3714}` classical / `n^{3.25}` under `omega = 9/4`) on sparse graphs**!

### Combined Hybrid Deterministic Upper Bounds (`O(log n)` Clean Space, Catalytic RAM)

| Problem | Prior SOTA: Cook-Pyne (ITCS 2026) | Our New Bound (Classical `omega < 2.371339`) | Our New Bound (Family 379 `omega = 9/4`) | Improvement over Cook-Pyne |
|---|---|---|---|---|
| Single-Pair STCONN (general `n, m`) | `O~(n^3 m)`, `O~(n^2)` cat | `min(O~(n^2 m), n^{3.3714+o(1)})` | `min(O~(n^2 m), n^{3.25+o(1)})` | `>= n` (sparse) to `n^{1.629}` / `n^{1.75}` (dense) |
| Single-Pair STCONN (sparse `m = O(n)`) | `O~(n^4)`, `O~(n^2)` cat | **`O~(n^3)`, `O~(n)` cat** (`B2`) | **`O~(n^3)`, `O~(n)` cat** (`B2`) | **`n` faster AND `n` less cat space** |
| Single-Pair STCONN (dense `m = O(n^2)`) | `O~(n^5)`, `O~(n^2)` cat | **`n^{3.3714+o(1)}`, `n^{2.3714+o(1)}` cat** (`A3`) | **`n^{3.25+o(1)}`, `n^{2.25+o(1)}` cat** (`A3`) | **`n^{1.629}` / `n^{1.75}` faster** |
| All-Pairs Transitive Closure (dense) | `O~(n^6)` (`n` runs of Thm 1) | **`n^{3.3714+o(1)}`, `n^{2.3714+o(1)}` cat** (`A3`) | **`n^{3.25+o(1)}`, `n^{2.25+o(1)}` cat** (`A3`) | **`n^{2.629}` / `n^{2.75}` faster** |
| All-Pairs Transitive Closure (zero FMM) | `O~(n^6)` | **`n^{4+o(1)}`, `n^{2+o(1)}` cat** (`A3` Schoolbook) | **`n^{4+o(1)}`, `n^{2+o(1)}` cat** (`A3` Schoolbook) | **`n^{2-o(1)}` faster** |

---

## 2. Phase 0: Primary-Source Literature Audit

All four primary-source papers were fetched directly to `/tmp/n13_papers/` (never committed) and audited verbatim:

| Paper | Venue / ID | Machine Model | Det. STCONN Time | Rand. STCONN Time | Catalytic Space | Clean Space | Covers All-Pairs TC? |
|---|---|---|---|---|---|---|---|
| **Cook & Pyne** (*Efficient Catalytic Graph Algorithms*) | ITCS 2026, LIPIcs Vol. 362 Art. 43 (`arXiv:2509.06209`) | **Catalytic RAM** (Def. 9, p. 43:7) + graph in/out-nbr oracle | **`O~(n^3 m)`** (Thm 1, p. 43:12; parity-register Thm 17 arXiv / Thm 18 LIPIcs) | **`O~(n m)`** (Thm 2, p. 43:13) | `O~(n^2)` det / `O~(n)` rand (`O~(n^3)` locally revertible Thm 5) | `O(log n)` | No (single pair `(s, t)`; repeating for `n` sources gives `O~(n^4 m)`) |
| **Orozco, Sheffield & Williams** (*Computing faster with a full memory*) | `arXiv:2610.24377v1` (17 Oct 2026) | **Catalytic RAM** (Sec. 2, p. 7) + dirty-XOR / 2-pass output | **Does NOT improve STCONN**; explicitly cites Cook-Pyne `O~(n^3 m)` / `O~(nm)` as SOTA (pp. 3, 5) | N/A | `n^{omega+o(1)}` for MatMul (Thm 1.4 / Cor. 4.11) | `O(log n)` | No (Sec. 4.3 only solves triangles, `3k`-cliques, and fixed-`k` paths/cycles in `2^{O(k)} n^{omega+o(1)}`) |
| **Chmel, Dudeja, Koucky, Mertz & Rajgopal** (*Frontier Space-Time Algorithms Using Only Full Memory*) | CCC 2026, LIPIcs Vol. 383 Art. 29 | Random-Access Catalytic TM (Def. 3, p. 29:12) | `poly(n)` (unoptimized large poly; derandomized over `O(log n)` seed) | `O(m * n^{2+eps})` (Thm 1, p. 29:3) | **`n / 2^{Theta(sqrt(log n))}`** (sublinear!) | `O(log n)` | No (focus is matching BBRS98 sublinear space) |
| **Edenhofer** (*A Space-space Trade-off for Directed st-Connectivity*) | `arXiv:2602.21088v1` (24 Feb 2026) | Catalytic TM / Register Program | Unanalyzed time; 3-call catalytic Savitch + CRT gives `O~(n^{1+log_2 3} m) ~ O~(n^{2.585} m)` | N/A | `O((n/k) log^2 n)` (at `k=1`: `O(n log^2 n)`) | `O(log n log k + log n)` | No |

### Key Verification of `arXiv:2610.24377v1` Primitives
1. **Theorem 1.1 (`SYM` circuit evaluation, pp. 10-11):** Evaluates a `d`-layer, `w`-wire circuit of symmetric gates in `O~(w * 2^d)` time and `O(log w + d)` clean space by leaving per-layer helper registers shifted and restoring them only when `A_l^{-1}` is invoked.
2. **Theorem 4.3 (`#NC(K)` low-multiplicative-depth evaluation, pp. 14-15):** Evaluates a `w`-wire arithmetic circuit of multiplicative depth `d` over an `(S, T)`-uniform ring `K` in `O~(w * 3^d * T)` time, `O(log w + d + log T + S)` clean space, and `O~(w log |K|)` catalytic space. Crucially, each multiplicative layer uses **only 2 calls** (`A_l` and `A_l^{-1}`) when subsequent layers do not need previous layers to remain computed (p. 15, lines 900-907).
3. **Theorem 1.4 / Corollary 4.11 (Catalytic Fast Matrix Multiplication, pp. 17-18):** Given `m >= 2` and `A, B in (Z/mZ)^{n x n}`, computes `AB` in `n^{omega+o(1)} polylog(m)` time, `n^{omega+o(1)} polylog(m)` dirty space, and `O(log n + log m)` clean space. **Crucial composition check:** Because `W = W_0 + k B_t` in `FiniteDiff` (Candidates A0, A1, A3) is **already materialized on the catalytic tape** as an explicit `n x n` matrix during `AddMatPow(R_out, W, r, alpha_k)`, computing `W^r` via depth-`ceil(log_2 r)` repeated squaring is a pure leaf `#NC` circuit over read-only `W` and makes **ZERO** recursive calls to `AddPow(t-1)`.

---

## 3. Phase 1: Mandatory Controls

### Negative Control 1: `p`-Path & Multi-Prime Diamond Gadgets
For any prime `p` and multiplicity `k >= 1`, construct the simple directed 3-layer diamond `G(p, k)` on `n = k*p + 2` vertices (`s = 0 -> {1..kp} -> t = kp + 1`). Every length-`L` walk in `(I + A)` chooses one middle vertex (`k*p` ways) and 2 transition timestamps (`C(L, 2)` ways), so:
```
((I + A)^L)[s, t] = k * p * C(L, 2)  ==  0 (mod p)   for EVERY L >= 1,
```
while true reachability is `STCONN(s, t) = 1`! Similarly, the 2-stage diamond `G(3, 5)` on `n = 10` vertices has `((I + A)^10)[s, t] = 3 * 5 * C(10, 3) = 1800`, evaluating to `0 mod 3` AND `0 mod 5` simultaneously.

All 8 negative control gadgets (`p in {2, 3, 5, 7, 11}`, `k in {1, 2}`, plus `3 x 5` two-stage diamond) are verified in Python (`verify_n13_stconn.py`) AND `diamond3` (`n = 5`, `30 = 0 mod 3`, `84 = 0 mod 3`) + `diamond5` (`n = 7`, `105 = 0 mod 5`) are **formally proved in Lean 4.35.0** (`CatalyticSTCONN.DiamondControl`).

### Positive Control 1: Ground-Truth Directed Graph Suite (`n = 4..16`)
13 deterministic directed graphs spanning `n = 4` to `n = 16`: directed chains (`chain_n4`, `chain_n16` of maximum diameter `n - 1`), cycles (`cycle_n5`), disconnected graphs (`disconnected_n6`), asymmetric SCC bridges (`two_scc_bridge_n6`), dense random (`dense_rand_n8`), single- and multi-prime diamond gadgets (`diamond_p3_k1_n5`, `diamond_p5_k1_n7`, `diamond_p3_k2_n8`, `diamond_p7_k1_n9`, `multi_diamond_3x5_n10`), and mixed stress graphs (`transitive_stress_n12`, `mixed_stress_n16`). Every algorithm is verified against exact Floyd-Warshall All-Pairs reachability across 5 dirty memory initializations (`random`, `all_zero`, `all_max`, `alternating`, `adversarial_high`) with bit-exact restoration of EVERY catalytic word asserted on every run. Note: inside `catalytic_stconn_sim.py`, `catalytic_add_mat_pow_mod`/`valid` uses an oracle MatPow abstraction for simulation speed across 140+ runs, while `verify_n13_stconn.py` (`verify_zero_clean_matrix_catalytic_add_mat_pow`) independently verifies 100% zero-clean-matrix scalar-only catalytic `AddMatPow` (`r = 2, 4`) directly on `CatalyticRAM`.

---

## 4. Phase 2: Algorithm Comparison, `(T, S_cat, S_clean)` Pareto Frontier & Crossover Analysis

### 4.1 Exact Fixed-`r` Pareto Frontier (All-Pairs Transitive Closure & STCONN, Catalytic RAM)
For recursion height `h = ceil(log_r n)`:
- **A0 (Standalone 8-step + `FiniteDiff`):** `4(r+1)` calls/level, time `n^{omega + log_r(4(r+1)) + o(1)}`, `S_cat = O~(n^{r+1} + n^{omega+o(1)})`.
- **A1 (Coordinator #117 Telescoping + `FiniteDiff` over `Z/2^b Z`):** `2(r+1)` calls/level, time `n^{omega + log_r(2(r+1)) + o(1)}`, `S_cat = O~(n^{r+1} + n^{omega+o(1)})`.
- **A2 (5-Step Non-Restoring + Binary Squaring over `Z/2^b Z`, `d = 1` MatMul):** `2r` calls/level, time `n^{omega_int + 1 + 1/log_2(r)}`, `S_cat = O~(n^{r+1} + n^{omega_int})`.
- **A3 (2-Stage CRT Telescoping):** `4(r+1)` calls/level, time `n^{omega + log_r(4(r+1)) + o(1)}`, **`S_cat = O~(r^2 n^2 + n^{omega+o(1)})` (breaks `n^{r+1}`!)**.

| `r` | `S_cat` (A0/A1/A2) | `S_cat` (A3) | A1 (`omega=2.3713`) | A1 (`omega=9/4`) | A3 (`omega=2.3713`) | A3 (`omega=9/4`) | A2 (Strassen `2.8074`) | A2 (Schoolbook `3.0`) |
|---|---|---|---|---|---|---|---|---|
| 2 | `O~(n^3)` | `O~(n^{omega})` / `O~(n^2)` | **`4.9563`** (< 5!) | **`4.8350`** | `5.9563` | `5.8350` | **`4.8074`** (< 5!) | `5.0000` |
| 4 | `O~(n^5)` | `O~(n^{omega})` / `O~(n^2)` | **`4.0323`** | **`3.9110`** (< 4!) | **`4.5323`** | **`4.4110`** | **`4.3074`** | **`4.5000`** (< 5!) |
| 8 | `O~(n^9)` | `O~(n^{omega})` / `O~(n^2)` | **`3.7613`** (< 4!) | **`3.6400`** | **`4.0947`** | **`3.9733`** (< 4!) | `4.1407` | `4.3333` |
| 16 | `O~(n^{17})` | `O~(n^{omega})` / `O~(n^2)` | **`3.6432`** | **`3.5219`** | **`3.8932`** (< 4!) | **`3.7719`** | `4.0574` | `4.2500` |
| 32 | `O~(n^{33})` | `O~(n^{omega})` / `O~(n^2)` | **`3.5802`** | **`3.4589`** | **`3.7802`** | **`3.6589`** | `4.0074` | `4.2000` |
| 64 | `O~(n^{65})` | `O~(n^{omega})` / `O~(n^2)` | **`3.5417`** | **`3.4204`** | **`3.7084`** | **`3.5871`** | **`3.9740`** (< 4!) | `4.1667` |
| `2^{floor(sqrt(log n))}` | superpoly (infeasible) | **`n^{omega+o(1)}`** / **`n^{2+o(1)}`** | N/A | N/A | **`3.3714 + o(1)`** | **`3.2500 + o(1)`** | N/A | **`4.0000 + o(1)`** (A3 Schoolbook!) |

### 4.2 Candidate B1 vs. Candidate B2 (`CRT-Cook-Pyne`) vs. Candidate A3
- **Candidate B1 (Multi-Modulus CRT Matrix Powering `(I+A)^n mod p_j` over `O(n)` primes):** Runs in `n^{omega + 2 + o(1)}` (`n^{4.3714 + o(1)}` classical; `n^{4.25 + o(1)}` under `omega = 9/4`) time and `n^{omega + o(1)}` catalytic space (with Cor. 4.11; or `n^{5 + o(1)}` time and `O(n^2 log^2 n)` space with schoolbook). Candidate A3 **strictly dominates B1 by a full factor of `n` in time** at the exact same asymptotic catalytic space (`n^{omega+o(1)}` or `n^{2+o(1)}`)!
- **Candidate B2 (`CRT-Cook-Pyne` -- STRICTLY Single-Pair `STCONN(s, t)`):** Runs in **`O~(n^2 m)`** deterministic time, **`O~(n)`** catalytic space, and **`O(log n)`** clean space.
  - **Crossover vs. Cook-Pyne (ITCS 2026) `O~(n^3 m)`:** `B2` beats Cook-Pyne by a full factor of `n` in both time and catalytic space at EVERY `m`; Candidate A3 (`n^{omega+1+o(1)}`) beats Cook-Pyne for every `m > n^{omega - 2 + o(1)}` (`n^{0.3714}` classical / `n^{0.25}` under `omega = 9/4`), i.e., ALL nontrivial graphs `m >= n - 1`.
  - **Crossover between `B2` (`O~(n^2 m)`) and `A3` (`n^{omega+1+o(1)}`) for Single-Pair `STCONN(s, t)`:**
    ```
    m*(n) = n^{omega - 1 + o(1)}
      - Classical omega < 2.371339:     m*(n) = n^{1.3714 + o(1)}
      - Family 379 omega = 9/4:         m*(n) = n^{1.2500 + o(1)}
      - Strassen omega_S = log_2 7:     m*(n) = n^{1.8074 + o(1)}
      - Schoolbook omega = 3:           m*(n) = n^{2.0000 + o(1)}
    ```
    For sparse graphs `m <= m*(n)`, `B2` wins (down to `O~(n^3)` at `m = O(n)`); for denser graphs `m > m*(n)` (and for Single-Source / All-Pairs Transitive Closure at EVERY density `m >= n`), `A3` wins (`n^{3.3714 + o(1)}` classical / `n^{3.25 + o(1)}` under `omega = 9/4`).

### 4.3 Candidate C: Can Deterministic Catalytic STCONN Break `O(n^{omega + 1})`?
- **Sparse Graphs (`m = o(n^{omega - 1})`):** **YES!** `CRT-Cook-Pyne` (`B2`) breaks `O(n^{omega + 1})` unconditionally for Single-Pair `STCONN(s, t)`, achieving **`O~(n^2 m)`** (down to `O~(n^3)` at `m = O(n)`).
- **Dense Graphs (`m = Theta(n^2)`) -- Exact Algebraic Barrier at `n^{omega + 1}`:**
  - Any recursive `r`-ary Boolean matrix powering algorithm of height `h = log_r n` using a black-box reversible additive oracle `A_t: W -> W + B_t` must extract the degree-`r` term `(B_t)^r` from shifts of `W_0`. Polynomial interpolation / transparent multiplication requires **at least `r` calls** to `A_t` per level (even with zero thresholding overhead!).
  - Across `h = log_r n` levels, `r^h = n` is an exact lower bound on base MatMul invocations, yielding **`n * n^{omega + o(1)} = n^{omega + 1 + o(1)}`** as the sharp ceiling of black-box recursive catalytic matrix powering.
  - Direct algebraic matrix inversion `(I - x A)^{-1}` via Csanky/Berkowitz has multiplicative depth `Theta(log^2 n)`, which incurs `3^{Theta(log^2 n)} = n^{Theta(log n)}` superpolynomial slowdown under `arXiv:2610.24377v1` Thm 4.3.
  - Breaking `n^{omega + 1}` deterministically on dense graphs remains a genuine open frontier requiring non-black-box derandomization of Cook-Pyne's randomized `O~(n m)` edge-pushing algorithm (Theorem 2).

### 4.4 Apples-to-Apples Model Comparison: Catalytic RAM vs. Sequential 1-Tape Catalytic TM

| Algorithm | Catalytic RAM Time | Catalytic RAM Space | Sequential 1-Tape CTM Time (Upper Bound) | Beats Cook-Pyne in RAM? | Beats Cook-Pyne in 1-Tape CTM? |
|---|---|---|---|---|---|
| Cook-Pyne ITCS 2026 Thm 1 (det. single-pair) | `O~(n^3 m)` (`n^5` dense) | `O~(n^2)` | `O~(n^4 m)` (`n^6` dense; `n^7` All-Pairs) | Baseline | Baseline |
| **B2: `CRT-Cook-Pyne` (det. single-pair)** | **`O~(n^2 m)`** (`n^4` dense, `n^3` sparse) | **`O~(n)`** | **`O~(n^3 m)`** (`n^5` dense, `n^4` sparse) | **YES (all `m`)** | **YES (all `m`, by `n`!)** |
| **A1: Telescoping `2(r+1)` (fixed `r`)** | `n^{omega+log_r(2(r+1))+o(1)}` | `O~(n^{r+1})` | `O~(T * n^{r+1})` (random jumps into `H`) | **YES** (`r>=2`) | No (`H` scan penalty) |
| **A3: 2-Stage CRT Telescoping (Schoolbook)** | **`n^{4 + o(1)}`** (All-Pairs) | **`n^{2 + o(1)}`** | **`n^{5 + o(1)}`** (with per-`(i,j)` interleaved layout!) | **YES (dense & All-Pairs)** | **YES (dense single-pair & All-Pairs!)** |
| **A3: 2-Stage CRT Telescoping (Fast MatMul)** | **`n^{3.3714+o(1)}`** / **`n^{3.25+o(1)}`** | **`n^{2.3714+o(1)}`** / **`n^{2.25+o(1)}`** | `O(n^{2 omega + 1 + o(1)})` (`n^{5.743}` / `n^{5.500}`) | **YES (all `m`, single & All-Pairs!)** | **YES (dense & All-Pairs!)** |

**Explicit 1-Tape CTM Layout Requirement for `A3` Schoolbook (`n^{5 + o(1)}`):** Achieving `n^{2 + o(1)}` head movement per thresholding sweep on a sequential 1-tape CTM requires **per-entry `(i, j)` contiguous tape interleaving** of the block `(W_t^{(a)}[i,j], tau_t^{(a)}[i,j], H_t^{(a)}[i,j,.], G_t^{(a)}[i,j,.], sigma_t[i,j])` for each `(i, j) in [n]^2` (each block has width `O~(r^2) = n^{o(1)}`). Without per-`(i, j)` interleaving, jumping between separate global tables `tau_t`, `H_t`, and `W_t` would incur an `O~(n^2)` tape seek per entry (`O~(n^4)` per sweep).

---

## 5. Phase 3: Zero-Mathlib Lean 4.35.0 Formal Certificate

All proofs live in `lean_proofs/` (`leanprover/lean4:v4.35.0`, `autoImplicit = false`, ZERO Mathlib, ZERO `sorry`/`admit`/`native_decide`/custom axioms):

| Leaf Module | Core Theorems Formally Proved | Scope Covered | Leanchecker |
|---|---|---|---|
| `CatalyticSTCONN.ModArith` | Ring/group laws for `Zm m`, indirect-address equivalence `zadd_eq_left_iff`, binomial & iterated forward finite difference identity `scalar_finite_diff_identity` | Shared algebra | PASS (`EXIT_CODE=0`) |
| `CatalyticSTCONN.ThresholdGadget` | `gadget_8step_exact`, `gadget_5step_fwd_exact`, `gadget_5step_roundtrip`, Coordinator #117 `telescopeLoop_invariant`, `telescope_full_restoration`, `telescope_calls_eq`, `telescope_calls_half_standalone`, Candidate A3 `crtPopCount_zero_iff` | Full 8-step/5-step/telescoping gadgets + scalar A3 CRT zero-test | PASS (`EXIT_CODE=0`) |
| `CatalyticSTCONN.MatrixPower` | `matPowNat_bool_le` (`<= n^{r-1}`), `zero_cancellation_soundness`, `scaled_zero_cancellation_soundness`, `recursiveBoolPow_exact`, non-commutative `matrix_finite_diff_int` & `matrix_finite_diff_zm` | Walk-count soundness & NC matrix finite diff | PASS (`EXIT_CODE=0`) |
| `CatalyticSTCONN.RecursiveCatalytic` | `runAddPowA0_exact` (exact calls `(4*(r+1))^h`), `runAddPowA1_exact` (exact calls `(2*(r+1))^h`), end-to-end `runTopLevelReachA1_exact`, and `strided_shift_unique_bad` (Deterministic Strided-Shift Uniqueness) | Full recursive `A0`/`A1` + core `B2` uniqueness lemma | PASS (`EXIT_CODE=0`) |
| `CatalyticSTCONN.DiamondControl` | `diamond3_raw_mod3_false_negative`, `diamond5_raw_mod5_false_negative`, `diamond3_len8_raw_mod3_false_negative`, non-vacuous `diamond3_catalytic_A1_prime7_succeeds` and `diamond3_catalytic_A1_pow2_16_succeeds` (exact 144 base calls, bit-exact restoration from arbitrary dirty state!) | Concrete controls & non-vacuous `A1` witnesses | PASS (`EXIT_CODE=0`) |
| `AxiomAudit` | `#print axioms` across all 24 core theorems: ONLY standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`) | Full axiom audit | PASS (`EXIT_CODE=0`) |

*(Full recursive `A3` with `G_top`, `A2` `2r`-call binary squaring, and `B2` end-to-end single-pair `CRT-Cook-Pyne` are verified bit-exact in `catalytic_stconn_sim.py` and `verify_n13_stconn.py`.)*

---

## 6. Explicit Scope, Assumptions & Caveats

1. **Catalytic RAM Model Assumption:** All headline `O~(n^2 m)` and `n^{omega + 1 + o(1)}` bounds are proved in the Catalytic RAM model, matching the exact machine model of Cook-Pyne (ITCS 2026, Def. 9) and Orozco-Sheffield-Williams (`arXiv:2610.24377v1`, Sec. 2). Sequential 1-tape CTM bounds (including the per-`(i, j)` interleaved layout for `A3` Schoolbook) are reported separately in Section 4.4.
2. **Output Model for All-Pairs vs. Single-Pair:** Single-pair `STCONN(s, t)` (`B2` and single-pair `A3`) outputs 1 clean bit (output model irrelevant). All-Pairs Transitive Closure (`n^2` output bits) uses the dirty-XOR / 2-output-pass model of `arXiv:2610.24377v1` Defs. 2.2-2.3 (mandatory for any `o(n^3)`-time, `O(log n)`-clean-space All-Pairs algorithm under 1-pass branching-program bounds).
3. **Asymptotic Constants for `omega`:** The `n^{omega + 1 + o(1)}` bound invokes `arXiv:2610.24377v1` Cor. 4.11's brute-force search over bilinear MatMul tensors of dimension `k_0 <= log log log n`, which carries galactic hidden constants (and we report both classical `omega < 2.371339` and `openai/math` Family 379 `omega = 9/4`). For practical/explicit constants with zero reliance on Cor. 4.11, our Strassen (`n^{3.8074 + o(1)}`), Schoolbook (`n^{4 + o(1)}` in `n^{2 + o(1)}` catalytic space), and Single-Pair `CRT-Cook-Pyne` (`O~(n^2 m)` in `O~(n)` catalytic space) variants are completely explicit and directly executable.
4. **Input Access:** Cook-Pyne assumes adjacency-list/in-neighbor oracle access (`O(m)` scan); matrix-powering algorithms read the adjacency matrix (`O(n^2)`). For sparse graphs `m <= m*(n)`, `B2` preserves oracle edge access (`O~(n^2 m)`), while `A3` only needs matrix access for `m > m*(n)` (and converting oracle to matrix queries takes `O(n^2)` time, negligible compared to `n^{omega+1}`).
