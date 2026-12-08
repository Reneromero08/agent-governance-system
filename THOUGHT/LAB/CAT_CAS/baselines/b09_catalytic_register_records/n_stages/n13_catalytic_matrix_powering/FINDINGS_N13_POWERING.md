# Stage N13-A Findings: Fast Catalytic Logspace Matrix Powering (`A^n mod p`) & Determinant (`DET`)

- **Verdict:** `SHARP_OMEGA_PLUS_1_BASELINE` (for full matrix powering `A^n mod p`, `IMM`, and `DET(A) mod m`; with a strict sub-`n^{omega + 1}` win on `A^n v` / Krylov in `O~(n^3)` and analytic Block-Krylov in `n^{3 - alpha_rect + o(1)}`, i.e., `n^{2.6787 + o(1)}` classical / `n^{2.5 + o(1)}` under `openai/math` Family 379 `alpha_rect = 1/2`)
- **Directory:** `n13_catalytic_matrix_powering/`
- **Clean-Space / Catalytic-Space Model:** Catalytic RAM / Dirty-XOR-output TM (`O(log n)` clean space for `p, m = poly(n)`, `poly(n)` catalytic space), matching `arXiv:2610.24377v1` (Orozco-Sheffield-Williams, Oct 17, 2026).
- **Lean 4.35.0 Formal Certificate:** Zero-Mathlib `CatalyticPower` (6 leaf modules + 1 import-only barrel, 24/24 audited theorems strictly within `{propext, Classical.choice, Quot.sound}` with 4 core barrier theorems using 0 axioms, 6/6 strictly sequential leaf-only `leanchecker --verbose` PASS under `MemoryMax=16G`).
- **ASCII Hygiene:** 100% pure 7-bit ASCII across every file in `n13_catalytic_matrix_powering/` (including `.md`, `.py`, `.json`, `.txt`, `.lean`, `.toml`).

---

## 1. Executive Summary & Headline Contributions

1. **Primary-Source Audit of `arXiv:2610.24377v1` (Orozco, Sheffield, Williams, Oct 17, 2026):**
   - `arXiv:2610.24377v1` **does NOT state any bound on `A^n`, `IMM(A_1, ..., A_n)`, or `DET(A)`** anywhere in the paper (it covers single MatMul `A*B` in `n^{omega + o(1)}`, triangle counting `tr(A^3)`, constant-`k` `3k`-clique counting, and `k`-path / `k`-cycle detection via color-coding at depth `O(log k)`).
   - Naive application of `arXiv:2610.24377v1` Theorem 4.3 (`O~(w * 3^d * T)`) to binary repeated squaring (`d = log_2 n` multiplicative layers of `n^{omega + o(1)}` MatMul) yields **`n^{omega + log_2(3) + o(1)}`** (`n^{3.9563 + o(1)}` under classical `omega < 2.371339`; `n^{3.8350 + o(1)}` under Family 379 `omega = 9/4`), and naive Theorem 4.3 on Berkowitz's depth-`log_2 n` Toeplitz product tree yields `>= n^{5.585}` (or `n^{omega + 2.585}`).
   - **Per-Step Helper-Cleanliness Clarification in `arXiv:2610.24377v1` Theorem 4.3 (pp. 14-15):** Steps (i)-(vi) plus the prose 3rd call ("running `A_ell` again") omit explicitly subtracting `R_k, R_j` from the helper registers `R_i^(1), R_i^(2)` during the 3rd call. Global restoration in OSW26 Thm 4.3 still holds when `A_{ell+1}` is paired with `A_{ell+1}^{-1}` at higher layers and helper registers are private per layer; adding the two explicit lines `R_i^(1) <- R_i^(1) - R_k` and `R_i^(2) <- R_i^(2) - R_j` during the 3rd call additionally guarantees per-step helper cleanliness at the exact same `3^d` call count (and works over non-commutative rings and characteristic 2!).

2. **Four New Deterministic Catalytic Logspace Upper Bounds (Closing the Gap to `O(n^{omega + 1 + o(1)})` and Sub-`n^{omega + 1}` on Krylov):**
   - **Result A (`A^n mod p` in `n^{omega + 1 + o(1)}` Time & Sub-Cubic `n^{omega + o(1)}` Catalytic Space):**
     Composing `r`-ary non-commutative `FiniteDiff` (`r + 1` calls per level via `(-r)` conjugation) with `arXiv:2610.24377` Corollary 4.11 at `r = ceil(log_2 n)` achieves **`n^{omega + 1 + o(1)} * polylog(p)` deterministic time** (`n^{3.3714 + o(1)}` classical; **`n^{3.25 + o(1)}`** under Family 379 `omega = 9/4`), **`O(log n + log p)` clean space**, and **sub-cubic `n^{omega + o(1)} * polylog(n, p)` catalytic space** (`n^{2.3714 + o(1)}` classical / `n^{2.25 + o(1)}` under `omega = 9/4`: only `h = log_r n` dirty matrix registers `W_1..W_h` plus ONE shared MatMul scratch region `S_MM` reused sequentially across all levels!). This beats naive Theorem 4.3 by a full polynomial factor of **`n^{log_2(3) - 1} ~ n^{0.585}`**.
     - *Composition Verified Rigorously:* At level `ell`, each `M_j = W_{ell,init} + j * B` sits statically in RAM on the catalytic tape while `M_j^r mod p` is computed in `S_MM` via Corollary 4.11 (`d_r = ceil(log_2 r)` inner squarings = `poly(r) = polylog(n)` MatMuls, `O(log n + log p)` clean space, zero nested `S_MM` blowup!).
     - *Small-Prime `p <= r` Lifting (Including `p = 2`!) with Exact Legendre `O(log n)` Bit Bound:* Selecting `r in {ceil(log_2 n), ceil(log_2 n) + 1}` coprime to `p` and lifting each level's `FiniteDiff` to `Z / p^{v_p(r!) + 1} Z`, Legendre's formula gives `v_p(r!) = (r - s_p(r)) / (p - 1) < r / (p - 1)`, hence:
       `log_2(p^{v_p(r!) + 1}) = (v_p(r!) + 1) * log_2(p) < r * (log_2 p) / (p - 1) + log_2(p) <= r + log_2(r) = O(log n)`
       for **ALL primes `p >= 2`** (since `(log_2 p)/(p - 1) <= 1` for every `p >= 2`, with equality at `p = 2`)! Thus the lifted modulus fits strictly in **`O(log n)` clean bits**. Moreover, `r! * B^r = p^e * u * B^r` modifies ONLY the top base-`p` digit (100% carry-free!) with invertible `u = (r!/p^e) mod p`; executing full recursive `T`- and `H`-uncomputation with zero clean `n x n` arrays uses `2(r + 1)` sub-calls at the top level (mod `p`, zero `H` table) and `4(r + 1)` sub-calls at internal levels (using a `p`-entry dirty table `H[i,j,0..p-1]` per cell), preserving `(4(r + 1))^{log_r n} = n^{1 + o(1)}` calls, `n^{omega + 1 + o(1)}` deterministic time, and `O(log n)` clean space even for `p = 2`!
   - **Result B (`A^1..A^n` & `IMM(A_1, ..., A_n) mod m` via Multiplicative-Depth-0 Linear Matrix Sweep):**
     Because the input matrices `A_1, ..., A_n` lie statically on the read-only input tape, the linear sweep `R[t] <- R[t] - A_t R[t-1]` (backward `t = n..1`), `R[0] <- R[0] + I`, `R[t] <- R[t] + A_t R[t-1]` (forward `t = 1..n`) has **multiplicative depth `d = 0`** (ZERO recursion!), uses **exactly `4n` calls** to Corollary 4.11 (`2n` compute + `2n` restore), runs in **`n^{omega + 1 + o(1)} * polylog(m)` deterministic time**, `O(log n + log m)` clean space, and `O~(n^3 log m)` catalytic space, and works over **EVERY** modular ring `Z / mZ` (`m >= 2`, prime or composite, no `p > r` restriction!).
   - **Result C (`DET(A) mod m` & Full `charpoly(A) mod m` in `n^{omega + 1 + o(1)}` via Depth-0 Matrix-Batched Mahajan-Vinay Clow Sweep):**
     Batching Mahajan-Vinay's (1997) clow-sequence DP by clow length `L = 0..n-1` collapses the entire transition into a single **strictly additive** linear operator `phiMV_A : Mat_n(Z/mZ) -> Mat_n(Z/mZ)` requiring only ONE matrix product `Y = X * A` per length layer:
     - `(phiMV_A(X))_{h, v} = Y_{h, v}` for `h < v`, `-(sum_{r < h} Y_{r, r})` for `h = v`, `0` for `h > v`;
     - `c_{L+1} = -tr(X^{(L)} * A)`, `det(A) = (-1)^n c_n mod m`.
     Because `phiMV_A` is strictly linear on ALL matrices (including arbitrary dirty matrices with nonzero lower triangles!), plugging `phiMV_A` into our depth-0 linear sweep computes **both `DET(A) mod m` and the full characteristic polynomial `det(xI - A) mod m`** in **`n^{omega + 1 + o(1)} * polylog(m)` deterministic time** (`n^{3.3714 + o(1)}` classical; **`n^{3.25 + o(1)}`** under Family 379 `omega = 9/4`), **`O(log n + log m)` clean space**, and **`O~(n^3 log m)` catalytic space**, completely **division-free and characteristic-free** (valid for ALL `m >= 2`, including `F_2` and composites, bypassing Csanky's `p > n` and Step-2 `exp(g)` bottlenecks!).
     - *Exact MatMul Count & Clean-Space Output Accounting:*
       - **Black-box `Cor 4.11` with dirty scratch matrix `T_scratch` (simulated in `simulate_n13_powering.py` and `verify_n13_powering.py`, ZERO clean `n x n` intermediate matrices):** Each layer uses the 4-step catalytic sandwich (`-phi_extract(T_scratch)`, `T_scratch += R[L]*A`, `+phi_extract(T_scratch)`, `T_scratch -= R[L]*A`), using `2` MatMuls per layer = **`8n` MatMuls** total (`4n` compute + `4n` restore), restoring `R[0..n-1]`, `C[1..n]`, AND `T_scratch` bit-for-bit!
       - **Linear-output-fused `Cor 4.11`:** Because `phi_extract(Y)` is purely linear in `Y = R[L] * A`, folding `phi_extract` directly into the linear output layer of `Cor 4.11`'s multiplicative-depth-1 `#NC` circuit eliminates `T_scratch` and reduces the count to **`4n` MatMuls** (`2n` compute + `2n` restore).
       - **Output Model:** Scalar `DET(A) mod m` fits directly in **`O(log m)` clean space** (saving only ONE clean scalar `cn_init = C[n]` before Step 1 and reading `(C[n] - cn_init) mod m` after Step 3 before restoring everything); full `charpoly(A) mod m` (`n` coefficients) is output in the standard **dirty-add / 2-pass output model** in `C[1..n]` using `O(log n + log m)` clean space.
   - **Result D (Sub-`n^{omega + 1}` Krylov `A^n v` in `O~(n^3)` & Analytic Block-Krylov in `n^{3 - alpha_rect + o(1)}`):**
     Applying the exact same depth-0 linear sweep to vectors `V[t] <- V[t] +/- A * V[t-1]` computes `A^n v` and the entire Krylov matrix `[v, A v, ..., A^{n-1} v] mod m` in **`O~(n^3 * polylog m)` deterministic time** (strictly beating `n^{omega + 1}` under both classical `n^{3.3714}` and Family 379 `n^{3.25}`!), `O(log n + log m)` clean space, and `O(n^2 log m)` catalytic space (executable-simulated for `b = 1`). Analytically, for rectangular block width `b = n^{alpha_rect}` (with `b > 1` analytic, not simulated), Block-Krylov `[V, AV, ..., A^{n/b} V]` runs in **`n^{3 - alpha_rect + o(1)}`** deterministic time (`n^{2.6787 + o(1)}` under classical `alpha_rect > 0.321334`; **`n^{2.5 + o(1)}`** under Family 379 `alpha_rect = 1/2`), `O(log n + log m)` clean space, and **`O(n^{2 + o(1)} log m)` catalytic space** (since `(n / b) * (n * b) = n^2` sweep scalars plus `n^{2 + o(1)} log m` rectangular MatMul scratch!).

3. **Sharp Barrier Suite Explaining Why `A^n mod p` and `DET(A) mod m` Hit a Wall at `n^{omega + 1 + o(1)}`:**
   - **Unconditional 1-Call Additivity Law for Black-Box Recursive Squaring Chains (0-Axiom Lean 4.35.0 Proof):**
     In `Barriers.lean`, `one_call_additivity_law` proves with **0 axioms** that even allowing arbitrary non-algebraic, non-oblivious catalytic RAM operations, unbounded helper memory `H`, and deferred reversible dirty leftovers, ANY 1-call protocol over an additive catalytic oracle `W <- W + B` outputting `sigma + phi(B)` forces `phi(x + B) = phi(x) + phi(B)`. Since `w*B + B*w != 0` in every ring with `2 != 0` AND in every matrix ring `Mat_n(Z/pZ)` (`n >= 2, p >= 2`, EVEN in characteristic 2 via `E_{00} E_{01} + E_{01} E_{00} = E_{01} != 0`), 1-call squaring is impossible (`one_call_squaring_impossible`). Combined with `pebbling_chain_call_lower_bound`, this proves that every **level-by-level black-box recursive squaring chain** (where level `k + 1` accesses level `k` solely via an additive catalytic oracle `W <- W + B`) of height `h = log_2 n` MUST make `>= 2^h = n` leaf calls. *(Scope note: this seals black-box recursive squaring chains; it does NOT constitute an unconditional lower bound against arbitrary non-recursive catalytic RAM algorithms.)*
   - **2-Call Non-Algebraic Indirect-Table Matching Construction vs. 2-Call Clean Algebraic Impossibility:**
     - Generalizing `arXiv:2610.24377` Theorem 1.1's indirect array `H[tau + x]` to `F_p` product gates (`H_i[(R_j - a) mod p, (R_k - b) mod p] += a*b`) breaks Theorem 4.3's `3^d` barrier down to **`2^d`** calls (matching the 1-call barrier sharply with deferred helper restoration via `A_h^{-1}`!), giving `2^{log_2 n} = n` calls -> `n^{omega + 1 + o(1)} * p^2` time (still `n^{omega + 1}`!).
     - Under clean restoration in the single-work-register degree-`<= 2` passive non-commutative model, even 2 calls fail (`two_call_clean_nc_squaring_impossible`, proved in Lean 4.35.0 over `Mat_n(K)` for all `n >= 2`, including characteristic 2; complementing Stage N11-A/N12-B's general multi-register non-commutative barrier `N <= t - 1`), forcing `>= 3` calls (`r = 2` matches at 3 calls via `three_call_sym_squaring_identity`: `(W+A)^2 + (W-A)^2 - 2W^2 = 2A^2`).
   - **Tensor Flattening Barrier Against Flattening `B^r` (`r >= 3`) Into 1 Layer:**
     The `(r + 1)`-mode `IMM_r` tensor `T_r` for `B_1 ... B_r` has alternating independent-set flattening rank **`n^{2 * floor((r+1)/2)} >= n^r`** (already `>= n^4 >> n^{omega + 1}` at `r = 3`!). Thus flattening `B^r` into a single depth-1 layer of `r`-way product gates for a 2-call indirect table blows up gate count to `Omega(n^4)`.
   - **Vinciguerra / N11-B `Sym^2(M_n)` Lifting Barrier (`t = 7 -> x^{21}`, `eps = 0.639151`):**
     Weight-2 registers in `Sym^2(M_n)` store `Theta(n^4)` independent dirty scalars each, and contracting `mu_5(y * v^{odot 2})` already costs `Omega(n^{2 + omega})` (`n^{4.3714}` classical / `n^{4.25}` Family 379) per level, yielding `>= n^{5.01}` (or `>= n^{4.89}`) `>> n^{omega + 1}` despite `eps < 1`.
   - **Wiedemann / Block-Wiedemann Step-2 Composition Wall:**
     Although Step 1 (Krylov / Block-Krylov) runs in `O~(n^3)` / `n^{3 - alpha_rect + o(1)}`, Step 2 (Berlekamp-Massey / degree-`n` Hankel / Pade solver) is not known to lie in `NC^1` (or `SYM` depth `o(log n)`), so composing Step 2 over Step 1 calls Step 1 `>= n^{log_2 3}` (Thm 4.3) or `>= n` (`FiniteDiff`) times, exceeding `n^{omega + 1}`.

---

## 2. Phase 0: Primary-Source Audit of `arXiv:2610.24377v1`

Primary source inspected directly from `https://arxiv.org/pdf/2610.24377v1.pdf` (`17 Oct 2026`, 27 pages, 1,581 lines extracted to `/tmp/`):
- **Authors:** Adelmo Morrison Orozco, Nathan Sheffield, Ryan Williams (MIT).
- **Title:** *Computing faster with a full memory: Catalytic algorithms break time-space lower bounds.*
- **Machine & Output Models (Section 2, pp. 7-9):**
  - Read-only random-access input tape, clean read-write random-access tape (`S` bits), dirty read-write random-access catalytic tape (`C` bits, arbitrarily initialized, restored upon halting).
  - **Dirty-XOR-output model (Def. 2.2):** First `|f(x)|` bits of dirty tape end as `tau XOR f(x)`, all remaining bits restored exactly. Equivalent up to `O(1)` factors to the **2-output-pass XOR model (Def. 2.3, Lemma 5.1)**, which unconditionally separates catalytic from non-catalytic time-space tradeoffs (Section 5.1) and separates 2-pass from 1-pass catalytic sorting (`ST >= Omega(n^2)`, Theorem 1.8 / 5.4).
  - **Modular register conversion (Appendix A, pp. 26-27):** [CDKMR26, App. A] packs `Z/mZ` registers at `polylog(m)` overhead; Lemma A.1 converts XOR output to `Z/mZ` additive (`O(1)` calls, `polylog(m)` time); Lemma A.2 converts `MOD m` additive to XOR (`O(1)` calls + `NC^1` subtraction via Thm 1.1); Lemma A.3 converts `MOD m` to `MOD a` when entries have magnitude `< a`.
- **Core Theorems of `arXiv:2610.24377v1`:**
  - **Theorem 1.1 (`SYM` Circuits, pp. 3, 10-11):** `d`-layer, `w`-wire circuit of arbitrary fan-in symmetric gates in **`O~(w * 2^d)` time**, **`O(log(w) + d)` clean space**, **`O(w log w)` catalytic space**, via indirect helper-array lookup `R_g^{(j_g - t)} += 1 mod w`.
  - **Theorem 4.3 (`#NC(K)` Arithmetic Circuits, pp. 14-15):** `w`-wire, multiplicative-depth-`d` succinctly-uniform arithmetic circuit over `(S, T)`-uniform ring `K_n` in **`O~(w * 3^d * T)` time**, **`O(log(w) + d + log(T) + S)` clean space**, **`O~(w log |K_n|)` catalytic space**.
  - **Theorem 1.4 / Corollary 4.11 (Fast Catalytic MatMul, pp. 4, 17-18):** Given `m >= 2` and `A, B in (Z/mZ)^{n x n}`, computes `A * B` in **`n^{omega + o(1)} polylog(m)` time**, **`O(log n + log m)` clean space**, and **`n^{omega + o(1)} polylog(m)` catalytic space**, by brute-forcing a `k <= log log log n` bilinear tensor over `Q`, lifting to `Z / m' Z` with `m' = d * n * m^2 + 1`, evaluating the multiplicative-depth-1 circuit via Thm 4.3, and converting via Appendix A.
  - **Explicit Coverage Check:** `arXiv:2610.24377v1` contains **ZERO** bounds or claims on `A^n`, `IMM`, or `DET` (verified by full-text audit of all 27 pages).
  - **Theorem 4.3 Per-Step Helper-Cleanliness Audit (`phase0_thm43_helper_reset_audit`):** Directly simulated on `M_3(F_2)` and `M_3(F_7)`: unpatched steps (i)-(vi) compute `R_i = tau_i + u*v` accurately while leaving `R_i^(1), R_i^(2)` shifted (globally undone by paired `A_{ell+1}^{-1}` when helpers are private per layer), and adding `H1 -= R_k; H2 -= R_j` during the 3rd call (`A_ell`) restores both helpers per-step at the same `3^d` call count.

---

## 3. Exact Composition Verification & Dual-`omega` Asymptotic Comparison Table

### 3.1 Rigorous Verification of Recursive `r`-ary `FiniteDiff` + Corollary 4.11 Composition
At height `h = ceil(log_r n)` with `r = ceil(log_2 n)` (or `ceil(log_2 n) + 1` so `gcd(r, p) = 1` when `p <= r`):
1. **Static Input Interface:** When level `ell` evaluates `M_j^r mod p` for `j = 0..r`, the matrix `M_j = W_{ell,init} + j * A^{r^{ell-1}}` is **already materialized statically** on the catalytic tape in register `W_ell`. It is NOT passed as a dirty-XOR oracle to Corollary 4.11; `W_ell` acts as a read-only static input disjoint from the MatMul scratch region `S_MM` and target register `target_reg`.
2. **Inner `M_j^r mod p` Cost:** Computing `M_j^r mod p` by binary squaring (`d_r = ceil(log_2 r)` steps of Corollary 4.11, reducing mod `p` at each step so `m' = d * n * p^2 + 1` never grows with `r`) uses `<= 2 * 3^{ceil(log_2 r)} = O(r^{log_2 3}) = polylog(n)` calls to Corollary 4.11, **`O(log n + log p)` clean space**, and **`n^{omega + o(1)} polylog(n, p)` catalytic space** (reused sequentially across every `M_j^r` call at every recursion level!).
3. **Exact Clean-Space Stack & Modulus Bound:**
   - Stack: each recursion frame stores ONLY the loop counter `j in {0..r+1}` (`ceil(log_2(r+2))` bits); `target_reg` is fixed by depth `ell`. Total clean stack = `h * ceil(log_2(r+2)) = (log_r n) * (log_2 r + O(1)) = O(log n)` bits.
   - Small-prime `p <= r` lifted modulus (Legendre's formula): `v_p(r!) < r / (p - 1)` implies `log_2(p^{v_p(r!) + 1}) < r * (log_2 p)/(p - 1) + log_2(p) <= r + log_2(r) = O(log n)` bits for ALL primes `p >= 2`!
   - Combined with non-nested `Cor 4.11` clean space (`O(log n + log p)`), total clean space is strictly **`O(log n + log p)`** (`O(log n)` for `p = poly(n)`).
4. **Exact Runtime Bound:**
   - For `p > r`: `(r + 1)^h = n * (1 + 1/r)^{log_r n} <= n * exp(ln(2) / ln(log_2 n)) = (1 + o(1)) * n`.
     Total time = `O((r + 1)^h * r^{log_2 3} * n^{omega + o(1)} * polylog(p)) = n^{omega + 1 + o(1)} * polylog(p)`.
   - For `p <= r`: Full recursive `T`- and `H`-uncomputation uses `2(r + 1)` sub-calls at the top level and `4(r + 1)` sub-calls at internal levels (`<= (4(r + 1))^{log_r n} = 4^{log_r n} * (r + 1)^{log_r n} = n^{2 / log_2(log_2 n)} * O(n) = n^{1 + o(1)}` leaf calls at `r = ceil(log_2 n)`), preserving **`n^{omega + 1 + o(1)}`** deterministic time and **`O(log n)`** clean space for ALL small primes `p <= r` (including `p = 2`)!

### 3.2 Consolidated Asymptotic & Resource Ledger
Comparing BOTH **Classical FMM** (`omega < 2.371339`, `alpha_rect > 0.321334`, ADWXXZ SODA 2025) AND **`openai/math` Family 379** (`omega = 9/4 = 2.25`, `alpha_rect = 1/2 = 0.50`):

| Algorithm / Problem | Time Exp (Classical) | Time Exp (Fam. 379) | Clean Space | Catalytic Space | Scope / Notes |
|---|---:|---:|---|---|---|
| MatMul `A*B` (`arXiv:2610.24377` Cor. 4.11) | `2.371339` (`omega`) | `2.250000` | `O(log n + log m)` | `n^{omega+o(1)} polylog m` | Baseline OSW26; mult depth `1` |
| Naive Thm 4.3 Binary Squaring (`A^n`) | `3.956302` (`omega + log_2 3`) | `3.834963` | `O(log n + log m)` | `n^{omega+o(1)} polylog m` | Depth `log_2 n`, `3^{log_2 n}` calls |
| **`r`-ary `FiniteDiff` + Cor. 4.11 (`A^n`) [NEW]** | **`3.371339` (`omega + 1`)** | **`3.250000`** | **`O(log n + log p)`** | **`n^{omega+o(1)} polylog(n,p)`** | All primes `p` (Legendre `O(log n)`-bit lift for `p <= r`) |
| **2-Call Indirect Table (`A^n`, small `p`) [NEW]** | **`3.371339` (`omega + 1`)** | **`3.250000`** | **`O(log n + log p)`** | `p^2 * n^{omega+o(1)} polylog n` | Small `p = n^{o(1)}`; `2^{log_2 n} = n` calls |
| **Depth-0 Linear Sweep (`A^1..A^n`, `IMM`) [NEW]** | **`3.371339` (`omega + 1`)** | **`3.250000`** | **`O(log n + log m)`** | `O~(n^3 log m)` | All `m >= 2`; zero recursion, `4n` MatMuls |
| **Depth-0 Mahajan-Vinay (`DET` & `charpoly`) [NEW]** | **`3.371339` (`omega + 1`)** | **`3.250000`** | **`O(log n + log m)`** | `O~(n^3 log m)` | All `m >= 2`, division-free; `8n` black-box (`T_scratch`) / `4n` fused |
| **Depth-0 Vector Sweep (`A^n v`, Krylov) [NEW]** | **`3.000000` (SUB-`omega+1`)** | **`3.000000`** | **`O(log n + log m)`** | **`O(n^2 log m)`** | Executable-simulated (`b = 1`); `4n` MatVecs |
| **Depth-0 Block-Krylov (`b = n^{alpha_rect}`) [NEW]** | **`2.678666` (`3 - alpha`)** | **`2.500000`** | **`O(log n + log m)`** | **`O(n^{2+o(1)} log m)`** | Analytic (`b > 1`); `(n/b)*(n*b) = n^2` sweep scalars |
| N11-B Comm. `Sym^2(M_n)` (`t=7 -> x^{21}`) | `>= 5.010490` | `>= 4.889151` | `O(log n + log p)` | `Theta(n^4 log p)` | Obstructed (`n^4` regs + `>= n^{2+omega}` `mu_N`) |

---

## 4. Phase 1 Mandatory Controls & Phase 2 Simulation Receipts (`evidence_n13_powering.json`)

All executable controls ran under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` via `simulate_n13_powering.py` and were independently re-verified with zero shared code by `verify_n13_powering.py`:

| Control / Probe | Scope Executed | Result | Key Metrics |
|---|---|---|---|
| **Positive 1A:** 1-level `r`-ary NC `FiniteDiff` | `r in {2,3,4,5}`, `n in {2,3,5,8}`, norm & unnorm | **16/16 PASS** | Exact `calls = r + 1`, 100% dirty `W` restoration |
| **Positive 1B:** Multi-level recursive `A^{r^h}` | `r in {2..5}`, `h in {1..3}`, `n in {2..8}` (up to `A^{125}`) | **13/13 PASS** | Exact `leaf_calls = (r+1)^h`, all `h` dirty regs restored, stack `h * ceil(log_2(r+2))` bits |
| **Positive 1C:** Small-`p` `p`-adic lift `A^{r^h} mod p` | `(r=3,5; p=2; h=1,2)`, `(r=4; p=3; h=2)` | **5/5 PASS** | Full recursive `T`- & `H`-uncomputation (ZERO clean `T0`), exact `2(r+1)*(4(r+1))^{h-1}` calls, Legendre `log_2 M <= r + log_2 r`, 100% `W/T/H` restore |
| **Positive 1D-IMM:** Depth-0 linear matrix sweep | `n in {3..6}`, `k in {5..8}`, `m in {2,6,11,101}` | **4/4 PASS** | All prefixes `A_t ... A_1` exact, `4k` MatMuls, 100% dirty restore |
| **Positive 1D-DET:** Depth-0 Mahajan-Vinay `DET` & `charpoly` | `n in {2..8}`, `m in {2,3,6,10,101}` | **35/35 PASS** | Dirty `T_scratch` (ZERO clean `n x n` matrix, single clean scalar `cn_init` for `DET`, dirty-add `C[1..n]` for `charpoly`), `8n` black-box MatMuls (`4n` fused), 100% `R/C/T` restore |
| **Positive 1D-Krylov:** Depth-0 vector sweep `A^n v` | `n in {4,5,6,8}`, `m in {2,6,11,101}` | **4/4 PASS** | Full Krylov `[v, ..., A^n v]` exact, `4n` MatVecs, 100% restore |
| **Negative 1:** 2-call NC squaring impossibility | Exhaustive over `F_7` (`1,764` coeff tuples) + non-comm `M_2(F_7)` | **0/1,764 hits** | Exact cross-term leak `WA + AW != 0`; 3-call sym passes `100/100` |
| **Negative 2:** `p <= r` breaks `r!`-inversion | `(2,2),(3,2),(3,3),(4,2),(4,3),(5,2),(5,3),(5,5)` | **8/8 PASS** | `r! = 0 mod p` annihilates output (`acc == 0` while `A^r != 0`) |
| **Phase 0:** `arXiv:2610.24377` Thm 4.3 helper audit | `M_3(F_2)`, `M_3(F_7)` | **2/2 PASS** | Verifies per-step helper-cleanliness 2-line addition in 3 calls |
| **Phase 2.1A:** 2-call indirect-table `A^{2^h} mod p` | `p in {2,3,5}`, `h in {1,2,3}`, `n in {2,3}` | **7/7 PASS** | Exact `2^h` compute leaf calls (vs Thm 4.3 `3^h`), 100% `R` & `H` restore |
| **Phase 2.1B:** `IMM_r` tensor flattening rank | `n in {2,3}`, `r in {2,3,4}` | **6/6 EXACT** | Disjoint-support rank `= n^{2*floor((r+1)/2)}` (`r=3, n=2 -> 16 = 2^4`) |
| **Phase 2.2:** 1-call additivity barrier | Exhaustive `Z_3` (`27` funcs) + `M_2(F_2)` char-2 witness | **0/27 hits** | `E00*E01 + E01*E00 = E01 != 0` in `M_2(F_2)`; linear homos `3/3` pass |

---

## 5. Phase 3: Zero-Mathlib Lean 4.35.0 Formal Certificate (`lean_proofs/`)

### 5.1 Package Architecture & Exact Formal Scope (`CatalyticPower`, ZERO Mathlib, 100% Pure 7-Bit ASCII)
- **Toolchain:** `leanprover/lean4:v4.35.0`, `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, ZERO compiler warnings, ZERO `sorry`/`admit`/`native_decide`/custom axioms.
- **Modules (6 leaf modules + 1 import-only barrel `CatalyticPower.lean`) & Exact Scope:**
  1. `CatalyticPower.Ring`: Zero-Mathlib `NRing`, `CRing`, `KAlg`, `ModP p hp`, `finSum`, `Mat n K`, and `elemUnit_anticomm_nonzero` (proving `E_{00} E_{01} + E_{01} E_{00} = E_{01} != 0` for all `n >= 2` and `1 != 0`, including `Mat 2 (ModP 2 _)`).
  2. `CatalyticPower.FiniteDiff`: Integer forward-difference theorem `fwdDiff_pow_le`, non-commutative binomial expansion `nc_binomial_expand`, exact non-commutative `r`-ary `FiniteDiff` identity `nc_finitediff_identity`, and executable 1-level catalytic machine correctness `fd1_unnormalized_correct` & `fd1_catalytic_correct` (exact restoration + `r + 1` calls).
  3. `CatalyticPower.RecursivePower`: Multi-level height-`h` recursive catalytic powering machine `execRecPower`, master inductive theorem `recPower_correct` (clean restoration of ALL `h` dirty registers `W : Fin h -> R`, exact output `O + A^(r^h)`, exact leaf call count `(r + 1)^h`), plus 4 concrete non-vacuous matrix instantiations (`M_2(F_7)` at `r=2,h=2` and `r=3,h=2`; `M_3(F_7)` at `r=2,h=2`; `M_3(F_11)` at `r=4,h=2`).
  4. `CatalyticPower.DepthZeroSweep`: Master depth-0 linear sweep theorem `depth0_linear_sweep_correct` (exact compute + exact restore for ANY additive operator sequence `Phi`), instantiated to `depth0_imm_sweep_correct`, `depth0_pow_sweep_correct`, `phiMV_add`, and `depth0_mahajan_vinay_sweep_correct`. *(Exact Lean vs. Python scope: `DepthZeroSweep.lean` formally proves additivity of `phiMV A` and catalytic compute/restore correctness of `iterOp (fun _ => phiMV A) 1 L` for arbitrary dirty matrices over any `CRing K`; the classical Mahajan-Vinay (1997) combinatorial identity `(-1)^n * (-tr(X^{(n-1)} * A)) = det(A)` and full characteristic polynomial match are empirically verified in Python across `n = 2..8` and prime/composite moduli `m in {2, 3, 6, 10, 17, 101}`.)*
  5. `CatalyticPower.Barriers`:
     - **0-axiom** `one_call_additivity_law`, **0-axiom** `one_call_squaring_impossible` (+ concrete corollaries on `ModP 7`, `Mat 2 (ModP 2 _)`, and all `Mat n (ModP p _)`), and **0-axiom** `pebbling_chain_call_lower_bound`: formally prove `>= 2^h` leaf calls for level-by-level black-box recursive squaring chains accessing level `k` solely via an additive catalytic oracle `W <- W + B` (not an unconditional lower bound against arbitrary non-recursive catalytic RAM).
     - Constructive `[propext, Quot.sound]` `two_call_clean_nc_squaring_impossible`: formally proves 2-call clean non-commutative squaring impossibility specifically for 1 work register and degree-`<= 2` passive output over `Mat_n(K)` (`n >= 2`, even in characteristic 2).
     - **0-axiom** `three_call_sym_squaring_identity`: sharp matching 3-call non-commutative identity `(W+A)^2 + (W-A)^2 - 2W^2 = 2A^2`.
  6. `AxiomAudit`: `#print axioms` audit of all 24 main theorems.

### 5.2 Verbatim `AxiomAudit.lean` Output (`lean_proofs/axiom_audit_output.txt`)
```text
'CatalyticPower.Mat.elemUnit_anticomm_nonzero' depends on axioms: [propext, Quot.sound]
'CatalyticPower.FiniteDiff.fwdDiff_pow_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.FiniteDiff.nc_binomial_expand' depends on axioms: [propext, Quot.sound]
'CatalyticPower.FiniteDiff.nc_finitediff_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.FiniteDiff.fd1_unnormalized_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.FiniteDiff.fd1_catalytic_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.RecursivePower.recPower_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.RecursivePower.recPower_mat2_mod7_r2_h2' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.RecursivePower.recPower_mat2_mod7_r3_h2' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.RecursivePower.recPower_mat3_mod7_r2_h2' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.RecursivePower.recPower_mat3_mod11_r4_h2' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.DepthZeroSweep.depth0_linear_sweep_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.DepthZeroSweep.depth0_imm_sweep_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.DepthZeroSweep.depth0_pow_sweep_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.DepthZeroSweep.phiMV_add' depends on axioms: [propext, Quot.sound]
'CatalyticPower.DepthZeroSweep.depth0_mahajan_vinay_sweep_correct' depends on axioms: [propext, Classical.choice, Quot.sound]
'CatalyticPower.Barriers.one_call_additivity_law' does not depend on any axioms
'CatalyticPower.Barriers.one_call_squaring_impossible' does not depend on any axioms
'CatalyticPower.Barriers.one_call_squaring_impossible_mod7' depends on axioms: [propext, Quot.sound]
'CatalyticPower.Barriers.one_call_squaring_impossible_mat2_mod2' depends on axioms: [propext, Quot.sound]
'CatalyticPower.Barriers.one_call_squaring_impossible_matn' depends on axioms: [propext, Quot.sound]
'CatalyticPower.Barriers.pebbling_chain_call_lower_bound' does not depend on any axioms
'CatalyticPower.Barriers.two_call_clean_nc_squaring_impossible' depends on axioms: [propext, Quot.sound]
'CatalyticPower.Barriers.three_call_sym_squaring_identity' does not depend on any axioms
```

### 5.3 Strictly Sequential Leaf-Only `leanchecker --verbose` Receipt (`lean_proofs/leanchecker_receipt.txt`)
```text
Stage N13-A Sequential Leaf-Only leanchecker Receipt (Lean 4.35.0)
Safety wrapper: systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0
Policy: strictly sequential ONE leaf submodule at a time (NO top-level package prefix)
================================================================================
--- Module: CatalyticPower.Ring ---
exit_code=0 max_rss_kb=437916 elapsed=0:23.89
replaying CatalyticPower.Ring
--- Module: CatalyticPower.FiniteDiff ---
exit_code=0 max_rss_kb=439152 elapsed=0:24.94
replaying CatalyticPower.FiniteDiff
--- Module: CatalyticPower.RecursivePower ---
exit_code=0 max_rss_kb=440028 elapsed=0:25.47
replaying CatalyticPower.RecursivePower
--- Module: CatalyticPower.DepthZeroSweep ---
exit_code=0 max_rss_kb=438728 elapsed=0:26.14
replaying CatalyticPower.DepthZeroSweep
--- Module: CatalyticPower.Barriers ---
exit_code=0 max_rss_kb=438164 elapsed=0:23.48
replaying CatalyticPower.Barriers
--- Module: AxiomAudit ---
exit_code=0 max_rss_kb=438980 elapsed=0:23.31
replaying AxiomAudit
================================================================================
ALL 6/6 LEAF SUBMODULES PASSED INDEPENDENT KERNEL CHECK (FAIL = 0)
```
Peak single-module RSS across all 6 sequential leaf kernel replays: `440,028 KB` (`0.420 GiB`), strictly bounded well below the `16 GiB` cgroup `MemoryMax` limit.

---

## 6. Deliverables & Verification Summary
- `FINDINGS_N13_POWERING.md` (this report; clear verdict `SHARP_OMEGA_PLUS_1_BASELINE`)
- `evidence_n13_powering.json` (full structured evidence for Phase 0, Phase 1, Phase 2)
- `simulate_n13_powering.py` (strictly `O(log n)` clean-space executable catalytic simulators & Phase 2 probes)
- `verify_n13_powering.py` (standalone zero-cheat independent verifier)
- `lean_proofs/` (`lean-toolchain`, `lakefile.toml`, `CatalyticPower.lean`, `CatalyticPower/{Ring,FiniteDiff,RecursivePower,DepthZeroSweep,Barriers}.lean`, `AxiomAudit.lean`, `axiom_audit_output.txt`, `leanchecker_receipt.txt`)
- `.gitignore` (ignores `.lake/`, `__pycache__/`, `*.pyc`, `*.o`, `*.so`, `*.pdf`)
