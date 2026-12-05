# Stage N13 Consolidated Frontier Report: Catalytic Logspace Matrix Powering, Determinant & Deterministic Directed STCONN World Records

- **Branch:** `neon/catalytic-phase-frontier` (parent commit `7d643614`)
- **Date:** 2026-12-04
- **Audit Status:** Both Stage N13 tracks (`n13_catalytic_matrix_powering/` and `n13_catalytic_stconn/`) passed primary-source adversarial review by `strategist` (`#121`, cross-checked verbatim against Cook-Pyne ITCS 2026 `arXiv:2509.06209` and Orozco-Sheffield-Williams `arXiv:2610.24377v1`), ALL `2 CRITICAL + 6 MODERATE + 2 MINOR` findings were surgically patched (`#124`, `#125`), and both tracks passed independent standalone re-verification (`FAIL = 0`, 100% pure 7-bit ASCII, `[lab_gate] OK`, 48/48 Lean 4.35.0 declarations audited, 12/12 explicit leaf modules passing sequential `leanchecker --verbose` under kernel `MemoryMax=16G` cgroup guards).

---

## 1. Executive Summary: Two Unscooped 2026 TCS World Records + Publishable Linear-Algebra Firsts

All bounds hold in the **Catalytic RAM model** (matching Cook-Pyne ITCS 2026 Def. 9 and Orozco-Sheffield-Williams `arXiv:2610.24377v1` Sec. 2) with **`O(log n)` clean workspace** (`O(log n + log m)` when modulus `m` is given). We report both **Classical FMM** (`omega < 2.371339`, `alpha_rect > 0.321334`, ADWXXZ SODA 2025) and **`openai/math` Family 379** (`omega = 9/4`, `alpha_rect = 1/2`, Nov 24, 2026).

### World Record #1 (`B2`: `CRT-Cook-Pyne` -- Deterministic Single-Pair Directed `STCONN(s, t)`)
- **New Deterministic Bound:** **`O~(n^2 m)` time**, **`O~(n)` catalytic space**, **`O(log n)` clean space**.
- **Prior SOTA (Cook-Pyne, ITCS 2026, `arXiv:2509.06209` Thm 1 / Thm 17):** `O~(n^3 m)` time, `O~(n^2)` catalytic space, `O(log n)` clean space.
- **Mechanism:** Cook-Pyne fell back to a single `Theta(n log n)`-bit power-of-2 modulus because they lacked fast deterministic register validation for small non-power-of-2 primes. Our formally proved **Deterministic Strided-Shift Register Validation Lemma** (`strided_shift_unique_bad`, Lean 4.35.0) proves that for `N` registers with moduli `q_i <= Q_max` and `2^ell >= (N + 1) Q_max`, each register is invalid for at most one strided shift `beta_s = s * Q_max` (`s in {0..N}`), enabling deterministic binary search in `O(N log N)` time and `O(log N)` clean space. Paired with Cook-Pyne Thm 17 (LIPIcs Thm 18) across `O(n)` small primes (`prod p_j > (n + 1)^n`), this achieves a **simultaneous factor-of-`n` deterministic speedup AND factor-of-`n` catalytic space reduction** across every graph density `m`. On sparse graphs (`m = O(n)`), it runs in **`O~(n^3)` time and `O~(n)` catalytic space**, beating `n^{omega + 1}`.
- **Scope Note:** Strictly **Single-Pair `STCONN(s, t)`** (holding only 2 clean `O(log n)`-bit scalars `(val0_t, val1_t)` for target `t`; Single-Source takes `O~(n^3 m)` via `n` calls to `B2` in `O~(n)` catalytic space, or `n^{omega + 1 + o(1)}` via `A3`).

### World Record #2 (`A3`: 2-Stage CRT Telescoping -- Deterministic All-Pairs Transitive Closure & Dense/Medium `STCONN`)
- **New Deterministic Bound (All-Pairs TC & Directed `STCONN`):**
  - **Classical `omega < 2.371339`:** **`n^{3.3714 + o(1)}` time**, **`n^{2.3714 + o(1)}` catalytic space**, `O(log n)` clean space.
  - **`openai/math` Family 379 `omega = 9/4`:** **`n^{3.25 + o(1)}` time**, **`n^{2.25 + o(1)}` catalytic space**, `O(log n)` clean space.
  - **Pure Schoolbook (`omega = 3`, zero FMM):** **`n^{4 + o(1)}` time**, **`n^{2 + o(1)}` catalytic space** (`n^{5 + o(1)}` even on a sequential 1-tape Catalytic TM using per-`(i, j)` contiguous tape interleaving).
  - **Pure Strassen (`omega_S ~ 2.8074`):** **`n^{3.8074 + o(1)}` time**, **`n^{2.8074 + o(1)}` catalytic space**.
- **Prior SOTA (Cook-Pyne ITCS 2026):** `O~(n^3 m)` (`O~(n^5)` dense) Single-Pair `STCONN`; `O~(n^4 m)` (`O~(n^6)` dense) All-Pairs TC. (`arXiv:2610.24377v1` explicitly cites Cook-Pyne as SOTA on pp. 3 & 5 and does not improve directed `STCONN` or All-Pairs TC.)
- **Improvement:** Beats Cook-Pyne dense Single-Pair by **`n^{1.63}`** (`n^{1.75}` under `omega = 9/4`) and dense All-Pairs TC by **`n^{2.63}`** (`n^{2.75}` under `omega = 9/4`). Combined with `B2`, our hybrid single-pair bound **`min(O~(n^2 m), n^{omega + 1 + o(1)})`** strictly beats Cook-Pyne across **EVERY graph density `m >= n`** (crossover `m*(n) = n^{omega - 1 + o(1)} ~ n^{1.3714}` classical / `n^{1.25}` under `omega = 9/4`).
- **Mechanism:** Fuses our **`2(r + 1)`-call Telescoping Indirect-Address Boolean `FiniteDiff`** (`A1`) with a 2-stage CRT PopCount zero-test over `k = O(r log n)` small primes (`q_a > r`, `prod q_a > n^{r-1}`, `q_max = O(r log n)`) at `r = 2^{floor(sqrt(log_2 n))}` (`4(r + 1)` calls/level; clean stack `h * log_2 r = O(log n)`; table space `O~(r^2 n^2) = n^{2 + o(1)}`; top-level dirty mod-2 `G_top` zero-test table for strictly `O(log n)`-clean-space dirty-XOR output; `F_{q_a}` MatMul scratch uses valid-register encoding at `polylog` overhead).

### Publishable Linear-Algebra Firsts & Sharp Barriers (Track N13-A)
1. **Depth-0 Matrix-Batched Mahajan-Vinay Clow Sweep (`DET(A) mod m` & `charpoly(A) mod m`):**
   - **`n^{omega + 1 + o(1)} polylog(m)`** deterministic time (`n^{3.3714+o(1)}` classical / **`n^{3.25+o(1)}`** under `omega = 9/4`), `O(log n + log m)` clean space, `O~(n^3 log m)` catalytic space, **division-free and characteristic-free** (works over `F_2` and arbitrary composite `m >= 2`). Uses `8n` black-box `Cor 4.11` MatMuls with dirty `T_scratch` (`4n` if linear extraction `phi_extract` is fused into `Cor 4.11`'s output linear layer); scalar `DET` fits in `O(log m)` clean space while full `charpoly` uses dirty-add / 2-pass output.
2. **Sub-Cubic Catalytic Space `A^n mod p` (`r`-ary NC `FiniteDiff` + `Cor 4.11`):**
   - **`n^{omega + 1 + o(1)} polylog(p)`** time (`n^{3.3714+o(1)}` / **`n^{3.25+o(1)}`**), `O(log n + log p)` clean space, **sub-cubic `n^{omega + o(1)} polylog(n, p)`** catalytic space (`r = ceil(log_2 n)`). Extends to ALL small primes `p <= r` (including `p = 2`) via Legendre's exact bound `log_2(p^{v_p(r!) + 1}) <= r * (log_2 p)/(p - 1) + log_2 p <= r + log_2 r = O(log n)` with full recursive `T`/`H` uncomputation (`2(r+1)*(4(r+1))^{h-1}` calls).
3. **Depth-0 Block-Krylov `A^n v`:**
   - **`n^{3 - alpha_rect + o(1)} polylog(m)`** deterministic time (`n^{2.6787+o(1)}` classical / **`n^{2.5+o(1)}`** under Family 379 `alpha_rect = 1/2`), `O(n^{2+o(1)} log m)` catalytic space, `O(log n + log m)` clean space (analytic for `b > 1`; `b = 1` `O~(n^3)` simulated).
4. **Sharp Recursive Barriers (`Barriers.lean`, 0 axioms for core laws):**
   - **1-Call Additivity Law (`one_call_additivity_law` + `pebbling_chain_call_lower_bound`):** Proves `>= 2^h = n` calls for level-by-level black-box recursive squaring chains accessing level `k` solely via an additive oracle `W <- W + B` (not an unconditional barrier against arbitrary non-recursive catalytic RAM); `two_call_clean_nc_squaring_impossible` seals 1-work-register deg-<=2 passive NC squaring even over char 2.

---

## 2. Combined Deterministic Catalytic Logspace Comparison Table

| Problem | Prior SOTA (`O(log n)` Clean) | Stage N13 Bound (Classical `omega < 2.3714`) | Stage N13 Bound (Family 379 `omega = 9/4`) | Catalytic Space |
|---|---|---|---|---|
| Single-Pair `STCONN` (sparse `m = O(n)`) | `O~(n^4)` (Cook-Pyne ITCS 2026) | **`O~(n^3)`** (`B2`) | **`O~(n^3)`** (`B2`) | **`O~(n)`** (vs `O~(n^2)`) |
| Single-Pair `STCONN` (general `n, m`) | `O~(n^3 m)` (Cook-Pyne ITCS 2026) | **`min(O~(n^2 m), n^{3.3714+o(1)})`** | **`min(O~(n^2 m), n^{3.25+o(1)})`** | `O~(n)` / `n^{omega+o(1)}` |
| Single-Pair `STCONN` (dense `m = O(n^2)`) | `O~(n^5)` (Cook-Pyne ITCS 2026) | **`n^{3.3714 + o(1)}`** (`A3`) | **`n^{3.25 + o(1)}`** (`A3`) | `n^{omega + o(1)}` |
| All-Pairs TC (dense, fast MatMul) | `O~(n^6)` (Cook-Pyne repeat) | **`n^{3.3714 + o(1)}`** (`A3`) | **`n^{3.25 + o(1)}`** (`A3`) | `n^{omega + o(1)}` |
| All-Pairs TC (pure Schoolbook, zero FMM) | `O~(n^6)` (Cook-Pyne repeat) | **`n^{4 + o(1)}`** (`A3`) | **`n^{4 + o(1)}`** (`A3`) | **`n^{2 + o(1)}`** |
| `A^n mod p` (all primes `p >= 2`) | `n^{3.9565}` (naive OSW26 Thm 4.3) | **`n^{3.3714 + o(1)}`** (`N13-A`) | **`n^{3.25 + o(1)}`** (`N13-A`) | **`n^{omega + o(1)}`** |
| `DET(A) mod m` & `charpoly(A) mod m` | None in OSW26 (`arXiv:2610.24377`) | **`n^{3.3714 + o(1)}`** (char-free MV) | **`n^{3.25 + o(1)}`** (char-free MV) | `O~(n^3 log m)` |
| `A^n v` (Block-Krylov) | `O~(n^3)` trivial / unstated | **`n^{2.6787 + o(1)}`** | **`n^{2.5 + o(1)}`** | `O(n^{2+o(1)} log m)` |

---

## 3. Independent Verification Receipts (Post-Audit Patches, All `FAIL = 0`)

- **Track N13-A (`n13_catalytic_matrix_powering/verify_n13_powering.py`):**
  - Executed under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`: **`TOTAL: PASS=6/6, FAIL=0`**.
  - Covers `recursive_fd` (5/5), `padic_small_p_full_uncompute` (4/4, bit-exact `W, T, H` restoration), `depth0_imm + dirty-T_scratch MV DET` (30/30, bit-exact `R, C, T_scratch` restoration), negative controls & barriers (0 invalid 2-call/1-call hits), zero-Mathlib Lean 4.35.0 (`7` files, `24/24` audited decls, `6/6` sequential leaf `leanchecker --verbose` PASS, peak RSS `0.420 GiB`), and `17/17` pure 7-bit ASCII.
- **Track N13-B (`n13_catalytic_stconn/verify_n13_stconn.py`):**
  - Executed under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`: **`ALL N13-B VERIFICATIONS PASSED in 7.30s`**.
  - Covers 8/8 `p`-path & multi-prime diamond negative controls, 1,182 8-step + 1,182 general-`c` telescoping checks, 3 zero-clean-matrix scalar-only `AddMatPow` (`r = 2, 4`), 4 deterministic strided-shift stress tests, **135 executable Catalytic RAM runs** (including patched `G_top` dirty-XOR `A3` and strictly 2-clean-scalar Single-Pair `B2`) + **20 adversarial dirty-mode diamond checks** (100% bit-exact restoration), zero-Mathlib Lean 4.35.0 (`24/24` audited theorems covering full `A0`/`A1`, `crtPopCount_zero_iff`, `strided_shift_unique_bad`, and `diamond3`/`diamond5`; `6/6` sequential leaf `leanchecker --verbose` PASS), and `7/7` pure 7-bit ASCII.
- **Lab Gate:** `python3 THOUGHT/LAB/CAT_CAS/tools/lab_gate.py --changed`: **`[lab_gate] OK`**.
