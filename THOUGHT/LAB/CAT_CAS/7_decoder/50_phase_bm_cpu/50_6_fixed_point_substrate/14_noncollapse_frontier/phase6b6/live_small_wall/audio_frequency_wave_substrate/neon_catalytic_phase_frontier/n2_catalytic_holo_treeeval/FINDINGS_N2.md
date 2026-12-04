# Stage N2: Catalytic Roots-of-Unity Holographic TreeEval Findings

## 1. Executive Summary and Pass/Fail Scorecard

Stage N2 implements and independently verifies two single-scalar-output catalytic TreeEval engines in C (`-O3 -Wall -Wextra -Werror`) with a strict metered clean-space arena (`CleanArena`) and an independent pure-Python reference verifier (`verify_n2.py`).

| Verification Track | Scope | Result | Independent Python Parity |
|---|---|---|---|
| **Part A.1: Arbitrary Nonlinear Boolean LUTs** | `b = 2, 3, 4` bits, `h = 2..5`, `p = 998244353` & exact `p = 997947721` | **16/16 PASS** (single-scalar & full-vector, SHA-256 bit-exact, telescoping exact `2(M+1)`) | **16/16 root, 16/16 SHA-256 PASS** |
| **Part A.2: Degree-D Algebraic Holographic Gates** | `w = 4, 8, 16, 32, 64`, `D = 2, 3, 4`, `h = 2..7`, both primes | **90/90 PASS** (all 90 DFS-pebbling-blocked under cap, 16/16 height series strictly monotonic) | **90/90 root, 90/90 SHA-256 PASS** |
| **Part A Multi-Generation Reuse (ZERO resets)** | 25 sequential independent trees on SAME dirty allocation (Boolean `b=3, h=4` + Algebraic `w=32, D=3, h=5`) | **25/25 Boolean, 25/25 Algebraic PASS** | **SHA-256 verified PASS** |
| **Part B: Bilinear pi-Antipodal Matrix TreeEval** | `k = 4, 8, 16, 32`, `h = 2..9` (`N = 4..512` leaves), 3 bits/level stack | **32/32 PASS** (all 32 DFS-pebbling-blocked under cap, 4/4 `k` series strictly monotonic) | **32/32 trace, 32/32 SHA-256 PASS** |
| **Part B Multi-Generation Reuse (ZERO resets)** | 25 sequential independent matrix trees (`k=16, h=6`) on SAME dirty allocation | **25/25 PASS** | **SHA-256 verified PASS** |
| **Part C.1: M257_DROP_INVERSE** | 20 trials x 4 modes (Alg, Bool, Mat surgical `pc=3` drop, Mat full `pc=2,3` drop) | **0/20 root match, 0/20 SHA-256 pass on all 4** -> **PASS** | **Verified PASS** |
| **Part C.2: TAMPER_DIRTY_TAPE** | 1-bit mid-run flip, 20 trials x 3 modes (Alg, Mat symmetric midpoint, Mat asymmetric corner 3-4) | **20/20 SHA-256 caught on all 3** (asymmetric Mat: 20/20 root corrupted) -> **PASS** | **Verified PASS** |
| **Part C.3: ENTROPY_INVARIANCE** | `ZERO`, `CONSTANT`, `STRUCTURED`, `MAX_ENTROPY_SHA256` across Bool, Alg, Mat | **4/4 identical roots, 4/4 exact SHA-256 restoration** -> **PASS** | **Verified PASS** |
| **Part C.4: INDEPENDENT_ORACLE_PARITY** | Pure-Python DFS oracles + pure-Python catalytic cross-language reference (4/4) + zlib incompressibility | **100% PASS** (`4.943 s`) | **PASS** |

All artifacts reside in `n2_catalytic_holo_treeeval/`:
- `sha256.h`: FIPS 180-4 SHA-256 + counter-mode rejection-sampled uniform `F_p` dirty-tape PRG (self-tested against NIST `"abc"` vector and Python `hashlib.sha256`).
- `n2_holo_treeeval.c` / `n2_holo_treeeval`: iterative catalytic Part A and Part B engines, metered `CleanArena`, Cook-McKenzie DFS pebbling baseline, Savitch path-index baseline, and all Part C adversarial controls.
- `verify_n2.py`: independent pure-Python tree generator, DFS ground-truth oracle, pure-Python catalytic algorithms, and SHA-256 digest verifier.
- `evidence_n2.json`: full machine-readable verified dataset (138 tree configs + 75 reuse generations + 140 adversarial trials).

---

## 2. Exact Architecture and Arithmetic Subtlety Over `p = 998244353`

### 2.1 Three-Register Cyclic Catalysis and Single-Scalar Output
At any internal node `u` of depth `>= 1`, evaluating an arbitrary nonlinear function `f_u(X, Y)` while accumulating into a target register requires three width-`w` registers simultaneously (`target`, `left`, `right`). Our iterative machine uses cyclic register rotation `(R_0, R_1, R_2)` across all `h` levels:
- **Single-Scalar-Output mode (primary, zero clean width-`w` buffers):** All three width-`w` registers `(R_0, R_1, R_2) = (C_0, A_0, B_0)` are initialized with incompressible SHA-256 dirty garbage and restored bit-for-bit. Depth `0` (root) accumulates only a single scalar (`val(root)[0]` in Part A, `tr(M_root)` in Part B) into a 4-byte clean scalar inside the control struct, while depths `>= 1` rotate `(R_0, R_1, R_2)` cyclically so every dirty register returns to its exact initial state. Clean memory is strictly `sizeof(CleanControlState) + ceil(h * bpl / 8)` bytes, completely independent of `w` (or `k^2`).
- **Full-Vector / Full-Matrix mode (companion check):** `R_0` is allocated from `CleanArena` as a clean `4w`-byte (or `4k^2`-byte) output buffer initialized to zero, while `(R_1, R_2) = (A_0, B_0)` is one shared dirty catalytic pair restored bit-for-bit. Both modes are verified against the ground-truth oracle.

### 2.2 Telescoping Around the `S^1` Circle (`M + 1` Calls per Child)
For a polynomial gate `f_u(X, Y)` of total degree `D`, let `omega` be a primitive `M`-th root of unity in `F_p^*` with `M >= D + 1` and `M | (p - 1)`. Then:
```
val(u) = (1/M) * sum_{k=0}^{M-1} f_u(omega^k * A0 + val(L), omega^k * B0 + val(R))
```
Because `sum_{k=0}^{M-1} omega^{j*k} = 0` for all `1 <= j <= D < M`, every dirty cross-term cancels identically. Using multiplicative telescoping:
1. Initial step (`k = 0`): call `L` and `R` with `alpha = +1` to form `(A0 + L, B0 + R)`.
2. Steps `k = 1 .. M - 1`: multiply `A, B` in-place by `omega`, then call `L` and `R` with `alpha = 1 - omega` to advance `(omega^k * A0 + L, omega^k * B0 + R)` in ONE call per child.
3. Uncompute step (`step = M`): call `L` and `R` with `alpha = -1`, then multiply `A, B` in-place by `omega`, closing `omega^M = 1` to restore `(A0, B0)` bit-for-bit.

Every internal node makes **exact `M + 1` calls per child** (`2(M + 1)` total child calls per internal call instead of `4M`), verified live by instrumentation counters on all 106 Part A runs (`telescope_exact = true`). Each stack level stores only `state = (step << 1) | side` in `0 .. 2(M+1)-1` (`bpl = ceil(log2(2(M+1)))` bits/level), while `u`, `target_idx`, and `alpha` are reconstructed without per-level storage.

### 2.3 Exact Obstruction/Divisibility Fact for `p = 998244353`
Note an exact number-theoretic constraint over `p = 998244353`:
- `p - 1 = 998244352 = 2^23 * 7 * 17`.
- Neither `3`, `5`, nor `9` divides `p - 1`. Therefore, over `p = 998244353`, a primitive `M`-th root of unity exists for `M = D + 1` **exactly** when `(D + 1) | (p - 1)` (`D = 3 -> M = 4`, `D = 6 (b=3) -> M = 7`), and otherwise uses the smallest valid divisor `M >= D + 1` of `p - 1`:
  - `D = 2 -> M = 4` (branching `2(M+1) = 10`)
  - `D = 4 (or b = 2) -> M = 7` (branching `16`)
  - `D = 8 (b = 4) -> M = 14` (branching `30`)
- To verify exact `M = D + 1` for every degree tested (`D = 2, 3, 4, 6, 8`), we also ran a companion suite over the smooth prime `p_exact = 997947721 = 2520 * 396011 + 1` (primitive root `g = 61`, divisible by `2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15`), verifying exact `M = D + 1`: `D=2 -> M=3`, `D=4 (b=2) -> M=5`, `D=6 (b=3) -> M=7`, `D=8 (b=4) -> M=9`.

---

## 3. Part A Measured Results

### 3.1 Part A.1: Arbitrary Nonlinear Boolean Lookup Tables (`b = 2, 3, 4`)
Every internal node `u` holds a distinct pseudorandom lookup table `g_u : {0,1}^b x {0,1}^b -> {0,1}^b`, evaluated via its exact multilinear polynomial extension over `F_p` using only `O(1)` scalar temporaries. Every generated tree was algebraically verified to attain full top-monomial degree `D_measured = 2b` (strictly nonlinear, non-affine).

| `b` | `h` | Prime `p` | `D` (meas) | `M` | `bpl` | Stack Bytes | Total Clean (`36B + stk`) | Pebbling Field Bytes `(h+1)*4b` | Pebbling Bool Bits `(h+1)*b` | Cat Stack Bits `h*bpl` | Leaf Calls | Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 998244353 | 4 (4) | 7 | 4 | 1 B | 37 B | 24 B | 6 b | 8 b | 256 | 0.02 |
| 2 | 5 | 998244353 | 4 (4) | 7 | 4 | 3 B | 39 B | 48 B | 12 b | 20 b | 1,048,576 | 65.26 |
| 3 | 2 | 998244353 | 6 (6) | 7 | 4 | 1 B | 37 B | 36 B | 9 b | 8 b | 256 | 0.08 |
| 3 | 4 | 998244353 | 6 (6) | 7 | 4 | 2 B | 38 B | 60 B | 15 b | 16 b | 65,536 | 20.23 |
| 3 | 5 | 998244353 | 6 (6) | 7 | 4 | 3 B | 39 B | 72 B | 18 b | 20 b | 1,048,576 | 321.30 |
| 4 | 2 | 998244353 | 8 (8) | 14 | 5 | 2 B | 38 B | 48 B | 12 b | 10 b | 900 | 1.57 |
| 4 | 3 | 998244353 | 8 (8) | 14 | 5 | 2 B | 38 B | 64 B | 16 b | 15 b | 27,000 | 47.81 |
| 4 | 4 | 998244353 | 8 (8) | 14 | 5 | 3 B | 39 B | 80 B | 20 b | 20 b | 810,000 | 1479.16 |
| 2 | 5 | 997947721 | 4 (4) | 5 | 4 | 3 B | 39 B | 48 B | 12 b | 20 b | 248,832 | 14.74 |
| 4 | 4 | 997947721 | 8 (8) | 9 | 5 | 3 B | 39 B | 80 B | 20 b | 20 b | 160,000 | 280.18 |

**Honest Boolean bit-width crossover note:** For tiny Boolean widths `b = 2, 3, 4`, a packed Boolean pebble is only `b` bits while one Cook-Mertz stack frame requires `1 + ceil(log2(M+1))` bits (`4` or `5` bits/level). Thus in packed-bit units, catalytic stack bits equal Boolean pebbling bits at `b = 4, h = 4` (`20 b` vs `20 b`) and strictly beat packed Boolean pebbling for `b >= 5` (scaling as `Gamma_bool = Theta(b / log b) -> infinity` as `b, h -> infinity`). In field-word units (`4b` bytes per node), catalytic already compresses below `(h+1)*4b` at `b = 3, h >= 3` and `b = 4, h >= 2`.

### 3.2 Part A.2: General Degree-D Algebraic Holographic Constraint Gates (`w = 4..64`, `D = 2, 3, 4`)
Clean control state `sizeof(CleanControlStateA) = 36` bytes (fixed `O(1)`). Every single one of the **90/90** configurations passed exact root parity, exact SHA-256 restoration, and caused optimal Cook-McKenzie DFS pebbling to **HARD-FAIL** (`ERR_CLEAN_SPACE_EXCEEDED`) when `CleanArena` was capped below `(h+1) * 4w` bytes.

**Height scaling at fixed `w = 64`, `D = 3`, `M = 4` (`p = 998244353`, `bpl = 4` bits/level):**

| `h` | Leaves `2^h` | Pebbling `(h+1)*4w` | Cat Stack | Cat Total (Scalar) | Cat Total (Vector) | `Gamma_total` (`peb / tot`) | `Gamma_vec` (`peb / vec`) | `Gamma_stack` (`peb / stk`) | DFS Blocked Under Cap? | Cat Time (ms) | DFS Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| 2 | 4 | 768 B | 1 B | 37 B | 293 B | **20.76x** | **2.62x** | 768.0x | YES | 0.08 | 0.004 |
| 3 | 8 | 1024 B | 2 B | 38 B | 294 B | **26.95x** | **3.48x** | 512.0x | YES | 0.79 | 0.009 |
| 4 | 16 | 1280 B | 2 B | 38 B | 294 B | **33.68x** | **4.35x** | 640.0x | YES | 7.90 | 0.019 |
| 5 | 32 | 1536 B | 3 B | 39 B | 295 B | **39.38x** | **5.21x** | 512.0x | YES | 79.49 | 0.040 |
| 6 | 64 | 1792 B | 3 B | 39 B | 295 B | **45.95x** | **6.07x** | 597.3x | YES | 792.45 | 0.079 |
| 7 | 128 | 2048 B | 4 B | 40 B | 296 B | **51.20x** | **6.92x** | 512.0x | YES | 7953.61 | 0.162 |

**Height scaling at exact `M = D + 1 = 3` (`w = 64`, `D = 2`, `p = 997947721`, `bpl = 3` bits/level):**

| `h` | Pebbling | Cat Stack | Cat Total | `Gamma_total` | `Gamma_vec` | Leaf Calls `8^h` | Cat Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 768 B | 1 B | 37 B | **20.76x** | **2.62x** | 64 | 0.04 |
| 3 | 1024 B | 2 B | 38 B | **26.95x** | **3.48x** | 512 | 0.31 |
| 4 | 1280 B | 2 B | 38 B | **33.68x** | **4.35x** | 4,096 | 2.45 |
| 5 | 1536 B | 2 B | 38 B | **40.42x** | **5.22x** | 32,768 | 19.57 |
| 6 | 1792 B | 3 B | 39 B | **45.95x** | **6.07x** | 262,144 | 157.41 |
| 7 | 2048 B | 3 B | 39 B | **52.51x** | **6.94x** | 2,097,152 | 1264.38 |

**Width scaling at fixed `h = 5`, `D = 3`, `M = 4` (`p = 998244353`):**

| `w` | Pebbling `6 * 4w` | Cat Stack | Cat Total (Scalar) | `Gamma_total` | `Gamma_vec` | `Gamma_stack` | Cat Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 96 B | 3 B | 39 B | **2.46x** | 1.75x | 32.0x | 6.35 |
| 8 | 192 B | 3 B | 39 B | **4.92x** | 2.70x | 64.0x | 10.29 |
| 16 | 384 B | 3 B | 39 B | **9.85x** | 3.73x | 128.0x | 20.02 |
| 32 | 768 B | 3 B | 39 B | **19.69x** | 4.60x | 256.0x | 39.73 |
| 64 | 1536 B | 3 B | 39 B | **39.38x** | 5.21x | 512.0x | 79.49 |

**Degree `D = 4` verification:**
- Over `p = 998244353` (`M = 7`, `h = 5`): `w = 4..64` all PASS (`Gamma_total = 2.46x .. 39.38x`, `77.78 ms .. 1068.93 ms`).
- Over `p = 997947721` (exact `M = 5 = D + 1`, `h = 4`): `w = 4..64` all PASS (`Gamma_total = 2.11x .. 33.68x`, `1.46 ms .. 20.53 ms`).

**Monotonicity and exact asymptotic behavior of `Gamma_space`:**
- Across all **16/16** `(w, D, p)` height series, both `Gamma_total(h) = ((h+1)*4w) / (36 + clean_stack_bytes)` and `Gamma_vec(h) = ((h+1)*4w) / (4w + 36 + clean_stack_bytes)` grow **strictly monotonically** with `h`.
- Exact asymptotic nuance (stated explicitly for claim discipline): for *fixed* `w` as `h -> infinity`, both pebbling `(h+1)*4w` and bit-packed stack `h * bpl / 8` scale linearly in `h`, so `Gamma_total(h, w)` rises monotonically toward the finite asymptote `32w / bpl` (`512x` at `w=64, bpl=4`), while `peb / clean_stack_bytes` without the `O(1)` control term fluctuates near `32w / bpl * (1 + 1/h)`. Unbounded divergence `Gamma_space -> infinity` occurs when `w` scales with `h` (e.g., `w = Omega(h)` or `b = Omega(h)`), giving `Gamma_space = Theta(w * log(p) / log(M)) -> infinity` (or `Theta(b / log b) -> infinity` in Boolean TreeEval).

### 3.3 Part A 25-Generation Continuous Reuse (ZERO Resets)
- **Boolean (`b=3, h=4, M=7`, 25 independent trees):** `25/25` exact root match, `25/25` bit-exact SHA-256 restoration (`a00f86e689043f4142e8f01a629c9d1abab816338749cf6c59280f9c213dfdbe`).
- **Algebraic (`w=32, D=3, h=5, M=4`, 25 independent trees):** `25/25` exact root match, `25/25` bit-exact SHA-256 restoration (`95e9d67b52e210cf8507073807cae53168ed70510122f6125d5b2d7bd410f880`).

---

## 4. Part B Measured Results: Polynomial-Time Bilinear `pi`-Antipodal Matrix TreeEval

Using the 4-corner bilinear identity `(A0+L)(B0+R) - A0(B0+R) - (A0+L)B0 + A0*B0 = L*R`, each internal node requires only **3 bits per level** (`(sign_bit << 2) | pc` in `0..7`), `sizeof(CleanControlStateB) = 16` bytes, and `4` recursive child calls, giving polynomial time `O(4^h * k^3) = O(N^2 * k^3)` (`(4^{h+1} - 4)/3` matrix multiplications) and `O(k^2)` dirty registers independent of `h`.

### 4.1 Selected Scaling Table Across `k = 4, 8, 16, 32` and `h = 2..9` (`p = 998244353`)

| `k` | `h` | `N = 2^h` | Pebbling `(h+1)*4k^2` | Cat Stack (`3h` b) | Cat Total (`16B+stk`) | `Gamma_total` | `Gamma_fullmat` | Cat Time (ms) | DFS Time (ms) | Savitch Time / Ops (`k*(2k)^h`) | Savitch Stack |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 4 | 4 | 16 | 320 B | 2 B | 18 B | **17.8x** | 3.90x | 0.03 | 0.005 | 0.047 ms (`16,384` ops) | 32 B |
| 4 | 7 | 128 | 512 B | 3 B | 19 B | **26.9x** | 6.17x | 1.18 | 0.011 | 24.575 ms (`8.39e6` ops) | 56 B |
| 4 | 9 | 512 | 640 B | 4 B | 20 B | **32.0x** | 7.62x | 18.04 | 0.029 | INTRACTABLE (`5.37e8` tr / `1.34e8` entry) | 71 B |
| 8 | 2 | 4 | 768 B | 1 B | 17 B | **45.2x** | 2.81x | 0.01 | 0.001 | 0.004 ms (`2,048` ops) | 16 B |
| 8 | 5 | 32 | 1,536 B | 2 B | 18 B | **85.3x** | 5.61x | 0.37 | 0.009 | 20.071 ms (`8.39e6` ops) | 40 B |
| 8 | 9 | 512 | 2,560 B | 4 B | 20 B | **128.0x** | 9.28x | 97.41 | 0.128 | INTRACTABLE (`5.50e11` tr / `6.87e10` entry) | 72 B |
| 16 | 2 | 4 | 3,072 B | 1 B | 17 B | **180.7x** | 2.95x | 0.05 | 0.010 | 0.031 ms (`16,384` ops) | 17 B |
| 16 | 4 | 16 | 5,120 B | 2 B | 18 B | **284.4x** | 4.91x | 0.56 | 0.026 | 36.716 ms (`1.68e7` ops) | 33 B |
| 16 | 9 | 512 | 10,240 B | 4 B | 20 B | **512.0x** | 9.81x | 573.04 | 0.853 | INTRACTABLE (`5.63e14` tr / `3.52e13` entry) | 74 B |
| 32 | 2 | 4 | 12,288 B | 1 B | 17 B | **722.8x** | 2.99x | 0.22 | 0.043 | 0.243 ms (`131,072` ops) | 17 B |
| 32 | 3 | 8 | 16,384 B | 2 B | 18 B | **910.2x** | 3.98x | 1.10 | 0.097 | 17.191 ms (`8.39e6` ops) | 25 B |
| 32 | 5 | 32 | 24,576 B | 2 B | 18 B | **1365.3x** | 5.97x | 18.78 | 0.428 | INTRACTABLE (`3.44e10` tr / `1.07e9` entry) | 42 B |
| 32 | 7 | 128 | 32,768 B | 3 B | 19 B | **1724.6x** | 7.96x | 304.91 | 1.774 | INTRACTABLE (`1.41e14` tr / `4.40e12` entry) | 58 B |
| 32 | 8 | 256 | 36,864 B | 3 B | 19 B | **1940.2x** | 8.96x | 1230.31 | 3.612 | INTRACTABLE (`9.01e15` tr / `2.82e14` entry) | 66 B |
| 32 | 9 | 512 | 40,960 B | 4 B | 20 B | **2048.0x** | 9.95x | 4926.43 | 7.225 | INTRACTABLE (`5.76e17` tr / `1.80e16` entry) | 75 B |

- **All 32/32 configurations** matched the independent Python DFS oracle on `tr(M_root)`, passed bit-exact SHA-256 dirty restoration, and forced standard DFS pebbling to **HARD-FAIL** under the strict clean-space cap. Full `k x k` matrix output parity was additionally confirmed on all 29 tested full-matrix runs (`k <= 16, h <= 8` and `k = 32, h <= 7`).
- **25-Generation Reuse (`k=16, h=6`, ZERO resets):** `25/25` exact trace match, `25/25` bit-exact SHA-256 restoration (`dcde1d409c4505353a1bc3ddb555b44fc68bc4c42194b31467f5fa43301f6b78`).

### 4.2 Honest Comparison: DFS Pebbling vs Savitch vs Part B vs Part A
1. **Unconstrained Clean RAM (`cap >= (h+1)*4k^2`):** Standard DFS pebbling runs in `O(2^h * k^3)` (`7.225 ms` at `k=32, h=9`) and is faster than catalytic Part B (`4926.43 ms`, `O(4^h * k^3)`). Catalytic TreeEval does **not** beat DFS pebbling on time when clean RAM is unconstrained; its advantage is strictly in the **clean-space-constrained regime** (`cap < (h+1)*4k^2`) where DFS pebbling cannot execute at all.
2. **Against Savitch Path-Index Recursion (Part B linear/matrix trees):**
   - Savitch applies to Part B because matrix multiplication `(L*R)[a][b] = sum_m L[a][m]*R[m][b]` is multilinear, allowing scalar path-index recursion in `O(h * (log k + log p))` clean bits (~`8-9` bytes/level, `75 B` at `k=32, h=9`).
   - At tiny heights (`h = 2`), Savitch is competitive or slightly faster (`0.031 ms` vs `0.05 ms` at `k=16, h=2`).
   - Beyond the crossover height (`h >= 3` for `k=32`, `h >= 3` for `k=16`, `h >= 3` for `k=8`, `h >= 4` for `k=4`), Savitch's `O((2k)^h)` (or `O(k * (2k)^h)` for trace) time explodes exponentially in `h`:
     - At `k=32, h=3`: Part B is already **15.6x faster** (`1.10 ms` vs `17.19 ms`).
     - At `k=16, h=4`: Part B is **65.6x faster** (`0.56 ms` vs `36.72 ms`).
     - At `k=32, h=9`: Part B runs in **4.93 s** (`349,524` matmuls, `1.15e10` scalar ops, `20 B` total clean space), whereas Savitch requires `1.80e16` leaf ops for a single entry (`5.76e17` for trace) and `75 B` clean stack.
   - Thus on bilinear matrix trees under a clean-space wall, Part B beats Savitch on **both** clean space (`3 bits/level` vs `~66 bits/level`) and asymptotic time (`O(N^2 * k^3)` vs `O(N^{1 + log2 k})`).
3. **Why Part A defeats Savitch completely:** In Part A, composing arbitrary nonlinear Boolean lookup tables (`D = 2b`) or degree-`D` algebraic gates along height `h` yields a root polynomial of degree `D^h` in the leaves with no single-index path sum. Attempting Savitch-style enumeration over a `2^b x 2^b` Boolean lookup table requires `Omega(b)` index bits per level = `Omega(h * b)` clean bits, giving zero space savings over Cook-McKenzie pebbling; for degree-`D` width-`w` gates, monomial expansion requires `D log w` bits/level and `((2w)^D)^h` time. Cook-Mertz roots-of-unity catalysis (Part A) requires only `O(h log M)` clean stack bits and `(2(M+1))^h` time, independent of `w` in the exponent.

---

## 5. Part C: Mandatory Adversarial Controls

1. **`M257_DROP_INVERSE` (20 trials each, 4 attack modes):**
   - Part A Algebraic (`w=16, D=3, h=4`, skip `step=M` uncompute): **0/20** root matches, **0/20** SHA-256 passes.
   - Part A Boolean (`b=3, h=4`, skip `step=M` uncompute): **0/20** root matches, **0/20** SHA-256 passes.
   - Part B Matrix surgical drop (`k=8, h=5`, keep ALL 4 corners and skip ONLY final `pc=3` `-R` uncompute): **0/20** root matches, **0/20** SHA-256 passes.
   - Part B Matrix full drop (`k=8, h=5`, skip `pc=2, 3`): **0/20** root matches, **0/20** SHA-256 passes.
   - **Verdict:** M257 forward-shadow stripping is structurally broken. Because child uncomputations occur *inside* the parent recursion on shared registers, even the most surgical forward-only shadow destroys tree #1's scalar output AND fails SHA-256 restoration.
2. **`TAMPER_DIRTY_TAPE` (1-bit mid-run flip in `R[1][0]`, 20 trials each):**
   - Part A Algebraic (`w=16, D=3, h=4`): **20/20** caught by SHA-256 (`13/20` also corrupted `val(root)[0]`, matching the probability that coordinate 0 enters the active root gate stencil).
   - Part B Matrix symmetric midpoint (`leaf_calls == 4^h / 2`): **20/20** caught by SHA-256 (`0/20` root corrupted because a perturbation introduced immediately before Corner 3 cancels between `+Corner 3` and `-Corner 4`, proving SHA-256 catches even algebraically root-invisible mid-run tampering!).
   - Part B Matrix asymmetric point (`leaf_calls == 5 * 4^h / 8`, between Corner 3 and Corner 4): **20/20** caught by SHA-256 AND **20/20** root trace corrupted.
3. **`ENTROPY_INVARIANCE` (`ZERO`, `CONSTANT`, `STRUCTURED`, `MAX_ENTROPY_SHA256`):**
   - All 4 dirty-tape regimes produced **bit-identical** root outputs across all three engines:
     - Boolean (`b=3, h=4`): `1` (4/4 exact SHA-256 restoration to each tape's own distinct hash).
     - Algebraic (`w=32, D=3, h=5`): `647177656` (4/4 exact SHA-256 restoration).
     - Matrix (`k=16, h=6`): `618234098` (4/4 exact SHA-256 restoration).
   - **Incompressibility verification on 4096-word `MAX_ENTROPY_SHA256` dirty tape:**
     - Uniform over `F_p` (`log2(998244353) = 29.8948` bits/word, conditional byte entropy `7.4737` bits/byte; pooled marginal byte Shannon entropy `7.8634` bits/byte due to Jensen concavity mixing 3 uniform bytes `0..255` and 1 MSB byte `0..59`).
     - `zlib` level-9 compression ratio: **0.9911** on raw 32-bit words, **1.0007** on packed 29-bit uniform payloads (genuinely incompressible).
4. **`INDEPENDENT_ORACLE_PARITY` (`verify_n2.py`):**
   - Independently regenerated all 138 tree instances and all SHA-256 dirty tapes in pure Python: **16/16** Boolean, **90/90** Algebraic, **32/32** Matrix, **75/75** multi-generation reuse SHA-256 digests, and **4/4** pure-Python catalytic cross-language reference runs passed with zero discrepancies.

---

## 6. Exact Claim Ceiling and Known Obstructions

1. **What IS proven here (exact claim ceiling):**
   - Under a strict clean-space wall strictly below the Cook-McKenzie pebbling threshold `(h+1)*w` words (or `(h+1)*k^2` words), catalytic roots-of-unity TreeEval (Part A, arbitrary nonlinear functions) and catalytic 4-corner `pi`-antipodal Matrix TreeEval (Part B, bilinear matrix trees) succeed with **100% exact single-scalar (and full-vector/matrix) outputs** and **100% bit-exact SHA-256 dirty-register restoration** across 25+ sequential independent generations, while optimal black-box DFS pebbling cannot run at all.
   - M257 inverse-stripping fails catastrophically (0% output match, 0% SHA-256 pass) because uncomputation is algebraically required *inside* the recursion to prevent cross-term contamination of parent registers.
   - Part B runs in polynomial time `O(N^2 * k^3)` and beats Savitch on both clean space (`3 bits/level` vs `~66 bits/level`) and runtime for `h >= 3..4`, while Part A solves general nonlinear trees that defeat Savitch structurally.
2. **Obstructions and non-claims (explicit boundaries):**
   - **Time vs unconstrained DFS:** Neither Part A (`O((2(M+1))^h * w)`) nor Part B (`O(4^h * k^3)`) beats unconstrained DFS pebbling (`O(2^h * w)` / `O(2^h * k^3)`) on wall-clock time when clean RAM exceeds `(h+1)*w` words. The separation is a **clean-space separation** (and in Part B, a simultaneous clean-space + time separation over Savitch).
   - **Exponential time in Part A:** Part A's runtime grows as `(2(M+1))^h`, which is exponential in `h` (super-polynomial in `N = 2^h` when `M` grows with `b`, or fixed polynomial `N^{log2(2(M+1))}` when `D` is constant, e.g., `N^{3.32}` for `D=3, M=4`).
   - **Prime divisibility over `p = 998244353`:** Because `3, 5, 9` do not divide `998244352 = 2^23 * 7 * 17`, exact `M = D + 1` roots of unity require either `(D+1) | (p-1)` (holds for `D=3, 6`) or a smooth prime such as `p = 997947721`; otherwise `M` rounds up to the next divisor of `p - 1` (`M = 4, 7, 14`).
   - **Fixed-`w` saturation vs scaling-`w` divergence:** For fixed width `w`, `Gamma_total(h)` grows strictly monotonically with `h` toward `32w / bpl`; unbounded `Gamma_space -> infinity` requires scaling `w` (or `b`) with `h`.
