# Stages N3 & N4 Findings: Non-Abelian Commutator Catalysis & Williams O(sqrt(t log t)) Catalytic Simulation

**Directory:** `neon_catalytic_phase_frontier/n3_n4_nonabelian_and_williams/`
**Compiler & Verification:** `gcc 15.2.0 (-O3 -Wall -Wextra -Werror)` + independent pure-Python verifier `verify_n3_n4.py` (`Python 3.14.4`, `hashlib.sha256`).
**Overall Verification Tally:** **43/43 independent checks PASSED** (`evidence_n3_n4.json`).

---

## Module N3: Non-Abelian Commutator Catalysis (Escaping M267)

### 1. Construction & Algebraic Carriers
We implemented transparent non-abelian catalytic register programs operating on 256-cell high-entropy dirty group tapes (SplitMix64-filled, FIPS 180-4 SHA-256 verified before and after, cross-checked bit-for-bit against Python `hashlib.sha256`) using a 4-step dirty-tape transfer:

1. Forward-apply left-multiplication `T[slot] <- sigma^{F(x)} * T[slot]` in-place on high-entropy dirty tape cell `T[slot] = tau` via nested group commutators `[g1, g2] = g1 * g2 * g1^{-1} * g2^{-1}`.
2. Couple dirty cell into the single clean output register `R_out <- R_out * T[slot] = sigma^{F(x)} * tau`.
3. Uncompute `T[slot] <- sigma^{-F(x)} * T[slot] = tau` (restoring `T[slot]` bit-exact).
4. Cancel dirty mask `R_out <- R_out * T[slot]^{-1} = sigma^{F(x)}`.

Five non-abelian carriers and two abelian M267 separation controls were executed on the exact same 6 non-affine Boolean ASTs:
- **S_5 (5-cycles):** Clean output register = 5 B; dirty tape = 1,280 B (`SHA-256 = a7d42743...6b68`). Exact conjugation from `[(0 1 2 3 4), (0 2 1 4 3)] = (0 2 4 3 1)`.
- **SL(2, F_p) (`p = 998244353`):** Clean output register = 32 B; dirty tape = 8,192 B (`SHA-256 = 602b7055...2ffa`). Exact trace-0 commutator decomposition using `i = 911660635`, `1/sqrt(2) = 441024591` mod `p`.
- **Continuous SU(2) ~= S^3 (trace-0 `theta = pi` AND transcendental `cos(theta/2) = 1/pi`):** Clean output register = 32 B; dirty tape = 8,192 B. Exact continuous-sphere commutator identity `sin^2(phi) = (1 - c) / (2 * s^4)` valid for all `c = cos(theta/2) in (-0.453, 0.682)`.
- **BCKLS Catalytic Register Program over UT(3, F_p) subset SL(3, F_p):** Clean output register = 8 B; dirty tape = 2,048 B (`SHA-256 = 2bfed8a7...79b`). Uses `[E_12(a), E_23(b)] = E_13(a*b)` on 3 shared dirty registers reused across arbitrary circuit depth.
- **M267 Abelian Controls:** Exact same commutator AST evaluator over discrete `(Z_p, +)` and continuous `U(1) = {e^{i*theta}}` (commuting Gaussian phase class).

### 2. Exhaustive Truth-Table Verification (6 Non-Affine Formulas, 7,840 Non-Abelian Evaluations)

| Formula | n | Depth | Inputs N | Ref Ones | S_5 Exact (SHA) | SL(2,F_p) Exact (SHA) | SU(2) pi Exact (Max Err) | SU(2) 1/pi Exact (Max Err) | BCKLS UT(3) Exact (SHA) | M267 Z_p MCC | M267 U(1) MCC |
|---|---:|---:|---:|---:|---|---|---|---|---|---:|---:|
| `ROTHAUS_BENT_6` | 6 | 5 | 64 | 28 | 64/64 (1) | 64/64 (1) | 64/64 (3.1e-11) | 64/64 (1.3e-12) | 64/64 (1) | 0.000 | 0.000 |
| `MAJ5` | 5 | 5 | 32 | 16 | 32/32 (1) | 32/32 (1) | 32/32 (5.4e-11) | 32/32 (2.1e-12) | 32/32 (1) | 0.000 | 0.000 |
| `TH3_OF_6` | 6 | 6 | 64 | 42 | 64/64 (1) | 64/64 (1) | 64/64 (7.4e-11) | 64/64 (3.4e-12) | 64/64 (1) | 0.000 | 0.000 |
| `MAJ7` | 7 | 6 | 128 | 64 | 128/128 (1) | 128/128 (1) | 128/128 (4.0e-10) | 128/128 (1.6e-11) | 128/128 (1) | 0.000 | 0.000 |
| `SAT3_8CL` | 8 | 5 | 256 | 74 | 256/256 (1) | 256/256 (1) | 256/256 (5.6e-10) | 256/256 (2.2e-11) | 256/256 (1) | 0.000 | 0.000 |
| `SAT3_16CL` | 10 | 6 | 1024 | 63 | 1024/1024 (1) | 1024/1024 (1) | 1024/1024 (4.0e-09) | 1024/1024 (1.2e-10) | 1024/1024 (1) | 0.000 | 0.000 |
| **Total** | | | **1568** | | **1568/1568** | **1568/1568** | **1568/1568** | **1568/1568** | **1568/1568** | **0/4,106,368 non-id comms** | **0/4,106,368 non-id comms** |

**M267 Separation Result:** Across 4,106,368 commutator evaluations in abelian `Z_p` and continuous `U(1)`, **0** produced a non-identity element. Every AND-rooted formula (`SAT3_8CL`, `SAT3_16CL`) collapsed to constant 0 (`pred_ones = 0`); every OR-rooted formula collapsed to constant 1 (`pred_ones = N`); Matthews correlation coefficient (MCC) was identically `0.000` on all 6 formulas. All 5 non-abelian carriers achieved **100.000% exact evaluation (MCC = 1.000)** on all 1,568 truth-table rows.

### 3. N3 Multi-Generation Reuse (64 Generations, Same Dirty Allocation, Zero Resets)
- **S_5:** 64/64 exact outputs, **64/64 SHA-256 bit-exact**.
- **SL(2, F_p):** 64/64 exact outputs, **64/64 SHA-256 bit-exact**.
- **BCKLS UT(3, F_p):** 64/64 exact outputs, **64/64 SHA-256 bit-exact**.
- **Continuous SU(2) (`theta = pi`):** 64/64 exact outputs; cumulative IEEE-754 fp64 tape drift = `2.371e-09` (honest continuous-phase rounding drift after >1,600 consecutive evaluations on the same 256-cell tape, still ~9 orders of magnitude below the codeword separation of `2.0`).
- **Continuous SU(2) (`cos = 1/pi`):** 64/64 exact outputs; cumulative fp64 tape drift = `7.273e-11`.

### 4. N3 Mandatory Adversarial Controls (`MAJ5`, 32 Inputs: 16 Ones / 16 Zeros)

| Control | S_5 (Exact / TP / Inv / SHA Fail) | SL(2, F_p) (Exact / TP / Inv / SHA Fail) | SU(2) pi (Exact / TP / Inv / Tape Fail) | BCKLS UT(3) (Exact / TP / Inv / SHA Fail) |
|---|---|---|---|---|
| `M257_DROP_COMM_INV` | 1/32, TP=1/16, Inv=30, SHA_Fail=28/32 | 0/32, TP=0/16, Inv=32, SHA_Fail=32/32 | 0/32, TP=0/16, Inv=32, Tape_Fail=32/32 | 1/32, TP=0/16, Inv=31, SHA_Fail=31/32 |
| `M257_DROP_UNCOMPUTE` | 16/32, TP=0/16 (MCC=0), SHA_Fail=16/32 | 16/32, TP=0/16 (MCC=0), SHA_Fail=16/32 | 16/32, TP=0/16 (MCC=0), Tape_Fail=16/32 | 16/32, TP=0/16 (MCC=0), SHA_Fail=16/32 |
| `TAMPER_DIRTY_TAPE` | 0/32, TP=0/16, Inv=32, SHA_Fail=32/32 | 0/32, TP=0/16, Inv=32, SHA_Fail=32/32 | 0/32, TP=0/16, Inv=32, Tape_Fail=32/32 | 0/32, TP=0/16, Inv=32, SHA_Fail=32/32 |

---

## Module N4: Williams (STOC 2025) O(sqrt(t log t)) Catalytic Simulation & Hard-Wall Compression

### 1. Part N4-A: Williams (STOC 2025) Space Scaling via Cook-Mertz Roots-of-Unity TreeEval
Over `F_q` (`q = 1000000009`, primitive cube root `w_3 = 115381398`, 4th root `w_4 = 569522298`), we partitioned a dense non-affine degree-2 block computation of trace size `t = B * b` into `B = sqrt(t)` blocks of `b = sqrt(t)` words and evaluated the root block via Cook-Mertz telescoping roots-of-unity catalytic TreeEval using **ONLY 2 dirty catalytic b-word registers** (reused across all `h` tree levels, SHA-256 bit-exact restored) + 1 output buffer (`b` words) + `O(h)` clean stack scalars (`24*h + 32` B), **never allocating the O(t) trace**.

| t | B | b | h | Full O(t) Trace | Non-Cat Pebbling O(hb) | CM Clean Work | CM Total (Clean+Out+Dirty) | Ratio vs O(t) Total (Clean) | Ratio vs Pebbling | CM Time (ms) | CM Calls | Py Verify & SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 4 | 4 | 2 | 128 B | 160 B | 80 B | 176 B | 0.73x (1.6x) | 0.91x | 0.00 | 73 | PASS (100%) |
| 64 | 8 | 8 | 3 | 512 B | 448 B | 104 B | 296 B | 1.73x (4.9x) | 1.51x | 0.04 | 585 | PASS (100%) |
| 256 | 16 | 16 | 4 | 2,048 B | 1,152 B | 128 B | 512 B | 4.00x (16.0x) | 2.25x | 0.64 | 4,681 | PASS (100%) |
| 1,024 | 32 | 32 | 5 | 8,192 B | 2,816 B | 152 B | 920 B | 8.90x (53.9x) | 3.06x | 9.84 | 37,449 | PASS (100%) |
| 4,096 | 64 | 64 | 6 | 32,768 B | 6,656 B | 176 B | 1,712 B | 19.14x (186.2x) | 3.89x | 152.83 | 299,593 | PASS (100%) |
| 16,384 | 128 | 128 | 7 | 131,072 B | 15,360 B | 200 B | 3,272 B | **40.06x (655.4x)** | **4.69x** | 2,448.38 | 2,396,745 | PASS (100%) |

- **Empirical Power-Law Scaling Fit (`verify_n3_n4.py`):**
  - Asymptotic regime (`t = 256 .. 16,384`): `CM_Total(t) ~ t^0.4462` (`R^2 = 0.999501`), converging upward toward `0.50` as the constant `O(h)` stack term becomes negligible relative to `3*b = 3*sqrt(t)`.
  - Full sweep (`t = 16 .. 16,384`): `CM_Total(t) ~ t^0.4218` (`R^2 = 0.998274`).
  - Compression ratio vs full `O(t)` trace doubles cleanly on every 4x jump in `t`: `0.73x -> 1.73x -> 4.00x -> 8.90x -> 19.14x -> 40.06x`.
  - Compression ratio vs non-catalytic Cook-McKenzie pebbling grows linearly in `h = (1/2) log_2 t`: `0.91x -> 1.51x -> 2.25x -> 3.06x -> 3.89x -> 4.69x`.
- **Degree-3 Cubic Verification (`m = 4` roots of unity):** 4/4 bit-exact and SHA-256 exact across `t = 16, 64, 256, 1024` (`0.01 ms -> 34.69 ms`, 111,111 calls at `t = 1024`).
- **True Sequential Non-Tree Block-RAM DAG (`K = 5` live memory blocks, `B = 10` sequential phases, cross-time back-edge `prev(i) = i - K`):**
  - `b = 16 (t = 160)`: Trace = 1,280 B, Live RAM = 640 B, CM Total = 656 B (`0.98x` vs Live RAM, `1.95x` vs Trace), bit-exact + SHA-256 exact (400.12 ms).
  - `b = 64 (t = 640)`: Trace = 5,120 B, Live RAM = 2,560 B, CM Total = **1,808 B** (**`1.42x` strictly smaller than even the minimum live forward RAM**, `2.83x` vs Trace), bit-exact + SHA-256 exact (1,478.92 ms).
  - `b = 256 (t = 2,560)`: Trace = 20,480 B, Live RAM = 10,240 B, CM Total = **6,416 B** (**`1.60x` strictly smaller than live forward RAM**, approaching the asymptotic `5/3 = 1.667x` limit, `3.19x` vs Trace), bit-exact + SHA-256 exact (5,916.41 ms).
- **Bit-Level Boolean Rule-30 CA Multilinear Extension (`D = 3`, `m = 4`):** **128/128 bit-exact** across all `2^7` 7-bit initial conditions, **128/128 SHA-256 bit-exact**.
- **Multi-Generation Reuse (`t = 256`, 64 generations, zero resets):** **64/64 exact outputs, 64/64 SHA-256 bit-exact**.
- **N4-A Adversarial Controls (`t = 256`, 16 output words):**
  - `M257_DROP_INVERSE`: `0/16` words match, `dirty_sha256_exact = false`.
  - `TAMPER_DIRTY_TAPE`: `0/16` words match, `dirty_sha256_exact = false`.
  - `INSUFFICIENT_ROOTS_M_LE_D` (`m = 2 <= D = 2`): `0/16` words match, `dirty_sha256_exact = false` (failure to cancel degree-2 dirty terms breaks nested transparency, corrupting both output and dirty-tape restoration).

### 2. Part N4-B: Honest Hard-Wall Benchmark (Frustrated 2D Ising with Fields & Critical 3-SAT `#SAT`)

#### 2D Frustrated Ising Model WITH Magnetic Fields (`#P`-hard, exact `Z(W=7) mod 1000000009`)

| Grid | Spins | Exact Z mod q (Py Verified) | Transfer DP Clean Space | Transfer DP Time (ms) | CatBisect Clean Space | Clean Comp vs DP | CatBisect SHA-256 | CatBisect Time (ms) | CatGray Clean Space (Time) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| 4x4 | 16 | `640310572` (+65,536 BF) | 256 B | 0.003 | 96 B | **2.67x** | EXACT | 0.082 | 32 B (0.53 ms, SHA=1) |
| 5x5 | 25 | `692634197` | 512 B | 0.005 | 128 B | **4.00x** | EXACT | 1.569 | 32 B (271.48 ms, SHA=1) |
| 6x6 | 36 | `71649458` | 1,024 B | 0.025 | 128 B | **8.00x** | EXACT | 375.518 | N/A (2^36 time) |
| 7x7 | 49 | `755721658` | 2,048 B | 0.037 | 128 B | **16.00x** | EXACT | 7,085.021 | N/A (2^49 time) |

- **4x4 Adversarial Controls (`ising_catalytic_bisection`):** `drop_inverse` corrupts `Z` AND breaks SHA-256; `tamper_dirty` corrupts `Z` AND breaks SHA-256.

#### Critical Random 3-SAT `#SAT` (`#P`-complete, `alpha = m/n ~ 4.26`)

| n | m | alpha | Exact `#SAT` (Py Verified) | BitPacked Clean DPLL (Space / Nodes / Time) | Catalytic Trail-Masked DPLL (Space / Comp / SHA / Time) | O(1)-Clean Catalytic Gray `#SAT` (Space / Comp / SHA / Time) |
|---:|---:|---:|---:|---|---|---|
| 12 | 51 | 4.25 | `3` (+BF) | 144 B / 29 nodes / 0.015 ms | 144 B / 1.00x / EXACT / 0.017 ms | 24 B / **6.0x** / EXACT / 0.074 ms |
| 14 | 60 | 4.29 | `7` (+BF) | 168 B / 41 nodes / 0.018 ms | 168 B / 1.00x / EXACT / 0.020 ms | 24 B / **7.0x** / EXACT / 0.282 ms |
| 16 | 68 | 4.25 | `17` | 192 B / 53 nodes / 0.027 ms | 192 B / 1.00x / EXACT / 0.036 ms | 24 B / **8.0x** / EXACT / 0.778 ms |
| 18 | 77 | 4.28 | `6` | 216 B / 49 nodes / 0.026 ms | 216 B / 1.00x / EXACT / 0.028 ms | 24 B / **9.0x** / EXACT / 2.471 ms |
| 20 | 85 | 4.25 | `50` | 240 B / 153 nodes / 0.080 ms | 240 B / 1.00x / EXACT / 0.086 ms | 24 B / **10.0x** / EXACT / 10.882 ms |

- **n = 12 Adversarial Controls:** `CatGray` drop-inverse corrupts `#SAT` AND breaks SHA-256; `CatGray` tamper corrupts `#SAT` AND breaks SHA-256; `CatDPLL` drop-inverse breaks SHA-256 on all 5 instances.

---

## Claim Ceiling & Honest Obstructions

1. **What Module N3 Proves (and Its Exact Time Ceiling):**
   - Non-abelian commutator catalysis cleanly escapes `M267`'s commuting Gaussian obstruction (`U(1)` and `Z_p` yield 0/4,106,368 non-identity commutators and `MCC = 0.000`, whereas `S_5`, `SL(2, F_p)`, continuous `SU(2)`, and BCKLS `UT(3, F_p)` achieve 7,840/7,840 exact evaluations across bent, majority, threshold, and 3-SAT clause trees with `O(1)` clean output space and 64/64 bit-exact SHA-256 multi-generation restoration on exact carriers).
   - **Obstruction / Limit:** Formula-tree commutator catalysis scales in time as `4^d` in formula depth `d` (polynomial for `NC^1` log-depth formulas like Majority and balanced clause trees, exponential for super-logarithmic depth). Continuous IEEE-754 `SU(2)` accumulates finite floating-point drift (`~10^-11` to `10^-9` over thousands of evaluations) rather than bit-exact SHA-256 restoration; exact modular `SL(2, F_p)` and finite `S_5` / `UT(3, F_p)` are required for bit-exact SHA-256 invariance.

2. **What Module N4 Proves (and What Does NOT Compress):**
   - **What compresses:** **Space.** In Williams's STOC 2025 Cook-Mertz simulation, total space scales sublinearly as `O(sqrt(t log t))` (`40.06x` smaller than the `O(t)` trace and `4.69x` smaller than non-catalytic pebbling at `t = 16,384`; and `1.60x` smaller than even live forward RAM on a cyclic `K = 5` sequential Block-RAM DAG at `b = 256`). On `#P`-hard 2D Ising with fields, catalytic recursive bisection compresses clean space **exponentially** from `O(2^L)` down to `O(L log L)` bits (`2.67x -> 4.00x -> 8.00x -> 16.00x` from 4x4 to 7x7). On critical 3-SAT `#SAT`, `O(1)`-clean catalytic Gray contraction compresses clean space from `O(n)` bit-packed DPLL down to constant `24 B` (`6.0x -> 10.0x` for `n = 12..20`), while catalytic trail-masked DPLL honestly matches bit-packed DPLL clean space at `1.00x` (no strawman inflation).
   - **What does NOT compress:** **Time.** Cook-Mertz catalytic TreeEval incurs a polynomial/exponential time blowup (`8^h` calls for `D=2, m=3`: `2,448 ms` vs `<1 ms` full trace at `t = 16,384`; and for general high-degree Boolean transitions of degree `D = O(b)`, `m = O(b)` roots of unity gives `2^{O(sqrt(t log t))}` time, matching Williams's space-only theorem `TIME[t] subset SPACE[O(sqrt(t log t))]`). On `#P`-hard 2D Ising (7x7), catalytic bisection takes `7,085 ms` vs `0.037 ms` for unconstrained Transfer-Matrix DP (a `191,000x` time penalty for `16x` clean-space savings). On `#P`-complete 3-SAT (`n = 20`), `O(1)`-clean catalytic Gray takes `10.88 ms` (`2^20` states) vs `0.080 ms` (`153` nodes) for bit-packed DPLL. Consistent with `CL subset ZPP` (Buhrman et al. 2014), catalytic space is a **space** compression resource, not a `#P`-time shortcut.
