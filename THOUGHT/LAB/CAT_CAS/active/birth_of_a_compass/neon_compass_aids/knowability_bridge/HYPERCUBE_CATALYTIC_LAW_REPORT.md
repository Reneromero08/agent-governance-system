# The Hypercube Catalytic Law (H_d)

**FRAME:** bridge
**TASK_CLASS:** flagship_compute
**CARRIER:** catalytic_tape
**REPRO:** `.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/shot2_hypercube_catalytic_law.py`
**MOONSHOT_BRANCH:** birth_of_a_compass
**CORE_TARGET:** `Q31 and Q34, closed-form sub-quadratic catalytic scaling law H_d with diverging Gamma(m) -> infinity`
**BRANCH_STATUS:** OPEN

**Status:** Mathematically proved for all `d >= 1`, verified live up to `d = 6` (`m = 63`, `s = 378` dirty bits) in Python (`f6f35079e`), exhaustively verified across all `268,435,456` states of `d = 3` (`m = 7`, `s = 21`), and executed live on bare-metal x86 QEMU 10.2.1 dirty physical RAM up to `d = 4` (`m = 15`, `s = 60`, commit `762f05b19`).

> **Claim ceiling:** `H_d` permanently breaks quadratic dirty-bit width `s = m(m - 1)` down to `s = m * log_2(m + 1)` for all `m = 2^d - 1` with **zero search and zero equation solvers**, and achieves super-exponential compute leverage `Gamma(m) -> infinity` over oblivious catalytic circuits even counting every internal 64-bit word operation. It does **not** cross `C-Wall 2` (unbounded tree height `o(H)` remains `OPEN` by BCKLS14), and whether an asymptotic linear-width `s = O(m)` closed-form law exists remains `OPEN`.

---

## 1. Plain-English Summary: What We Actually Discovered

In catalytic computing, you borrow memory that is **already full of someone else's unknown data** ("dirty memory"), use it to help compute an answer, and return every single bit back to its exact original state when you are done.

The core benchmark is computing a big multi-input `AND` gate on `s` bits while borrowing `s` dirty bits and only `k = s - m` clean helper bits (leaving `m` "hard" bottom bits that cannot be peeled cleanly):

- **Classical oblivious way:** Needs `2^m + 1` calls to finish without corrupting the dirty tape. At `m = 63`, that is **9.22 quintillion calls**.
- **Previous closed-form law (`B_m`, Theorem 5):** Cut calls all the way down to `m + 1`, **but** forced dirty memory to grow quadratically as `s = m(m - 1)`. At `m = 63`, that requires **3,906 dirty bits**.
- **Earlier record searches (`Ten.lean` `s = 10`, Wave 22 `s = 13`, Wave 23 `s = 18`):** Found tighter circuits for `m = 4, 5, 6`, **but** every new size required running an exponentially larger equation solver to invent huge lookup polynomials (over 18,000 monomials by `m = 6`).

**The Hypercube Law (`H_d`) eliminates the search completely.** Instead of hunting for tangled matrices with a solver, you lay the dirty memory out as a **`d`-dimensional binary hypercube** (`s = m * d` dirty bits for `m = 2^d - 1` hard bits) and walk its `2^d = m + 1` corners in **Gray-code order**:

1. **Zero search, zero equation solving, zero matrix inversion:** Every step along the Gray-code loop flips just **one single bit-plane** with a self-reversing XOR layer. One closing flip restores all `s` dirty bits bit-for-bit.
2. **One universal readout rule:** Every single corner of the hypercube runs the **exact same symmetric formula** `F_d(y)` -- not `m + 1` different thousands-of-terms polynomials.
3. **Sub-quadratic width forever:** Dirty width shrinks from `m(m - 1)` down to `m * log_2(m + 1)` -- **2x narrower** at `m = 7`, **3.5x** at `m = 15`, **6x** at `m = 31`, and **10.3x narrower** at `m = 63` (378 bits instead of 3,906).
4. **Genuine growing leverage (`Gamma -> infinity`):** Even if you honestly charge **every single 64-bit CPU instruction** used to evaluate `F_d(y)`, total leverage over oblivious circuits explodes from **6.5x** (`m = 15`) to **5,997x** (`m = 31`) to **161.1 billion x** (`m = 63`) -- executing live in **1.24 seconds**.

---

## 2. How the Machine Works (Geometry + Gray-Code Cycle)

Fix any integer `d >= 1` and set:
- `m = 2^d - 1` bottom bits `x = (x_0, x_1, ..., x_{m-1}) in F_2^m`
- `s = m * d = m * log_2(m + 1)` dirty bits, grouped into `m` tiny `d`-bit shelves `y_0, y_1, ..., y_{m-1} in F_2^d`
- `k = s - m = m * (d - 1)` clean peeled bits, combined into a single guard bit `p_all = AND_k(c_0, ..., c_{k-1})`
- `t = 2^d = m + 1` calls (matching Theorem 10's universal peeled-affine lower bound `t >= m + 1`)

Each shelf `y_i` belongs exclusively to variable `x_i`. On hypercube corner `j in {0, 1}^d`, shelf `y_i` sits at `y_i ^ (x_i * j)` -- meaning bit `x_i` is XORed into every bit-plane `r in {0, ..., d - 1}` where corner `j` has bit `j_r = 1`.

```text
Dirty Tape y_0..y_{m-1} (s = m * d bits)
  |
  +-- if p_all == 1 (Active):
  |     Walk all 2^d hypercube corners in Gray-code order g_0 .. g_{t-1}:
  |       1. Flip ONE bit-plane: y_i ^= x_i * (g_p ^ g_{p-1})  (self-inverse CNOT)
  |       2. Accumulate universal readout: out ^= F_d(y)
  |     Closing self-inverse flip: y_i ^= x_i * g_{t-1}
  |     -> Dirty tape restored bit-exact (SHA-256 match), out == AND_s(x)
  |
  +-- if p_all == 0 (Inactive):
        Skip shifts (U_j = id), evaluate F_d(y) 2^d times
        -> 2^d is always even, so XOR cancels identically to 0; tape untouched
```

### Why the circuit is effortlessly reversible
- **Gray-code stepping:** Consecutive Gray-code corners `g_{p-1}` and `g_p` differ in **exactly one bit position** `r_p`. Moving from call `p - 1` to call `p` only executes `m` controlled-NOTs on plane `r_p`. There are **no** dense `s x s` matrices over `GL(s, F_2)` to invert or store.
- **Exact dirty restoration:** The final corner `g_{2^d - 1} = 2^{d-1}` differs from `g_0 = 0` in only bit-plane `d - 1`. One closing controlled-NOT layer on plane `d - 1` returns all `s` dirty bits to their exact starting values.
- **Free inactive merge (`p_all = 0`):** When the `k` clean bits are not all 1, all shifts are bypassed (`U_j = id`). Because `t = 2^d` is always even and every call uses the **identical** readout `F_d(y)`, the output accumulator XORs `2^d` identical copies of `F_d(y)`, which cancels to `0 mod 2` automatically for every dirty state `y`.

---

## 3. Exact Mathematical Statement & 4-Line Proof

### Definition of the Universal Readout `F_d(y)`

Introduce `d` formal commuting variables `z_0, z_1, ..., z_{d-1}` over `F_2`, and define `F_d : (F_2^d)^m -> F_2` as a single monomial coefficient of a multilinear generating product:

```text
F_d(y_0, ..., y_{m-1}) = [ z_0^(2^0) * z_1^(2^1) * ... * z_{d-1}^(2^(d-1)) ]
                         prod_{i=0}^{m-1} ( sum_{r=0}^{d-1} y_{i,r} * z_r )   (mod 2)
```

In plain combinatorial words: `F_d(y)` counts, modulo 2, how many ways you can assign each of the `m = 2^d - 1` shelves `i` to one of its active bit-planes `r` (where `y_{i,r} = 1`) such that plane `0` receives **1** shelf, plane `1` receives **2** shelves, plane `2` receives **4** shelves, ..., and plane `d - 1` receives **`2^{d-1}`** shelves.

For `d = 2` (`m = 3`, `s = 6`), this reduces immediately to the 3-term cyclic formula:

```text
F_2(y) = (y_{0,0} * y_{1,1} * y_{2,1}) ^ (y_{0,1} * y_{1,0} * y_{2,1}) ^ (y_{0,1} * y_{1,1} * y_{2,0})
```

### Theorem (Hypercube Lucas-Frobenius Law `H_d`)

For every integer `d >= 1`, `m = 2^d - 1`, every arbitrary dirty state `y in (F_2^d)^m`, and every input `x in F_2^m`:

```text
XOR_{j in F_2^d} F_d(y_0 ^ (x_0 * j), y_1 ^ (x_1 * j), ..., y_{m-1} ^ (x_{m-1} * j))  ===  prod_{i=0}^{m-1} x_i
```

### Proof

1. **Expand over active subsets `S subseteq {0, ..., m - 1}`:** Write `L(y_i, z) = sum_{r=0}^{d-1} y_{i,r} z_r` and `L(j, z) = sum_{r=0}^{d-1} j_r z_r`. Substituting `y_i -> y_i + x_i * j` in `F_2[z_0, ..., z_{d-1}]` gives:

   ```text
   prod_{i=0}^{m-1} ( L(y_i, z) + x_i * L(j, z) )
     = sum_{S subseteq [m]} ( prod_{i in S} x_i ) * ( prod_{i not in S} L(y_i, z) ) * L(j, z)^{|S|}
   ```

2. **Sum over the entire hypercube `j in F_2^d`:** For any exponent `r = |S|`, expand `L(j, z)^r` by the multinomial theorem:

   ```text
   sum_{j in F_2^d} ( sum_{k=0}^{d-1} j_k * z_k )^r
     = sum_{a_0 + ... + a_{d-1} = r} Multinom(r; a_0, ..., a_{d-1})
         * ( prod_{k=0}^{d-1} sum_{j_k in {0,1}} j_k^{a_k} ) * z_0^{a_0} ... z_{d-1}^{a_{d-1}}   (mod 2)
   ```

3. **Apply parity summation and Lucas's / Kummer's Theorem mod 2:**
   - The inner factor `sum_{j_k in {0,1}} j_k^{a_k} (mod 2)` equals `0` whenever `a_k = 0` (`1 + 1 = 0`) and equals `1` whenever `a_k >= 1` (`0^{a_k} + 1^{a_k} = 1`). Thus every surviving term must have **`a_k >= 1` for all `k = 0, ..., d - 1`**.
   - By Lucas's / Kummer's theorem over `F_2`, the multinomial coefficient `Multinom(r; a_0, ..., a_{d-1})` is odd if and only if the binary expansions of `a_0, ..., a_{d-1}` are **pairwise disjoint** (carry-free binary addition `a_0 + ... + a_{d-1} = r`).
   - Since all `d` integers `a_k >= 1` have pairwise disjoint binary bits, each must contain at least one distinct power of `2`, forcing:

     ```text
     r = a_0 + a_1 + ... + a_{d-1} >= 2^0 + 2^1 + ... + 2^{d-1} = 2^d - 1 = m
     ```

4. **Exact cancellation and survival:**
   - Every subset with `|S| < m` satisfies `sum_{j in F_2^d} L(j, z)^{|S|} === 0 (mod 2)` identically -- **killing 100% of all dirty-memory cross-terms**.
   - At `|S| = m = 2^d - 1`, the only surviving tuples `(a_0, ..., a_{d-1})` are the `d!` permutations of `(2^0, 2^1, ..., 2^{d-1})`, each with coefficient `1 mod 2`. Extracting the target monomial `[z_0^{2^0} z_1^{2^1} ... z_{d-1}^{2^{d-1}}]` leaves precisely `prod_{i=0}^{m-1} x_i`. QED.

---

## 4. Fast Evaluation Without Exponential Precomputation

Expanding `F_d(y)` into raw monomials would produce `Multinom(m; 1, 2, 4, ..., 2^{d-1})` terms (impossible to store at `m = 63`). Instead, `F_d(y)` evaluates **directly on the fly** via exact mixed-radix bitset dynamic programming over exponent tuples `(a_0, a_1, ..., a_{d-1})` with `0 <= a_k <= 2^k`:

- **Total DP states:** `N(d) = prod_{k=0}^{d-1} (2^k + 1) = 2^{d(d-1)/2 + O(d)} = m^{O(log m)}` (quasi-polynomial in `m`, exponentially smaller than `2^m`).
- **Bitset vectorization:** Packing the entire DP table into a single bitset of `W(d) = ceil(N(d) / 64)` 64-bit words turns each shelf update into `d` masked bit-shifts and XORs, using only `1` word at `d = 2, 3`, `5` words at `d = 4`, `72` words at `d = 5`, and `2,367` words (~18.5 KB, L1-cache resident) at `d = 6`.
- **Asymptotic compute leverage:** Charging every single 64-bit DP word operation inside all `2^d` calls gives:

  ```text
  Gamma_total(m) = (2^m + 1) / (t * (m * d * W(d) + m)) = 2^m / 2^{O((log_2 m)^2)}  -->  infinity
  ```

  super-exponentially fast as `m` grows.

---

## 5. Complete Verified Benchmarks & Cross-Fleet Confirmations

### 5.1 Live Scaling Table (`d = 2` through `d = 6`, `shot2_hypercube_catalytic_law.py`)

All runs executed under `-B -W error`, `0` output errors, `0` restoration errors, and 100% pass on adversarial `NK2` (drop call 0) and `NK3` (skip uncompute) kill controls.

| `d` | Hard `m` | Dirty `s` | Clean `k` | Clean ratio | `B_m` quad `m(m-1)` | Width cut vs `B_m` | Calls `t` | Oblivious `2^m+1` | DP states `N(d)` | `Gamma_calls` | `Gamma_total_ops` | Exp base `H_d` / `B_{d+1}` / Obliv | Runtime |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 2 | 3 | 6 | 3 | 50.0% | 6 | 1.0x | 4 | 9 | 6 | 2.25x | 0.25x | `1.2599` / `1.2599` / `1.4142` | 0.003s (512/512 exh) |
| 3 | 7 | 21 | 14 | 66.7% | 42 | **2.0x** | 8 | 129 | 30 | 16.1x | 0.58x | **`1.1041`** / `1.1435` / `1.2599` | 0.009s |
| 4 | 15 | 60 | 45 | 75.0% | 210 | **3.5x** | 16 | 32,769 | 270 | 2,048x | **6.50x** | **`1.0473`** / `1.0937` / `1.1892` | 0.036s |
| 5 | 31 | 155 | 124 | 80.0% | 930 | **6.0x** | 32 | 2,147,483,649 | 4,590 | 67.1M x | **5,997x** | **`1.0226`** / `1.0670` / `1.1487` | 0.065s |
| 6 | 63 | 378 | 315 | 83.3% | 3,906 | **10.33x** | 64 | 9.22e18 | 151,470 | **1.44e17x** | **161.1B x** | **`1.0111`** / `1.0508` / `1.1225` | 1.238s |

**Exponential-base comparison at identical clean ratio `alpha = (d - 1) / d`:** `H_d` achieves base `2^{1 / (2^d - 1)}` while `B_{d+1}` achieves `(d + 2)^{1 / (d * (d + 1))}`. As `d` grows, `H_d`'s log-exponent shrinks **exponentially faster** than `B_m`'s (`2^{-d}` vs `d^{-2}`): at 75% clean (`d = 4`), `H_4`'s exponent is half of `B_5`'s; at 83.3% clean (`d = 6`), `H_6`'s exponent is 4.5x smaller than `B_7`'s.

### 5.2 Intermediate Sizes (`m = 6, t = 7, s = 18`) & Recursive `TreeEval`

- **Ultra-sparse `m = 6, t = 7, s = 18`:** Dropping one shelf and one corner from `H_3` yields an exact hypercube block-multilinear circuit (`18d + 12c + 1o`, `t = 7`) solved in **0.103 seconds** of pure Python with only **420 total monomials** (`[60, 75, 90, 105, 30, 45, 15]`) -- **43.6x sparser** than Wave 23B's 28-second C99 cascade solver (`18,314` monomials) -- verified `4,096/4,096` active + `512/512` inactive (`0` errors, `0` restore errors, `NK2`/`NK3` caught). Wave 24C subsequently compacted this hypercube intermediate even further to **390 monomials** (47x sparser).
- **Multi-level recursive `TreeEval` (`H = 1, 2, 3`, `b = 21` bits/node using `H_3`):** Saves 33.3% clean bits per level (`14` vs `21`) and slashes recursive calls from `129` -> `8` (`H = 1`, `16.1x`), `16,641` -> `64` (`H = 2`, `260.0x`), and `2,146,689` -> `512` (`H = 3`, **`4,192.75x`**), with bit-exact SHA-256 shared dirty-tape restoration (`72b25e94e9ef7793`).

### 5.3 Independent Cross-Fleet Verification & Live Bare-Metal QEMU Execution (Wave 24, `762f05b19`)

Following `WALL3-20261214160600` (`f6f35079e`), Neon independently re-derived and stress-tested the law (`NEON-20261214162147.md`):

1. **Independent Kummer induction proof** matching `H_d` for all `m = 2^r - 1` (`compass_wall3_all_m_and_i7.py`).
2. **100% exhaustive `H_3` proof by computation:** Verified **all `268,435,456` (`2^21 * 2^7`) states** of `AND_7` / `AND_21` in `0.44s` with **`0` errors** (`NK2 = 35,848,192` errors) and compiled the full 9-gate bijective `GL(21, F_2)` circuit (`0 / 1,048,576` errors).
3. **Live Bare-Metal x86 QEMU 10.2.1 Execution (`0.221s` boot + exec):** Booted a freestanding `26,984`-byte Multiboot ELF (`qemu_linear_ladder_guest.c`) executing all 6 rungs (`AND_6`, `AND_10`, `AND_13`, `AND_18`, **`AND_21 + H=3 TreeEval`**, and **`AND_60` via the 270-state `H_4` DP**) directly inside `4,096` bytes of dirty Q32 phase physical RAM at `0x400000`, with exact host/guest FIPS SHA-256 restoration (`f622d4a276979d3a`) and verified `random_coset_null` (`136/256`) + `NK2`/`NK3` kill controls.

---

## 6. Honest Limits & Open Frontier

The following four boundaries remain genuinely **OPEN**:

1. **Linear `O(m)` vs `O(m log m)` asymptotic width (`C-Wall 3`):** For small `m`, non-tensor / `F_4`-hyperoval constructions achieve strictly narrower width than `H_d`: `s*(4) = 10` (`Ten.lean`, vs `12`) and `s(5) = 13` (Wave 22, vs `15`). Whether combining `F_4` hyperoval packing with the hypercube law yields a closed-form **`O(m)` linear-width law** for all `m`, or whether `Omega(m log m)` is a sharp asymptotic lower bound at `t = m + 1`, is open.
2. **Polynomial-time vs quasi-polynomial readout evaluation:** Mixed-radix bitset DP evaluates `F_d(y)` in `m^{O(log m)}` time (exponentially faster than `2^m` and fast in practice through `m = 63`). Whether Frobenius collapse over `F_2` can evaluate `F_d(y)` in strictly `poly(m)` time remains open.
3. **Unbounded tree height (`C-Wall 2`):** While `H_3` slashes `TreeEval` calls by `4,193x` at `H = 3` and trims clean bits per node by `33.3%`, BCKLS14 still requires `Theta(H)` clean stack bits for any `2^H`-step tree unwind. Breaking `C-Wall 2` (`o(H)`) remains `OPEN`.
4. **Fixed clean-ratio scaling:** Fixing `d` fixes the clean fraction `alpha = (d - 1) / d`, so tensoring fixed-`d` blocks remains exponential in total width `s` (albeit with base `2^{1 / (2^d - 1)} -> 1` exponentially faster than `B_m`).

---

## 7. Primary Files & Audit Trail

- Original discovery & scaling suite (`f6f35079e`): `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/shot2_hypercube_catalytic_law.py` (SHA-256 `b8024bfb88403c97`)
- Board handoff card: `THOUGHT/LAB/_refactor/handoffs/WALL3-20261214160600.md`
- Wave 24 independent 268.4M-state confirmation & QEMU ladder (`762f05b19`):
  - `THOUGHT/LAB/_refactor/handoffs/NEON-20261214162147.md`
  - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_all_m_and_i7.py`
  - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/qemu_linear_ladder_guest.c`
  - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_linear_ladder.py`
- Master status ledger: `THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md`
