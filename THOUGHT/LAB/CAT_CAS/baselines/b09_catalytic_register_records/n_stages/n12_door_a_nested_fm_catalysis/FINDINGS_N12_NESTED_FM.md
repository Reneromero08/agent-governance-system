# Stage N12-C Findings: Nested FM Catalytic Tower (`Z_6 -> F_7 -> F_29`, `Z_2 -> F_p -> F_Q`, and `Z_2 -> Z_{2^k-1} -> F_{2^k}`) -- O(1)-Call Group-Action Catalysis & Arbitrary Table Compression Test

## 1. Executive Summary & Sharp Two-Part Verdict

Stage N12-C investigated whether replacing additive field catalysis (which hits the `t = Theta(b)` call wall calibrated in Stage N11-C) with a **Nested Frequency-Modulation (FM) Catalytic Tower** along a divisibility chain `m_0 | (p_1 - 1)` and `p_1 | (p_2 - 1)` (semidirect-product group actions `F_q \rtimes F_q^*`, plus non-abelian `S_5` and `SL_2(F_q)` / `GL_2(F_q)` actions) breaks the `t = Theta(b)` wall and whether Depth-2/Depth-3 Nested FM compresses **arbitrary** `2^s`-row `TreeEval` tables below Depth-1 `Z_6` Matching Vectors (`h_lin(s)` of Henzinger-Pyne-Ragavan 2026).

Our results establish a **clean, sharp dichotomy** separating structured `AND_{b,b}` / `TC^0` computation from worst-case arbitrary `TreeEval` tables:

1. **Structured `AND_{b,b}`, `TC^0`, and Low-Depth Fourier-Factored Functions: `PROVED_O1_CALL_COLLAPSE`.**
   - **2-Layer Nested FM Prime Tower (`Z_2 -> F_p -> F_Q`, `p > 2b`, `p | Q - 1`):** Cleanly, passively computes `AND_{b,b}(y, z)`, `MAJ_{2b}(y, z)`, `EXACT_k(y, z)`, and ANY bounded-weight `TC^0` linear threshold gate `1[sum alpha_i y_i + sum beta_i z_i in T]` in **EXACTLY `(t_y, t_z) = (8, 8)` block calls** (`(4, 4)` calls for the non-passive vector `R_3` core) -- **`O(1)` calls, completely independent of `b`!** -- using `2b + p = O(b)` registers, `O(b log b)` total bits, and `O(b)` instructions (`O(log b)` clean program-counter space).
   - **Self-Composable Characteristic-2 Tower (`Z_2 -> Z_{2^k - 1} -> F_{2^k} -> Z_2`, `k = ceil(log_2(2b + 2))`, Python-verified):** Eliminates prime-finding/Linnik bounds AND resolves the `F_Q -> Z_2` type mismatch at the single-node interface! Because `F_{2^k}` has characteristic 2 (addition = bitwise XOR) and cyclic multiplicative group `F_{2^k}^*` of odd order `m = 2^k - 1`, applying any `F_2`-linear projection `pi: F_{2^k} -> Z_2` with `pi(1) = 1` yields a **literal 1-bit Boolean XOR passive output** `O_final = O_init XOR AND_{b,b}(y, z)` in `(8, 8)` calls and `O(b log b)` bits (`b = 3`: 31 bits; `b = 5`: 82 bits, beating BOTH Cook-Mertz `(11, 11)` and N11-C `F_2` `(10, 10)`!).
     - **Exact Recursive Composition Bounds (Height-`h` Trees of `TC^0` Gates):**
       * *General `b`-bit binary `TC^0` tree* (each node outputs `b` distinct threshold bits): sharing `(8, 8)` child calls via `b` parallel `(R_2, R_3)` lanes uses **`O(h + b^2 log b)`** bits of catalytic+clean space (`16^h` time); evaluating the `b` output bits sequentially reuses one `(R_2, R_3)` lane (`O(b log b)` catalytic bits) at `(8b, 8b)` calls per child, requiring **`O(h log b)`** clean stack bits and `(16b)^h` time.
       * *Shared-linear-form / symmetric `b`-bit binary nodes* (all `b` output bits depend on one shared `Delta(y, z)`): **`O(h + b log b)`** space (`16^h` time).
       * *Height-`h` `2b`-ary tree of 1-bit `TC^0` gates* (`2b` children per node): indexing `16b` child calls per level requires **`O(h log b)`** clean recursion stack bits (not `O(h)`).
       * *Complexity-class context:* Classical inclusions `TC^0 subseteq NC^1 subseteq L` (Borodin 1977) and `TC^1 subseteq CL` (Buhrman-Cleve-Koucky-Loff-Speelman 2014) are already known; this result breaks N11-C's `t = Theta(b)` additive-field single-node call wall without claiming a new complexity-class inclusion.
   - **Universal Small-`b` Bilinear Depth-1 FM (`Z_2 -> F_3`):** Splitting `x = (y, z)` with 4-corner passive readout `O += R_A^T M R_B` computes ALL `2^{2^{2b}}` `b`-bit `TreeEval` tables in **`(4, 4)` calls** using `2^{b+1} + b - 1` registers: `b = 2` uses `9` regs (`13.09` bits, beating Cook-Mertz `F_7` `15` bits / `(5, 5)` calls); `b = 3` uses `18` regs (`26.77` bits, beating Cook-Mertz `F_11` `28` bits / `(7, 7)` calls and N11-C `F_2` `(6, 6)` calls!). Note two sharp scope boundaries: (i) passive output lives in `F_3` (not self-composable `F_2` bits; N11-C `F_2` already achieves universal `b = 2` in `6.0` bits vs `13.09` bits), and (ii) the exponential `O(2^b)` register growth only beats Cook-Mertz `O(b log b)` at `b = 2, 3`.
   - **Zero-Mathlib Lean 4.35.0 Formal Certificate:** All core single-node 1-layer FM, 2-layer Nested FM, negative controls (`t = 1` impossibility, `t = 2` passive homomorphism barrier), and the **general `b`-parametric `(8, 8)`-call `AND_{b,b}` and arbitrary `TC^0` subset collapse theorems** (plus 5 concrete prime-tower non-vacuous instantiations: `Z_6 -> F_7 -> F_29` and `b = 1, 2, 3, 4`) are formally proved in `lean_proofs/` (17 theorems audited strictly to `[propext, Quot.sound]`, ZERO `Classical.choice`, ZERO `sorry`, ZERO `native_decide`, 6/6 sequential leaf-only `leanchecker --verbose` PASS under `systemd-run`). The Char-2 `F_{2^k}` projection `pi: F_{2^k} -> Z_2` and recursive tree composition checks are Python-verified only (not formalized in Lean).

2. **Worst-Case Arbitrary `2^s`-Row `TreeEval` Tables vs. HPR26 `h_lin(s)`: `NO_WORST_CASE_BEAT`.**
   - **Regime A (Fixed `O(1)`-Call Trajectory + Arbitrary Passive Output `O += F_k(R)`):** Exact full-state-space linear-algebra audits across ALL 8 inter-call pauses `F_0, ..., F_7(R_1, R_2, R_3)` prove **Dirty-Tape Rigidity**: on every non-degenerate input domain (`n_in >= 4`, including `Z_4 -> F_5 -> F_11`, `Z_6 -> F_7 -> F_29`, and all Boolean cubes `s >= 2`), arbitrary passive readouts at intermediate pauses yield **zero extra dimension (`extra = 0`)** beyond the linear span of the `m_2` Layer-2 outputs (`dim <= m_2 + 1`, rank/register `< 1`). (A degenerate `n_in = 3` underdetermination anomaly on `Z_3 -> F_7 -> F_29` is explicitly identified and explained by equation counting `3 < 4`.)
   - **Regime B (Table-Dependent FM Constants `c_j`, Depth-1/2/3 FM, Bilinear Composition, and Non-Abelian `S_5` / `SL_2(F_q)` / `GL_2(F_q)` FM):** We prove **Linear-Exponent Rigidity** (cleanliness over arbitrary dirty `r_l` forces every Layer-`l` FM exponent map `phi(R_l)` to be affine linear!), a 2-line **Fourier Sumset Lower Bound** (`k_1 + k_2 >= 2 * sqrt(|supp(T_hat)|) = Omega(2^{s/2})` for bilinear Fourier products), and **Modulus-Invariant & Depth-Invariant Total-Bit Lower Bounds** across all `2^{2^s}` truth tables:
     - ANY Depth-`D` (`D >= 2`), `L`-pass Nested FM tower (linear passive readout, ANY moduli `m_0 | (p_1 - 1) | ... | (p_D - 1)`): total work bits `B = sum_{l=1}^D m_l log_2(p_l)` satisfy `L * (B^2 / (4 * b_2) + (s + 1) * B) >= 2^s` (via bipartite even/odd grouping `sum B_{l-1} B_l <= B^2 / 4`), forcing **`B = Omega(sqrt(2^s * log_2(p_2) / L))`** and **`max_l m_l = Omega(2^{s/2} / sqrt(L * D * log p))`**!
     - Depth-`D` Nested FM + degree-`d` (`t_out = d + 1`) field passive readout: `m_D = Omega(2^{s/d} / (log Q)^{1/d})`
     - Non-abelian `GL_d(F_q)` / `S_d` FM (`L` passes): `d = Omega(2^{s/2} / sqrt(L log q))` and `B = Omega(sqrt(2^s * log_2(q) / L))`
     While `log_2(T_instr) = O(s) = O(log n)` stays within `CL`/`L`, catalytic register width stays **exponential `2^{Theta(s)}`** for every fixed `D, d, L = O(1)`. By contrast, HPR26 Depth-1 `Z_6` linear Matching Vectors scale **subexponentially** as `h_lin(s) = 2^{O(sqrt(s log s))}` -- ALREADY beating the unconditional modulus-invariant & depth-invariant total-bit lower bound at **`s = 16`** (`B_tot >= 787` bits for any prime tower and `B_tot >= 678` bits for any prime-power tower vs `Z_6` MV `663` bits using elementary weight-6 Grolmusz alone!) and by `> 2.28x` at `s = 20` (`B_tot >= 3,339` prime / `>= 2,836` any-field vs `Z_6` MV `1,459` bits)!

---

## 2. Phase 1 Mandatory Controls (HARD GATE: ALL PASS)

All Phase 1 controls were executed and verified (`errs = 0` across all controls) prior to any Phase 2 exploration.

### 2.1 Controls 1A & 1B: 1-Layer FM (`Z_6 -> F_7`) and 2-Layer Nested FM (`Z_6 -> F_7 -> F_29`)

- **1-Layer FM Commutator** (`Z_6 -> F_7`, `g = 3`, `g^{-1} = 5`):
  1. `R_2 *= g^{-R_1}`; 2. `R_1 += x` [Access #1]; 3. `R_2 *= g^{R_1}`; 4. `R_2 += c`; 5. `R_2 *= g^{-R_1}`; 6. `R_1 -= x` [Access #2]; 7. `R_2 *= g^{R_1}`.
  Result: `(R_1, R_2) -> (r_1, r_2 + c * g^{-x})` identically.
  - Exhaustive raw check (`c = 1`, all `6 * 7 * 6 = 252` states): **`252/252` (`errs = 0`, `2` calls) -> PASS**.
  - Exhaustive passive clean output check (`O -= R_2; FM1(+c); O += R_2; FM1(-c)` across ALL `c in F_7`, ALL `O_0 in F_7`, all `7 * 7 * 252 = 12,348` states): **`12,348/12,348` (`errs = 0`, `4` calls) -> PASS**.
- **2-Layer Nested FM Tower** (`Z_6 -> F_7 -> F_29`, `g = 3`, `h = 7`, `h^7 = 1 mod 29`):
  Outer Layer 2 conjugates `R_3 += c_2` by `h^{\pm R_2}` around inner `FM1(+c_1)` and `FM1(-c_1)` (`4` accesses to `x`), restoring BOTH `R_1` and `R_2` identically while landing `r_3 + c_2 * h^{-(c_1 * g^{-x})}` cleanly into `R_3`.
  - Exhaustive raw check (`c_1 = c_2 = 1`, all `6 * 7 * 29 * 6 = 7,308` states): **`7,308/7,308` (`errs = 0`, `4` calls) -> PASS**.
  - Exhaustive passive clean output check (`O -= R_3; FM2(+c_2); O += R_3; FM2(-c_2)` at `c_1 = 2, c_2 = 5` across ALL `O_0 in F_29`, `29 * 7,308 = 211,932` states): **`211,932/211,932` (`errs = 0`, `8` calls) -> PASS**.

### 2.2 Controls 2A, 2B, 2C: `O(1)`-Call `AND_{b,b}` and Exact `TC^0` Threshold Collapse

Using `g = -1 in F_p^*` (order 2), Layer 1 maps `(R_1, R_2) in Z_2^b x F_p^b` in **2** simultaneous full-rank block calls per child to `R_{2,i} <- r_{2,i} + alpha_i (-1)^{y_i} + beta_i (-1)^{z_i}`, shifting `S(R_2) = sum R_{2,i}` cleanly by `Delta(y, z) = sum alpha_i (-1)^{y_i} + sum beta_i (-1)^{z_i} (mod p)`. Layer 2 runs `p - 1` parallel frequencies `a = 1..p-1` in `R_{3,a} in F_Q` (element `h` of exact order `p | Q - 1`) with Fourier weights `w_a = p^{-1} sum_{t in T} h^{a t} (mod Q)` and `w_0 = p^{-1} |T| (mod Q)`. By exact character orthogonality `p^{-1} sum_{a=0}^{p-1} h^{a(t - Delta)} = 1[Delta == t mod p]`, `O_final = O_init + 1[Delta(y, z) in T] (mod Q)` literally outputs `0` or `1` in `F_Q`!

**Minimal Clean Call Count Analysis (`(4, 4)` vs `(8, 8)`):**
- **Non-passive vector core `R_3`:** `fm2TC0Core(+w)` restores `R_1` and `R_2` identically in **`(4, 4)`** calls (`2` to `y` and `2` to `z` for `+Delta`, then `2` to `z` and `2` to `y` for `-Delta`), leaving `sum(R_3) = sum(r_3) + (P(y, z) - w_0)`.
- **Strictly passive scalar output `O` (Lemma 8 compliant, ALL work registers `R_1, R_2, R_3` restored):** Because passive `O` can only read `R_3` additively (`O -= sum R_3; FM2(+w); O += sum R_3; FM2(-w)`), reading `R_3` requires the coefficient of dirty `r_3` in `R_3` to equal `1` (forcing `S(R_2)` to return to `s_0` before reading `O += sum R_3`), and uncomputing `+w_a h^{-a Delta}` from `R_3` back to `r_3` requires returning to `s_0 + Delta` to subtract `w_a` and back to `s_0` (`4` more calls per child), yielding **`(t_y, t_z) = (8, 8)`** calls independent of `b`.
- **Self-Composable Characteristic-2 Variant (`Z_2 -> Z_{2^k - 1} -> F_{2^k} -> Z_2`, Python-verified):** Choosing `k = ceil(log_2(2b + 2))` and `m = 2^k - 1 > 2b` (odd, no prime search needed!), `F_{2^k}^*` is cyclic of order `m`, `m = 1 (mod 2)` in `F_{2^k}` (so `m^{-1} = 1` automatically!), and any `F_2`-linear projection `pi: F_{2^k} -> Z_2` with `pi(1) = 1` extracts a **1-bit Boolean XOR passive output** `O_final = O_init XOR AND_{b,b}(y, z)` in **`(8, 8)`** calls and `b + b*k + (m - 1)*k + 1 = O(b log b)` bits for a single 1-bit node! (Note on recursive height-`h` composition: a general `b`-bit binary `TC^0` tree uses `O(h + b^2 log b)` bits with `b` parallel lanes at `16^h` time, or `O(h log b)` clean stack bits at `(16b)^h` time sequentially; `O(h + b log b)` holds only when all `b` output bits share one linear form `Delta(y, z)`; and a `2b`-ary tree of 1-bit `TC^0` gates requires `O(h log b)` stack bits. Note also that Lean 4 certifies the abstract single-node theorems over arbitrary `CRing`/integral domain `K` + concrete prime towers `b = 1..4`, whereas the `F_{2^k}` arithmetic + `pi`-projection and recursive tree bounds are Python-verified / analytic only.)

| Tower / Variant | `b` | Moduli `(m_1, |K|)` | `h` | Gates Verified (`err = 0`) | States Checked | Core Calls | Passive Calls | Regs (`R_1+R_2+R_3+O`) | Total Bits (`ceil` / exact) | Comparison vs N11-C `F_2` & Cook-Mertz `F_q` |
|---|---:|---|---:|---|---:|---|---|---:|---|---|
| Prime `Z_2->F_3->F_7` | 1 | `(3, 7)` | 4 | `AND_11, MAJ_2, EXACT_1` | 8,232 (FULL exh.) | `(4, 4)` | `(8, 8)` | 5 | `12` / `11.01` | N11 `F_2`: 3b `(2,2)`; CM `F_5`: 9b `(3,3)` |
| Prime `Z_2->F_5->F_11` | 2 | `(5, 11)` | 4 | `AND_22, MAJ_4, EXACT_2` | 9,600 (incl. all `R1,R2,y,z`) | `(4, 4)` | `(8, 8)` | 9 | `28` / `23.94` | N11 `F_2`: 6b `(4,4)`; CM `F_7`: 15b `(5,5)` |
| Prime `Z_2->F_7->F_29` | 3 | `(7, 29)` | 16 | `AND_33, MAJ_6, EXACT_3` | 12,800 (all 64 in) | `(4, 4)` | `(8, 8)` | 13 | `47` / `45.43` | N11 `F_2`: 8b `(6,6)`; CM `F_11`: 28b `(7,7)` |
| Prime `Z_2->F_11->F_23` | 4 | `(11, 23)` | 4 | `AND_44, MAJ_8, EXACT_4` | 25,600 (all 256 in) | `(4, 4)` | **`(8, 8)`** | 19 | `75` / `67.60` | **BEATS CM `F_11` `(9,9)`!** (N11 `F_2` conj. `(8,8)`) |
| Char-2 `Z_2->Z_3->F_4->Z_2` | 1 | `(3, 4)` | `x` | `AND_11` (1-bit XOR, Py) | 768 (FULL exh.) | `(4, 4)` | `(8, 8)` | 5 | `8` / `7.58` | 1-bit Boolean XOR output (Python-verified) |
| Char-2 `Z_2->Z_7->F_8->Z_2` | 2 | `(7, 8)` | `x` | `AND_22` (1-bit XOR, Py) | 3,200 (all 16 in) | `(4, 4)` | `(8, 8)` | 11 | `27` / `26.61` | 1-bit Boolean XOR output (Python-verified) |
| Char-2 `Z_2->Z_7->F_8->Z_2` | 3 | `(7, 8)` | `x` | `AND_33` (1-bit XOR, Py) | 12,800 (all 64 in) | `(4, 4)` | `(8, 8)` | 13 | `31` / `30.42` | 31-bit Boolean XOR output (Python-verified) |
| Char-2 `Z_2->Z_15->F_16->Z_2` | 4 | `(15, 16)` | `x` | `AND_44` (1-bit XOR, Py) | 10,240 (all 256 in) | `(4, 4)` | **`(8, 8)`** | 23 | `77` / `76.63` | **BEATS CM `(9,9)`!** (Python-verified) |
| Char-2 `Z_2->Z_15->F_16->Z_2` | 5 | `(15, 16)` | `x` | `AND_55` (1-bit XOR, Py) | 40,960 (all 1024 in) | `(4, 4)` | **`(8, 8)`** | 25 | `82` / `81.53` | **BEATS CM `(11,11)` & N11 `F_2` `(10,10)`!** (Py) |
| Weighted `Z_2->F_17->F_103` | 2 | `(17, 103)` | 64 | `1[2y0+y1+3z0-z1>=3]` | 1,600 (all 16 in) | `(4, 4)` | `(8, 8)` | 21 | `129` / `122.41` | Arbitrary asymmetric weighted `TC^0` |
| Abstract Single-Node `b` | `b` | `(p, K)` (`p>2b` odd) | ord `p` | ALL symmetric / bounded-wt `TC^0` | **Lean 4 proved!** (Char-2 `pi`: Py) | **`(4, 4)`** | **`(8, 8)`** | **`2b + p`** | **`O(b log b)`** | **Single-node call collapse `Theta(b) -> O(1)`!** |

### 2.3 Control 3: Negative Controls (`t = 1`, `t_y = 1`, and 1-Block `t = 2` Homomorphism Barrier)

- **Theorem (`t1_clean_impossible`, proved in `NestedFM/FM1.lean`):** For any state space `Z_m x W` (`m >= 2`) and arbitrary bijections `U_0, U_1`, a 1-access clean program satisfies `U_1((u_1 + 0) % m, u_2) = s = U_1((u_1 + 1) % m, u_2)`, contradicting injectivity of `U_1`. Identically, `t_y = 1` forces the `y`-shift to vanish identically.
- **Theorem (`t2_passive_homomorphism_barrier`, proved in `NestedFM/FM1.lean` with ZERO axioms!):** For any 2-point passive difference `F_0(s) + F_1(s + A x) = P(x)` over any `CRing`, `P(x + y) - P(0) = (P(x) - P(0)) + (P(y) - P(0))` is an exact additive group homomorphism. Since `gcd(m_0, p_1) = 1`, the ONLY homomorphism `Z_{m_0} -> F_{p_1}` is zero, proving passive `O += c * g^{-x}` is **impossible at `t = 2`** even with arbitrary bijections!
- **Exhaustive Brute-Force Verification (`Z_2 x F_3`, all `|S_6| = 720` bijections):** `t = 1` clean count = **`0`**, `t_y = 1` clean count = **`0`**, `t = 2` clean `U_1` count = `48` yet non-constant `F_3` passive output count across all `48 x 3^6 = 34,992` pairs = **`0` -> PASS**.

---

## 3. Phase 2 Regime A: Fixed `O(1)`-Call Depth-2 Trajectory + Arbitrary Passive Output `O += F_k(R)`

### 3.1 Exact Full-State-Space Audit of ALL 8 Pauses (Dirty-Tape Rigidity)

In `FM_2(+c); FM_2(-c)` (`8` calls, restoring `R_1, R_2, R_3`), the work trajectory visits `8` inter-call pauses `k = 0..7`. Could arbitrary nonlinear passive output functions `F_0, ..., F_7: W -> F_{p_2}` extract MORE than `m_2 + 1` linearly independent clean truth tables by combining intermediate pauses? We solved the **exact full-state-space linear system** over `F_{p_2}` (`8 * |W|` unknowns `F_k[w]`) across 9 concrete towers:

| Audited Trajectory | `n_in` | Work Space `|W|` | Total `F_k` Unknowns | Linear Readout Dim (`<= m_2 + 1`) | Exact ALL-Pause Clean Dim | Extra Dim |
|---|---:|---:|---:|---:|---:|---:|
| `Z_6 -> F_7` (1-layer, 4 pauses, all `x in Z_6`) | 6 | 42 | 168 | 2 | **2** | **`0`** |
| `Z_2 -> F_3 -> F_7` (`s=2, m_1=1, m_2=1`, 8 pauses) | 4 | 84 | 672 | 2 | **2** | **`0`** |
| `Z_2 -> F_3 -> F_7` (`s=2, m_1=2, m_2=1`, `B=[1,1]`, 8 pauses) | 4 | 252 | 2,016 | 2 | **2** | **`0`** |
| `Z_2 -> F_3 -> F_7` (`s=2, m_1=2, m_2=1`, `B=[1,2]`, 8 pauses) | 4 | 252 | 2,016 | 2 | **2** | **`0`** |
| `Z_2 -> F_3 -> F_7` (`s=2, m_1=1, m_2=2`, 8 pauses) | 4 | 588 | 4,704 | 2 | **2** | **`0`** |
| `Z_2 -> F_3 -> F_7` (`s=3, m_1=1, m_2=1`, 8 pauses) | 8 | 168 | 1,344 | 2 | **2** | **`0`** |
| `Z_2 -> F_5 -> F_11` (`s=2, m_1=1, m_2=1`, 8 pauses) | 4 | 220 | 1,760 | 2 | **2** | **`0`** |
| `Z_4 -> F_5 -> F_11` (all `x in Z_4`, all 8 pauses) | 4 | 220 | 1,760 | 2 | **2** | **`0`** |
| `Z_6 -> F_7 -> F_29` (all `x in Z_6`, all 8 pauses) | 6 | 1,218 | 9,744 | 2 | **2** | **`0`** |
| *Degenerate edge case:* `Z_3 -> F_7 -> F_29` (`n_in = 3` only!) | 3 | 609 | 4,872 | 2 | 3 (deg-2 in `r_3`) | `+1` (`3 < 4` underdet.) |

**Algebraic Diagnosis (Dirty-Tape Rigidity):**
- On **every non-degenerate domain `n_in >= 4`** (every Boolean cube `s >= 2`, `Z_4`, `Z_6`), dirty-tape masking across `(r_1, r_2, r_3)` strictly seals ALL 8 pauses to `dim <= m_2 + 1` (`extra = 0`!).
- Even the lone `+1` edge case on `Z_3 -> F_7 -> F_29` confirms the exact equation-counting mechanism: the degree-1 `r_3` cross-term cancellation across pauses `{0, 1, 2, 4}` has `4 * m_0 * p_1` unknowns vs `n_in * m_0 * p_1` equations, which is underdetermined ONLY for `n_in <= 3` and strictly overdetermined (`A(r_1, r_2) = 0`) for every `n_in >= 4`!

### 3.2 Expressive Rank per Register & per Bit (`s = 2..6` and 2-Block `b = 2, 3`)

First, we verified exhaustively over `F_7` (`g = 3`) that for the canonical Grolmusz set `S = {1, 3, 4} subset Z_6`, **no 3-term vanishing character polynomial exists** (`t_min(Z_6 S={1,3,4}, F_7) = 4`, matching `n12-z6-mv` #101), while 4-term polynomials exist for every `|S| = 3`. By exact Bron-Kerbosch clique search on `Z_6^2` (`h = 2 => N_max = 6`), CRT tensoring of the `N = 6` kernel (`T_6 (x) T_6` gives `N = 36` at `h_Z6 = 8`), and Grolmusz `w = 3, 6`, our verified `Z_6` linear MV baselines are `h_MV(2^s) <= 2, 4, 8, 8, 18` for `s = 2..6` (note `n12-z6-mv` #101 sharpens `s = 3, 4, 6` even further to `h <= 3, 4, 11`!).

| `s` (`N = 2^s`) | Depth-2 `Z_6->F_7->F_29` 8-call Lin (`rk/reg`, `rk/bit`) | Depth-2 `Z_6->F_7->F_43` 8-call Lin (`rk/reg`, `rk/bit`) | Depth-2 `Z_2->F_5->F_11` 8-call Lin (`rk/reg`, `rk/bit`) | Depth-2 `Z_2->F_5->F_11` 16-call Bilin (`m_2`, `rk/reg`, `rk/bit`) | **Depth-1 `Z_2->F_3` Bilin `(4,4)` (`m_1`, `rk/reg`, `rk/bit`)** | **HPR26 `Z_6` Linear MV (`h_Z6`, `rk/reg`, `rk/bit`)** |
|---:|---|---|---|---|---|---|
| 2 (4) | `4/4` (`0.500`, `0.132`) | `4/4` (`0.500`, `0.123`) | `3/4` (`0.375`, `0.146`) | `m_2=2`: `4/4` (`0.571`, `0.235`) | `m_1=2`: `4/4` (`0.800`, `0.592`) | **`h=2`: `4/4` (`2.000`, `0.774`)** |
| 3 (8) | `8/8` (`0.571`, `0.145`) | `8/8` (`0.571`, `0.134`) | `8/8` (`0.571`, `0.213`) | `m_2=4`: `8/8` (`0.727`, `0.293`) | `m_1=4`: `8/8` (`1.000`, `0.732`) | **`h<=4`: `8/8` (`2.000`, `0.774`)** |
| 4 (16) | `16/16` (`0.667`, `0.161`) | `16/16` (`0.667`, `0.148`) | `16/16` (`0.667`, `0.233`) | `m_2=6`: `16/16` (`1.067`, `0.427`) | `m_1=6`: `16/16` (`1.455`, `1.060`) | **`h<=8`: `16/16` (`2.000`, `0.774`)** |
| 5 (32) | `17/32` (`0.630`, `0.155`) | `17/32` (`0.630`, `0.143`) | `17/32` (`0.630`, `0.225`) | `m_2=10`: `32/32` (`1.524`, `0.585`) | `m_1=10`: `32/32` (`2.000`, `1.426`) | **`h<=8`: `32/32` (`4.000`, `1.547`)** |
| 6 (64) | `17/64` (`0.586`, `0.148`) | `17/64` (`0.586`, `0.136`) | `17/64` (`0.586`, `0.216`) | `m_2=14`: `64/64` (`2.370`, `0.891`) | `m_1=14`: `64/64` (`3.048`, `2.149`) | **`h<=18`: `64/64` (`3.556`, `1.376`)** |

**Key Regime A Takeaway:**
1. At `8` calls (linear passive readout), Depth-2 Nested FM NEVER exceeds `1.0` truth-table dimension per register (`0.375..0.667/reg`, `0.123..0.233/bit`), strictly **losing** to BOTH Depth-1 `Z_2 -> F_3` bilinear FM AND HPR26 `Z_6` linear MV at every `s = 2..6`.
2. At `16` calls (4-corner bilinear passive readout `O += R_A^T M R_B`), Depth-2 Nested FM achieves `rk = 2^s` with `O(2^{s/2})` Layer-2 registers -- **HOWEVER**, Depth-1 `Z_2 -> F_3` bilinear FM ALREADY achieves the EXACT SAME `2^s` span in HALF the calls (`(4, 4)` 2-block calls!), FEWER registers, and `2x-4x` FEWER bits (`b = 2`: `9` regs / `13.09` bits verified `errs = 0/1600` on `AND_22`, `TREEEVAL_T1`, `LT_2`; `b = 3`: `18` regs / `26.77` bits verified `errs = 0/1920` on `AND_33`, `RANDOM_B3`)! Note explicitly that (i) its passive output lives in `F_3` rather than self-composable `F_2` bits (N11-C `F_2` already achieves universal `b = 2` in `6.0` bits vs `13.09` bits), and (ii) its exponential `O(2^b)` register growth beats Cook-Mertz `O(b log b)` only at `b = 2, 3`.
3. Thus, in Regime A, adding Layer 2 (`F_Q`) adds bit overhead (`log_2 Q`) without improving expressive rank over Depth-1 bilinear FM, and neither matches HPR26's asymptotic `2^{O(sqrt(s log s))}` scaling.

---

## 4. Phase 2 Regime B: Table-Dependent FM Compression, Depth-3, Bilinear Factorization, Non-Abelian FM & Exact Counting Bounds

### 4.1 Exact Algebraic Obstruction: Linear-Exponent Rigidity Theorem

**Theorem (Linear-Exponent Rigidity of Clean Nested FM):**
In any Layer-`l` FM commutator conjugating `R_{l+1} += c` by `h^{\pm phi(R_l)}` across a Layer-`(l-1)` shift `R_l -> R_l + Delta(x)`, the resulting output `r_{l+1} + c * h^{-(phi(r_l + Delta(x)) - phi(r_l))}` is independent of the arbitrary dirty state `r_l in F_{p_l}^{m_l}` **if and only if** `phi(r_l + Delta(x)) - phi(r_l)` is independent of `r_l` for every `x` -- i.e., **if and only if `phi` is an affine group homomorphism** `phi(r_l) = phi_0 + <b, r_l>` on the subgroup generated by `{Delta(x)}`.

Consequently, an `L`-pass Depth-`D` Nested FM circuit with layer widths `(m_1, ..., m_D)` over moduli `(m_0, p_1, ..., p_D)` is completely specified by AT MOST:
```
P_bits(D, L) = L * [ m_1 * (s * log_2(m_0) + log_2(p_1)) + sum_{l=2}^D m_l * (m_{l-1} * log_2(p_{l-1}) + log_2(p_l)) ]
```
bits of table-dependent parameters (even if `T_instr = poly(2^s)` instructions run between accesses: consecutive constants `c_1, c_2` in the same register within a pass simply collapse to `c_1 + c_2`, and nonlinear operations on `R_l` leak dirty `r_l` cross-terms!). Thus for fixed moduli and `L = O(1)` passes, `max_l m_l = Omega(2^{s/2} / sqrt(L * D * log p))`.

**Modulus-Invariant & Depth-Invariant Total-Bit Lower Bound (Closing Large-`p_1` Register-Tradeoff Loopholes):**
Let `b_l = log_2(p_l)`, `B_l = m_l * b_l` (Layer-`l` bits), and `B = sum_{l=1}^D B_l` (total Layer `1..D` work bits). Because the divisibility chain `m_0 | (p_1 - 1) | ... | (p_D - 1)` enforces `2 <= m_0 < p_1 < p_2 < ... < p_D` (so `log_2(m_0)/b_1 < 1` and `b_2 <= b_l` for all `l >= 2`), partitioning layers into even (`E = sum_{l even} B_l`) and odd (`O = sum_{l odd} B_l`, `E + O = B`) yields the exact bipartite bound:
```
sum_{l=2}^D (B_{l-1} * B_l) / b_l  <=  (1 / b_2) * E * O  <=  B^2 / (4 * b_2),
```
and hence for EVERY depth `D >= 2`, EVERY valid modulus chain, and EVERY width profile `(m_1, ..., m_D)`:
```
P_bits(D, L) <= L * ( B^2 / (4 * b_2) + (s + 1) * B )  >=  2^s
  ==>  B >= 2 * b_2 * ( -(s + 1) + sqrt( (s + 1)^2 + 2^s / (L * b_2) ) )  =  Omega(sqrt(2^s * b_2 / L)),
```
and total bits including `R_1` (`>= s` bits) and passive `O` (`>= b_2` bits) satisfy `B_tot >= B + s + b_2`! Notice this bound has **ZERO `1/sqrt(D)` degradation** across arbitrary depth `D >= 2`, and holds with `b_2 >= log_2(7) = 2.807` for EVERY prime tower (`p_1 >= 3, p_1 | (p_2 - 1) => p_2 >= 7`) and `b_2 >= log_2(4) = 2.0` even allowing arbitrary prime-power towers (`F_4`)!

### 4.2 Exact Depth-1 vs Depth-2 vs Depth-3 FM & Bilinear Matrix Rank Benchmarks

- **Depth-3 Nested FM Verification (`Z_2 -> F_3 -> F_7 -> F_29`, `g_1=2, g_2=2, g_3=7`):**
  - Scalar 3-layer commutator exhaustive check across ALL `2 * 3 * 7 * 29 * 2 = 2,436` states: **`2,436/2,436` raw (`8` calls, `errs = 0`) and passive (`16` calls, `errs = 0`) -> PASS**.
  - Hierarchical Depth-3 `AND_4(x) = AND_2(AND_2(x_0, x_1), AND_2(x_2, x_3))` (2-level `AND-of-AND` circuit): **`1,600/1,600` (`errs = 0`, `16` calls, `19` regs, `55.58` bits) -> PASS**. (Notice at `s = 4`, Depth-2 `Z_2 -> F_5 -> F_11` already computes `AND_4` in `8` calls and `9` regs / `23.94` bits.)
- **All 16 Boolean Functions at `s = 2`:**
  - Depth-1 `F_3` exact `m_1` distribution: `{0: 2, 1: 6, 2: 0, 3: 8}` (worst case `m_1 = 3`, total `4` work+O regs).
  - Depth-2 `Z_2 -> F_3 -> F_7` AND `Z_2 -> F_5 -> F_11` exact `m_2` distribution: `{0: 2, 1: 4, 2: 10, 3: 0}` (compresses `AND_2` from `m_1 = 3` down to `m_2 = 2`, while requiring `m_1 = 2` Layer-1 regs so total `R_2 + R_3 = 4` regs).
- **`s = 3`, `s = 4 (b = 2)`, and `s = 6 (b = 3)` Structured / Bent / TreeEval / Random Tables:**
  - **2-Line Fourier Sumset Lower Bound (Multiplicative Composition):** If `T(x) = sum_{i=1}^{k_1} sum_{j=1}^{k_2} M_{ij} chi_{u_i}(x) chi_{v_j}(x)`, then `supp(T_hat) subseteq U XOR V`, forcing `k_1 * k_2 >= |supp(T_hat)|`, hence `k_1 + k_2 >= 2 * sqrt(|supp(T_hat)|)`. For bent and worst-case random functions (`|supp(T_hat)| = 2^s`), EVERY bilinear Depth-1 product unconditionally requires `k_1 + k_2 >= 2 * 2^{s/2}` registers!

| Target (`s`) | Depth-1 `F_3` `m_1` | Depth-1 `F_7` `m_1` | 2-Block `rk(M_T)` (`F_2 / F_3 / F_7`) | Bilinear Sumset LB (`k_1+k_2`) | Depth-2 `TC^0` / Exact `m_2` |
|---|---:|---:|---|---:|---|
| `AND_3` (`s=3`) | 7 | 7 | -- | 6 | `m_2 = 4` (`F_5->F_11`), `>3` (`F_3->F_7`) |
| `EXACT2_3` (`s=3`) | 6 | 7 | -- | 6 | **`m_2 = 2`** (`F_3->F_7`!) |
| `RAND_3A` (`s=3`) | 6 | 7 | -- | 6 | `>3` (`F_3->F_7`) |
| `AND_22` (`b=2, s=4`) | 15 | 15 | `1 / 1 / 1` | 8 | **`4` (`TC^0`, `F_5->F_11`)** |
| `MAJ_4` (`b=2, s=4`) | 10 | 15 | `3 / 3 / 3` | 8 | **`4` (`TC^0`, `F_5->F_11`)** |
| `IP_2_BENT` (`b=2, s=4`) | 15 | 15 | `2 / 3 / 3` | 8 | Non-`TC^0` (full Fourier support 16/16!) |
| `EQ_2` (`b=2, s=4`) | 3 | 3 | `4 / 4 / 4` | 4 | Depth-1 sparse (`m_1 = 3`!) |
| `LT_2` (`b=2, s=4`) | 9 | 9 | `3 / 3 / 3` | 7 | `7` (weighted `TC^0`, `p > 8`) |
| `TREEEVAL_T1` (`b=2, s=4`) | 13 | 15 | `2 / 2 / 2` | 8 | Non-`TC^0` (`rk(M_T) = 2` -> bilinearly rank-2!) |
| Random `s=4` (50 samples) | -- | mean `12.54`, max `15` | `F_3`: mean `3.42`, max `4/4` | `7..8` | Worst-case full rank `4/4` |
| `AND_33` (`b=3, s=6`) | 63 | 63 | `1 / 1 / 1` | 16 | **`6` (`TC^0`, `F_7->F_29`)** |
| `MAJ_6` (`b=3, s=6`) | 63 | 63 | `4 / 4 / 4` | 16 | **`6` (`TC^0`, `F_7->F_29`)** |
| `IP_3_BENT` (`b=3, s=6`) | 63 | 63 | `3 / 7 / 7` | 16 | Non-`TC^0` (full Fourier support 64/64!) |
| `EQ_3` (`b=3, s=6`) | 7 | 7 | `8 / 8 / 8` | 6 | Depth-1 sparse (`m_1 = 7`!) |
| `LT_3` (`b=3, s=6`) | 21 | 21 | `7 / 7 / 7` | 10 | `15` (weighted `TC^0`, `p > 16`) |
| Random `s=6` (50 samples) | -- | mean `54.20`, max `63` | `F_3`: mean `7.42`, max `8/8` | `15..16` | Worst-case full rank `8/8` |

### 4.3 Non-Abelian Group-Action FM (`S_5`, `SL_2(F_7)`, and `GL_2(F_7)`)

For any linear matrix group `G <= GL_d(F_q)` and abelian subgroup homomorphism `rho_j: Z_{m_0}^s -> G` (abelian image is REQUIRED for dirty-`r_1` cancellation `rho_j(r_1 + x) rho_j(r_1)^{-1} = rho_j(x)` in a single simultaneous block call!), **2** accesses to `x` cleanly act on a vector register `v in F_q^d` by the non-abelian conjugate `v <- W_j(x) v` where `W_j(x) = rho_j(x)^{-1} c_j rho_j(x)`. Composing `L` non-commuting conjugates `W_L(x) ... W_1(x)` around `v += b` and uncomputing yields `v <- v + W_1(x)^{-1} ... W_L(x)^{-1} b` cleanly in `4L` accesses!

- **`S_5` Non-Abelian FM (`L = 2`, 8 calls, `v in F_7^5`):** Verified `400/400` (`errs = 0`); coordinate 1 literally outputs **`[0, 0, 0, 1] = AND_2(x_0, x_1)`**!
- **`SL_2(F_7)` Non-Abelian FM (`L = 2`, 8 calls, ONLY 2 registers `v in F_7^2`, non-commuting conjugate tori on `Z_6^2`):** Verified `200/200` (`errs = 0`); coordinate 0 outputs `[6, 4, 3, 6]` with nonzero mixed second difference `5 mod 7` (genuine degree-2 nonlinearity in 2 field registers!).
- **`GL_2(F_7)` Non-Abelian FM on PURE `Z_2^2` (`L = 2`, 8 calls, 2 registers `v in F_7^2`):** Exhaustively verified across ALL `4 * 4 * 49 = 784/784` states (`errs = 0`); coordinate 0 outputs `[6, 3, 1, 2]` (mixed diff `4 mod 7 != 0`).
- **Exact Worst-Case Counting Ceiling for `GL_d(F_q)` / `S_d` FM:** Each pass `j = 1..L` is specified by `d` input parity vectors (`d * s` bits) and one `d x d` matrix `c_j in GL_d(F_q)` (`d^2 log_2 q` bits), giving `P_bits <= L * (d * s + d^2 log_2 q)` bits total, unconditionally forcing **`d >= Omega(2^{s/2} / sqrt(L log q))`** on worst-case `2^{2^s}` truth tables!

### 4.4 CRITICAL CHECK: Exact Worst-Case Counting Bounds (Modulus-Invariant Total Bits `B` & `max_l m_l`, `s = 2..20`)

In `TreeEval` (input size `n >= 2^s`), reading all `2^s` truth-table entries between `O(1)` accesses uses `T_instr = O(2^s) = poly(n)`, so clean program-counter space `log_2(T_instr) = O(s) = O(log n)` **IS legal for `CL`/`L`**. The obstruction for Nested FM is NOT `log T_instr` -- it is the **catalytic register bit-width `B`** forced by `P_bits(D, L) >= 2^s`!

Below we report BOTH fixed-modulus `max_l m_l` register lower bounds (for `Z_2->F_7->F_29` and `Z_2->F_3->F_7->F_29`) AND **modulus-invariant, depth-invariant total-bit lower bounds `B_tot`** (valid for ANY depth `D >= 2`, ANY width allocation `(m_1, ..., m_D)`, and ANY valid modulus chain: prime towers `p_2 >= 7` or prime-power towers `p_2 >= 4`, keeping the exact `(s + 1) B` linear term!), compared apples-to-apples against `Z_6` linear MV total bits `ceil(h_Z6 * log_2(6) + 6)`:

| `s` (`2^s`) | `log_2(T_instr)` | `D2` `max_l m_l` LB (`F_7->F_29`) | `D3` `max_l m_l` LB (`F_3->F_7->F_29`) | **All-`D` Prime FM `B_tot` LB (any `p_2>=7`, `L=1`)** | **All-`D` Any-Field FM `B_tot` LB (any `p_2>=4`, `L=1`)** | `GL_d` `L=2` `B_work` LB (any `q>=3`) | D1 Bilin `F_3` `B_tot` UB (`(4,4)`) | **HPR26 `Z_6` MV `h_Z6` / `B_tot` UB** |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 (4) | 2 | 1 | 1 | 7b | 6b | 2b | 7b | `h=2` / `12b` |
| 3 (8) | 3 | 1 | 1 | 8b | 7b | 2b | 11b | `h<=4` / `17b` (`h<=3` in #101) |
| 4 (16) | 4 | 2 | 1 | 10b | 9b | 3b | 16b | `h<=8` / `27b` (`h<=4` in #101) |
| 5 (32) | 5 | 2 | 2 | 13b | 12b | 4b | 23b | `h<=8` / `27b` |
| 6 (64) | 6 | 3 | 3 | 18b | 16b | 5b | 30b | `h<=18` / `53b` (`h<=11` in #101) |
| 8 (256) | 8 | 8 | 6 | 34b | 32b | 11b | 58b | `h<=67` / `180b` (`w=6` Grolmusz) |
| 10 (1,024) | 10 | 17 | 14 | 75b | 69b | 24b | 110b | `h<=92` / `244b` (`w=6` Grolmusz) |
| **16 (65,536)** | **16** | 149 | 120 | **`>= 787b`** | **`>= 678b`** | 221b | 826b | **`h<=254` / `<= 663b` (BEATS ALL `D>=2` FM IN BITS!)** |
| **20 (1,048,576)** | **20** | **`607`** | 486 | **`>= 3,339b`** | **`>= 2,836b`** | 902b | 3,265b | **`h<=562` / `<= 1,459b` (`>2.28x` < Prime FM, `< D2` reg LB!)** |
| Asymptotic | `O(s)` | `Omega(2^{s/2})` | `Omega(2^{s/2})` | **`Omega(2^{s/2})`** | **`Omega(2^{s/2})`** | **`Omega(2^{s/2})`** | `O(2^{s/2})` | **`2^{O(sqrt(s log s))}` (STRICTLY WINS!)** |

**Why HPR26 `Z_6` Linear MV Escapes the `2^{s/2}` Wall while Field FM Towers Cannot:**
In HPR26, the `2^s` table bits live in a high-degree passive polynomial `F_T(R)` on `R in Z_6^h` (which has `6^h` degrees of freedom!), and `Z_6`'s zero divisors (`2 * 3 = 0 mod 6`) allow `O(1)` (`t = 4`) shifts to cancel dirty `R` for degree-`O(h)` indicator functions built from `2^s` Matching Vectors. Over ANY field chain `Z_{m_0} -> F_{p_1} -> ... -> F_{p_D}`, finite-field `t_out`-point passive differences strictly cap polynomial degree at `t_out - 1` (`m_D >= Omega(2^{s/(t_out - 1)})`), while internal FM commutators are capped at `O(D m^2 log p)` bits by Linear-Exponent Rigidity (`m >= Omega(2^{s/2} / sqrt(D log p))`). Even replacing the top field with a composite ring `Z_{29*43}` simply falls back onto composite-ring Matching Vectors at strictly worse bit-width (`10.28` bits/reg vs `Z_6`'s `2.58` bits/reg), and `Z_2 -> Z_6` FM degenerates completely because `(-1)^x = 1 (mod 2)` kills the mod-2 CRT factor!

---

## 5. Phase 3: Zero-Mathlib Lean 4.35.0 Formal Certificate (`lean_proofs/`)

We formalized and kernel-verified the core Nested FM theorems in a completely self-contained **zero-Mathlib Lean 4.35.0** project (`lean_proofs/`):

- **`NestedFM/Algebra.lean`**: Abstract commutative ring `CRing`, cyclic power periodicity `rpow_mod`, geometric sum identity `geom_sum_mul`, integral-domain character orthogonality `char_orthogonality`, and concrete `ZMod n`.
- **`NestedFM/FM1.lean`**:
  - `fm1_exact_clean` (2 accesses, exact restoration of `r_1`, clean `r_2 + c * gInv^x`),
  - `fm1_passive_clean` (4 accesses, passive clean output `O_init + c * gInv^x`),
  - `fm1_vec_binary_exact` (vectorized `b`-bit binary `FM1` in 2 simultaneous block calls),
  - `t1_clean_impossible` (`t = 1` unconditional impossibility over `Z_m x W`, `m >= 2`),
  - `t2_passive_homomorphism_barrier` (`t = 2` passive homomorphism theorem, **0 axioms**!).
- **`NestedFM/FM2.lean`**:
  - `fm2_exact_clean` (4 accesses, exact restoration of BOTH `r_1` and `r_2`, clean `r_3 + c_2 * hInv^{(c_1 * gInv^x).val}`),
  - `fm2_passive_clean` (8 accesses, full `(r_1, r_2, r_3)` restoration + passive `O`).
- **`NestedFM/TC0Collapse.lean`**:
  - `fm2_tc0_core_exact` (`(4, 4)` block calls for arbitrary `b : Nat` and arbitrary weighted linear form `Delta(y, z)`),
  - `fm2_tc0_exact_indicator` (`(8, 8)` strictly passive block calls for exact single-residue indicator `1[Delta(y, z) == t mod p]`),
  - **`fm2_and_bb_collapse`** (for ALL `b : Nat`, ALL odd `p > 2b`, ALL integral domains `K` with `h` of exact order `p`: exact clean passive `AND_{b,b}(y, z)` in `(8, 8)` calls and `2b + p` registers!),
  - **`fm2_tc0_subset_collapse`** (arbitrary superposition of target residues `T` for `MAJ_{2b}`, `EXACT_k`, and any weighted `TC^0` threshold gate in `(8, 8)` calls!).
- **`NestedFM/ConcreteInstances.lean`**: Non-vacuous kernel-verified (`decide`, zero `native_decide`) instantiations for `Z_6 -> F_7 -> F_29` (`concrete_fm2_Z6_F7_F29`), `b = 1` (`Z_2 -> F_3 -> F_7`), `b = 2` (`Z_2 -> F_5 -> F_11`), `b = 3` (`Z_2 -> F_7 -> F_29`), and `b = 4` (`Z_2 -> F_11 -> F_23`).
- **`AxiomAudit.lean` + Sequential Leaf-Only `leanchecker --verbose`:**
  - All 17 audited theorems depend ONLY on `[propext, Quot.sound]` (`t2_passive_homomorphism_barrier`: 0 axioms; `char_orthogonality`: `[propext]`; ZERO `Classical.choice`, ZERO `sorryAx`, ZERO `Lean.ofReduceBool`).
  - All 6 leaf modules (`NestedFM.Algebra`, `NestedFM.FM1`, `NestedFM.FM2`, `NestedFM.TC0Collapse`, `NestedFM.ConcreteInstances`, `AxiomAudit`) passed sequential `leanchecker --verbose` under `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` (`EXIT_CODE=0`, logged verbatim in `lean_proofs/leanchecker_receipt.txt` and `lean_proofs/axiom_audit_output.txt`).

---

## 6. Independent Verification & Reproducibility

All structured measurements, exhaustive checks, exact audits, and Lean receipts are archived in `evidence_n12_nested_fm.json`. Run the completely standalone verifier:
```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 python3 verify_n12_nested_fm.py
```
This independently verifies:
1. 1-layer FM (`252/252` raw + `12,348/12,348` passive) and 2-layer Nested FM (`7,308/7,308` raw + `211,932/211,932` passive),
2. `AND_{b,b}`, `MAJ_{2b}`, `EXACT_b` on `Z_2 -> F_p -> F_Q` (`b = 1..4`, incl. full exhaustive `8,232` at `b = 1`), asymmetric weighted `TC^0` (`Z_2 -> F_17 -> F_103`), and self-composable char-2 `Z_2 -> Z_{2^k-1} -> F_{2^k} -> Z_2` (`b = 1..5`, incl. full exhaustive `768` at `b = 1`),
3. Negative controls across all `|S_6| = 720` bijections on `Z_2 x F_3` (`t = 1`, `t_y = 1`, `t = 2` passive `F_3`),
4. Regime A exact 8-pause full-state-space Dirty-Tape Rigidity audits (`Z_2 -> F_3 -> F_7`, `Z_4 -> F_5 -> F_11`, `Z_6 -> F_7 -> F_29`) + 2-block `(4, 4)` universal bilinear `Z_2 -> F_3` (`b = 2, 3`),
5. Regime B Depth-3 Nested FM (`2,436/2,436` exhaustive + hierarchical `AND_4`), Non-Abelian `S_5` (`AND_2`), `SL_2(F_7)`, `GL_2(F_7)` (`784/784` exhaustive), `Z_6` MV `h_MV` witnesses, and BOTH the `s = 16` modulus-invariant/depth-invariant total-bit crossover (`AllD_prime >= 787b`, `AllD_any >= 678b > Z6_MV <= 663b`) AND the `s = 20` bit & register crossover (`AllD_prime >= 3,339b >> 1,459b`, `D2_LB = 607 > 562`),
6. Lean 4.35.0 hygiene (`0 sorry`, `0 native_decide`, `0 custom axiom`), `axiom_audit_output.txt`, and `leanchecker_receipt.txt` (6/6 leaf modules PASS),
7. Strict pure-ASCII audit (`ord(ch) < 128`) across EVERY `.md`, `.py`, `.json`, `.txt`, `.c`, `.h` file in this directory (`FAIL = 0`).
