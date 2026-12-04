# Stage N5 Findings: Zero-Scratch Catalytic Dirty-Ancilla 2048-Bit Lazy Reduction

**Verdict:** `PASS_ZERO_SCRATCH_2048_LAZY_REDUCTION_FITS_DESIGN_A`
**Compilation:** `gcc -O3 -Wall -Wextra -Werror` (zero warnings)

## 1. Problem Solved (DeepSeek `E228` Open Research Circuit)
In `REPORT_E228_WORKSPACE.md`, DeepSeek expanded the RSA-2048 Ekera-Hastad layout by `+2,057` logical qubits (`4,098 -> 6,155` logical / `19.74M` physical qubits) because its `E229` lazy reduction allocated an explicit `(n+b) = 2,057`-bit clean `SCRATCH` register.

## 2. Exact Gate-Level Catalytic Solution
By combining:
1. Active-window slicing: at reduction step `j` (`j = b-1 .. 0`), `C = N << j` has `j` trailing zeros and `ACC < 2^(j+1) * N`, so step `j` acts only on the `(n+1)`-bit slice `ACC[j .. j+n]` against `N`, requiring **strictly `n = 2048` dirty borrowed bits (`x[0..n-1]`)**.
2. Haner-Roetteler-Svore `4m`-CCX dirty-ancilla `Carry` comparator (`q[j] ^= (slice >= N)`).
3. Cuccaro + Takahashi (2009) 0-ancilla dirty controlled incrementer (`(b + d + t) - d = b + t`).
4. Recursive split-in-half dirty-ancilla constant adder using **only `1` reusable clean bit `clean_t`** (restored to `0` at every recursion level).
5. Exact 4-step two's-complement controlled constant subtraction for any even or odd `N`.

## 3. Exact Gate-Level Verification Results
- **Exhaustive `n = 8, N = 13, b = 3` (strictly `8` dirty bits):** `104/104` EXACT (`rem = v mod 13`, `q = v / 13`, `clean_t = 0`, all `8` dirty bits restored). Gate count: `528 CCX`, `768 CNOT`.
- **Full RSA-2048 `n = 2048, b = 9` (strictly `2048` dirty bits `x[0..2047]`):** `32/32` EXACT (including worst-case `512*N - 1`), all `2048` dirty bits restored bit-for-bit, `clean_t = 0`, runtime `0.191 s`.
- **Exact gate count per 2048-bit reduction:** `2,028,960 CCX`, `2,029,464 CNOT`, `1,344,690 X`.
- **Full 3,084-step Ekera-Hastad trajectory budget (`2 * 3,084 = 6,168` reductions):**
  - `k = 4` QROM multiplier CCX (`E233`): `1.314e10 CCX`
  - Zero-scratch dirty-ancilla reduction CCX: `1.251e10 CCX`
  - **Total trajectory CCX:** **`2.565e10 CCX` (`0.86x` of Design A's `3.0e10` budget -> FITS!).**
- **Workspace savings vs DeepSeek `E228`:**
  - `E228`: `6,155` logical / `19.74M` physical qubits (`86.4 h`)
  - `N5`: **`4,115` logical / `13.20M` physical qubits (`57.7 h`)** (`x[2048] + ACC[2057] + q[9] + clean_t[1]`)
  - **Net savings:** **`2,040` logical qubits / `6.54M` physical qubits (`-33.1%`)**.
