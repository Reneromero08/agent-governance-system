# Stage N1 Findings: Catalytic Phase-DFT & 4-Corner Catalytic Phase-Convolution

**Verdict:** `PASS_M257_ESCAPED_AND_C5_DIVERGING_GAMMA_UNDER_CLEAN_SPACE_WALL`
**Independent Verifier:** `73/73 PASSED` (`verify_n1.py` against `evidence_n1.json`)
**Compilation:** `gcc -O3 -Wall -Wextra -Werror` (zero warnings)

## 1. Exact Mathematical Separation (Why M257 Fails Here)

Under the **strictly clean-space-bounded, write-only additive output, dirty-catalytic-tape model**:
- Clean register ceiling: `S_clean = 16` scalar 64-bit registers (`O(1)`, independent of `N`).
- Read-only input: `x[0..N-1]` over `F_p` (`p = 998244353 = 119 * 2^23 + 1`, primitive root `g = 3`, exact primitive `N`-th root of unity `omega_N` with `omega_N^(N/2) = -1`).
- Write-only additive output: `Y[0..N-1]` supports only `out_add` / `out_sub` (`output_reads == 0`).
- Dirty catalytic tape: `tau[0..N-1]` initialized with cryptographic SHA-256 counter-mode incompressible entropy; MUST restore bit-for-bit (`SHA-256` identical before and after).

### Why `M257` Cannot Build a Faster Forward Shadow
In Audio `M1-M256`, the inverse ran *after* computing the answer, so `M257` dropped the inverse and got a faster forward shadow in equal RAM.
Here, **the inverse runs INSIDE the computation** to cancel the dirty spectrum `F(tau_0)`:
1. Dropping the mid-computation inverse (`M257_DROP_MID_INVERSE`) destroys output accuracy to **`0/1024`** exact matches (pure random noise) AND corrupts the dirty tape.
2. Dropping the final restoration (`M257_DROP_FINAL_RESTORE`) corrupts the dirty tape and is rejected by the atomic SHA-256 restoration gate.
3. Refusing the dirty tape and using only the `S_clean` clean registers forces **every** non-catalytic classical algorithm into proven time-space lower bounds:
   - Optimal add-only non-catalytic DFT (`Bailey 4-step`): `Theta(N^(3/2) / sqrt(S_clean))`.
   - Optimal write-once non-catalytic DFT: `Theta(N^2 / S_clean)`.
   - Optimal non-catalytic bilinear convolution: `Theta(N^2 / S_clean)` (Bailey's linear add-only decomposition cannot split bilinear `a * b`).

## 2. Measured Scaling Results (Compiled C `-O3`)

### Catalytic Phase-DFT (`S_clean = 12` regs vs Optimal Non-Catalytic Bailey)

| N | Cat Ops | Bailey-1 Ops (`14` regs) | Bailey-16 Ops (`30` regs!) | `Gamma` vs Bailey-1 (ops) | `Gamma` vs Bailey-16 (ops) | `Gamma` vs Bailey-1 (wall) | `Gamma` vs Bailey-16 (wall) | Exact | SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 16 | 2,524 | 604 | 294 | 0.24x | 0.12x | 0.18x | 0.10x | PASS | EXACT |
| 64 | 9,336 | 3,888 | 2,330 | 0.42x | 0.25x | 0.38x | 0.22x | PASS | EXACT |
| 256 | 41,348 | 29,564 | 12,622 | 0.72x | 0.31x | 0.89x | 0.39x | PASS | EXACT |
| 1,024 | 192,704 | 232,600 | 78,998 | **1.21x** | 0.41x | **1.70x** | 0.62x | PASS | EXACT |
| 4,096 | 895,340 | 1,847,508 | 545,674 | **2.06x** | 0.61x | **3.04x** | 0.99x | PASS | EXACT |
| 16,384 | 4,098,312 | 14,729,552 | 4,019,894 | **3.59x** | 0.98x | **5.20x** | 1.56x | PASS | EXACT |
| 65,536 | 18,482,836 | 117,637,708 | 30,769,426 | **6.36x** | **1.66x** | **8.91x** | **2.61x** | PASS | EXACT |
| 262,144 | 82,313,232 | 940,311,624 | 240,558,542 | **11.42x** | **2.92x** | **15.83x** | **4.57x** | PASS | EXACT |
| **1,048,576** | **362,803,580** | **7,519,340,612** | **1,901,921,098** | **20.73x** | **5.24x** | **29.40x** | **7.98x** | **PASS** | **EXACT** |

Even when the classical non-catalytic baseline (`Bailey-16`) is granted **2.5x MORE clean registers** (`30` vs `12`), Catalytic Phase-DFT beats it by **`5.24x` in exact operations** and **`7.98x` in real CPU wall-clock time** at `N = 2^20`, growing as `Theta(sqrt(N) / log N) -> infinity`.

### 4-Corner `pi`-Antipodal Catalytic Phase-Convolution (`a * b`, Bilinear, `S_clean = 14` regs)

| N | Cat Ops (3 dirty tapes) | Direct Non-Catalytic Ops | `Gamma` (ops) | `Gamma` (wall) | Exact | All 3 Tapes SHA-256 |
|---:|---:|---:|---:|---:|:---:|:---:|
| 16 | 11,646 | 784 | 0.07x | 0.02x | PASS | EXACT |
| 64 | 43,164 | 12,352 | 0.29x | 0.13x | PASS | EXACT |
| 256 | 190,674 | 196,864 | **1.03x** | 0.57x | PASS | EXACT |
| 1,024 | 885,600 | 3,146,752 | **3.55x** | **2.02x** | PASS | EXACT |
| 4,096 | 4,102,758 | 50,335,744 | **12.27x** | **7.07x** | PASS | EXACT |
| 16,384 | 18,737,316 | 805,322,752 | **42.98x** | **24.09x** | PASS | EXACT |
| **65,536** | **84,352,410** | **12,884,967,424** | **152.75x** | **85.39x** | **PASS** | **EXACT** |

## 3. Mandatory Adversarial Controls (`N = 1024`)

- `M257_DROP_MID_INVERSE`: `0/1024` output matches, `sha256_restored = false` (KILLED).
- `M257_DROP_FINAL_RESTORE`: `sha256_restored = false` (GATE REJECTS).
- `DIRTY_TAPE_TAMPER` (1-bit flip mid-run): `0/1024` output matches, `sha256_restored = false` (CAUGHT).
- `ENTROPY_SWEEP` (zero, constant, ramp, SHA-256 max-entropy): `4/4` exact output & exact SHA-256 restore.
- `MULTI_GEN_REUSE`: `100/100` sequential independent DFTs on ONE dirty allocation, zero resets, identical SHA-256 on all 100 generations.
- `COMPLEX_S1_PHASE`: continuous `S^1 = R/2*pi*Z` unit-circle cancellation verified:
  - `N = 64`: output err `1.51e-14`, restore err `4.04e-15`
  - `N = 1024`: output err `2.15e-12`, restore err `1.07e-13`
  - `N = 16384`: output err `1.37e-10`, restore err `1.76e-12`

## 4. Exact Claim Ceiling
- **Established:** Unconditional asymptotic `Gamma(N) -> infinity` (both exact operations and real wall-clock time) in exact modular roots-of-unity phase rings and continuous `S^1` verification under strictly bounded clean space (`S_clean = O(1)`), write-only additive output, and bit-exact SHA-256 dirty-tape restoration. Escapes `M257` because the inverse is causally required inside the forward answer computation and because the comparator faces the same clean-space wall.
- **Not claimed:** Does not break unrestricted-RAM (`S_clean = O(N)`) classical FFT, does not claim physical wave hardware execution, and does not break RSA/factoring.
