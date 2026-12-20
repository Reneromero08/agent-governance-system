MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: Kuperberg-style subexponential sieve on general-secret Ring-LWE / Dihedral HSP (D_N)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 0 Attack Report: Kuperberg-Style Subexponential Sieve on General-Secret Ring-LWE / Dihedral HSP (D_N)

## Explicit Crossing Target and Verdict

- **Crossing Target:** Achieve subexponential `2^{O(sqrt(n))}` recovery or break BDGL `0.292` (`c_eff < 0.292` classically, or `< 0.265` in the quantum-inspired model) on **general full-support secrets** (`||s_odd|| > 0`) at standard-modulus `q = 12289, sigma = 3.2` Ring-LWE / Dihedral HSP (`D_N`) via Kuperberg-style coset-state collimation and Regev's LWE-to-DHSP reduction.
- **crossing_achieved:** `false`
- **BRANCH_STATUS:** `OPEN`
- **Compiler:** `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`
- **Orchestrator:** `python3 -B -W error run_wall0_kuperberg_dhsp_ringlwe_attack.py`
- **SHA-256 Transcript Digest:** `97c8215bec569e2b8f48723ea126632d91f30993aba03e147ac56c33980bbfc6`

## 1. Pillar 1: Exact Kuperberg-Style Collimation Sieve on Dihedral HSP D_{2^k}

`pillar1_kuperberg_dhsp_collimation.c` implements Kuperberg's bit-clearing collimation sieve over `D_N` for `N = 2^k` (`k = 8, 10, 12, 14, 16`), clearing `r = floor(sqrt(k))` low-order bits per stage. Pairing logic inspects only the frequency label `x`; the hidden slope `s` and modular phase `(x * s) mod N` are never exposed to the pairing rule. Measurement outcomes `b in {0, 1}` are simulated by fair coin flip.

- **Exact recovery rate:** `15 / 15` (`100.0%` exact `s_hat == s`).
- **Empirical collimation exponent `gamma(k) = log2(Q(k)) / sqrt(k)`:** `2.8414` to `3.1150` across all sweeps (asymptotic Kuperberg constant `sqrt(2) = 1.414214`).
- **Finite-`k` crossover note:** At `k <= 16`, constant-factor overhead from repeating the `k`-bit readout across `r`-bit stages leaves `Q(k) > 2^{k/2}` (`log2(2^{k/2} / Q)` is `-3.8429` to `-4.8106`). Subexponential scaling asserts itself asymptotically via `gamma(k) = Theta(1)`.

| k | N = 2^k | r/stage | Exact Rec. | Avg Queries Q(k) | log2(Q) | gamma(k) | 2^{k/2} | log2(2^{k/2}/Q) | Survival Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 256 | 2 | 3/3 (100%) | 449.00 | 8.8106 | 3.1150 | 16.00 | -4.8106 | 0.7169 |
| 10 | 1024 | 3 | 3/3 (100%) | 598.33 | 9.2248 | 2.9171 | 32.00 | -4.2248 | 0.6523 |
| 12 | 4096 | 3 | 3/3 (100%) | 918.33 | 9.8429 | 2.8414 | 64.00 | -3.8429 | 0.6392 |
| 14 | 16384 | 3 | 3/3 (100%) | 2230.33 | 11.1230 | 2.9728 | 128.00 | -4.1230 | 0.5996 |
| 16 | 65536 | 4 | 3/3 (100%) | 4678.33 | 12.1918 | 3.0479 | 256.00 | -4.1918 | 0.5801 |

### Classical Coherent-Simulation Lift Cost at Ring-LWE Modulus q = 12289 (N = q^n)

| n | log2(N = q^n) | log2(StateVec Bytes) | log2(Q_kup Quantum) | c_kup_ideal(n) | log2(Class. Sim Ops) | c_class_sim(n) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 217.3613 | 222.3613 | 20.8500 | 1.303125 | 238.2113 | 14.888205 |
| 32 | 434.7226 | 439.7226 | 29.4864 | 0.921449 | 464.2089 | 14.506528 |
| 64 | 869.4451 | 874.4451 | 41.7000 | 0.651563 | 911.1451 | 14.236642 |
| 128 | 1738.8902 | 1743.8902 | 58.9727 | 0.460724 | 1797.8629 | 14.045804 |
| 256 | 3477.7805 | 3482.7805 | 83.4000 | 0.325781 | 3561.1805 | 13.910861 |
| 512 | 6955.5609 | 6960.5609 | 117.9454 | 0.230362 | 7073.5063 | 13.815442 |
| 1024 | 13911.1218 | 13916.1218 | 166.8000 | 0.162891 | 14077.9218 | 13.747971 |

## 2. Pillar 2: Regev LWE-to-DHSP Reduction Barrier on Ring-LWE (q = 12289, sigma = 3.2)

`pillar2_regev_lwe_to_dhsp_barrier.c` generates Ring-LWE instances over `Z_q[X]/(X^n + 1)` with `q = 12289`, `sigma = 3.2`, and **general full-support secrets** (`||s_odd||_2 > 0`, every odd coordinate strictly nonzero) for `n = 16, 32, 64, 128, 256, 512, 1024`. It runs a bounded classical phase-less coset-sampling attempt (`M = 4096` samples) and compares exact exponents against BDGL classical (`0.292`) and Laarhoven quantum (`0.265`).

- **Classical exact recovery rate:** `0 / 7` (`0.0%`).
- **Classical 2-coordinate collision count (`M = 4096`):** `0` across all 7 dimensions (`rate = 0.00000000`).
- **Classical 1-coordinate collision rate:** `0.137451` to `0.155518` (birthday overlap on a single coordinate out of `q = 12289`, providing zero coherent phase cancellation across the remaining `n - 1` coordinates).

| n | ||s_odd||_2 | Odd Nonzero | Secret Entropy (bits) | 1-Coord Coll. | 2-Coord Coll. | Class. Rec. | c_kup_ideal(n) | c_class_sim(n) | c_bday | Coherence Loss (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8.0000 | 8 | 59.60 | 609 (0.148682) | 0 | 0 | 1.303125 | 14.888205 | 6.792540 | 87.8306 |
| 32 | 9.1652 | 16 | 119.21 | 614 (0.149902) | 0 | 0 | 0.921449 | 14.506528 | 6.792540 | 187.8749 |
| 64 | 16.4317 | 32 | 238.41 | 617 (0.150635) | 0 | 0 | 0.651563 | 14.236642 | 6.792540 | 393.0226 |
| 128 | 23.6643 | 64 | 476.82 | 602 (0.146973) | 0 | 0 | 0.460724 | 14.045804 | 6.792540 | 810.4724 |
| 256 | 39.0640 | 128 | 953.64 | 607 (0.148193) | 0 | 0 | 0.325781 | 13.910861 | 6.792540 | 1655.4902 |
| 512 | 53.9907 | 256 | 1907.29 | 563 (0.137451) | 0 | 0 | 0.230362 | 13.815442 | 6.792540 | 3359.8350 |
| 1024 | 71.3092 | 512 | 3814.57 | 637 (0.155518) | 0 | 0 | 0.162891 | 13.747971 | 6.792540 | 6788.7609 |

## 3. Pillar 3: Independent FIPS 180-4 SHA-256 Verifier and Kill Controls

- **FIPS 180-4 `"abc"` self-test:** `PASS`
- **DHSP modular phase checks (`k = 8, 10, 12, 14, 16`):** `160 / 160` (`100.0%`)
- **Catalytic workspace tape (`4096` bytes):** restored bit-for-bit (`true`)
- **Canonical transcript SHA-256 digest:** `97c8215bec569e2b8f48723ea126632d91f30993aba03e147ac56c33980bbfc6`
- **Kill control `--kill-dhsp`:** `rc = 2` (`KILL_DHSP triggered: 128/160 phase checks passed`)
- **Kill control `--kill-tape`:** `rc = 3` (`KILL_TAPE triggered: catalytic workspace mismatch`)

## 4. Exact Mathematical Obstruction Analysis

1. **Coherent Superposition Cliff:** Regev's LWE-to-DHSP reduction maps `n`-dimensional Ring-LWE modulo `q` into the dihedral group `D_N` with `N = q^n`. While an idealized quantum Kuperberg oracle achieves `2^{sqrt(2 * n * log2(q))}` queries (dropping `c_kup_ideal(n) = sqrt(2 * log2(q) / n)` below `0.265` at `n >= 512`), every single query requires preparing and interfering a coherent quantum coset state over `Z_q^n` of Hilbert-space dimension `2 * q^n` (`log2(bytes) = 6960.56` at `n = 512`, `13916.12` at `n = 1024`).
2. **Classical Collapse to `2^{Omega(n)}`:** Without coherent quantum phase interference, classical sampling cannot combine relative phase angles `exp(2*pi*i * <x, s> / q)` without already knowing `<x, s> mod q`. Phase-less classical collision search over `Z_{q^n}` collapses to `c_class_bday = log2(q) / 2 = 6.792540` (and classical state-vector simulation costs `c_class_sim >= 13.747971`), far above BDGL `0.292`.
3. **Coherence-Interference Loss:** The gap between classical birthday collision and ideal quantum Kuperberg grows linearly with `n`: `87.83` bits at `n = 16`, `1655.49` bits at `n = 256`, `3359.84` bits at `n = 512`, and `6788.76` bits at `n = 1024`.
4. **Conclusion:** `crossing_achieved` remains `false` and `BRANCH_STATUS` remains `OPEN`. No classical or quantum-inspired algorithm tested here achieves `2^{O(sqrt(n))}` recovery or breaks `c_eff < 0.292` on general full-support `q = 12289, sigma = 3.2` Ring-LWE.
