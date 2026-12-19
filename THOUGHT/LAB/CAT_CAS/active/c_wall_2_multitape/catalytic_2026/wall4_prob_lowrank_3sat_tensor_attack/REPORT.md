<!-- MOONSHOT_BRANCH: c_wall_4_weak_eth -->
<!-- CORE_TARGET: C-Wall 4 (Constructive Probabilistic Low-Rank 3-SAT Tensor Contraction) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 4 Constructive Attack Report: Probabilistic Low-Rank 3-SAT Tensor Contraction

- **Date:** 2026-12-18
- **Research Gate:** diagnostic research audit only
- **Branch:** `c_wall_4_weak_eth`
- **Compiler:** `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`

## 1. Constructive Summary

Three C99 engines were compiled cleanly inside a temporary directory and verified via pure Python stdlib (`python3 -B -W error`) with zero leftover binaries:

1. **Mechanism 1 (`pillar1_rs_prob_3sat_tensor_contraction.c`):** Razborov-Smolensky probabilistic clause-subset compression over `GF(65521)` coupled to an output-free `n/3`-split tensor contraction + Schwartz-Zippel zero-tester + `O(n)` binary-search witness extraction + exact 3-SAT verifier across `n = 15, 18, 21, 24` (`m/n = 2.0` sparse and `m/n = 4.26` critical).
2. **Mechanism 2 (`pillar2_clause_hash_tensor_pruning_3sat.c`):** Clause-subset hashing + bounded-bond-dimension (`chi <= 4096`) tensor pruning 3-SAT solver with **32/32 (100%) exact SAT/UNSAT parity** vs. complete DPLL across sparse and critical instances.
3. **Mechanism 3 (`pillar3_prob_lowrank_3sat_sha256_verifier.c`):** End-to-end FIPS 180-4 SHA-256 catalytic tape verifier (4,096-byte SplitMix64 tape) executing both Mechanism 1 and Mechanism 2 atop XOR-borrowed tape memory with **100% bit-exact SHA-256 parity** vs. Python `hashlib.sha256` (`ee7660ba1a90b00476be53c64db547f321e16e4a3bb82a7800e9b712cc518ab4`) and both kill controls verified (`--kill-corrupt-tape` -> `rc=2`, `--kill-skip-uncompute` -> `rc=3`).

## 2. Quantitative Results vs. 2^n, DPLL, and PPSZ (1.307^n)

### Mechanism 1: False-Positive / Degree-Amplification Wall (Critical `m/n = 4.26`)

| n | m | r | Rank M(r) | SAT Recovery | FP Trial Rate | FN Trial Rate | `b_eff` (RS) | `b_eff` (DPLL) | Ratio vs. `2^n` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 64 | 4 | 16 | 0.00 | 1.00 | 0.00 | 2.2057 | 1.6184 | 0.23x |
| 15 | 64 | 8 | 256 | 0.00 | 1.00 | 0.00 | 2.6057 | 1.6184 | 0.02x |
| 18 | 77 | 4 | 16 | 0.00 | 1.00 | 0.00 | 2.0255 | 1.5225 | 0.80x |
| 18 | 77 | 8 | 256 | 0.00 | 1.00 | 0.00 | 2.3192 | 1.5225 | 0.07x |
| 21 | 89 | 4 | 16 | 0.00 | 1.00 | 0.00 | 1.9001 | 1.4947 | 2.93x |
| 21 | 89 | 8 | 256 | 0.00 | 1.00 | 0.00 | 2.1412 | 1.4947 | 0.24x |
| 24 | 102 | 4 | 16 | 0.00 | 1.00 | 0.00 | 1.8116 | 1.3941 | 10.74x |
| 24 | 102 | 8 | 256 | 0.00 | 1.00 | 0.00 | 2.0108 | 1.3941 | 0.88x |

- **Exact Wall Pinned:** Output-free `n/3`-split contraction eliminates `2^n` table materialization (`10.74x` reduction vs. `2^n` at `n=24, r=4`), with `0.00` false negatives on planted-SAT instances. However, at bounded rank (`r <= 8, M(r) <= 256`), expected false-positive assignments scale as `2^n * (7/8)^r`, driving `fp_trial_rate = 1.00` and `sat_recovery_rate = 0.00` on critical 3-SAT. Suppressing false positives to `O(1)` requires `r >= n / log2(8/7) ~ 5.19n` clauses, forcing rank `M(r) = 2^r = 2^(Omega(n))` (or degree-amplification explosion `(m+1)^(r(p-1))` under Fermat `GF(p)` indicators).

### Mechanism 2: Cross-Block Expander Survival Wall (100% DPLL Parity)

| Regime | n | m | Parity | `chi_peak` | Cross-Clause Frac | `surv_A` | `surv_AB` | `b_eff` (P2) | `b_eff` (DPLL) | Ratio vs. `2^n` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse | 15 | 30 | 4/4 | 454 | 0.925 | 0.875 | 0.3452 | 1.7445 | 1.4954 | 7.77x |
| sparse | 18 | 36 | 4/4 | 1964 | 0.917 | 0.883 | 0.3293 | 1.7186 | 1.4223 | 15.33x |
| sparse | 21 | 42 | 4/4 | 4096 | 0.934 | 0.938 | 0.2386 | 1.6968 | 1.3904 | 31.59x |
| sparse | 24 | 48 | 4/4 | 4096 | 0.922 | 0.803 | 0.0625 | 1.6401 | 1.3383 | 116.84x |
| critical | 15 | 64 | 4/4 | 212 | 0.934 | 0.938 | 0.1616 | 1.8146 | 1.6779 | 4.30x |
| critical | 18 | 77 | 4/4 | 878 | 0.948 | 0.852 | 0.1055 | 1.7627 | 1.5396 | 9.71x |
| critical | 21 | 89 | 4/4 | 606 | 0.907 | 0.547 | 0.0298 | 1.6826 | 1.4508 | 37.65x |
| critical | 24 | 102 | 4/4 | 2571 | 0.912 | 0.779 | 0.0171 | 1.6892 | 1.3861 | 57.58x |

- **Exact Wall Pinned:** Mechanism 2 achieves `57.58x` reduction vs. `2^n` at critical `n=24` (`116.84x` at sparse `n=24`) with 100% exact DPLL parity and bounded active chunk bond dimension `chi <= 4096`. However, `90.7%-94.8%` of clauses cross the 3-way partition, keeping `b_eff(24) = 1.6892` above both DPLL (`1.3861`) and PPSZ (`1.3070`), and far above Weak ETH (`b_eff -> 1.0`).

## 3. Remaining Gap to Breaking Weak ETH

Breaking Weak ETH (`2^(o(n))` for 3-SAT) requires a sub-exponential (`2^(o(n))`) low-rank representation of the full `m`-clause conjunction `prod_{c=1}^m (1 - C_c(x))` on expander-like critical 3-SAT instances without either:
1. Exponential false-positive survival `2^n * (7/8)^r` (Mechanism 1), or
2. Exponential cross-block candidate survival across any balanced variable cut (Mechanism 2).
