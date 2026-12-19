<!-- MOONSHOT_BRANCH: c_wall_0_dihedral -->
<!-- CORE_TARGET: C-Wall 0 (Constructive Ring-LWE Automorphism-Orbit Sieving & Subgroup-Coset Collimation) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 0 Constructive Attack Report: Ring-LWE Automorphism-Orbit Sieving & Subgroup-Coset Collimation

- **Date:** 2026-12-18
- **Research Gate:** diagnostic research audit only
- **Branch:** `c_wall_0_dihedral` (`BRANCH_STATUS: OPEN`)

## 1. Mechanism 1: Ring-LWE Negacyclic Orbit-Compressed Dual Sieve (`pillar1_ringlwe_orbit_rotation_sieve.c`)

Implemented a C99 negacyclic ideal-lattice (`Z[x]/(x^n + 1)`, `q = 12289`) orbit-compressed dual sieve across `n = 16, 32, 64` (10 trials per dimension, 30 trials total) using length-`2n` radix-2 FFT negacyclic cross-correlation to evaluate all `n` rotations per orbit pair simultaneously.

| `n` | `L_raw` | `L_orbit` | List Ratio | `c_raw` | `c_orbit` | `delta_c = log2(n)/n` | Op Reduction Ratio | Orbit Exact Recovery |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 16 | 16.00x | 0.500000 | 0.250000 | 0.250000 | 18.13x | 10/10 |
| 32 | 1024 | 32 | 32.00x | 0.312500 | 0.156250 | 0.156250 | 58.67x | 10/10 |
| 64 | 4096 | 64 | 64.00x | 0.187500 | 0.093750 | 0.093750 | 198.10x | 10/10 |

- **Exact Recovery:** 30/30 (100%) exact planted Ring-LWE secret recovery across `n = 16, 32, 64`.
- **Asymptotic Verdict:** Negacyclic rotation orbits deliver a genuine polynomial `O(n)` list-size reduction factor (`L_raw / L_orbit = n`) and an `O(n^2 / log n)` pairwise operation reduction ratio (`18.13x` to `198.10x`) via FFT correlation. However, the exponent shift `delta_c = c_raw - c_orbit = log2(n) / n` decays to `0` as `n -> infinity`, confirming that negacyclic rotation orbits alone do not produce a constant asymptotic exponential shift below BDGL (`0.292`).

## 2. Mechanism 2: Non-Abelian Subgroup-Coset Multi-Stage Collimation (`pillar2_subgroup_coset_collimation.c`)

Implemented a C99 subgroup-coset tower collimation engine for `D_N` (`N = 2^m`, `m = 10, 12, 14, 16`, 10 trials each = 40 instances total) exploiting subgroup towers `H_0 < H_1 < ... < H_r = Z_N` with adaptive bit-strides `k_j ~ floor(sqrt(m))` and both same-coset (`x1 - x2`) and inverse-coset (`x1 + x2`) pairing.

| `m` | `N = 2^m` | Exact Recovery | Avg `Q(m)` (Full `m`-bit) | Avg `Q1(m)` (LSB) | Avg Peak `M(m)` | `gamma_coset(m)` | `gamma_lsb(m)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1024 | 10/10 | 177.80 | 44.40 | 8.20 | 2.363522 | 1.730553 |
| 12 | 4096 | 10/10 | 360.10 | 93.60 | 10.70 | 2.451503 | 1.890371 |
| 14 | 16384 | 10/10 | 631.10 | 169.20 | 13.00 | 2.485991 | 1.978424 |
| 16 | 65536 | 10/10 | 1062.30 | 210.90 | 18.00 | 2.513244 | 1.930104 |

- **Exact Recovery:** 40/40 (100%) exact hidden-shift recovery across `m = 10, 12, 14, 16`.
- **Constant Reduction:** Full-recovery `gamma_coset(m)` improved from `2.6462..3.4094` down to `2.3635..2.5132` (and `1.7306..1.9784` for single-bit LSB), while remaining strictly above Kuperberg's asymptotic `sqrt(2) = 1.414214`.

## 3. Mechanism 3: FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls (`pillar3_ringlwe_orbit_sha256_verifier.c`)

- Executed both Mechanism 1 (`n = 32`, 5/5 exact) and Mechanism 2 (`m = 12`, 5/5 exact) atop an opaque 4,096-byte SplitMix64 catalytic tape.
- **Bit-Exact SHA-256 Verification:** C99 FIPS 180-4 `sha256_before` and `sha256_after` matched Python `hashlib.sha256` bit-for-bit (`rc = 0`).
- **Mandatory Kill Controls:**
  - `--kill-corrupt-tape`: exited with `rc = 2`.
  - `--kill-skip-uncompute`: exited with `rc = 3`.

## 4. Remaining Gap to Break C-Wall 0

1. **Ideal-Lattice Sieving:** Negacyclic rotation orbits give an `O(n)` list-size factor (`delta_c = log2(n)/n -> 0`), leaving the asymptotic exponential barrier (`BDGL = 0.292` / quantum `0.265`) intact. Breaking C-Wall 0 via algebraic structure requires an exponential-factor reduction (e.g., exploiting full cyclotomic unit-group / Stickelberger ideal-class structure or a quantum polynomial-time reduction).
2. **Dihedral HSP Collimation:** Subgroup-coset towers tighten the finite-`m` subexponential constant (`gamma_coset = 2.3635..2.5132` vs. `sqrt(2) = 1.4142`), but the complexity remains subexponential `2^(O(sqrt(m)))` rather than `poly(m)`.
