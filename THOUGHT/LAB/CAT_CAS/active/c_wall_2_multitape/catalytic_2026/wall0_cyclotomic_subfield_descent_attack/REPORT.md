<!-- MOONSHOT_BRANCH: c_wall_0_dihedral -->
<!-- CORE_TARGET: C-Wall 0 (Constructive Cyclotomic Subfield-Norm Descent & Multi-Coset Interference Collimation) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 0 Constructive Wall-Crossing Mechanism Report

- **Date:** 2026-12-18
- **Research Gate:** diagnostic research audit only
- **Branch:** `c_wall_0_dihedral`
- **Target:** C-Wall 0 (Cyclotomic Subfield-Norm Descent & Multi-Coset Interference Collimation)

## 1. Mechanism 1: Cyclotomic Subfield-Norm & Relative-Norm Ideal-Lattice Descent

Implemented in `pillar1_cyclotomic_subfield_norm_descent.c` over power-of-two cyclotomic rings `R_n = Z[x]/(x^n + 1) -> R_{n/2} -> R_{n/4}` (`n = 16, 32, 64`) using the exact relative norm `N_{K/K'}(a(x)) = a(x) * a(-x)`. All odd-degree coefficients vanish identically, and `N(f) * N(h) = N(g) mod q` holds in 100% of trials (`12/12` per regime and dimension).

| `n` | Regime (`q`, `sigma`) | Exact Norm Checks | Subfield LLL Recovery | Blowup `||N(e)||/||e||` (d1 / d2) | `rho_GH` (d1) | `c_full` | `c_sub` |
|---|---|---|---|---|---|---|---|
| 16 | Overstretched (`167772161`, `1.0`) | 12/12 | 7/12 (58.33%) | 4.1553 / 45.4229 | 0.001809 | 0.292 | 0.146 |
| 16 | Standard (`12289`, `3.2`) | 12/12 | 3/12 (25.00%) | 11.2324 / 1462.0900 | 1.908681 | 0.292 | 0.292 |
| 32 | Overstretched (`167772161`, `1.0`) | 12/12 | 10/12 (83.33%) | 5.8509 / 197.4135 | 0.002869 | 0.292 | 0.146 |
| 32 | Standard (`12289`, `3.2`) | 12/12 | 0/12 (0.00%) | 17.3172 / 3872.8876 | 2.727668 | 0.292 | 0.292 |
| 64 | Overstretched (`167772161`, `1.0`) | 12/12 | 2/12 (16.67%, d2 LLL) | 8.0471 / 487.1761 | 0.003949 | 0.292 | 0.292 |
| 64 | Standard (`12289`, `3.2`) | 12/12 | 0/12 (0.00%) | 25.4778 / 12326.9871 | 4.519524 | 0.292 | 0.292 |

### Exact Modulus/Noise Threshold

Equating the depth-1 projected norm `||(N(f), N(g))||_2 ~ sqrt(2) * sigma^2 * n` to the subfield Gaussian Heuristic `GH(L_{N(h)}) = sqrt(n / (2 * pi * e)) * sqrt(q)` yields:

`q_thresh(n, sigma) = 4 * pi * e * sigma^4 * n`

- At `n = 16, sigma = 3.2`: `q_thresh = 57,309.19` (`> 12289`)
- At `n = 32, sigma = 3.2`: `q_thresh = 114,618.37` (`> 12289`)
- At `n = 64, sigma = 3.2`: `q_thresh = 229,236.75` (`> 12289`)
- At `n = 64, sigma = 1.0`: `q_thresh = 2,186.17` (`<< 167772161`)

In the overstretched regime (`q >> q_thresh`), `rho_GH << 1` and depth-1 subfield descent cuts the lattice dimension in half, yielding a genuine exponential-factor reduction (`c_sub = 0.146` vs. BDGL `0.292`). At standard cryptographic modulus `q = 12289` (`sigma = 3.2`), relative-norm noise squares and blows up by `11.2x..25.5x` at depth 1 (`1462x..12327x` at depth 2), pushing `rho_GH` to `1.91..4.52 > 1` and saturating `q`.

## 2. Mechanism 2: Multi-Coset Interference Collimation (`D_{2^m}`)

Implemented in `pillar2_multicoset_interference_collimation.c` for `m = 10, 12, 14, 16` (10 instances each = 40 instances total) using `k = 3` and `k = 4` coherent interference cancellations across nested coset towers while strictly enforcing no-cloning.

| `m` | Exact Recovery (`k=3` / `k=4`) | `avg Q(m)` (`k=3` / `k=4`) | `avg M(m)` states (`k=3` / `k=4`) | `gamma_interf(m)` (`k=3` / `k=4`) |
|---|---|---|---|---|
| 10 | 10/10 / 10/10 | 178.10 / 225.30 | 14.70 / 11.90 | 2.364291 / 2.471542 |
| 12 | 10/10 / 10/10 | 419.90 / 469.00 | 20.20 / 15.40 | 2.515487 / 2.561543 |
| 14 | 10/10 / 10/10 | 569.80 / 810.90 | 23.70 / 17.20 | 2.446593 / 2.582647 |
| 16 | 10/10 / 10/10 | 736.70 / 1442.40 | 23.40 / 18.50 | 2.381233 / 2.623564 |

- **Exact recovery:** `40/40` (100%) for both `k = 3` and `k = 4`.
- **Constant comparison:** `k = 3` achieves `gamma_interf(m) = 2.3643..2.5155` (tracking the lower edge of prior `2.3635..2.5132` with `14.7..23.7` peak states), while `k = 4` reduces peak memory (`11.9..18.5` states) at higher query overhead (`2.4715..2.6236`). Both remain above Kuperberg's asymptotic `sqrt(2) = 1.414214`.

## 3. Mechanism 3: FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls

Implemented in `pillar3_cyclotomic_descent_sha256_verifier.c` atop a deterministic 4,096-byte SplitMix64 catalytic tape:

- **Bit-exact SHA-256 match (C99 = Python `hashlib.sha256`):** `5267fa65dc9338ec216844481d841ef4a1e1dbb7589dc5d830e20224bdb0ef7b`
- **Normal run (`rc=0`):** `mech1_exact_ok = true`, `mech2_exact_ok = true`, `tape_restored = true`, `status = PASS`
- **Kill control 1 (`--kill-corrupt-tape`, `rc=2`):** `tape_restored = false`, `status = KILL_CORRUPT_TAPE_DETECTED`
- **Kill control 2 (`--kill-skip-uncompute`, `rc=3`):** `tape_restored = false`, `status = KILL_SKIP_UNCOMPUTE_DETECTED`

## 4. Remaining Gap to Breaking C-Wall 0

1. **Standard-modulus ideal-lattice barrier:** Subfield-norm descent crosses BDGL (`0.292 -> 0.146`) only when `q > 4 * pi * e * sigma^4 * n` (overstretched NTRU). Breaking standard Ring-LWE/NTRU (`q = 12289, sigma = 3.2`) requires a non-norm projection that avoids quadratic noise blowup (`sigma -> sigma^2 * sqrt(n)`) and uniform cross-terms.
2. **Dihedral subexponential barrier:** Multi-coset `k`-way collimation achieves 100% exact shift recovery with low classical memory (`11.9..23.7` states) but remains subexponential (`gamma_interf = 2.364..2.624` vs. Kuperberg `1.4142`) rather than polynomial in `m`.
