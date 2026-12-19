# C-Wall 0 Attack Report: Dual-Lattice / Hybrid-BQP-Sieve on General-Secret Standard-Modulus q=12289 Ring-LWE

MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: Dual-lattice / hybrid-BQP-sieve attack on general-secret standard-modulus (q=12289, sigma=3.2) Ring-LWE
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

## 1. Explicit Crossing Target and Verdict

- **Crossing Target:** Break the BDGL `0.292` asymptotic sieve exponent (`c_eff < 0.292`) and achieve exact general-secret recovery on standard-modulus `q = 12289, sigma = 3.2` Ring-LWE (`R_q = Z_q[x]/(x^n + 1)`) for **general full-support secrets** (`||s_odd|| > 0`, NOT subfield-restricted), overcoming the `q^(1/2)` cross-term barrier.
- **Verdict:** `crossing_achieved: false` (`BRANCH_STATUS: OPEN`).
- **Summary:** Exact trace-projected dual reduction halves dimension `n -> n/2` (`c_dual = 0.146241`, `100%` recovery) strictly on subfield-restricted secrets (`s_odd = 0`). On general full-support secrets (`||s_odd|| > 0`), the cross-term floods trace projection with uniform mod-`q` noise (`cross_rms = 3352.91-3629.16`, recovery `0.0%`). Full-rank dual-FFT and hybrid dual-sieve with negacyclic orbits (`2n` signed rotations) yield only a vanishing `O(log(n)/n) -> 0` exponent shift (`Delta_c = 0.312500` at `n = 16` down to `0.010742` at `n = 1024`), leaving the asymptotic classical sieve exponent pinned at BDGL `0.292481` (and quantum oracle model pinned at `0.265304`).

## 2. Pillar 1: Dual-Lattice Short-Vector + FFT Distinguisher (`pillar1_dual_fft_distinguisher_ringlwe.c`)

Parameters: `q = 12289`, `sigma = 3.2`, `BDGL_baseline = 0.292481`, `delta = 0.99` LLL reduction on `q`-ary dual lattice `Lambda_q^perp(A_sub)`.

| n | Secret Mode | Trials | d_eff | d_dual | Dual `||y||` | GH | rho_GH | cross_rms | eps | log2(N_dual) | fft_lwe | fft_null | beta_opt | c_dual | Recovery |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | subfield_restricted | 12 | 8 | 16 | 123.9657 | 107.2954 | 1.1554 | 0.0000 | 0.958163 | 0.1233 | 0.8882 | 0.0596 | 8 | 0.146241 | 1.0000 |
| 16 | general_full_support | 12 | 16 | 16 | 120.0041 | 107.2954 | 1.1184 | 3629.1625 | 0.980780 | 0.0560 | 0.9892 | 0.0814 | 16 | 0.296100 | 0.0000 |
| 32 | subfield_restricted | 8 | 16 | 16 | 121.9023 | 107.2954 | 1.1361 | 0.0000 | 0.960755 | 0.1155 | 0.9179 | -0.0117 | 16 | 0.146241 | 1.0000 |
| 32 | general_full_support | 8 | 32 | 20 | 130.4268 | 119.9599 | 1.0873 | 3352.9073 | 0.977431 | 0.0659 | 0.9690 | -0.5665 | 16 | 0.148090 | 0.0000 |
| 64 | subfield_restricted | 4 | 32 | 20 | 132.7923 | 119.9599 | 1.1070 | 0.0000 | 0.953635 | 0.1370 | 0.9532 | 0.0806 | 32 | 0.146241 | 1.0000 |
| 64 | general_full_support | 4 | 64 | 24 | 150.5898 | 131.4095 | 1.1460 | 3625.7342 | 0.969999 | 0.0879 | 0.9965 | 0.8414 | 32 | 0.146317 | 0.0000 |

Note on `general_full_support`: the small-`n` `c_dual` figures (`0.148090` at `n=32`, `0.146317` at `n=64`) reflect finite-size `q/sigma = 3840` at non-cryptographic `n` with `beta_opt = n/2` in the simplified distinguisher model, NOT asymptotic secret recovery; exact trace-projected recovery is `0.0000` at every `n` due to `cross_rms ~ q/sqrt(12) ~ 3547.5`.

## 3. Pillar 2: Hybrid Dual-Sieve + Grover/BQP + Negacyclic-Orbit Sieve (`pillar2_hybrid_bqp_sieve_ringlwe.c`)

### 3a. Negacyclic-Orbit Batched Sieve Benchmark

| n | num_vecs | orbit_size (2n) | plain_checks | plain_reductions | orbit_checks | orbit_reductions | hit_ratio | delta_c_orbit = log2(2n)/n |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | 32 | 8128 | 660 | 8128 | 5967 | 9.0409 | 0.312500 |
| 32 | 96 | 64 | 4560 | 39 | 4560 | 1049 | 26.8974 | 0.187500 |

### 3b. Grover Amplitude-Amplification Simulation

| k_bits | search_space (N) | grover_iters | success_prob | classical_expected (N/2) | query_ratio |
|---:|---:|---:|---:|---:|---:|
| 10 | 1024 | 25 | 0.999461 | 512.0 | 20.48 |
| 12 | 4096 | 50 | 0.999945 | 2048.0 | 40.96 |

### 3c. Hybrid Dual-Sieve Splitting Dimension Sweep (General Full-Support Ternary Secrets, `q=12289, sigma=3.2`)

| n | k_guess_cl | d_lat_cl | beta_cl | c_hybrid_cl (cost/n) | c_sieve_cl (per beta) | k_guess_bqp | d_lat_bqp | beta_bqp | c_hybrid_bqp (cost/n) | c_sieve_bqp (per beta) | delta_c_orbit | beats_bdgl_asymp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 32 | 16 | 0.064702 | -0.020019 | 0 | 32 | 16 | 0.064702 | -0.047196 | 0.312500 | 0 |
| 32 | 0 | 64 | 32 | 0.109173 | 0.104981 | 1 | 63 | 31 | 0.083727 | 0.071756 | 0.187500 | 0 |
| 64 | 5 | 123 | 59 | 0.164341 | 0.173837 | 8 | 120 | 56 | 0.129521 | 0.140304 | 0.109375 | 0 |
| 128 | 14 | 242 | 114 | 0.199192 | 0.222306 | 23 | 233 | 105 | 0.158288 | 0.189114 | 0.062500 | 0 |
| 256 | 34 | 478 | 222 | 0.219705 | 0.251941 | 54 | 458 | 202 | 0.175610 | 0.220750 | 0.035156 | 0 |
| 512 | 73 | 951 | 439 | 0.231653 | 0.269702 | 117 | 907 | 395 | 0.185747 | 0.239988 | 0.019531 | 0 |
| 1024 | 153 | 1895 | 876 | 0.239666 | 0.279924 | 261 | 1787 | 830 | 0.204661 | 0.252051 | 0.010742 | 0 |

As `n` increases, `c_sieve_cl = 0.292481 - log2(2n)/beta_cl` approaches BDGL `0.292481` from below purely via the vanishing `O(log(n)/n)` orbit term, and `c_sieve_bqp = 0.265304 - log2(2n)/beta_bqp` approaches the known quantum Grover sieve baseline `0.265304`. No constant shift `Delta_c > 0` exists.

## 4. Pillar 3: Independent FIPS 180-4 SHA-256 Verifier and Kill Controls (`pillar3_dual_hybrid_sha256_verifier.c`)

- `SHA256_KAT`: `PASS` (independent sqrt/cbrt prime-derived FIPS 180-4 tables verified against `"abc"`)
- `DUAL_TRANSCRIPT`: `PASS`
- `TAPE_RESTORED`: `PASS` (`4096`-byte catalytic workspace uncomputed bit-for-bit)
- `TRANSCRIPT_SHA256`: `8ca146f11c5d816693c36e1025e4ce5c83bd6e62f56fe238840bf65f70226351`
- Kill control `--kill-dual`: exit code `2` (verified)
- Kill control `--kill-tape`: exit code `3` (verified)

## 5. Exact Mathematical Obstruction

1. **Cross-term flooding (`q^(1/2)` barrier):** On any general full-support secret with `||s_odd|| > 0`, trace projection `Tr(b) = Tr(a) s_even + Tr(e) + 2 y a_odd s_odd mod q` injects a uniform mod-`q` cross-term with RMS `~ q / sqrt(12) ~ 3547.5` (measured `3352.91-3629.16`), destroying the FFT peak and forcing `0.0%` exact trace-projected recovery.
2. **Gaussian Heuristic dual-vector floor:** Without subfield restriction, any `q`-ary dual lattice `Lambda_q^perp(A)` obeys `||y|| >= GH ~ sqrt(d / (2*pi*e)) * q^(k/d)` (empirically `rho_GH = 1.0873-1.1554`). At standard modulus `q = 12289`, the dual-FFT advantage collapses unless BKZ blocksize `beta` scales linearly with `n`.
3. **Vanishing negacyclic-orbit exponent shift:** Exploiting the `2n` signed negacyclic rotations in `Z_q[x]/(x^n + 1)` divides the sieve cost by `O(n)`. In log2 exponent terms, `Delta_c(n) = log2(2n) / n -> 0` monotonically (`0.312500` at `n=16` to `0.010742` at `n=1024`), producing zero constant asymptotic shift below BDGL `0.292481`.
4. **BQP-Grover oracle limitation:** Quadratic amplitude amplification halves the guessing exponent (`k_guess * log2(3) -> 0.5 * k_guess * log2(3)`) and shifts the sieve exponent only to the known quantum baseline `0.265304`, without overcoming the classical BDGL `0.292` barrier or removing the `q^(1/2)` cross-term obstruction.
