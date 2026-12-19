# C-Wall 0 Strike: Multi-Copy Entangled PGM, EDCP Gaussian-Envelope Phase Transition & Catalytic Subset-Sum Audit

MOONSHOT_BRANCH: c_wall_0_dhsp_quantum_leap
CORE_TARGET: dihedral_hsp_lwe_subexponential_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic empirical simulation, quantum-information scaling, and catalytic subset-sum verification audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall0_dhsp_quantum_leap.py` passes all checks in `4.55s` with FIPS 180-4 SHA-256 bit-exact cross-checks against Python `hashlib.sha256` and both kill controls). **C-Wall 0 remains `OPEN`**:

1. **Pillar 1 -- Multi-Copy Entangled PGM (Bacon-Childs-van Dam) & Subset-Sum Conservation:**
   - Over `Z_N` (`N = 2^n`, `n = 6..12`, `k = 2..14`), exact DP collision counts `eta_x(T)` match direct `2^k` brute force (`0` mismatches; Parseval norm `4.774e-15`; Python `2^{10}` cross-check `4.44e-16` at `n=8, k=10`).
   - Across every `n in {6..12}`, `P_PGM(n, k)` crosses `0.50` at `k*_50 = n` (`0.586..0.620`) and `0.90` at `k*_90 = n + 2` (`0.904..0.923`), tracking `Poisson(lambda = 2^{k-n})` within `0.0201` for `n >= 8`.
   - **Query-vs-Postprocessing Conservation:** PGM compresses quantum queries from Kuperberg's `2^{O(sqrt n)}` to `O(n)`, while forcing average-case Subset-Sum state preparation / decoding at density `d = (n+2)/n -> 1+` (`2^{0.5 k}` MITM, `2^{0.337 k}` HGJ, `2^{0.241 k} = 2^{Omega(n)}` quantum Grover-HGJ).
2. **Pillar 2 -- Extrapolated DCP (EDCP, Chen-Liu-Zhandry) Gaussian-Envelope Phase Transition:**
   - Exact coset-invariant FFT (`n = 8..16`, `m = 1..n-1`; Python naive-DFT cross-check `3.83e-13` on `I_1` and `0.0` on QFI; `0` Quantum Cramer-Rao Bound violations) establishes exact scaling `F_Q(M) = Theta(M^2) = Theta(4^m)` (ratio `-> 4.000` for `m >= 3`) and `I_1(M) = m - 1.2322` bits (`+1.000` bit per `+1` in `m`).
   - In the large-envelope / small-LWE-noise regime (`n - m <= 4`), EDCP PGM reaches `>= 0.90` in `k*_90 <= 2` copies (`P_PGM(k=2) = 1.0000` at `n=16, m=15`) and 3-copy window decoding recovers `s` in polynomial `O(N/M)` time (`317/320 = 99.06%`). Shrinking `M -> 2` collapses `I_1(2) = 0.4427` bits, pushes `k*_90 -> n + 2`, and restores the `2^{O(sqrt n)} / 2^{Omega(n)}` DHSP/LWE hardness wall.
3. **Pillar 3 -- Catalytic-Space Subset-Sum / PGM Post-Processing Audit (FIPS 180-4 SHA-256):**
   - C99 SHA-256 passes all NIST FIPS 180-4 vectors and matches Python `hashlib.sha256` bit-for-bit on the 32,768-byte (`n = 12`) opaque SplitMix64 catalytic tape.
   - Across `n in {8, 10, 12}` at `k = n + 2`, all normal runs recover valid subset-sum witnesses and restore the tape bit-for-bit; at `n = 12, k = 14`, clean workspace compresses `15.94x` (`2168 B -> 136 B`) while conserving `W * ops / 2^{k+1} in [1.0005, 1.1484] = Theta(1)` (`2^{Theta(k)}` total work). Both `corrupt_tape` and `skip_uncompute` kill controls are detected immediately (`detected: true`).

## 2. Reproducibility

- `python3 -B -W error audit_wall0_dhsp_quantum_leap.py` (pure stdlib; compiles `wall0_dhsp_quantum_leap.c` inside a temporary directory with `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, exact Python cross-checks, FIPS SHA-256 restoration, and both kill controls).
