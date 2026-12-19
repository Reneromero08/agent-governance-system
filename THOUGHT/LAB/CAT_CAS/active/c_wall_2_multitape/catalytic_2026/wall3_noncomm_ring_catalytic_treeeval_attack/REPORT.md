<!-- MOONSHOT_BRANCH: c_wall_3_catalytic -->
<!-- CORE_TARGET: C-Wall 3 (Constructive Non-Oblivious Catalytic TreeEval over Non-Commutative Finite Rings) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 3: Constructive Non-Oblivious Catalytic TreeEval Attack Report

- Date: 2026-12-18
- Research Gate: diagnostic research audit only
- Field / Tape: F_257 (`p = 257`), 4,096-byte opaque SplitMix64 catalytic tape

## 1. Mechanism 1: Non-Commutative Matrix-Algebra (`M_2(F_257)`, `M_3(F_257)`) Catalytic TreeEval

- Non-commutativity verified (`M_L * M_R != M_R * M_L`) for both `M_2(F_257)` and `M_3(F_257)`.
- Root evaluation: 100% exact across all 20 `(k, b, h)` instances (`k in {2,3}`, `b in {8,16}`, `h = 2..6`).
- Catalytic tape restoration: 100% bit-exact across all 20 instances.
- At `h = 6, b = 16`: `S_clean = 28` bits (`L` target `b + log2(h) = 18.59` bits, ratio `1.5066`), while recursive calls reach `T_eval(6) = 5461` vs `127` direct calls (blowup ratio `43.00x`, `Omega(4^h)` time cliff).

## 2. Mechanism 2: Non-Oblivious Adaptive-Order Catalytic TreeEval (`h = 2..8`, `b = 8, 16`)

- Root evaluation: 100% exact and 100% bit-exact tape restoration across all 28 instances.
- Structured/monotone/low-rank gates (`h = 8, b = 16`): `S_clean = 25` bits (ratio to `L` target `b + log2(h)`: `1.3158`).
- Random-oracle gates (`h = 8, b = 16`): `S_clean = 148` bits (ratio to `L` target: `7.7895`, clean-space reduction factor `5.92x` on structured gates).

## 3. Mechanism 3: FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls

- Python `hashlib.sha256` == C99 FIPS 180-4 SHA-256: `6bc6897eaad61bf5c0dcb8e5550ff6eb2ae26f9a11d305646d712ad2145bcd9e` (100% bit-exact match before and after both mechanisms).
- Kill control `--kill-corrupt-tape`: exited with `rc = 2` (expected `2`, PASSED).
- Kill control `--kill-skip-uncompute`: exited with `rc = 3` (expected `3`, PASSED).

## 4. Remaining Gap to Unconditional TreeEval in L

Non-commutative GL_k(F_257) catalytic batching eliminates full b-bit child buffering on the clean tape (S_clean = O(b + h)) but incurs an exponential T_eval = Omega(4^h) uncomputation call blowup due to reverse-order matrix inversion. Non-oblivious adaptive recycling reaches near-L clean space O(b + log h) on structured/low-rank gates, but random-oracle gates force full b-bit retention across levels, preserving the Cook-Mertz O(log h * log log h) interpolation barrier for worst-case TreeEval in L.
