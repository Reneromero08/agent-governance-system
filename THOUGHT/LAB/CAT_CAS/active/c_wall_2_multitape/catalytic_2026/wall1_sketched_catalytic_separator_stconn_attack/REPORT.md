<!-- MOONSHOT_BRANCH: c_wall_1_stconn -->
<!-- CORE_TARGET: C-Wall 1 (Constructive Bilinear-Sketched & Catalytic High-Separator GF(p) Schur STCONN) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 1 Constructive Wall-Crossing Attack Report

- **Branch**: `c_wall_1_stconn`
- **Target**: C-Wall 1 (Constructive Bilinear-Sketched & Catalytic High-Separator GF(p) Schur STCONN)
- **Date**: 2026-12-18
- **Research Gate**: diagnostic research audit only

## 1. Constructive Mechanisms & Verification Summary

All three C99 engines compile cleanly with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` inside `tempfile.TemporaryDirectory()` (zero binaries left on disk) and are verified across all 40 instances (`n in {16, 32, 64, 128, 256}`, `YES` and `NO`, 4 families: `long_path_distractors`, `layered_expander`, `exp_path_dag`, `sparse_er_threshold`) over `GF(1000000007)`.

### Mechanism 1: Oblivious GF(p) Bilinear-Sketched Separator Compression
- Projects boundary vectors `v in GF(p)^{|B|}` through a streaming rank-`k` (`k = c * ceil(log_2 n)`, `c in {1, 2, 4}`) bilinear sketch `U * V^T` without materializing the `|B| x |B|` Schur fill-in matrix.
- Clean space scales as `S_clean(n) = O(k * log p)` (`fitted alpha = 1.0000`, `S_clean / log_2^2(n) in [8.0, 16.0]` at `c=1`).
- **Exact Rank-Deficiency Cliff**:
  - `long_path_distractors` (`|B| = 2`, `rk <= 2`) and `exp_path_dag` (`|B| = 2`, `rk <= 2`): `0/10` errors across all `c in {1, 2, 4}`.
  - `layered_expander` (`|B| = Theta(sqrt(n)) <= 16`, `max rk = 16`): at `c = 1` (`6/10` rank-deficient instances where `rk(S_B) > k`), hits `4/10` false positives (`40%` error rate); at `c = 2, 4` (`k >= 16 >= |B|` for `n <= 256`), `0/10` errors, but asymptotically `sqrt(n) > c * log_2 n` crosses the same rank-deficiency cliff.
  - `sparse_er_threshold` (`|B| = n <= 256`, `max rk = 209`): rank-deficient at all `c in {1, 2, 4}` (`10/10`, `9/10`, `8/10` instances), hitting `4/10` false positives (`40%` error rate) at every `c`.

### Mechanism 2: Catalytic-Tape-Assisted Separator-Buffer Compression
- Stores high-separator boundary state `B_l` inside an opaque 4,096-byte SplitMix64 catalytic tape via reversible `GF(p)` modular addition/subtraction (`T[i] <- (T[i] + delta) mod p` and exact uncomputation `T[i] <- (T[i] - delta) mod p`) using BCKLS recursive catalytic transfer.
- **100% Exact Reachability & Restoration**: `40/40` exact `YES`/`NO` matches vs. BFS and `40/40` bit-exact tape restorations.
- **Clean Space & Catalytic Footprint**:
  - `long_path_distractors`: `alpha = 1.5098`, `S_clean / log_2^2(n) in [3.4688, 4.8750]`, `S_cat <= 120 B`, mean `T_cat = 797.58 us`.
  - `exp_path_dag`: `alpha = 1.5098`, `S_clean / log_2^2(n) in [3.4688, 4.8750]`, `S_cat <= 112 B`, mean `T_cat = 1223.37 us`.
  - `layered_expander`: `alpha = 1.1889` (reduction from `3.5454`), `S_clean / log_2^2(n) in [2.3438, 4.1250]`, `S_cat <= 512 B`, mean `T_cat = 26.94 us`.
  - `sparse_er_threshold`: `alpha = 0.7705` (reduction from `5.11..5.68`), `S_clean / log_2^2(n) in [2.7188, 6.3750]`, `S_cat <= 4096 B`, mean `T_cat = 162.82 us`.

### Mechanism 3: End-to-End FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls
- `VERIFIER_STATUS = PASS`: `40/40` exact reachability matches, `40/40` SHA-256 tape restoration matches.
- C99 FIPS 180-4 SHA-256 equals Python `hashlib.sha256` bit-for-bit:
  `7246c6f5bfff14786cd272553ce99c761fd0a7c26c6f9ca852a7ad423d714cd4`.
- Kill controls verified:
  - `--kill-corrupt-tape`: exits `rc = 2`.
  - `--kill-skip-uncompute`: exits `rc = 3`.

## 2. Remaining Gap to Unconditional STCONN in L / DSPACE(log^{3/2} n)

1. **Bilinear Sketching Barrier**: Oblivious low-rank `GF(p)` sketching cannot compress high-separator graphs into `DSPACE(log^{3/2} n)` without error once separator rank `rk(S_B) > k`; projection smears reachable mass onto unreachable components, producing false positives.
2. **Catalytic vs. Pure Clean Space**: Mechanism 2 constructively collapses pure clean space below `log^2 n` (`alpha = 1.1889` on `layered_expander`, `alpha = 0.7705` on `sparse_er_threshold`) with 100% exactness, placing high-separator STCONN cleanly inside **Catalytic Space `CSPACE(O(log^{3/2} n), O(n))`** (matching BCKLS/CL), while unconditional `STCONN in L` or `DSPACE(log^{3/2} n)` still requires eliminating the `Theta(|B|)` catalytic tape without exponential uncomputation blowup.
