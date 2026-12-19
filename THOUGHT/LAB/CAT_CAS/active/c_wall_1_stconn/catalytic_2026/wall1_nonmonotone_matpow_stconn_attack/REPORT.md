MOONSHOT_BRANCH: c_wall_1_stconn
CORE_TARGET: Break Savitch's O(log^2 n) pure-clean-space barrier (alpha < 2.0) on Theta(n)-depth acyclic condensation DAGs and general directed YES/NO instances without catalytic tape via non-monotone algebraic matrix-powering compression.
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 1 Attack Report: Non-Monotone / Spectral-Gap-Free Catalytic-Free Directed STCONN via Algebraic Matrix-Powering Compression

## Explicit Crossing Target and Verdict

- **Crossing Target:** Break Savitch's `O(log^2 n)` pure-clean-space barrier (`alpha < 2.0`) on `Theta(n)`-depth acyclic condensation DAGs and general directed `YES`/`NO` instances **without catalytic tape**.
- **Verdict:** `"crossing_achieved": false` (`BRANCH_STATUS: OPEN`).
- **Reason:** Non-monotone algebraic matrix-powering over `F_p` (`p = 2^31 - 1` or minimal Schwartz-Zippel `p = Theta(n)`) achieves 40/40 exact BFS parity, but fails to reduce pure-clean-space complexity below `Theta(log^2 n)` asymptotically on `Theta(n)`-depth acyclic DAGs without catalytic tape.

## Experimental Protocol

All three C99 pillars were compiled with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` into a temporary directory (zero binaries retained on disk) and orchestrated via `python3 -B -W error run_wall1_nonmonotone_matpow_stconn_attack.py`.

- **Instance Suite:** 40 directed graphs across `n in {16, 32, 64, 128, 256}`, 4 families (`exp_path_dag`, `layered_expander`, `sparse_er_threshold`, `long_path_distractors`), both `YES` and `NO` labels.
- **Exactness and Verification:** 40/40 exact BFS parity across Pillar 1 and Pillar 3; 2/2 direct recursive Savitch matrix-powering smoke verification at `n = 16` (`exp_path_dag`); cross-language FIPS 180-4 SHA-256 transcript digest match between C99 and Python stdlib.
- **Transcript SHA-256:** `9c55af08f86674430677fc1810e559806a3f39e1231b9d3a870f39a26b43048d`
- **Catalytic Tape SHA-256 (zero mutation):** `a3a0821a18ce712c1b13b3ce314e0d71e599c7386b58667437db6403e3dbc811`
- **Kill Controls:** `--kill-reach` returned `rc=2` (`KILL_REACH_TRIGGERED total=40 matches=39`); `--kill-tape` returned `rc=3` (`KILL_TAPE_TRIGGERED`).

## Pillar 1: Non-Monotone Algebraic Matrix-Powering STCONN

For each instance, edges receive independent nonzero random weights in `F_p` (`p = 2^31 - 1`), and reachability is tested via `e_s^T (I + B)^{n-1} e_t mod p`. Clean-space bits per recursion frame are modeled exactly as `3 * ceil(log2 n) + 2 * b_p + 1` (vertex triple `(u, v, w)`, two field registers `(acc, left)`, and 1 phase bit), multiplied by recursion depth `L = ceil(log2 n)`.

| n | m (`exp_path_dag` YES) | `minpoly_deg` | `S_clean_sz` (bits) | `S_clean_fixed` (bits) | `S_clean_bm` (bits) | `S_clean_sz / log2^2(n)` |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 19 | 16 | 92 | 300 | 160 | 5.7500 |
| 32 | 39 | 32 | 140 | 390 | 384 | 5.6000 |
| 64 | 79 | 64 | 198 | 486 | 896 | 5.5000 |
| 128 | 159 | 128 | 266 | 588 | 2048 | 5.4286 |
| 256 | 319 | 256 | 344 | 696 | 4608 | 5.3750 |

- **OLS / Secant Scaling Exponents (vs. `log2(n)`):**
  - Minimal Schwartz-Zippel `S_clean_sz(n) = L*(5L + 3) = 5*L^2 + 3*L`: OLS `alpha = 1.902747`, secant `alpha(128 -> 256) = 1.925730`.
  - Fixed 31-bit field `S_clean_fixed(n) = L*(3L + 63)`: OLS `alpha = 1.213563`, secant `alpha(128 -> 256) = 1.262795`.
  - Berlekamp-Massey / Krylov-Wiedemann `S_clean_bm(n) = 2 * deg(minpoly) * ceil(log2(2n))`: OLS `alpha = 4.829708`, secant `alpha(128 -> 256) = 6.072956`.

**Finite-size caveat (no false crossing):** The measured slopes `1.9027` (`S_clean_sz`) and `1.2136` (`S_clean_fixed`) are strictly finite-size artifacts of the lower-order additive terms `+3L` and `+63L`. Analytically, `d log(5L^2 + 3L) / d log L = 2 - 3 / (5L + 3) -> 2.0` from below as `n -> infinity`, while `S_clean_sz(n) / log2^2(n) = 5 + 3/L -> 5.0` (never `0`).

## Pillar 2: DAG Depth-Compression / Nilpotency / Hankel-Rank Barrier

Direct computation of exact DAG nilpotency index `nil_idx`, exact `F_p` Hankel matrix rank `rank(H_n)`, Krylov subspace dimension, and minimal-polynomial degree `deg(minpoly)` contrasts `Theta(n)`-depth acyclic DAGs against shallow `layered_expander` DAGs.

| Family | n | `nil_idx` | `hankel_rank` | `krylov_dim` | `minpoly_deg` | `S_bm` (bits) | `S_rec` (bits) | `Savitch` (bits) | `S_rec / Savitch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `jordan_block_dag` | 16 | 16 | 16 | 16 | 16 | 160 | 92 | 92 | 1.0000 |
| `exp_path_dag_yes` | 16 | 16 | 16 | 16 | 16 | 160 | 92 | 92 | 1.0000 |
| `exp_path_dag_no` | 16 | 15 | 15 | 15 | 15 | 150 | 92 | 92 | 1.0000 |
| `layered_expander_yes` | 16 | 4 | 4 | 4 | 4 | 40 | 46 | 92 | 0.5000 |
| `jordan_block_dag` | 32 | 32 | 32 | 32 | 32 | 384 | 140 | 140 | 1.0000 |
| `exp_path_dag_yes` | 32 | 32 | 32 | 32 | 32 | 384 | 140 | 140 | 1.0000 |
| `exp_path_dag_no` | 32 | 31 | 31 | 31 | 31 | 372 | 140 | 140 | 1.0000 |
| `layered_expander_yes` | 32 | 4 | 4 | 4 | 4 | 48 | 56 | 140 | 0.4000 |
| `jordan_block_dag` | 64 | 64 | 64 | 64 | 64 | 896 | 198 | 198 | 1.0000 |
| `exp_path_dag_yes` | 64 | 64 | 64 | 64 | 64 | 896 | 198 | 198 | 1.0000 |
| `exp_path_dag_no` | 64 | 63 | 63 | 63 | 63 | 882 | 198 | 198 | 1.0000 |
| `layered_expander_yes` | 64 | 8 | 8 | 8 | 8 | 112 | 99 | 198 | 0.5000 |
| `jordan_block_dag` | 128 | 128 | 128 | 128 | 128 | 2048 | 266 | 266 | 1.0000 |
| `exp_path_dag_yes` | 128 | 128 | 128 | 128 | 128 | 2048 | 266 | 266 | 1.0000 |
| `exp_path_dag_no` | 128 | 127 | 127 | 127 | 127 | 2032 | 266 | 266 | 1.0000 |
| `layered_expander_yes` | 128 | 8 | 8 | 8 | 8 | 128 | 114 | 266 | 0.4286 |
| `jordan_block_dag` | 256 | 256 | 256 | 256 | 256 | 4608 | 344 | 344 | 1.0000 |
| `exp_path_dag_yes` | 256 | 256 | 256 | 256 | 256 | 4608 | 344 | 344 | 1.0000 |
| `exp_path_dag_no` | 256 | 255 | 255 | 255 | 255 | 4590 | 344 | 344 | 1.0000 |
| `layered_expander_yes` | 256 | 16 | 16 | 16 | 16 | 288 | 172 | 344 | 0.5000 |

- `jordan_all_full_rank = 1` across all 5 sizes (`n = 16, 32, 64, 128, 256`).
- Berlekamp-Massey / Krylov state scaling vs. `n`: OLS exponent `1.211103`, secant exponent `(128 -> 256) = 1.169925` (`Omega(n log n)` bits).

## Pinned Mathematical Obstruction

Non-monotone cancellation over `F_p` removes the need for a spectral gap or monotonicity, but it does **not** compress the nilpotent depth of a `Theta(n)`-depth acyclic condensation DAG without catalytic tape:

1. **Krylov-Wiedemann / Minimal-Polynomial Obstruction:** For a nilpotent Jordan block `J_n` (and `exp_path_dag_yes` / `exp_path_dag_no`), `A^k != 0` for all `k < nil_idx`, with `nil_idx = n` (or `n - 1` for the isolated-target `NO` variant), `rank(H_n) = nil_idx`, `dim(Krylov) = nil_idx`, and `deg(minpoly(A)) = nil_idx`. Any black-box Krylov-Wiedemann or Berlekamp-Massey algorithm that stores the minimal polynomial / recurrence state in clean space requires `Omega(n log n)` bits -- exponentially larger than Savitch's `O(log^2 n)`.
2. **Repeated-Squaring Stack Obstruction:** Evaluating `(I + B)^{n-1}[s][t] mod p` recursively without storing intermediate vectors avoids the `Omega(n log n)` state cost, but retains `Theta(log n)` recursion depth with `Theta(log n)`-bit vertex indices and Schwartz-Zippel field registers per stack frame. Thus `S_clean(n) = Theta(log^2 n)` (`S_clean_sz / log2^2(n) -> 5.0`, ratio `1.0000` relative to Savitch on all `Theta(n)`-depth DAGs).
3. **Contrast on Shallow DAGs:** On `layered_expander_yes` (depth `L << n`), `nil_idx = L`, giving a constant-factor depth reduction (`S_rec / Savitch = 0.4000` to `0.5000`), confirming that the barrier specifically pins `Theta(n)`-depth acyclic chains.
