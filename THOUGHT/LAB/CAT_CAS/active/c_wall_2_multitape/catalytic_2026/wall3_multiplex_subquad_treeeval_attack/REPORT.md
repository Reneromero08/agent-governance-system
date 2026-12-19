MOONSHOT_BRANCH: c_wall_2_multitape
CORE_TARGET: C-Wall 3 (General Random-Oracle TreeEval via Catalytic Register Multiplexing & Sub-Quadratic Polynomial Interpolation)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 3 Attack Report: General Random-Oracle TreeEval via Catalytic Register Multiplexing & Sub-Quadratic Polynomial Interpolation

## Explicit Crossing Target & Verdict

- **Crossing Target:** Break Cook-Mertz's `O(log h * log log h)` clean-space overhead toward `S_clean = O(b + h)` in polynomial time `O(d^h)` on **general random-oracle gate tables** (NOT Frobenius-affine or structured), with exact root parity and 100% catalytic tape restoration.
- **Verdict:** `"crossing_achieved": false`
- **Branch Status:** `BRANCH_STATUS: OPEN`
- **Compiler:** `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`
- **Date:** 2026-12-18

## Pinned Mathematical Obstruction

Two orthogonal barriers block any crossing of `S_clean = O(b + h)` in `O(d^h)` time on general random-oracle `d`-ary `TreeEval` (`g_u: {0,1}^{d*b} -> {0,1}^b`):

1. **Uncomputation Call-Tree Cliff (`Omega(4^h)`):** Catalytic register multiplexing with XOR-reversible restoration preserves exact root parity (`15/15` instances) and 100% bit-exact restoration of the 4,096-byte SplitMix64 catalytic tape (`15/15` instances) in `S_clean = b + 2*h + ceil(log2(max_slots + 1))` clean bits. However, because general random-oracle gates are NOT linear or Frobenius-affine, every internal node must evaluate both children and reverse-uncompute both children to restore the multiplexed slots, yielding exact recursive call count `T_eval(h) = (4^(h+1) - 1) / 3 = Omega(4^h)`. At `h = 7`, `T_eval(7) = 21,845` calls, which is `170.6641x` larger than `d^h = 2^7 = 128` (`1.3333x` of `4^7 = 16,384`).
2. **Algebraic Degree & Interpolation-Point Barrier (`M_min = deg(g) + 1`):** Sub-quadratic Cooley-Tukey NTT over `F_65537` (`N = 256`, `6,400` field ops, exact match = `true`) and barycentric Lagrange interpolation (`M = 16`, `64` ops, exact match = `true`) reduce *per-node interpolation arithmetic* to `O(M log M)` or `O(M)`. They cannot reduce the minimum number of distinct evaluation points `M_min = deg(g) + 1` required to recover a general random-oracle gate at `t = 0`:
   - Over `F_2`, the exact Algebraic Normal Form (ANF) degree of random-oracle gates saturates `d * b`: `deg_ANF = 8` for `db = 8`, `11` for `db = 12`, and `16` for `db = 16`, compared to `1` (affine) and `2` (quadratic).
   - Over `F_257`, the exact univariate line-slice degree of a random-oracle gate is `deg = 255` (`254` nonzero coefficients, `M_min = 256`, `c_branch = 512`), compared to `deg = 1` (`M_min = 2`, `c_branch = 4`) for affine and `deg = 2` (`M_min = 3`, `c_branch = 6`) for quadratic.
   - Along a generic curve for `d = 2` over `F_p`, full interpolation requires `M_min = d * (p - 1) + 1` points: `513` (`b = 8, p = 257`), `8,197` (`b = 12, p = 4,099`), and `131,073` (`b = 16, p = 65,537`).
   - Truncating Lagrange interpolation to `M < M_min` over `F_257` collapses exact accuracy to random chance (`~1/257 = 0.0039`) and parity accuracy to `~0.50` across all `M in {2, 4, 8, 16, 32, 64, 128, 256}` (256 trials each).

## Pillar 1: Catalytic Register Multiplexing & Sub-Quadratic Interpolation (`d = 2`)

- **NTT Self-Test (`F_65537`, `N = 256`):** `6,400` field ops, `exact_match = true`.
- **Barycentric Self-Test (`F_65537`, `M = 16`):** `64` field ops, `barycentric_exact_match = true`.
- **Aggregate:** `15/15` instances (`h in {3..7}`, `b in {8, 12, 16}`) achieved `root_exact = true`, `parity_exact = true`, and `tape_restored = true`.

| `b` | `h` | `p` | `S_clean` (bits) | `L(h,b)` CM Target | `O(b+h)` | `S_clean / L` | `S_clean / (b+h)` | `T_direct` | `T_cat` | `d^h` | `4^h` | `T_cat / d^h` | `T_cat / 4^h` | `M_min` (RO) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | 257 | 17 | 10.1716 | 11.0 | 1.6713 | 1.5455 | 15 | 85 | 8 | 64 | 10.6250 | 1.3281 | 513 |
| 8 | 4 | 257 | 20 | 11.1699 | 12.0 | 1.7905 | 1.6667 | 31 | 341 | 16 | 256 | 21.3125 | 1.3320 | 513 |
| 8 | 5 | 257 | 22 | 12.0216 | 13.0 | 1.8300 | 1.6923 | 63 | 1365 | 32 | 1024 | 42.6562 | 1.3330 | 513 |
| 8 | 6 | 257 | 24 | 12.7614 | 14.0 | 1.8807 | 1.7143 | 127 | 5461 | 64 | 4096 | 85.3281 | 1.3333 | 513 |
| 8 | 7 | 257 | 26 | 13.4148 | 15.0 | 1.9382 | 1.7333 | 255 | 21845 | 128 | 16384 | 170.6641 | 1.3333 | 513 |
| 12 | 3 | 4099 | 21 | 14.1716 | 15.0 | 1.4818 | 1.4000 | 15 | 85 | 8 | 64 | 10.6250 | 1.3281 | 8197 |
| 12 | 4 | 4099 | 24 | 15.1699 | 16.0 | 1.5821 | 1.5000 | 31 | 341 | 16 | 256 | 21.3125 | 1.3320 | 8197 |
| 12 | 5 | 4099 | 26 | 16.0216 | 17.0 | 1.6228 | 1.5294 | 63 | 1365 | 32 | 1024 | 42.6562 | 1.3330 | 8197 |
| 12 | 6 | 4099 | 28 | 16.7614 | 18.0 | 1.6705 | 1.5556 | 127 | 5461 | 64 | 4096 | 85.3281 | 1.3333 | 8197 |
| 12 | 7 | 4099 | 30 | 17.4148 | 19.0 | 1.7227 | 1.5789 | 255 | 21845 | 128 | 16384 | 170.6641 | 1.3333 | 8197 |
| 16 | 3 | 65537 | 25 | 18.1716 | 19.0 | 1.3758 | 1.3158 | 15 | 85 | 8 | 64 | 10.6250 | 1.3281 | 131073 |
| 16 | 4 | 65537 | 28 | 19.1699 | 20.0 | 1.4606 | 1.4000 | 31 | 341 | 16 | 256 | 21.3125 | 1.3320 | 131073 |
| 16 | 5 | 65537 | 30 | 20.0216 | 21.0 | 1.4984 | 1.4286 | 63 | 1365 | 32 | 1024 | 42.6562 | 1.3330 | 131073 |
| 16 | 6 | 65537 | 32 | 20.7614 | 22.0 | 1.5413 | 1.4545 | 127 | 5461 | 64 | 4096 | 85.3281 | 1.3333 | 131073 |
| 16 | 7 | 65537 | 34 | 21.4148 | 23.0 | 1.5877 | 1.4783 | 255 | 21845 | 128 | 16384 | 170.6641 | 1.3333 | 131073 |

## Pillar 2: Random-Oracle Algebraic Degree Barrier

### Exact ANF Degree over `F_2` (`d = 2`)

| `b` | Input Bits (`d*b`) | `deg_ANF` (Random Oracle) | `deg_ANF` (Affine) | `deg_ANF` (Quadratic) |
|---:|---:|---:|---:|---:|
| 4 | 8 | 8 | 1 | 2 |
| 6 | 12 | 11 | 1 | 2 |
| 8 | 16 | 16 | 1 | 2 |

### Exact Univariate Line-Slice Degree over `F_257`

| Gate Class | Degree | Nonzero Coeffs | `M_min = deg + 1` | Branching Factor `c_branch = d * M_min` |
|---|---:|---:|---:|---:|
| Random Oracle | 255 | 254 | 256 | 512 |
| Affine | 1 | 2 | 2 | 4 |
| Quadratic | 2 | 3 | 3 | 6 |

### Truncation Cliff over `F_257` (256 Trials per `M`, Projected `h = 6, b = 8`)

| `M` Points | Exact Hits | Exact Accuracy | Parity Accuracy | `S_clean` Est (bits) | Projected `M^6` Calls | Exceeds `d^6 = 64` |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 1 | 0.0039 | 0.4883 | 14 | 64.00 | false |
| 4 | 0 | 0.0000 | 0.5312 | 20 | 4096.00 | true |
| 8 | 0 | 0.0000 | 0.4961 | 26 | 262144.00 | true |
| 16 | 2 | 0.0078 | 0.5156 | 32 | 16777216.00 | true |
| 32 | 0 | 0.0000 | 0.5273 | 38 | 1073741824.00 | true |
| 64 | 1 | 0.0039 | 0.5039 | 44 | 68719476736.00 | true |
| 128 | 2 | 0.0078 | 0.4961 | 50 | 4398046511104.00 | true |
| 256 | 1 | 0.0039 | 0.4844 | 56 | 281474976710656.00 | true |

## Pillar 3: Independent FIPS 180-4 SHA-256 Verifier & Kill Controls

- **Test Instance:** `d = 2, h = 6, b = 16`, `root_ref = 16554`, `root_cat = 16554`, `root_ok = true`, `tape_ok = true`.
- **SHA-256 (`tape_before`):** `30cb6321ac9ee137134ed51edff6bd7f19ba6946c22faeb5ef7ffce0d28cb302`
- **SHA-256 (`tape_after`):** `30cb6321ac9ee137134ed51edff6bd7f19ba6946c22faeb5ef7ffce0d28cb302`
- **Python `hashlib.sha256` Cross-Check:** `match = true`
- **Exit Codes:**
  - `pillar1`: `rc = 0`
  - `pillar2`: `rc = 0`
  - `pillar3` (normal): `rc = 0`
  - `pillar3 --kill-root`: `rc = 2` (detected 1-bit root corruption)
  - `pillar3 --kill-tape`: `rc = 3` (detected 1-bit tape corruption via SHA-256 mismatch)

## Artifacts

1. `pillar1_catalytic_multiplex_treeeval.c`
2. `pillar2_random_oracle_degree_barrier.c`
3. `pillar3_multiplex_treeeval_sha256_verifier.c`
4. `run_wall3_multiplex_subquad_treeeval_attack.py`
5. `wall3_multiplex_subquad_treeeval_summary.json`
6. `REPORT.md`
