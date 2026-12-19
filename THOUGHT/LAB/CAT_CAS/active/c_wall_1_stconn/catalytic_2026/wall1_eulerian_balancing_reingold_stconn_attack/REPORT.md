<!-- MOONSHOT_BRANCH: c_wall_1_stconn -->
<!-- CORE_TARGET: C-Wall 1 (General Directed STCONN Clean-Space Below Savitch O(log^2 n) Without Catalytic Tape) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 1 Constructive Attack Report: Directed Eulerian-Balancing & Reingold Expander Squaring STCONN

- **Date:** 2026-12-18
- **Research Gate:** diagnostic research audit only
- **Branch:** `c_wall_1_stconn`
- **Crossing Target:** Break Savitch's `O(log^2 n)` pure-clean-space barrier (`alpha < 2.0`, targeting `DSPACE(log^{3/2} n)` / `alpha <= 1.5`) in polynomial time on general directed graphs (`YES` and `NO`) **without catalytic tape**.
- **Verdict:** **BLOCKED (`crossing_achieved = false`).**

## 1. Summary of Empirical Findings

All three C99 engines compiled cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` inside a temporary directory (zero binaries left on disk) and were verified via pure Python stdlib (`python3 -B -W error`).

- **Instance Suite:** 40 directed graphs across `n in {16, 32, 64, 128, 256}`, 4 families (`long_path_distractors`, `layered_expander`, `exp_path_dag`, `sparse_er_threshold`), both `YES` and `NO`.
- **Exactness:** 40/40 exact reachability agreement with BFS for both Pillar 1 and Pillar 2, 40/40 cross-pillar FNV-1a graph fingerprint agreement, and 40/40 agreement with intended `YES`/`NO` labels.

| Metric | Pillar 1 Exact Clean-Space Fallback | Pillar 1 Eulerian-Balancing Attempt | Pillar 2 SCC Condensation (Worst General) |
| --- | ---: | ---: | ---: |
| Fitted OLS `alpha` (`n = 16..256`) | `1.9435` | `4.1489` | `1.9435` |
| Local secant `alpha(128 -> 256)` | `1.9573` | - | `1.9573` |
| `S_clean(16)` bits (`S/log2^2`) | `52` (`3.2500`) | `456` | `52` (`3.2500`) |
| `S_clean(32)` bits (`S/log2^2`) | `80` (`3.2000`) | `1030` | `80` (`3.2000`) |
| `S_clean(64)` bits (`S/log2^2`) | `114` (`3.1667`) | `2346` | `114` (`3.1667`) |
| `S_clean(128)` bits (`S/log2^2`) | `154` (`3.1429`) | `5320` | `154` (`3.1429`) |
| `S_clean(256)` bits (`S/log2^2`) | `200` (`3.1250`) | `7120` | `200` (`3.1250`) |

Note on the finite-size OLS slope `1.9435`: the exact formula is `ceil(log2(n)) * (3 * ceil(log2(n)) + 1) = 3 * log2^2(n) + log2(n)`. The additive `+log2(n)` term causes a finite-size downward bias below `2.0` on `n = 16..256`; the local secant slope rises monotonically toward `2.0` (`1.9573` on `128 -> 256`) and `S_clean / log2^2(n)` approaches `3.0` from above (`3.2500 -> 3.1250`). This is strictly Savitch `Theta(log^2 n)`, not a crossing.

## 2. Mechanism 1: Streaming Directed Eulerian-Balancing + Walk Squaring

- Sinkhorn/Osborne log-space diagonal balancing (`max_iters = clamp(2*n, 32, 512)`, `tol = 1e-6`) **diverged on 35/40 instances** (only 5/40 `sparse_er_threshold` instances converged).
- Peak balancing weight precision `b_bal(n)` grew rapidly with `n`:

| Family | Diverged / Total | `b_bal(16)` | `b_bal(32)` | `b_bal(64)` | `b_bal(128)` | `b_bal(256)` | Mean `T_bal` (us) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `long_path_distractors` | 10 / 10 | 24.0 | 27.0 | 29.0 | 31.0 | 38.0 | 7762.3 |
| `layered_expander` | 10 / 10 | 113.0 | 205.0 | 390.0 | 759.0 | 889.0 | 8486.1 |
| `exp_path_dag` | 10 / 10 | 113.0 | 205.0 | 390.0 | 759.0 | 889.0 | 6616.1 |
| `sparse_er_threshold` | 5 / 10 | 68.0 | 115.0 | 390.0 | 391.0 | 760.0 | 7496.9 |

Because `b_bal(n)` grows with the Sinkhorn iteration horizon on graphs with sources, sinks, or non-SCC directed cuts, the Eulerian-balanced walk-squaring attempt scales at `alpha = 4.1489` (worse than Savitch).

## 3. Mechanism 2: SCC Condensation + SCC-Local Eulerian Balancing

Tarjan SCC condensation separates Eulerian-balanceable SCCs from the acyclic condensation DAG:

| Family | Fitted `alpha` (Worst YES/NO) | `S_clean(256) / log2^2(256)` | `num_sccs` at `n=256` | `dag_depth` at `n=256` | SCC-Local Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| `long_path_distractors` | `1.0000` | `0.3750` | `2` | `0` | 1 / 10 |
| `sparse_er_threshold` | `1.0560` | `0.3750` | `2` | `1` | 10 / 10 |
| `layered_expander` | `1.6766` | `1.9531` | `256` | `28` | 10 / 10 |
| `exp_path_dag` | `1.9435` | `3.1250` | `256` | `255` | 10 / 10 |

- On graphs where back-edges merge vertices into 1-2 large SCCs (`long_path_distractors`, `sparse_er_threshold`), condensation collapses the DAG and local balancing/Reingold walks reduce space.
- On strictly acyclic general directed graphs (`exp_path_dag`: 256 trivial SCCs, depth 255; `layered_expander`: 256 trivial SCCs, depth 28), SCC condensation yields zero vertex reduction and pure-clean-space reachability across the condensation DAG reverts directly to Savitch `3 * log2^2(n) + log2(n)` bits.

## 4. Mechanism 3: FIPS 180-4 SHA-256 Verifier & Kill Controls

- Reference tape: `4,096` bytes initialized via SplitMix64 (seed `0xC1A11E01BEEF2026`).
- Python `hashlib.sha256`: `f8117862b4fba75ec9ed643e29c4b3eb5aa643f31825539f20b0ddec4b29d10b`
- C99 pre-run SHA-256: `f8117862b4fba75ec9ed643e29c4b3eb5aa643f31825539f20b0ddec4b29d10b`
- C99 post-run SHA-256: `f8117862b4fba75ec9ed643e29c4b3eb5aa643f31825539f20b0ddec4b29d10b`
- Normal run: `rc = 0`, bit-exact match = `true`, tape untouched (zero catalytic-tape mutation).
- Kill control `--kill-corrupt-tape`: `rc = 2`, corruption detected (`tape_restored = 0`).
- Kill control `--kill-skip-uncompute`: `rc = 3`, skipped uncomputation detected (`tape_restored = 0`).

## 5. Exact Mathematical Obstruction

A directed graph `G = (V, E)` admits a strictly positive Eulerian scaling `w(u, v) = d(u) A[u, v] / d(v)` with balanced weighted in-degree and out-degree if and only if every connected component of `G` is strongly connected. On general directed graphs containing sources, sinks, DAG structures, or one-way `NO` cuts:

1. Global Sinkhorn/Osborne balancing pushes `max_u d(u) / min_u d(u) -> infinity` exponentially in iteration count (`35/40` instances diverged), so balancing weight precision `b_bal(n)` destroys any `O(log^{3/2} n)` clean-space budget.
2. Decomposing `G` into SCCs resolves balancing locally inside each nontrivial SCC, but leaves an acyclic condensation DAG `D` of size `|V_scc| = Theta(n)` and depth `Theta(n)` (`exp_path_dag`: 256 SCCs, depth 255). Without catalytic tape or an external non-Eulerian breakthrough for directed DAG reachability, exact pure-clean-space STCONN over `D` remains stuck at Savitch's `Theta(log^2 n)`.
