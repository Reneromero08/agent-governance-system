MOONSHOT_BRANCH: c_wall_2_multitape
CORE_TARGET: C-Wall 2 (Algebraic Polynomial-Commitment / Reed-Muller Compressed Williams TIME[t] Simulation)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 2 Attack Report: Algebraic Polynomial-Commitment / Reed-Muller Compressed Williams TIME[t] Simulation

## Upfront Crossing Target & Verdict

- Crossing Target: Break Williams' `S_clean = sqrt(T log2 T)` space barrier (`S_clean / sqrt(T log2 T) < 1` and catalytic product `Pi < 1`, or scaling exponent `beta < 0.5`) on incompressible adversarial Feistel TMs with exact soundness and bit-exact tape restoration.
- Verdict: `crossing_achieved: false` (`BRANCH_STATUS: OPEN`).
- All 15 `(family, T)` runs in Pillar 1 achieved bit-exact final TM tape equivalence and sum-check verification over `F_p` (`p = 2^31 - 1 = 2147483647`).
- All 15 `(family, T)` runs in Pillar 2 achieved bit-exact restoration of the opaque 4,096-byte SplitMix64 catalytic tape.
- Independent FIPS 180-4 SHA-256 verification and both kill controls passed (`--kill-commit` -> `rc=2`, `--kill-tape` -> `rc=3`).

## Pillar 1: Reed-Muller Polycommit / Sum-Check Compressed Williams Simulator

Unit basis: exact bits compared against `sqrt(T * log2(T))` bits over `T = 64, 128, 256, 512, 1024`, field prime `p = 2^31 - 1`.

| TM Family | `beta_ols` | `beta_secant` | `S_clean(1024)` (bits) | `S_commit(1024)` (bits) | `sqrt(T log2 T)` | `ratio` at `T=1024` | `Pi` at `T=1024` | `avg_deg(1024)` | `max_eval(1024)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `structured_sorter` | 0.4836 | 0.4896 | 261.04 | 160.00 | 101.19 | 2.5797 | 4.1043 | 29.06 | 32 |
| `sparse_graph_walker` | 0.4758 | 0.4815 | 266.00 | 192.00 | 101.19 | 2.6286 | 5.0135 | 31.00 | 32 |
| `adversarial_feistel_tm` | 0.8480 | 0.8471 | 2335.00 | 8192.00 | 101.19 | 23.0747 | 1868.2280 | 31.00 | 32 |

Full `adversarial_feistel_tm` scaling trajectory (Pillar 1):

| `T` | `K` (blocks) | `b` (block size) | `S_clean` (bits) | `S_commit` (bits) | `sqrt(T log2 T)` | `S_clean / sqrt(T log2 T)` | `Pi` | `t_sim_ops` | `exact_match` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 8 | 8 | 223.00 | 512.00 | 19.60 | 11.3799 | 297.9141 | 576 | 1 |
| 128 | 11 | 12 | 391.00 | 1056.00 | 29.93 | 13.0624 | 461.2578 | 1712 | 1 |
| 256 | 16 | 16 | 671.00 | 2048.00 | 45.25 | 14.8271 | 671.3276 | 4352 | 1 |
| 512 | 23 | 23 | 1273.00 | 4232.00 | 67.88 | 18.7531 | 1169.4030 | 12679 | 1 |
| 1024 | 32 | 32 | 2335.00 | 8192.00 | 101.19 | 23.0747 | 1868.2280 | 33792 | 1 |

## Pillar 2: Catalytic Reed-Muller / Cook-Mertz TreeEval Bridge

Evaluated atop the opaque 4,096-byte SplitMix64 catalytic tape (`cat_restored = 1` for all 15 runs). `Pi_norm = (S_clean * S_cat) / (T * log2 T)`, `Pi_raw = (S_clean * S_cat) / T`.

| TM Family (`T=1024`) | `S_clean` (bits) | `S_cat` (bits) | `ratio` | `Pi_norm` | `Pi_raw` | `H_avg` (bits/B) | `dag_rank` | `eff_deg` | `eval_req` | Crosses `< 1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `structured_sorter` | 67.04 | 24.00 | 0.6625 | 0.1571 | 1.5714 | 1.7480 | 20 / 32 | 31 | 32 | YES (structured) |
| `sparse_graph_walker` | 60.00 | 22.00 | 0.5929 | 0.1289 | 1.2891 | 2.6307 | 9 / 32 | 8 | 9 | YES (structured) |
| `adversarial_feistel_tm` | 296.36 | 256.00 | 2.9286 | 7.4089 | 74.0888 | 3.8664 | 32 / 32 | 31 | 32 | NO (obstructed) |

## Pillar 3: Independent FIPS 180-4 SHA-256 Verifier & Kill Controls

- `verify_T`: `1024`
- `commit_eval_alpha` (`alpha = 10007`): `1874538450` (`commit_verified = 1`)
- `cat_tape_init_sha256`: `e9c98b89aa87d464e09af3a9a20cb8fb67ffe20040f3656bd631d1c594fe64b1`
- `cat_tape_restored_sha256`: `e9c98b89aa87d464e09af3a9a20cb8fb67ffe20040f3656bd631d1c594fe64b1`
- `python_cat_tape_sha256_verified`: `true`
- `tm_tape_sha256.structured_sorter`: `630dcd2966c4336691125448bbb25b4ff412a49c732db2c8abc1b8581bd710dd`
- `tm_tape_sha256.sparse_graph_walker`: `51a99241dab538da0e4a9c133eb76b6ab28f0159010ebda7ddd9243d6d4d817f`
- `tm_tape_sha256.adversarial_feistel_tm`: `26fcc06a169578ddb53c14ee188122024eb54fcd0733bd3fe9faf759fae0400e`
- `combined_sha256`: `e5b75f297644b0995d82a0394072a8258c8d34a7d662fa8bbba1a8ceab724e78`
- Kill control `--kill-commit`: exited with `rc = 2` (detected 1-bit polynomial commitment tampering).
- Kill control `--kill-tape`: exited with `rc = 3` (detected 1-bit catalytic tape restoration tampering).

## Exact Obstruction Analysis

On `adversarial_feistel_tm`, the attack fails to cross Williams' `sqrt(T log2 T)` barrier in both Pillar 1 (`ratio = 23.0747`, `Pi = 1868.2280`, `beta_ols = 0.8480`) and Pillar 2 (`ratio = 2.9286`, `Pi_norm = 7.4089`, `Pi_raw = 74.0888`). The pinned obstruction is information-theoretic and algebraic:

1. **Full-degree interpolation floor:** A 4-round balanced Feistel transition across each block of size `b` produces pseudo-random block deltas with rising Shannon entropy (`H_avg` increases from `2.4410` bits/byte at `T=64` to `3.8664` bits/byte at `T=1024`). Over `F_p`, the exact univariate interpolating polynomial reaches full degree `d = b - 1` (`31` at `T=1024`), forcing at least `d + 1 = b` (`32`) evaluation points per block boundary for unique decoding and exact soundness.
2. **Full-rank block-dependency DAG:** In Pillar 2, the GF(2) rank of the `K` block-delta vectors reaches `rank = 32 / 32` at `T=1024` (compared to `9 / 32` for `sparse_graph_walker`). Algebraic linear-combination batching (Cook-Mertz style evaluation over `F_p`) cannot collapse linearly independent incompressible block summaries into fewer than `rank` basis elements without destroying exactness.
3. **Structured vs. adversarial separation:** While catalytic Reed-Muller compression achieves `ratio < 1` and `Pi_norm < 1` on structured/sparse workloads (`structured_sorter`: `0.6625`, `0.1571`; `sparse_graph_walker`: `0.5929`, `0.1289`), that reduction relies entirely on low rank and sparsity rather than breaking Williams' worst-case barrier.
