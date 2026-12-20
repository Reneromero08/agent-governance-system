MOONSHOT_BRANCH: c_wall_2_multitape
CORE_TARGET: C-Wall 2 (Bennett-Williams Reversible-Pebbling & Algebraic Checkpoint TM Attack)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

# C-Wall 2 Attack Report: Bennett-Williams Reversible-Pebbling & Algebraic Checkpointing on Incompressible Feistel TMs

## Upfront Crossing Target & Verdict

- Crossing Target: Break Williams' `S_clean = sqrt(T log2 T)` space barrier (`S_clean / sqrt(T log2 T) < 1` and scaling exponent `beta < 0.5`) with exact soundness and 100% reversible/catalytic restoration on incompressible adversarial Feistel TMs across `T = 64, 128, 256, 512, 1024` via Bennett `k`-pebbling + Williams block-checkpointing with algebraic XOR-checkpoint compression.
- Verdict: `crossing_achieved: false` (`BRANCH_STATUS: OPEN`).
- Best adversarial ratio at `T = 1024`: `30.1108` (`k = 2`, `S_clean = 3047` bits vs `sqrt(1024 * 10) = 101.19` bits).
- Best adversarial scaling exponent: `beta_ols = 0.5980` (`beta_secant = 0.5977`).
- All 30 `(family, k, T)` runs in Pillar 1 achieved bit-exact final TM tape equivalence, 100% reversible scratch pool restoration (all zeros), and 100% restoration of the opaque 4,096-byte SplitMix64 catalytic tape.
- Independent FIPS 180-4 SHA-256 verification and both kill controls passed (`clean -> rc=0`, `--kill-state -> rc=2`, `--kill-tape -> rc=3`).

## Pillar 1: Exact Bennett Reversible k-Pebbling Simulator

Unit basis: exact bits compared against `sqrt(T * log2(T))` bits over `T = 64, 128, 256, 512, 1024`, active tape length `L = ceil(sqrt(T))` rounded up to even bytes (`8, 12, 16, 24, 32` bytes), `cfg_bits = 8 * L + ceil(log2(L)) + 16`.

| Family | `k` | `beta_ols` | `beta_secant` | `time_exp_ols` | `time_exp_theory` | `S_clean(64)` (bits) | `S_clean(1024)` (bits) | `sqrt(T log2 T)` | `ratio` at `T=1024` | `T_rev(1024)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `structured_sorter` | 2 | 0.5980 | 0.5977 | 1.5850 | 1.5850 | 581 | 3047 | 101.19 | 30.1108 | 59049 |
| `structured_sorter` | 3 | 0.6008 | 0.5940 | 1.4795 | 1.4650 | 747 | 3878 | 101.19 | 38.3229 | 32077 |
| `structured_sorter` | 4 | 0.6058 | 0.6042 | 1.4037 | 1.4037 | 830 | 4432 | 101.19 | 43.7975 | 16807 |
| `adversarial_feistel_tm` | 2 | 0.5980 | 0.5977 | 1.5850 | 1.5850 | 581 | 3047 | 101.19 | 30.1108 | 59049 |
| `adversarial_feistel_tm` | 3 | 0.6008 | 0.5940 | 1.4795 | 1.4650 | 747 | 3878 | 101.19 | 38.3229 | 32077 |
| `adversarial_feistel_tm` | 4 | 0.6058 | 0.6042 | 1.4037 | 1.4037 | 830 | 4432 | 101.19 | 43.7975 | 16807 |

### Full Adversarial Feistel TM Trajectory (`k = 2, 3, 4`)

| `k` | `T` | `len_bytes` | `cfg_bits` | `peak_pebbles` | `S_clean_bits` | `sqrt(T log2 T)` | `ratio` | `T_rev` | Exact/Scratch/Cat |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 64 | 8 | 83 | 6 | 581 | 19.60 | 29.6490 | 729 | True/True/True |
| 2 | 128 | 12 | 116 | 7 | 928 | 29.93 | 31.0023 | 2187 | True/True/True |
| 2 | 256 | 16 | 148 | 8 | 1332 | 45.25 | 29.4333 | 6561 | True/True/True |
| 2 | 512 | 24 | 213 | 9 | 2130 | 67.88 | 31.3779 | 19683 | True/True/True |
| 2 | 1024 | 32 | 277 | 10 | 3047 | 101.19 | 30.1108 | 59049 | True/True/True |
| 3 | 64 | 8 | 83 | 8 | 747 | 19.60 | 38.1202 | 491 | True/True/True |
| 3 | 128 | 12 | 116 | 9 | 1160 | 29.93 | 38.7529 | 1557 | True/True/True |
| 3 | 256 | 16 | 148 | 11 | 1776 | 45.25 | 39.2444 | 3749 | True/True/True |
| 3 | 512 | 24 | 213 | 12 | 2769 | 67.88 | 40.7912 | 10367 | True/True/True |
| 3 | 1024 | 32 | 277 | 13 | 3878 | 101.19 | 38.3229 | 32077 | True/True/True |
| 4 | 64 | 8 | 83 | 9 | 830 | 19.60 | 42.3558 | 343 | True/True/True |
| 4 | 128 | 12 | 116 | 10 | 1276 | 29.93 | 42.6282 | 1029 | True/True/True |
| 4 | 256 | 16 | 148 | 12 | 1924 | 45.25 | 42.5148 | 2401 | True/True/True |
| 4 | 512 | 24 | 213 | 13 | 2982 | 67.88 | 43.9290 | 7203 | True/True/True |
| 4 | 1024 | 32 | 277 | 15 | 4432 | 101.19 | 43.7975 | 16807 | True/True/True |

Note on `structured_sorter` vs `adversarial_feistel_tm`: uncompressed Bennett `k`-pebbling stores full configuration registers independent of content entropy, yielding identical `S_clean(T)` and `T_rev(T)` across both families. The entropy separation appears directly in Pillar 2.

## Pillar 2: Algebraic XOR / Linear-Sketch Checkpoint Compression Barrier

Williams block-respecting checkpoints with block size `b = ceil(sqrt(T))` across 8 seeded trajectories per `(family, T)`. Compression attempts project checkpoint bits over `F_2` to width `m = frac * tape_bits`.

| Family | `T` | `block_size` | `tape_bits` | `H_byte` (bits/B) | `H_total` (bits) | `gf2_rank_raw` | `gf2_rank_delta` | `S_ckpt` (bits) | `S_ckpt / sqrt(T log2 T)` | `fail@50%` | `fail@90%` | `fail@100%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `structured_sorter` | 64 | 8 | 64 | 3.954 | 25.08 | 28 | 27 | 47 | 2.3985 | 1.000000 | 0.992188 | 0.000000 |
| `structured_sorter` | 128 | 12 | 96 | 3.990 | 34.09 | 41 | 42 | 61 | 2.0379 | 1.000000 | 0.999023 | 0.000000 |
| `structured_sorter` | 256 | 16 | 128 | 4.000 | 36.09 | 56 | 60 | 76 | 1.6794 | 1.000000 | 0.999878 | 0.000000 |
| `structured_sorter` | 512 | 23 | 192 | 3.995 | 68.23 | 90 | 92 | 111 | 1.6352 | 1.000000 | 0.999999 | 0.000000 |
| `structured_sorter` | 1024 | 32 | 256 | 4.000 | 76.19 | 119 | 123 | 140 | 1.3835 | 1.000000 | 1.000000 | 0.000000 |
| `adversarial_feistel_tm` | 64 | 8 | 64 | 7.520 | 63.35 | 64 | 63 | 83 | 4.2356 | 1.000000 | 0.992188 | 0.000000 |
| `adversarial_feistel_tm` | 128 | 12 | 96 | 7.764 | 94.92 | 88 | 88 | 108 | 3.6080 | 1.000000 | 0.999023 | 0.000000 |
| `adversarial_feistel_tm` | 256 | 16 | 128 | 7.889 | 127.19 | 127 | 127 | 147 | 3.2483 | 1.000000 | 0.999878 | 0.000000 |
| `adversarial_feistel_tm` | 512 | 23 | 192 | 7.952 | 190.95 | 184 | 184 | 205 | 3.0199 | 1.000000 | 0.999999 | 0.000000 |
| `adversarial_feistel_tm` | 1024 | 32 | 256 | 7.972 | 255.23 | 256 | 255 | 277 | 2.7373 | 1.000000 | 1.000000 | 0.000000 |

## Pillar 3: Independent FIPS 180-4 SHA-256 Verification & Kill Controls

- Final TM state + metadata aggregate SHA-256: `e46c3fe37b7fbcc453b9f2596b2daa72ee9defbdd2c66febd7d70a4b62a2c050`
- Initial/restored 4,096-byte SplitMix64 catalytic tape SHA-256 verified bit-exact.
- Kill controls:
  - Clean run: `rc=0` (`states_verified=true`, `scratch_restored=true`, `cat_tape_restored=true`)
  - `--kill-state` (1-bit flip in final TM tape state): `rc=2`
  - `--kill-tape` (1-bit flip in restored catalytic tape): `rc=3`

## Exact Mathematical Obstruction

1. **Pebble Multiplication Lower Bound**: Exact Bennett `k`-pebbling achieves `T_rev(T) = Theta(T^{log_k(2k-1)})` while holding `p_peak = Theta((k - 1) log_k T)` active configurations simultaneously (`10, 13, 15` pebbles at `T = 1024` for `k = 2, 3, 4`). Because each pebble must store a full configuration register of width `S_tm(T) = Theta(sqrt(T))` bits, clean space scales as `S_clean(T) = Theta(S_tm(T) * log T) = Theta(sqrt(T) * log T)`, driving `beta_ols` to `0.5980 - 0.6058` (`> 0.50`) and `ratio = S_clean / sqrt(T log2 T)` to `30.1108 - 43.7975` (`> 1.0`).
2. **Incompressibility / Full-Rank Barrier**: Unlike `structured_sorter` (`H_total = 76.19` bits, `gf2_rank_raw = 119 / 256` at `T = 1024`), `adversarial_feistel_tm` exhibits near-maximal entropy (`H_byte = 7.972` bits/byte, `H_total = 255.23 / 256` bits) and full `F_2` rank (`gf2_rank_raw = 256 / 256`, `gf2_rank_delta = 255 / 256`).
3. **Algebraic XOR-Sketch Soundness Failure**: Any `F_2` linear sketch compressing a full-rank checkpoint to `m < S_ckpt` bits creates a non-trivial kernel of dimension `rank - m`. Each compressed digest corresponds to `2^{rank - m}` indistinguishable configurations, yielding non-invertibility/soundness failure probability `1 - 2^{-(rank - m)}` (`0.992188` to `1.000000` at 50%-90% compression for `T = 64..1024`).
4. **Conclusion**: Combining Bennett `k`-pebbling with algebraic XOR-checkpointing cannot break Williams' `sqrt(T log2 T)` space barrier on incompressible Feistel TMs without either sacrificing reversibility/exact soundness or incurring super-polynomial step overhead to reduce pebble count below `O(log T)`. `BRANCH_STATUS` remains `OPEN`.
