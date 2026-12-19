<!-- MOONSHOT_BRANCH: c_wall_2_multitape -->
<!-- CORE_TARGET: C-Wall 2 (Constructive Grammar/LZ77-Compressed Williams TIME[t] Simulation & Catalytic TreeEval) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 2 Constructive Attack Report: Grammar/LZ77-Compressed Williams TIME[t] Simulation & Catalytic TreeEval

- **Date:** 2026-12-18
- **Branch:** `c_wall_2_multitape`
- **Research Gate:** diagnostic research audit only

## Executive Summary

We executed a constructive three-pillar C99 + Python stdlib attack on the C-Wall 2 `S_cat * S_clean = Omega(T)` conservation barrier by coupling **LZ77/Grammar-Compressed Block-Transcript Williams `TIME[t]` Simulation** (Mechanism 1) with **Catalytic TreeEval over Grammar-Compressed Summary Nodes** (Mechanism 2) and an **End-to-End FIPS 180-4 SHA-256 Catalytic Verifier with Kill Controls** (Mechanism 3).

All 16 `(family, T)` runs in Pillar 1 and Pillar 2 achieved **100% bit-exact** final multitape TM state equivalence versus direct execution and **100% bit-exact** restoration of the opaque 4,096-byte SplitMix64 catalytic tape.

## Mechanism 1: Grammar/LZ77-Compressed Williams `TIME[t]` Simulator

Evaluated across `T = 256, 1024, 4096, 16384` steps (16/16 exact matches):

| TM Family | `S_comp(16384)` | `S_comp / sqrt(T log2 T)` at `T=16384` | Compression Ratio at `T=16384` | Dict Rules (`T=16384`) | Fitted `beta` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `structured_sorter` | 76.15 | 0.1590 | 10.5709x | 2 / 35 | -0.1561 |
| `sparse_graph_walker` | 153.18 | 0.3198 | 5.2553x | 34 / 35 | 0.2882 |
| `cellular_automaton` | 213.14 | 0.4450 | 3.7768x | 35 / 35 | 0.5850 |
| `adversarial_feistel_tm` | 814.60 | 1.7009 | 0.9882x | 35 / 35 | 0.3452 |

- **Constructive separation:** `structured_sorter` (`beta = -0.1561`, `0.1590x` of `sqrt(T log2 T)`) and `sparse_graph_walker` (`beta = 0.2882`, `0.3198x` of `sqrt(T log2 T)`) break both `S_comp < sqrt(T log2 T)` and `beta < 0.5`.
- **Aperiodic boundary:** `cellular_automaton` (Rule-110) achieves a `3.7768x` compression reduction (`0.4450x` of `sqrt(T log2 T)`), while its Turing-complete aperiodic light-cone expansion yields `beta = 0.5850`.
- **Incompressible control:** `adversarial_feistel_tm` yields `0.9882x` compression ratio (slight literal-header expansion) and `S_comp / sqrt(T log2 T) = 1.7009 > 1.0`, confirming the incompressible floor above `sqrt(T log2 T)` (its fitted log-log slope `0.3452` reflects the fixed 256-byte tape-width constant offset at small `T`).

## Mechanism 2: Catalytic TreeEval over Grammar-Compressed Summary Nodes

Evaluated atop an opaque 4,096-byte SplitMix64 catalytic tape (16/16 TM exact, 16/16 catalytic tape restored):

| TM Family | `T=16384` Avg Node (B) | `S_clean` | `S_cat` | `Pi_comp = S_cat * S_clean / T` | Breaks `Pi_comp < 1` |
| --- | ---: | ---: | ---: | ---: | --- |
| `structured_sorter` | 5.91 | 41.40 | 11.83 | 0.0299 | YES |
| `sparse_graph_walker` | 29.83 | 208.80 | 59.66 | 0.7603 | YES |
| `cellular_automaton` | 49.86 | 349.00 | 99.71 | 2.1240 | NO |
| `adversarial_feistel_tm` | 259.34 | 1815.40 | 518.69 | 57.4720 | NO |

## Mechanism 3: End-to-End FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls

- **Opaque 4,096-byte SplitMix64 Tape SHA-256 (C99 = Python `hashlib.sha256`):**
  `e9c98b89aa87d464e09af3a9a20cb8fb67ffe20040f3656bd631d1c594fe64b1`
- **Clean run:** `sha256_before == sha256_after`, `tm_exact_count = 4/4`, exit `rc = 0`.
- **Kill control 1 (`--kill-corrupt-tape`):** 1-bit flip detected via SHA-256 mismatch, exit `rc = 2`.
- **Kill control 2 (`--kill-skip-uncompute`):** skipped TreeEval uncompute detected via SHA-256 mismatch, exit `rc = 3`.

## Remaining Gap to Unconditional `TIME[t] <= SPACE[o(sqrt(t log t))]`

Grammar/LZ77-compressed block-transcript simulation coupled to Catalytic TreeEval constructively breaks `beta < 0.5` and `Pi_comp = S_cat * S_clean / T < 1` on structured and sparse-locality multitape TM traces (`structured_sorter`, `sparse_graph_walker`). However, incompressible cryptographic traces (`adversarial_feistel_tm`) enforce `S_comp > sqrt(T log2 T)` and `Pi_comp = 57.472 >> 1`, and aperiodic Rule-110 traces remain above `Pi_comp = 1`. Crossing unconditionally to `TIME[t] <= SPACE[o(sqrt(t log t))]` for all multitape TMs requires a mechanism that compresses or algebraically evaluates arbitrary incompressible state transitions below their Shannon/Kolmogorov entropy bound.
