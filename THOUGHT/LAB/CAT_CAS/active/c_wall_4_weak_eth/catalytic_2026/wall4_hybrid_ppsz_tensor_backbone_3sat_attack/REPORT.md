<!-- MOONSHOT_BRANCH: c_wall_4_weak_eth -->
<!-- CORE_TARGET: C-Wall 4 (Critical Random 3-SAT b_eff < 1.307 via Hybrid PPSZ + Tensor Contraction + Backbone Collapse) -->
<!-- BRANCH_STATUS: OPEN -->
Research-Gate: diagnostic research audit only

# C-Wall 4 Diagnostic Audit: Hybrid PPSZ + Bounded-Bond-Dimension Tensor Contraction & BIG-SCC Compression for Critical 3-SAT

- **Date:** 2026-12-18
- **Branch:** `c_wall_4_weak_eth` (`OPEN`)
- **Research Gate:** diagnostic research audit only
- **Crossing Target:** `b_eff < 1.307` on general random critical 3-SAT (`m/n = 4.26`)
- **Verdict:** **BARRIER HELD (`crossing_achieved = false`; `b_eff < 1.307` NOT achieved)**

## Executive Findings

Across 40 deterministic instances (`n = 16, 20, 24, 28`; 8 unplanted general random critical 3-SAT instances at `m/n = 4.26` plus 2 `structured_xor_hybrid` controls per size), both constructive C99 mechanisms achieved **100% exact SAT/UNSAT parity** vs. complete DPLL (40/40 each, 30/30 SAT witnesses verified) and **bit-exact FIPS 180-4 SHA-256 catalytic tape restoration** (`4,096` bytes, verified vs. Python `hashlib.sha256`).

Neither mechanism broke the PPSZ `1.307` barrier on general random critical 3-SAT. At `n = 28`, the residual expander core refused to collapse under bounded-width resolution (`w = 3, 4`) or Tarjan SCC on the Binary Implication Graph (BIG), forcing exponential separator branching before bounded-bond-dimension exact tensor contraction (`tw_max = 10`, `chi_max = 1024`) could fire.

## Pillar 1: Hybrid PPSZ + Bounded-Bond-Dimension Tensor Contraction

`pillar1_hybrid_ppsz_tensor_3sat.c` (`tw_max = 10`, `chi_max = 1024`, `n_handoff = 10`, `40/40` exact parity with DPLL).

| n | m | SAT/UNSAT (rand) | `f_forced(n)` | `tw_res(n)` | `tw_res / n` | DPLL `b_eff` | PPSZ-Tree `b_eff` | Hybrid PPSZ+TC `b_eff` | Breaks `1.307`? | XOR-Hybrid `b_eff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 16 | 68 | 5 / 3 | 0.0000 | 11.500 | 0.719 | 1.5470 | 1.6863 | 1.9381 | false | 1.6795 |
| 20 | 85 | 6 / 2 | 0.0000 | 14.500 | 0.725 | 1.4433 | 1.5583 | 1.6737 | false | 1.5654 |
| 24 | 102 | 4 / 4 | 0.0000 | 16.875 | 0.703 | 1.3853 | 1.4879 | 1.5193 | false | 1.4634 |
| 28 | 119 | 7 / 1 | 0.0000 | 19.375 | 0.692 | 1.3398 | 1.4114 | 1.4410 | false | 1.4091 |

Mean operation counts on general random critical 3-SAT at `n = 28`: DPLL `3,853.8`, PPSZ-Tree `16,517.6`, Hybrid PPSZ+TC `34,088.6`.

## Pillar 2: BIG Tarjan SCC Compression & Critical-Clause Density Audit

`pillar2_backbone_implication_tensor_3sat.c` (`tw_max = 10`, `40/40` exact parity with DPLL).

| n | m | Binary Derived | SCC Forced | SCC Equiv | Var Collapse Ratio | Residual Density `m_res/n_res` | `tw_compressed` | BIG-SCC+TC `b_eff` | Breaks `1.307`? | XOR-Hybrid Collapse |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 16 | 68 | 3.12 | 0.00 | 0.00 | 0.0000 | 4.445 | 11.500 | 1.9610 | false | 0.0000 |
| 20 | 85 | 1.50 | 0.00 | 0.00 | 0.0000 | 4.325 | 14.500 | 1.7247 | false | 0.0000 |
| 24 | 102 | 0.88 | 0.00 | 0.00 | 0.0000 | 4.286 | 16.875 | 1.5669 | false | 0.0208 |
| 28 | 119 | 1.38 | 0.00 | 0.00 | 0.0000 | 4.299 | 19.375 | 1.4591 | false | 0.0357 |

On general random critical 3-SAT, `w = 3` resolution yields only `0.88` to `3.12` binary clauses per instance (`< 0.2 * n`, far below the 2-SAT percolation threshold `m_2 / n = 1.0`), producing zero SCC variable collapse and slightly raising effective clause density above `4.26`.

## Pillar 3: FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls

`pillar3_hybrid_ppsz_tensor_sha256_verifier.c` executed atop a 4,096-byte opaque SplitMix64 catalytic tape:

- **Expected Python `hashlib.sha256`:** `2c206bad42b07abe398e1bce7c4b2fbd05e93b5a625520a861fe6eeab7547eca`
- **Normal Run (`rc = 0`):** `sha256_before == sha256_after == 2c206bad...547eca`, `tape_restored = true`, `12/12` checks passed, `7` SAT witnesses verified.
- **Kill Control `--kill-corrupt-tape` (`rc = 2`):** flipped 1 byte at offset `1337`; detected SHA-256 mismatch (`7d5475e9...f5193`), `tape_restored = false`.
- **Kill Control `--kill-skip-uncompute` (`rc = 3`):** skipped reverse XOR uncompute; detected SHA-256 mismatch (`31223ff7...d34ab`), `tape_restored = false`.

## Exact Remaining Obstruction

1. **Zero root forcing:** At `m/n = 4.26`, unplanted random critical 3-SAT produces `f_forced(n) = 0.0000` under `w = 3, 4` bounded-width resolution and `0.0000` variable collapse under BIG Tarjan SCC.
2. **Linear residual treewidth barrier:** Min-fill residual treewidth scales linearly at `tw_res(n) ~= 0.69n - 0.72n`, reaching `19.375` at `n = 28` (required exact bond dimension `chi = 2^{tw_res} ~= 2^{19.4} >> chi_max = 1024`).
3. **Separator-branching regression:** Because the tensor contraction handoff cannot trigger until branching shrinks the expander core below `tw_max = 10` (or `n_handoff = 10`), the hybrid engines pay both branching cost and factor-table overhead, keeping `b_eff(28)` at `1.4410` (Pillar 1) and `1.4591` (Pillar 2) vs. `1.4114` (PPSZ-Tree), `1.3398` (DPLL), and the `1.307` target.
