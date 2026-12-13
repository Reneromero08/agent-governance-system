# What the Compass can verify about its coordinate edits

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B verify_transfer.py --replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, carry a reversible change of representation into a measured comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three frozen cohorts of simulated binary panels

[Three FormalGen chains](transfer_chains.json) connect a shortage of stable
drafts to the editor's decisions and the reader's held-out scores. Each
chain covers 36 open mixed panels, with 28 distinct initially tied pairs
per panel. The three cohorts have different seeds. Compare policies within
a row. The panel is the unit of comparison.

| Cohort | First rank | Edited panels | Edits | Combined rank | Installed | Fixed | Learned | Gain | Attainable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Absolute editor](scores.json) | 13 | 30 | 116 | 27 | 22 | 152 | 300 | 148 | 960 |
| [Relative editor](follow_scores.json) | 16 | 36 | 420 | 133 | 81 | 204 | 876 | 672 | 960 |
| [Learned switch](switch_scores.json) | 14 | 36 | 413 | 114 | 84 | 172 | 888 | 716 | 980 |

First rank sums the independent stable programs in each panel's first
16 drafts. The available dimensions sum to 168 in each cohort. Combined
rank uses both batches of 16 drafts. A stable program can duplicate a
measurement, so fewer programs reached installation. The matched fixed
arm also gets both batches. Actual measurement costs vary by arm.

On the switch cohort, editing gained separations on 32 panels and tied
on four. It never split an identical pair. Of the original 1,008 ties,
28 were beyond the measured ceiling and 92 attainable distinctions
remained. On these 36 panels the learned switch, the hand-written rank
alarm and always editing all invoked the same editor and obtained the
same per-panel scores. This comparison supports changing coordinates.
It leaves the benefit of learning when to intervene open.

## What crosses the boundary

1. The edit record checks the initial rank deficit, tied pair count,
   number of edited panels, edit count and combined rank. The first seal
   binds the blind proposals and weights. [Edit.undo](Coordinate.lean)
   proves each elementary XOR edit is reversible.
2. The transfer record receives exactly those five values. It binds the
   measurement bank, certificates and scores to the preceding receipt.
   [Edit.preserves](Coordinate.lean) proves the zero-XOR condition survives
   any sequence of these edits. The reader can find different programs
   while the family of stable programs stays the same.
3. Lean checks the table lookups at these inputs, equality across the
   handoff and arithmetic such as `172 + 716 = 888` and `888 + 92 = 980`.
   The split counts come from replay. The proof supplies no performance
   guarantee on new panels.

## Reproduce

Use the Lab's PyTorch environment and Lean 4.35.0. From this directory,
run `python -B verify_transfer.py` to check the archived files, recount
learned separations, recreate the seals in memory and compare the live
chain receipts. Add `--replay` to regenerate all 384 presentations from
the frozen weights and rerun every arm, including individual instrument
checks and scoring. Training stays frozen.

[The replay checker](recheck_formalgen.py) verifies the original study
manifest from `d4736cb8` and prints the historical and live verifier
digests separately. It checks the full gate under both commitments.
The original study commands still require the original auditor bytes.
The checks here leave that history intact.

For the latest pair alone, run the following from the Lab root.

```sh
dir=CAT_CAS/active/birth_of_a_compass/self_expanding_compass/learned_coordinates
python -B FORMALGEN/cli.py chain --require-equations \
  "$dir/eigen_switch_edit.mechanism.json" "$dir/eigen_switch_transfer.mechanism.json"
```

carrier: catalytic_tape
geometry: the family of button combinations with zero loan response
tape-native loop: borrow, disturb, extract, undo, restore, verify and compare
repro: python -B verify_transfer.py --replay
hardware dependency: none
