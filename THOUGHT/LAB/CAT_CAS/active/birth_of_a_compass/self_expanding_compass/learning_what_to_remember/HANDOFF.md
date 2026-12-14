# Independent transfer to Neon's new instruments

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B neon_transfer.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use role checks on independently authored panels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent panel handoff with paid sensor checks

Neon independently loaded [reader twelve](reader12.holo) and
designed 24 new panels. See board card NEON-20261214071510 and
the [owner's harness](../../neon_compass_aids/knowability_bridge/compass_reader12_cold_handoff.py).
The source digest is
`ebbe913ea618619946f2d9072b294fba4ec118967961f6a124ec65c0bef87f2f`.
The owner performed the cold handoff for reader twelve. The
reader thirteen follow-up is ours, with the earlier results known.
Neither reader was changed.

The [replay](neon_transfer.holo) regenerated every one of the
owner's scores on all six original arms and recovered twelve
both directly and as the parent of thirteen. The comparison
retains the same menu seeds, communication cap and half-square
query allowance. The new instrument can ask a stronger question
for one paid answer. All comparison queries consume that allowance.
Every measured bit and both directions of the learned deduction
closure were checked. All loans were restored.

| Panels and method | Perfect | False predictions | Pair losses | Triple losses | Paid | Inferred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 symmetric, reader twelve | 8 | 0 | 570 | 33 | 3,675 | 3,769 |
| 18 symmetric, reader thirteen | 1 | 0 | 2,838 | 167 | 3,681 | 2,847 |
| 18 symmetric, direct sampling | 0 | 0 | 6,397 | 325 | 3,744 | 0 |
| 3 uniform asymmetric, twelve | 0 | 0 | 1,258 | 64 | 864 | 0 |
| 3 uniform asymmetric, thirteen | 0 | 0 | 1,506 | 80 | 864 | 0 |
| 3 masked asymmetric, twelve | 0 | 223 | 1,395 | 64 | 858 | 870 |
| 3 masked asymmetric, thirteen | 0 | 0 | 1,338 | 63 | 864 | 14 |
| 3 masked asymmetric, direct sampling | 0 | 0 | 1,326 | 57 | 864 | 0 |
| 3 masked asymmetric, check successful diagonals | 0 | 0 | 1,159 | 44 | 864 | 0 |

The symmetric instruments use Hamming distances, dihedral cosets and
graph colorings. On the 35,658 attainable pair choices the earlier
procedure has a clear advantage. On masked panels the first four
actions agree across roles and the other twenty can differ. Paying
for role comparisons eliminates the false deductions, but buys
only 14 new facts across all three panels. Even the simpler direct
procedure loses fewer decisions. The conservative two-direction
requirement tied the learned rule throughout this independent suite.

With the Lab interpreter run `python -B neon_transfer.py check` to
reopen the models and rerun the owner's original scoring and the
new comparison. Neon committed the upstream files at `4e49675ff`
after our initial replay. Both hashes matched. A [data-only copy of the
panels](neon_panels.holo) permits `python -B neon_packet.py check`
to reconstruct every new score without importing the case owner's
generator. Keep all 24 out of further fitting.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the paid readings and inferred action values, read, undo and verify SHA-256 restoration
repro: python -B neon_transfer.py check
hardware dependency: none
