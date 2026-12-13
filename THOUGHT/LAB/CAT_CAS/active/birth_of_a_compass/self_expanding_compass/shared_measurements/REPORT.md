# An extra question can make a shorter message possible

The [return to the original clocks](CLOCKS.md) tests the learned
rule on the cases that motivated this study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks

The reader found a one-bit instrument on **314 of 320** regular devices
with two coordinates fixed after sealing. All six remaining devices
were infeasible under the allowed measurements. A separate algebraic
solver agreed with every decision across all four restrictions. Keeping
the old stopping point worked on zero regular devices. Searching all
single taps solved 17. A random legal choice solved four.

## What changed

Imagine three possible answers. The receiver knows which two are still
possible. The sender knows the answer but has only one bit to send.
A single assignment of bits to the three answers must give the same
bit to some pair. That pair defeats the code. A shared reading can
tell both parties which code to use.

[From successful and failed transmissions](fit_share.py), the learner
selected six clauses. They have a short interpretation. **Find two
receiver pairs that force opposite readings.** The third pair can
give either answer. Then after either reading at least one edge is
gone, and the remaining graph can be colored with two symbols. If
there are no two forced opposites, some reading leaves every edge
possible. These statements are exact for this binary triangle game.

The reader fitted 6,120 mask trials on 24 eight-tap calibrations, with
473 successes. It classified 4,080 of 4,080 validation trials correctly
on 16 more devices, including 329 successes. All 27 support signatures
occurred during fitting. Exhaustive search over the 64 possible binary
sender functions independently confirmed the rule on those signatures.
The transfer test changes the number of taps and the constraints on
them. It reuses the same small set of signatures.

The [updated native core](shared.holo) encodes the six selected clauses
on 27 phase prompts. A constrained update changed 2,096 EIGEN_BUDDY
parameters using 1,212 derivative rows. Reopening the child and its
parent recovers the program directly from the change in responses.
I supplied the trigger for reconsidering a failed transmission,
the language of conjunctions, the fitting algorithm and the linear
compiler after seeing the [outside failures](../outside_handoff/REPORT.md).
This is a separate study. It earns no additional uninterrupted generation.

## Scaling the choice of an observation

Each regular device allows one parity of a subset of its wires and one
message bit. The [sealed family](families.holo) holds six linear systems
per hard device. A mask fixes a reading on an edge when it gives that
reading on the center and zero on each generator. The choice of pins
was derived from the complete family hash after commitment. A pin fixes
one mask coordinate. All counts below are out of 64 regular devices
per row. The central comparison uses two pins.

| Wires | Free | Two pins | Gain over stopping, paired 95% interval in points | Single tap, two pins | Random, two pins | Four pins | All off |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8  | 64 | 63 | 98.4 [95.3, 100] | 17 | 4 | 42 | 0 |
| 16 | 64 | 62 | 96.9 [92.2, 100] | 0 | 0 | 45 | 0 |
| 24 | 64 | 63 | 98.4 [95.3, 100] | 0 | 0 | 50 | 0 |
| 40 | 64 | 63 | 98.4 [95.3, 100] | 0 | 0 | 55 | 0 |
| 64 | 63 | 63 | 98.4 [95.3, 100] | 0 | 0 | 48 | 0 |

All five widths passed the [registered test](PROTOCOL.md). The intervals
resample devices within each width conditional on one learned rule.
The other columns reuse these same devices. All 40 easy controls
succeeded at the old stopping point with no new read. All 40 common-word
controls were correctly refused. Both results held for every restriction.

| Wires | Rows per family | Mean bytes per family | Mean bytes for four replies and single taps | Total solve steps, two pins | Total taps selected, two pins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 36 | 258 | 398 | 1,400 | 222 |
| 16 | 84 | 643 | 541 | 6,247 | 475 |
| 24 | 132 | 1,268 | 685 | 16,101 | 751 |
| 40 | 228 | 3,203 | 967 | 39,101 | 1,200 |
| 64 | 372 | 7,823 | 1,396 | 113,989 | 2,016 |

At 40 wires the domain contains 1,099,511,627,775 nonempty masks. At
64 it contains 18,446,744,073,709,551,615. Only width eight was fully
enumerated, with 255 masks on each of 72 nontrivial devices. A solve
step counts a row elimination or back substitution. Constructing
the families required 61,344 rows in 2,160 systems. The four restriction
queries used 1,265,331 solve steps in total. These are work counts,
excluding the cost of generating and checking the single-tap tables.
The observation ceiling stayed fixed while the number of underlying
tap operations and the computation grew. There is no demonstrated
advantage over the direct algebraic reference at equal compute.

## Cold checks

The policy, family and [answer packet](instruments.holo) occupy 754,963,
959,573 and 304,737 bytes. After reopening, [an independent check](check_share.py)
verified 4,118 contradictions by XORing the claimed source equations
and checked positive witnesses against their rows. A different pivot
order and pairwise center differences gave a second feasibility check.
For each feasible code both endpoints ran on each center, all generator
increments and three sampled combinations. The centers and increments
cover every attainable bit. Across all devices and restrictions, 101,740
transmissions used 7,843,456 reversible tap operations, restoring each loan.

[FormalGen and Lean](Shared.lean) checked six locked obligations on
two-coloring, affine constancy given linearity, combining equations,
contradiction and restoration. The implementation and estimates were
checked separately. The edited parameters reproduced the 384 earlier
trees, 144 controls, all 15 outside task records with their shuffled
orders and [earlier regression history](scores.json).

The [protocol](PROTOCOL.md) was registered in `05d0a4c8`, implementation
in `991eed49`, program and families in `059246aa`, answers in `f198a600`.
Run `python -B run.py check` with Lab Python and Lean 4.35.0. It repeats
the fit, family construction, answers, checks and five focused tests.

carrier: catalytic_tape
geometry: binary separation of receiver contexts by choices of parity
tape-native loop: borrow, read, transmit, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
