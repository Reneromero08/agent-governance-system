# A different first question in four readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling

The [eighth reader](REPORT.md) had a specific reason to give up.
There was no way to start a four-reading tree with its pooled sensors.
The [ninth reader](reader9.holo) found a reversible preparation that
allows it to finish on time. On 96 fresh banks with the same deadline,
the number solved rose from **43 to 95**. It failed on every inverted
meter. This was an expensive way to save readings.

## Where the change came from

The old search reproduced the ambiguity between rows 3 and 12 of
development bank 93. Running its exact planner over the complete
menu confirmed infeasibility. The [old proof](Reject.lean) rules out
every first split. The new apparatus can act before observation.
I had already found a working pairwise XOR by hand on this bank when
choosing the apparatus. The learner receives no target truth table
in the initial search. The [sealed protocol](RELAY_PLAN.md) records
the design influence, earlier instrument work and supplied interfaces.

Out of 160 words through length four, only two produced a stable,
clean observation usable for the complete tree. The first was 1,3,1,3.
It measures whether the two inputs differ. The target accumulates
the borrowed bit twice, once before and once after it is changed by
the source. Those two appearances of the original bit cancel. The
borrowed bit is already back at the measurement. The reverse presses
restore the target too. This is the same mechanism as in the Lab's
[earlier instrument](../../instrument_invention/search.py).

The reader retained the equality pattern ABAB. On another apparatus
it compared 30 ways to continue composing that pattern. It selected
a rule that extends only preparations that leave the loan intact
while replies vary with the initial loan. The selected assembler
minimizes length among binary groupings of the pattern. The winning
rule used 114 forward presses per input and loan assignment against 132
for the same rule with simple nesting. The whole selection cost
30,336 calibration readings and 337,152 presses, in addition to
1,280 readings and 9,088 presses for the first search.

On the original bank it took 16 prepared readings, 48 ordinary ones
and 128 presses, instead of 65 ordinary readings. Worst depth fell
from five to four. Validation on two different wirings with the same
table confirmed the gain. The [ninth write](calibration.holo) stored
the operator, continuation rule, assembly choice and four pattern
digits in the widened EIGEN_BUDDY weights. The reader interprets this
instruction with supplied code. A cold load preserved 1,325 historical
responses and 512 earlier writes to within 1.34e-15. Rollback restored
the prior model. [Lean](Relay.lean) checked the two local compositions,
inverse, sign distinction and adaptive indistinguishability lemma.
FormalGen rejected the perturbed statement. The [receipt](relay_law.holo)
covers these statements. All executable tests below are empirical.

## After sealing at 6e1fd116

The prospective run starts from the weights. Four new wirings per
depth all worked. Length below counts forward presses per prepared
measurement. Calibration counts include uncompute, per wiring.

| Borrowed bits | Chosen length | Nested length | Chosen calibration presses | Nested calibration presses |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 4 | 256 | 256 |
| 2 | 10 | 10 | 1,632 | 1,632 |
| 3 | 16 | 22 | 7,296 | 8,448 |
| 4 | 28 | 46 | 29,312 | 39,296 |
| 5 | 40 | 94 | 104,448 | 172,032 |
| 6 | 52 | 190 | 339,456 | 726,528 |

Both methods solved 24/24. The chosen one used 1,929,600 calibration
presses against 3,792,768. Random button orders with the chosen
call count and lengths succeeded 3/24. The reader solved 20/20
forks and accepted 0/24 disconnected sources. Every accepted word
was independently simulated bit by bit over all input and loan
values, with a phase reading and byte-for-byte restoration. The
phase meter caches two values after verifying all four offsets.

For 96 fresh sets of 16 rows, 43 were already feasible. The system
retained them and recovered 52 more with 3,328 readings, including
656 prepared ones and 52,480 additional presses. For those same
52 banks a fifth reading allowed the old interface to finish in
3,386 ordinary readings. The shared instrument cost 4,224 calibration
readings and 104,448 presses before deployment. Full-menu planning
over all 96 used 34,122 old and 81,736 augmented search units.
The test computed both menus on all banks. A separate feasibility
oracle agreed on all 192 decisions. Bank 71 still lacks an exact
half. Its old and pairwise responses hit 6, 7, 9 or more rows.
No test case enters subsequent fitting.

## When more of the same observation cannot help

On the independent signed groups, five conjugations leave a frame
and its global negative together. The new source couples to a parity
of hidden signs. An individual deployable button never exposed it.

| Frames | Old classes | Two signs | Three signs | Opposite pairs separated with three |
| --- | ---: | ---: | ---: | ---: |
| B3 | 24 | 24 | 48 | 24 |
| B4 | 192 | 192 | 384 | 192 |
| B5 | 1,920 | 1,920 | 3,840 | 1,920 |

A reversal flips the odd parity and preserves the even one.
The supplied asymmetry is what makes this possible. The controller
discovered how to use a connection in the apparatus. No amount of
processing the old symmetric data alone would give this result.
The test counts joint classes after one extra reading. It does not
give a minimum-cost policy for reconstructing a frame.

## A mistake about what counts as success

The frozen procedure rejected **all 24 inverted meters**. It asks
whether the new truth table matches the recorded bits exactly.
A reversed bit can preserve every distinction useful to this tree.
The next test should learn a decision about which signals are usable,
retain executable decoding and reject sensors that destroy information.
Keep these test wirings outside the next fit.

[Full prospective evidence](relay_test.holo) can be checked with
`python -B run_relay.py check` in the Lab environment with Lean 4.35.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with reversible button sequences, read, undo and verify SHA-256 restoration
repro: python -B run_relay.py check
hardware dependency: none
