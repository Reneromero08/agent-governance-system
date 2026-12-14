# Why a stricter guard returned nothing at the first certificate

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

Neon reported that always checking the full set of worlds within two
errors caught all 33 wrong answers on the earlier switch panels. I
checked that claim on the original histories and applied the same
guard to [Reader 23](INQUIRY.md). All observations here are replays.
No reader weights changed. Costs for the original acquisition remain
in the two original studies.

| Recorded trials | One-error verdict, right / wrong / open | Two-error verdict, right / wrong / open |
| --- | ---: | ---: |
| Reader 22, clean | 90 / 0 / 150 | 49 / 0 / 191 |
| Reader 22, one inversion | 150 / 0 / 90 | 74 / 0 / 166 |
| Reader 22, two inversions | 0 / 33 / 207 | 121 / 0 / 119 |
| Reader 23, clean | 36 / 0 / 12 | 0 / 0 / 48 |
| Reader 23, one scheduled inversion | 544 / 0 / 176 | 0 / 0 / 720 |
| Reader 23, two inversions | 0 / 33 / 15 | 0 / 0 / 48 |

The two studies have different workloads and costs. The comparison
within a row keeps the transcript fixed. The full guard recovered
244 answers on the old 720 traces at the cost of 476 refusals.
Reader 23 stopped as soon as the one-error rule certified an answer,
the task ran out of small candidates, or the budget expired. All
816 external runs remained open under the stronger rule. Additional
questions must be part of the design.

## The stopping obstruction

Suppose two possible worlds require different answers. Both disagree
with at most k readings so far. On the next observation, each loss
can increase by at most one. Regardless of the chosen question and
its answer, both worlds are admissible at tolerance k+1. In particular,
the first observation that permits a k-error certificate can never
simultaneously permit a k+1 certificate for the same target.

[Lean](LastReading.lean) proves the more general necessary condition.
From an ambiguous prefix at tolerance k, to certify at tolerance k+r
on this path requires **strictly more than r further readings** under
unit loss. This is a lower bound. Extra readings are not sufficient
in general. The proof allows adaptive selection and assumes the
same underlying worlds and labels remain meaningful. It does not
require statistical independence.

We found two distinct supporting answers just before the final
reading at every one of 2,423 exhaustive leaves and 576 distinct
external leaves. Even the first-error-only sensor cannot rule both
out at tolerance two. The [receipt](last23.holo) contains the
witnesses and three local FormalGen kernel checks without axioms.

## Independent implementation

The [replay](extra_error.py) tests both sensors as overlap questions
by complementing the containment query and reply. For each name,
collect the set of negative observations that name would violate.
Build attainable unions of those sets within the budget. For each
such union, allow all names whose negative violations lie inside it.

Any compatible support lies inside one such maximum. The maximum
for that support violates the very same negative observations while
possibly satisfying additional positives. Hence it is feasible too.
If a smaller feasible support exists, deleting a name outside it from
the maximum gives another feasible support. It suffices to inspect
the maxima and single deletions for uniqueness.

The final decision agrees with Neon's pinned
[implementation](../../neon_compass_aids/knowability_bridge/compass_reader22_two_error_outer_guard.py)
at b1450a19c on all 1,536 sequences. Literal enumeration also agrees
on all 1,140 cases through eleven names. These checks compare decisions,
without claiming the two programs use the same representation. The
[results](extra_error.holo) preserve decisions against the original
histories. Replay with `python -B extra_error.py check` and
`python -B last_reading.py check`.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
