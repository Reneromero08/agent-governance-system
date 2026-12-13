# Getting the answer and being able to send it are separate tests

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning

The final reader solved **6 of 15** independently authored Lab problems
under both original limits. Its starting procedure in the same packet
solved **3 of 15**. All three starting successes survived. The final
reader matched the four-port certainty test with private context and
whole probes, then added both public-context tasks with sign readings.
This cleared the [registered threshold](PROTOCOL.md) of two additional
tasks and no losses. Nine published problems remain unsolved by this
reader. The [benchmark's own solver](../../../../../_refactor/HANDOFF.md)
solves all 15.

The tasks at `c28bc245` predate this experiment. Their public description,
limits and reference outcomes were known to the experimenter. The
earlier curriculum used a private receiver context. No benchmark table,
reference program or transfer result entered neural training. Treat this
as transfer to existing public tasks. It provides no estimate of success
on future peers or a separately commissioned blind test.

## What transferred

The [same core](../learning_to_inquire/reader3.holo) emits four
procedures for acquiring information. Each reader has the same
response catalogue, question budget, one decision tree construction
and the same exact procedure for compressing that tree. Only the
active scoring expression varies. The final rule counts pairs
separated by a question that share a receiver context and would need
different answers. The earlier analytic heuristic is identical at
these prices. No new weight fit took place.

| Active procedure | Complete tree under read limit | Also meets symbol limit, cold verified | Matched shuffled orders meeting both |
| --- | ---: | ---: | ---: |
| Initial | 9 | 3 | 146 / 480 |
| First | 11 | 5 | 179 / 480 |
| Second | 10 | 4 | 149 / 480 |
| Final | 13 | 6 | 211 / 480 |

The 480 orderings are 32 repeats on the same 15 tasks. They test
sensitivity only. All 32 matched orderings preserved both wins on
certainty. The public curve with sign measurements was order-sensitive,
with 30 of 32 successful orders for the final reader versus 29 for
the initial one. Both readers succeeded on the public curve with
whole probes in 21 shuffled orders despite failing in canonical order.
The headline count is the complete canonical suite, with no case
selection or independence claim for repeated rows.

## Where it failed

An observer who stops as soon as it knows enough to answer may have
lost its chance to learn **how the receiver can interpret its message**.
After the frozen run, [a separate audit](witness.py) recomputed every
canonical split by explicitly counting separated pairs. It then found
the minimum number of symbols required by each completed tree using
clique bounds and an independent Z3 check.

| Final tree | Published symbol budget | Minimum on this tree |
| --- | ---: | ---: |
| Private certainty, sign readings | 8 | 16 |
| Private curve, six sign readings | 12 | 17 |
| Private curve, whole probes | 12 | 14 |
| Clock with lag 1, 2, 3 or 5, four cases | 2 each | 3 each |

Better compression alone cannot fix these seven cases. Two further
failures lacked even a complete decision tree within the required depth,
the private curve with five sign readings and the public curve with whole
probes. On the private curve with six signs, the old tree needed 15
symbols and the new one needed 17. Both fail at 12. A gain in completed
tasks can coexist with worse intermediate costs.

In the clock example the reader measures the fourth moment D, learns
the answer and stops. Values −2, −1 and 0 must then be distinguishable
pairwise at different receiver contexts. That requires at least three
messages. The [outside study](../../../../../_refactor/HANDOFF.md)
shows that one more measurement of a lag the receiver already knows
lets the sender use two symbols. Here the information value of that
measurement for the answer alone is zero.

## Verification and costs

The [discovery packet](senders.holo) holds all failures, canonical
encoders and order checks. The final procedure scored 817 candidate
splits and used 215 color assignments including failed assignments,
versus 908 and 144 respectively for the starting rule. These work
units have different costs. Each reader received one greedy build and
the same complete compression algorithm per task.

For the six final successes, serialized programs total 15,702 bytes.
Across 18,912 legal rows the sender used 19,350 question reads.
Four-port deployments were also run with the original reversible
phase apparatus for 12,936 phase trials. The clock check calculated
all 9,240 word signatures independently by direct integer summation.
The verifier checked the context-free sender and message-only decoder,
restoration on each transmission and all official ceilings.
[FormalGen and Lean](Sender.lean) cover message compatibility,
irreversible ambiguity at a shared leaf and one-bit restoration.
The finite deployments, coloring checks and measurements are empirical.

The [protocol](PROTOCOL.md) is at `755c197c`, the adapter and scorer at
`20e5ac6d`, and the sealed programs at `fd85adfc`. Run
`python -B run.py check` with Lab Python and Lean 4.35.0 on PATH,
then `python -B witness.py` for the independent retrospective audit.
[Results](scores.json) include every task, arm and failure.

carrier: catalytic_tape
geometry: a leaf can be locally sufficient and globally incompatible with a message budget
tape-native loop: borrow, acquire, transmit, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
