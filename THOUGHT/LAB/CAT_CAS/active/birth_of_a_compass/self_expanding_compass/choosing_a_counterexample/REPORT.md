# The reader chose a case that defeated its own rule

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software

The Compass used earlier mistakes to choose new tests. One of its
chosen cases ruled out the procedure it had been using. After the
resulting weight edit it solved **760 of 760 fresh cases**, against
748 on rollback. It generated 56.3% fewer allowed pairings. The
job count, slot count, mark decoder and search instructions stayed
fixed. This is an improvement to a bounded representation and
question selection procedure. The experimenter supplied the
language of possible changes and the tests for whether a marking
is acceptable.

## Why the old rule failed

[The previous reader](../learning_the_objects/REPORT.md)
distinguished repeated records. It still allowed a record to
stand in for a different one starting at the same vertex. The
[third request](committee.holo), diagnostic index 793, exposed
the consequence. On nine vertices and 64 directed records the
incumbent marked 23 and violated conservation at vertex 3.
The replacement marked 22 and passed. The number of marks is
a diagnostic here. It is not the amount transported.

The learner replaced the shared-start test with record identity.
Its other test still connects an arrival and a departure at the
same vertex. It chose program 4103 instead of 4091. The guard,
direction, tie order and truth table 325 did not change. This is
a selection from the retained family. It required no new join
primitive or supplied example of the correct repair.

## What selected the case

The learner recovered the 48 remaining interpretations from
the earlier development packet, including both weight edits.
It predicted whether the first edit had failed by comparing
proposals before and after the second on 297 development cases.
The 41 recorded errors and their corrections supplied the labels.
No previous final test, declined example, Q57 score or historical
failure bank entered training.

Seventeen of 48 candidate statistics fit the history exactly.
The simplest by the fixed tie order was whether the total number
of marks changed. The reader scanned a newly generated stream of
4,096 networks. It asked for a verdict only when surviving rules
disagreed by this statistic. Distinct actions on the same case
were checked separately. Passing actions stayed in the family.

| Selection | Cases scanned | Cases requested | Markings checked | Searches | Allowed pairs | Survivors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned comparison | 4,096 | 7 | 14 | 10,937 | 5,183,588 | 16 |
| First cases | 7 | 7 | 7 | 42 | 3,948 | 48 |
| Any marking difference | 119 | 7 | 14 | 714 | 434,232 | 48 |
| Shuffled history | 4,096 | 0 | 0 | 24,576 | 15,340,980 | 48 |
| Every interpretation on every case | 4,096 | 4,096 | 4,262 | 24,576 | 15,340,980 | 16 |

The earlier history comparison cost another 594 searches and
14,314 allowed pairs per fitted selector. The case allowance
was matched. The work of choosing a case was unequal. A direct
software veto can be much cheaper than a search. This study
makes no speed claim.

Indices 470, 685 and 793 reduced the population to 40, 32 and
16. The last four requests produced different legal solutions
and eliminated nothing. After sealing selection, checking every
program on every diagnostic case found exactly the same 16
survivors. In that full pool there were 17 cases that could veto
some interpretation, nine that could veto the incumbent and
none that could veto the selected rule.

**The choice of statistic is fragile.** In a post-selection
[comparison](coverage.json), only nine of the 17 equally fitting
statistics would have reached this survivor set in seven requests.
Eight would have left all 48. Some alternatives needed just three
requests. None of these observations was used to change the choice.
The unresolved problem is how to choose among equally predictive
ways of asking a question without a lucky enumeration order.

## Transfer after committing the native edit

The learner checks the incumbent's actual failure and the new rule
on all requests and 297 earlier development cases. A three-digit
quaternary address in the inherited EIGEN_BUDDY weights selects
from the pinned 48-entry table. Zero means retain the incumbent.
The writer reused the earlier channel shift. All 1,049 requested
outputs were locally independent. One update used 1,049 gradient
rows, changed 2,096 parameters and reached maximum error 1.14e-12.
The preceding programs still decoded correctly. The weights
depend on the base, address table and readout convention in the
lineage. A standalone network cannot reconstruct the experiment
without them.

| Frozen arm | 11 named graph topologies | Larger generated cases | All |
| --- | ---: | ---: | ---: |
| Incumbent after rollback | 433 / 440 | 315 / 320 | 748 / 760 |
| New rule, greedy | 26 | 84 | 110 |
| New rule, fewest first | 19 | 41 | 60 |
| New rule, truncated search | 53 | 108 | 161 |
| New rule, inherited recursive search | 440 | 320 | 760 |
| Conventional exact flow | 440 | 320 | 760 |

The 760 directed inputs were distinct. They include 78 with zero
flow and 492 with multiple optimal cuts. The independent verifier
checked the whole family, including 333 cases with coupled free
vertices. It also enumerated every legal cut on 200 small inputs.
All 12 gains came from former declines and there were no regressions.
The directed conversions are supplied. Multiple cases on the
same named graph are related. The population reaches 257 vertices
and stays under the same conservation law.

Both readers made 5,539 search attempts on 483,735 jobs and
483,869 slots. Every case had identical attempt counts. Allowed
pairings fell from 16,101,730 to 7,032,108. This measures search
space, not elapsed time. The improvement here is relative to the
earlier reader, with no claim of outperforming exact flow.

## Reproduction and limits

[Protocol](PROTOCOL.md) 63b78d75, [selected questions](committee.holo)
1b6a8c05, [student](student.holo) 4297a47c and
[held-out proposals](plans.holo) 89cda19f. The [audit](external.py)
needed an import qualification to disambiguate an older module
after freezing the plans. It changed no input or proposal.
[Scores](scores.json) include three rejected corruptions. Cold
processes reproduced all five artifact digests. Transfer through
borrowed buffers of 29,854, 35,700 and 686,621 bytes restored the
original SHA-256 values. FormalGen and Lean checked [conditional
lemmas](Evidence.lean) about vetoes, agreement and preserving
correct alternatives. They do not certify the entire program
or show that the chosen statistic always separates failures.
Replay with `python -B run.py check` in the Lab environment.

carrier: catalytic_tape
geometry: viable relational programs and closed directed sides consistent with a fixed boundary
tape-native loop: transfer the unresolved program family and its failure witnesses through borrowed bytes and verify restoration
repro: python -B run.py check
hardware dependency: none
