# A backup selected before transfer repaired two new failures

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_repair_team.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn directed rescue from prior execution failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic two verified rescues and stopped competitive transfer for compass-counterfactual/040

**STOP_LOCAL_TUNING.** The Compass selected rule 17 in advance from
aligned failure records. The primary abstained on exposure 5 and 6.
Rule 17 supplied both answers, and removing it lost both. The other
family saw no gain. Simple greedy selection chose exactly the same team.

[Protocol](REPAIR_TEAM_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/040.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/040.result.json)
· [Prices](repair_pairs.json) · [Ledger](repair_ledger.json)

## How a backup earned a slot

The [rehearsal](repair_practice.json) included 64 fresh four-input
programs, with 42 standalone searches on each. Absolute correlation
(rule 41) solved 36. Only eight of its other 28 tasks were solved by
any strategy. The [learner](repair_selector.py) received only the
success sets. For each directed pair it recorded where the first failed
and the second succeeded. It chose three backups for rule 41 to cover
the most such failures, with the [registered tie rules](REPAIR_TEAM_TEST.md).

| Frozen backup | Total rehearsal successes | Rehearsal repairs of 41 | New repairs |
|---|---:|---|---|
| 0 | 28 | 57 | None |
| 17 | 29 | 18, 41, 55 | Exposure 5 and 6 |
| 23 | 29 | 4, 31, 43 | None |

The three covered seven different misses. They were stored in
[repair_team.holo](repair_team.holo) with the primary before any
five-input cases. No external examples or historical transfer grades
entered selection. The experiment designer supplied the training
distribution, priorities, primary, objective and control flow.
The learner chose the backups. Repair means a different strategy
succeeded from the same examples after the primary abstained.
There was no modification of the primary or neural weight update.

## What transferred

| Selection | Exposure /16 | Difference /16 |
|---|---:|---:|
| Primary alone | 6 | 8 |
| Strongest three by total wins, plus primary | 6 | 8 |
| Prior priority diversity | 6 | 8 |
| Learned team | 8 | 8 |
| Greedy repair | 8 | 8 |
| Three largest individual rescue counts | 8 | 8 |
| Retrospective 039 team | 8 | 8 |
| 95th percentile, all 10,660 teams | 8 | 11 |
| 95th percentile, 199 misaligned rehearsals | 8 | 11 |
| Corner interpolation | 0 | 0 |

The [sealed programs](repair_programs.json) show that the primary
returned no code on either rescued case. Deleting 0 or 23 had no cost.
Deleting 17 dropped the live team from 16 to 14. Rule 17 was necessary
within the deployed team. Across the whole pool rule 27 also solved
exposure 5, and 28 also solved exposure 6. Rule 17 was the only one
covering both. It also made unique contributions in [038](archive.md)
and [039](priority_memory.md). This run selected it prospectively.

The primary returned no false calibration fits on the transfer cases.
Neither a more elaborate tie-break at deployment nor omniscient routing
of these four outputs could have added a solve. Transfer failures on
difference all remained unanswered or incorrect across the chosen team.
The full pool could solve 12 difference cases and eight exposure cases.
The failed correctness flag in the difference registry row denotes
absence of the required rescue witness. The reversal control passed.

## What the objective failed to distinguish

The [selection record](repair_selection.json) stores the directed sets
as bit masks. Read bit j of edges[41][i] for a repair of primary 41 by
rule i. Five teams tied after all three numeric criteria. Each contained
17 and 23, with the last slot going to 0, 5, 16, 18 or 22. The first
four repaired the same practice case, 57. Only 22 repaired case 34.
The protocol picked 0 by ID. Using the sealed scores after grading,
the first four teams solved 16 each. The fifth solved 19.

The sole team scoring 20 used 17, 22 and 24. Its practice coverage was
only five. Rule 24's sole primary rescue on rehearsal was already
covered by 23. On transfer, 24 alone solved difference 10 while 22 alone
solved difference 13, 14 and 15. Thus even retaining the full set of
practice-optimal teams would have excluded the best future one.
These are retrospective bounds. No team was changed after scoring.

## Accounting and replay

Rehearsal used 61,178,092 fit vectors of length 144, 930 screen vectors
of length 625, 1,826 accepted-target vectors on calibration and 1,649-row
blind batches, and 8,820 blind prediction vectors. Ranking evaluated
8,917,115 candidates. Full rehearsal costs were charged to each learned
family separately. The shared prior libraries and fixed search rules
are sunk. Each team had four searches available per external case.
We ran all of them for attribution. The software packet used 1,591 bytes.

| Work including setup where applicable | Exposure | Difference |
|---|---:|---:|
| Live vector subtractions | 64,075,663 | 63,371,346 |
| Primary alone | 665,602 | 515,760 |
| Live priority scores | 9,383,289 | 9,268,679 |
| All standalone deployment searches, vectors only | 29,584,275 | 23,514,498 |

Each family used 2,560 new calibration and 34,484,688 grading rows.
The first census used 29.91 CPU seconds for rehearsal and selection,
27.41 for deployment fits and routing, 64.43 total CPU seconds,
65.97 elapsed and 420,704 KiB peak RSS. These are finite constructed
cases with shared operations and images. No general statistical claim.

Plan `4c07027e9`, implementation `f86a80923`. Independent execution
checked rehearsal outcomes, 1,764 directed masks, selection, 341,120
routes, deletions, predictions and margins. Replay reproduced all six
records byte for byte. Run beside this report.

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_repair_team.py
../../../../../../.venv-linux/bin/python -B -W error audit_repair_team.py check
```
