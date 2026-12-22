# More distinct options, no additional solves

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_priority_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve evaluation diversity before future tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic failed prospective priority selection for compass-counterfactual/039

**STOP_LOCAL_TUNING.** The Compass preserved different judgments before
the task was known. Its chosen memory added zero solves to absolute
correlation alone. A different memory of the same size covered four
additional tasks. That memory was identified after grading.

[Preregistration](PRIORITY_MEMORY_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/039.plan.json)
· [Price](../../../../_research/gates/compass-counterfactual/039.result.json)
· [Paired results](priority_pairs.json) · [Ledger](priority_ledger.json)

## What the Compass chose

On 64 invented panels of clipped subtraction computations, each priority
nominated eight of 64 partial programs. The selector maximized the union
of the four lists. Of 10,660 trios alongside fixed correlation (ID 41),
exactly one won. It stored IDs 3, 9, 37 and 41 in
[priority_memory.holo](priority_memory.holo). This happened before the
independent confirmation bank or either transfer panel was generated.
The selection bank contained no task labels or exposure or difference
macro. The [criterion](priority_memory.py), search and fixed anchor were
engineered. No priority was refitted and no neural weights were updated.

| Memory | Selection /32 | Confirmation /32 | Exposure /16 | Difference /16 |
|---|---:|---:|---:|---:|
| Live | 29.28 | 28.70 | 6 | 6 |
| Prior success coverage | 24.30 | 23.05 | 6 | 7 |
| Practice top three | 20.11 | 20.23 | 6 | 6 |
| Shuffled identities | 26.44 | 25.56 | 6 | 6 |
| Correlation alone | 8 | 8 | 6 | 6 |
| Absolute error alone | 8 | 8 | 1 | 1 |
| Corner interpolation | — | — | 0 | 0 |
| 95th percentile by family | — | — | 7 | 8 |
| Best combined team, retrospective | 24.47 | 24.55 | 8 | 8 |

The first columns are mean distinct nominations per panel. Live kept
362 more positions over 64 [confirmation panels](priority_validation.json)
than coverage, clearing the required 64. All row reversal checks passed.
The [selection bank](priority_selection.json) and confirmation bank
share a generator. Neither establishes transfer by itself.

## Where the useful differences were

The [sealed routes](priority_programs.json) returned the shortest exact
calibration fit, with ties by code then rule ID. No blind routing.
For every team in each family the number of routed successes equaled
the number reachable by any member on that task set. Better routing of
these same outputs could not have rescued the chosen team.

Across both families, 5,456 teams solved 12, 4,036 solved 13, 1,086
solved 14, 81 solved 15 and one solved 16. All teams contained the
anchor. The following is an exhaustive **post-score** incidence check,
using zero-based case and priority IDs. These are all cases solved by
any individual when the anchor failed.

| Case | Successful priorities |
|---|---|
| Exposure 7 | 4 |
| Exposure 9 | 17 |
| Difference 4 | 0, 5, 16, 18, 20, 27 |
| Difference 5 | 20 |

Consequently any team reaching 16 needs 4, 17 and 20. Those three
suffice, as independently checked at lexicographic index 3246. They
capture the entire attainable union here. The remaining 16 tasks were
unsolved by every individual. This ceiling concerns the frozen search
only. No rule from the winning trio was in the selected trio.

There is a concrete recurrence. In [038](archive.md) rule 17 was the
only independent solver of chain 2. Its prior training successes were
a subset of 37's. Here it alone solves exposure 9. Its expression
`*l~~u` minimizes the product of candidate mean and the fraction of
rows below target. Rule 4 minimizes the smaller of standard deviation
and covariance. On normalized bytes that is covariance, so it favors
negative association. Rule 20 caps target error using a target second
moment. These explanations follow the [interpreter](search_policy.py).
Repeated specialist success motivates studying *which errors another
strategy can repair*. The gate does not validate a selector for that.

## Costs and limits

Each search independently used at most 32 active partials for six rounds.
All four returns were available to each full team. Search results were
cached once per task and priority. The selected arm paid for both probe
banks, reversal and all team comparisons per family. Probe generation
used 11,269 vector subtractions on 64 rows and 516,096 priority scores.
Each deployment vector spans 160 rows. Each family had 2,560 calibration
rows and 34,484,688 grading rows. Counts are work units with different
row lengths. Reused [035](bytecode.md), [036](feedback.md) and
[037](search_rule.md) training costs are common sunk inputs.

| Arm | Exposure vectors | Difference vectors | Exposure scores | Difference scores |
|---|---:|---:|---:|---:|
| Live with setup | 3,025,028 | 2,777,011 | 967,808 | 996,259 |
| Prior coverage | 2,800,819 | 2,537,592 | 440,259 | 447,978 |
| Correlation | 676,249 | 588,768 | 99,565 | 98,389 |
| Complete standalone cache, search only | 29,339,394 | 23,633,136 | 4,653,544 | 4,089,911 |

The live packet used 1,609 bytes. First census used 0.93 CPU seconds
for setup and 30.10 for fitting and sealing routes, 43.36 CPU seconds
total, 45.90 elapsed and 420,704 KiB peak RSS. Limits are per deployment.
The cache exists for the census only. The fixed families share image
streams, grammar and some target behaviors. Counts are not independent
draws or a claim about unrestricted tasks.

Plan `bca3ca902`, implementation `1e73d31c8`. After scoring, corrected
the independent verifier to read selection votes from the nested train
field. No change to the selector, tasks, outputs or criteria. Independent
execution checked all blind program predictions, 341,120 routing decisions
and all team scores. Replay reproduced all six records byte for byte.
The registry's failed correctness flags mean no qualifying live-only
solve on either family. Reproduce beside this file.

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_priority_memory.py
../../../../../../.venv-linux/bin/python -B -W error audit_priority_memory.py check
```
