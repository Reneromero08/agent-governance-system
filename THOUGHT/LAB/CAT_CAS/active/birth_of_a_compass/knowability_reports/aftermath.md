# When the Compass paid for answers it already knew

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic induced rule with failed improvement and attribution for compass-counterfactual/043

**STOP_LOCAL_TUNING.** The Compass induced a different strategy from
its own histories. It solved 152/162 on fresh tasks, compared with
153 for its parent. Four rescues came with five lost successes.
Neither panel met the registered improvement threshold. The evidence
does not support a benefit from training on the failed histories.

[Plan](../../../../_research/gates/compass-counterfactual/043.plan.json) · [Protocol](AFTERMATH_TEST.md)
· [Registry](../../../../_research/gates/compass-counterfactual/043.result.json)
· [Prices](aftermath_pairs.json) · [Policy](aftermath_policy.holo)
· [Sealed decisions](aftermath_decisions.holo) · [Ledger](aftermath_ledger.json)

## The failure mechanism

In terrace case 3, the first two answers were **50 and 32**.
The Compass had narrowed the field to 300 programs by behavior.
Of 126 unused questions, 114 could still separate some of them.
It then spent six questions and reduced the field by **zero**.

| Question index | 105 | 104 | 0 | 3 | 8 | 11 | 17 | 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Answer | 50 | 32 | 0 | 0 | 255 | 255 | 0 | 0 |
| Survivors | 594 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |

The [post-score audit](audit_stalls.py) reconstructs the score without
another call to the target. The rule estimated 2.714 more readings for
the unchanged state. Its best forecast after an informative question
was 2.786. That question, index 101, would have split the 300 behaviors
into 22 groups, none larger than 135. Each purchase cost the same.
The rule preferred the unchanged state. The next decision repeated the
comparison with one fewer constant question available.

There were 29 such purchases across eight of the ten live abstentions.
The parent made none. The success-only control also made 12, so training
on failures alone cannot explain this defect. No claim that another
action would necessarily have solved these eight tasks.

## What is invariant

Let S be the remaining behaviors. A question with one possible answer on
S has a known reply and leaves S unchanged. With a fixed deterministic
target, equal costs and no side effects, a planner can compute that reply
for free and simulate the rest of any policy that bought it. This saves
a purchase. It holds for any finite catalog and any renaming of replies.
It need not hold if querying changes the system or gives a noisy sample.

There is also a constraint on an optimal forecast of remaining loss V.
For groups G formed by a free reading, under a uniform prior on S and
the same remaining budget,

    V(S) >= sum over groups G of (|G| / |S|) V(G).

The informed planner can always ignore the extra reply. The inequality
uses an optimal continuation and access to the same actions, including
the ability to replay a known reply. The learned forecast violated it
in the example above. Its labels came from how long an older policy took
on selected histories. Predicting those labels does not enforce the
value of additional information. Rejecting constant questions is an
analytic guardrail. Autonomous discovery of that constraint remains open.

## What was learned

[Training](aftermath.py) used only the 697 live readings sealed in
[042](active_reads.holo) and its public simulation. The learner saw
535 unresolved visits, including 91 from failed trajectories. It fit
a 29-node conditional expression before generating the transfer menus.
For each hypothetical answer group, the rule predicts remaining
deadline cost. The strategy averages that forecast over the possible
replies assuming uniform surviving behaviors.

The first split used total ordered collisions across all 128 questions.
This is the sum over distinct ordered pairs of programs of 128 minus
their Hamming distance on the menu. The learner chose the feature
and threshold. Of 113 visits above 19,506,154 collisions, 63 belonged
to failed histories. Below or at the split it was 28 of 422. These
are repeated training visits and the raw count depends on group size.

At 24 distinct survivor counts the fitted rule gave different estimates
to groups of the same size. One branch recovered a known criterion
from [042](active_reads.md). When the best available column left zero
pairs tied, all 108 such training visits finished in one more reading.
The parent already rewards this property. The learner was given
collision counts as possible features.

The coordinator supplied the catalog, feature vocabulary, regression
procedure, averaging rule, objective and eight-read budget. The
Compass chose the splits, thresholds, leaf costs, queries and emitted
programs. It received no test for zero or instruction to avoid a
constant column. This is a software policy update, with no neural
weight change or autonomous revision of the learning procedure.

## External test

Each cell shows exact solves and deadline credits out of 81 tasks and
648 credits. An exact solve on read t earns 9−t. No arm made an incorrect
declaration on the grading panels. The registry's validity flag includes
the required improvement and intervention witnesses. Its correctness
failure reflects those missing conditions.

| Rule | Canopy | Terrace | Total paid reads |
|---|---:|---:|---:|
| Induced | 77 / 403 | 75 / 382 | 663 |
| Parent | 75 / 396 | 78 / 382 | 671 |
| Entropy | 80 / 407 | 81 / 393 | 657 |
| Minimum collisions | 79 / 404 | 81 / 393 | 659 |
| Minimax | 77 / 384 | 77 / 351 | 715 |
| Immediate singleton | 76 / 387 | 76 / 374 | 687 |
| Projected collisions | 79 / 402 | 78 / 386 | 665 |
| Size only | 75 / 398 | 80 / 396 | 657 |
| Shuffled training credit | 78 / 404 | 79 / 387 | 662 |
| Omit failed histories | 76 / 401 | 81 / 401 | 651 |
| Rename replies | 77 / 403 | 75 / 382 | 663 |

Gains vs parent were +7 and 0 credits. Against the strongest rivals
they were −4 and −19. Both required +9 on each shape. Renaming preserved
every decoded decision. Live recovered canopy 1, 8 and 26 and terrace 30
after parent abstention. Removing failed histories lost canopy 1 and 26
but kept terrace 30. Parent successes lost under live were canopy 3
and terrace 5, 32, 59 and 60. Shuffled credit won by one and five credits.
No further policy was fitted to the outcomes.

## Evidence

Plan `9e702f26b` preceded [source freeze](audit_aftermath.py)
`1c295ebfa`. The AGS graph linked the parent to the previous byte
library and [036](feedback.md). The [042 handoff](../../../../_refactor/handoffs/COMPASS-20261222040227.md)
motivated testing failures without supplying a particular answer label.
OpenCode Go DeepSeek Flash reviewed the mechanism and controls. The
coordinator implemented and verified the gate.

Each learned arm is charged the shared 697 archived inputs. The public
catalog simulation used 26,880 programs on 128 probes per menu,
3,440,640 hypothetical responses each for the archive and two fresh
menus. The [oracle](aftermath_tasks.py) returned one paid reply at a
time. Decisions were sealed before grading on 32 corners, 3,125 grid
rows, 8,192 random rows per case and three archived image streams.
Finite shapes can share functions. Agreement on the probe menu does
not imply equivalence on every byte tuple.

Recording took 0.80 CPU seconds for reconstruction and induction, 75.23
for simulation, selection and sealing, and 8.08 for grading and recording.
Elapsed 84.95 seconds, peak 420,704 KiB. [Independent refit and decision
verification](verify_aftermath.py) used 63.87 CPU seconds. Full replay
reproduced both .holo records, the ledger and the paired results byte for
byte. From this directory run

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_aftermath.py
../../../../../../.venv-linux/bin/python -B -W error audit_aftermath.py check
../../../../../../.venv-linux/bin/python -B -W error audit_stalls.py
```
