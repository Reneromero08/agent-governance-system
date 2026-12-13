# Learning the width of a useful question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners

The [restored reader](model.holo) identified both possible wirings
and completed both follow-up tasks on **192 of 192** new
hidden-context sources. The parent did so on **one**. Every new
question on the 192 used the minimum number of original inputs
according to a separate exhaustive check. On another 32 sources
where no such extra question could work, the reader left the two
wirings unresolved. The simple score with the same learned
generator made exactly the same choices.

## What the reader learned from its own record

The earlier [three-input reader](../revising_signs/REPORT.md) had
changed which questions it could build and how it ranked them.
It carried 160 development receipts comprising 12 useful purchases
and 148 inconclusive ones. Its positive examples all agreed on
three equations, selected out of eight by the [history reader](width_source.py).

* The new sign sums to zero over all rows.
* It also sums to zero within each context.
* It is constant on copies of one answer in one context.

The first equation is redundant. One failure also satisfied the
three equations. The earlier 24 predictors supplied a second test.
The lowest vote count on a successful example was four. The
fixed-pair planner had succeeded on all 160 observations. The
reader used that as a prediction about the meaning of an asymmetric
reply on new calibration sources. It could be false on another law.

For any set of inputs, identical sign strings must be assigned the
same response. The [generator](project_signs.py) projects the learned
equations onto those variables, solves the homogeneous system modulo
three, eliminates zero values and checks surviving assignments over
the integers. Complementing every sign preserves the cuts. One
free variable can therefore be fixed. Every accepted column becomes
a partial table on observed signatures. The [compiler](switch_width.py)
executes the table with the multiplexer recovered from the parent.
It defers outside its domain. At execution, only input signs reach
the switch circuit. Construction uses the public calibration
partitions. This does not establish generalization to unlabeled
partitions or to previously unseen signatures.

The parent's eight inconclusive development trials activated search.
All six supplied procedures achieved eight successes. Increasing,
shuffled and decreasing widths used 36, 56 and 80 inputs respectively
across the eight questions. Increasing width won the cost comparison.
The inferred threshold and the first positive vote tied at every
order. The inherited enumeration settled the tie. The 48 program
trials had 24 distinct purchases within sources. The update encoded
17 bits in nine prompts, changing 2,096 parameters subject to 958
response constraints. The new fields, earlier instruction sets,
empty rollback field and earlier 384 trees, 144 controls and 15
external tasks were checked after restoration.

## A question with a consequence

Two anonymous ports execute two known planners. Their order is
hidden. Only their two success bits may return. Both possible
assignments are evaluated on the same source. First the reader
sealed its [questions](questions.holo), then every [conditional
belief](responses.holo) for every reply, including no observation.
A fresh process sealed the [port choices](actions.holo) for two
new devices from the prior [matched generator](../choosing_procedures/matched.py)
before any of these purchases were scored. One task requires waiting,
the other committing. Foreknowledge of the better planner alone
does not identify its port.

| Calibration source | Cases | New reader | Three-input parent | Blind tables with learned vote | Simple score with learned equations | Any width possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 contexts | 64 | 64 | 1 | 0 | 64 | 64 |
| 8 contexts | 64 | 64 | 0 | 0 | 64 | 64 |
| 16 contexts | 64 | 64 | 0 | 0 | 64 | 64 |
| Visible context bit | 32 | 32 | 32 | 1 | 32 | 32 |
| Blocked controls | 32 | 0 | 0 | 0 | 0 | 0 |

Counts require both decisions under both assignments. All 32
blocked sources produced correct deferrals on all four decisions.
The reader made no wrong nominations. On the primary sources the
unranked generator, old 72 votes and random construction from
scratch each achieved zero robust completions. Direct and majority
rules guessing a fixed assignment got half of the individual
decisions and zero robust completions. Given the assignment, the
direct rule got every decision. The primary gains over the parent
in percentage points were 98.44 (95% interval 95.31 to 100),
100 (100 to 100) and 100 (100 to 100). All gains over blind table
search were 100 with degenerate intervals. The [registered test](PROTOCOL.md)
passed. There is only one trained lineage.

## Independent bounds and cost

The verifier considered arbitrary binary functions on subsets of the
ten offered signs. A fixed pair already solves the original source.
Adding a question cannot remove it. To defeat waiting, the new
question must win the first tie and leave at least one reply branch
without a common follow-up. The [independent checker](oracle_width.py)
uses that criterion, outside the learner, after all choices are
sealed. It tested 131,570 input subsets, including controls. The
minimum width on the primary sources shifted with scale.

| Contexts | 3 signs | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 50 | 13 | 0 | 0 |
| 8 | 0 | 2 | 47 | 15 | 0 |
| 16 | 0 | 0 | 2 | 54 | 8 |

The learner visited 120,415 supports and tested 162,455 sign
assignments before ranking 4,741 distinct questions on these 192
sources. It truncated no primary projection. It used 79,808 input
readings, 14,336 output checks and 28,672 planner readings versus
43,008, 14,336 and 57,280 for the parent. The parent ranked its
276,480 allowed offers using a shared implementation that also
computed the larger catalogue of 2,511,166 candidate scores. Blind
tables reached the 1,440 ranking limit per primary source without
buying a trial. All arms had the same maximum allowances. Different
amounts of work were consumed. Compiled questions use precomputed
software decks. No runtime or physical cost advantage follows.

## Where access actually changed

On 191 primary sources every added binary question of three inputs
or fewer leaves the two port assignments indistinguishable. The
wider question elicits different replies. This gives access to an
unknown relation in a deliberately restricted interface. No raw sign
was created. The port task, the partitions, the linear solver, search
orders, update mechanism and proof obligations were supplied. The
reader inferred which equations held and chose the search order.
A simple rule can replace the vote once the generator is available.
The study leaves autonomous design of that machinery open.

FormalGen checked five [Lean lemmas](Width.lean) on identical and
different replies, signature equality, extension of input sets and
the modular sieve. The Python search and numerical claims were
checked empirically. The [cold scores](scores.json) retain
trajectories and comparisons. Reproduce with `python -B run.py check`
using Lab Python with single-threaded linear algebra and Lean
4.35.0. Protocol `a26ea7b3`, construction `f2fc9236`, selected
questions `04911729`, port commitments `e476a670`.

carrier: catalytic_tape
geometry: shared constraints on interventions and the family of indistinguishable planner assignments
tape-native loop: acquire signed replies, reverse the disturbance and verify restoration
repro: python -B run.py check
hardware dependency: none
