# Reader 25 learns when a guarantee is out of reach

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope

A sensor can be reliable enough to answer the case in front of it
even when some other case is impossible to guarantee. A useful
controller needs to distinguish those two situations.

## What was learned

I supplied a [grammar](capacity_grammar.py) for how to group worlds,
charge for a binary reply, and combine charges. I also supplied the
test for an acceptable terminal, the proof obligations, and the option
of changing policy only on certified failures. The exact evaluator
already had a capacity bound. The fitting code did not import that
bound, any challenge file or the original 157 failures.

The learner tried 1,000 programs on its internal six-name histories.
760 failed a terminal or arithmetic check. Of the 240 remaining,
the learner selected the one ruling out the most cases, with a
larger total lower bound breaking ties. The [winning rule](discover25.holo)
independently reconstructs the lower bound used by the evaluator.

1. Give each possible singleton or pair its own group. Place all larger
   supports together. Each small target needs a different answer. A
   single refusal could satisfy all the other cases.
2. Start each surviving world at one required reply string. With
   another question, add the counts for a matching and a mismatching
   answer. A world that has used its last allowed error survives only
   the match.
3. Take the maximum inside each group, then add across groups. If that
   sum exceeds the number of binary strings available, no strategy
   can guarantee safe identification of every small target.

The simulation excluded 570 of 2,695 six-name cases and 917 of
4,210 seven-name cases. On the 570 development exclusions, the
learner selected a target-only split score with weights 6, 2, 1
and a preference for larger question masks on ties. It solved 1,356
target paths, compared with 1,108 for reader 24 and 1,140 for the
parent score. It retained the inherited choice outside this region.
The supplied two-error allowance remains an assumption.

## What the test showed

The [protocol](CAPACITY_PLAN.md), weights and evaluation code were
committed at b439310b1 before testing. The [raw trial](score25.holo)
used 480 new devices with five budgets, 8 through 12 names. They
shared 5,271 original readings per budget per arm. Each method
used at most two through six extra questions according to the
budget. All 16,800 paired executions restored their tapes. No
method made a false claim.

| Policy | Guaranteed | Actual correct | Open | Extra readings | Scored splits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reader 23 score | 896 | 1,337 | 1,063 | 7,239 | 1,507,784 |
| Direct conflict | 922 | 1,062 | 1,338 | 7,277 | 1,485,852 |
| Reader 24 | 923 | 1,176 | 1,224 | 7,233 | 1,506,780 |
| Reader 25 | 923 | 1,322 | 1,078 | 7,115 | 1,818,377 |
| Reader 24 with reader 23 on exclusions | 923 | 1,327 | 1,073 | 7,162 | 1,505,942 |
| Preview both strategies | 937 | 1,338 | 1,062 | 7,233 | 5,881,521 |
| Preview only if attainable in principle, else learned fallback | 937 | 1,333 | 1,067 | 7,186 | 3,219,443 |

A non-exclusion simply means the bound is inconclusive. Of 96
eight-name cases with three extra questions, the rule excluded
73. Exact search found 19 solvable and four more impossible. The
preview strategy guaranteed 16. Improving the search and tightening
the bound are separate problems.

The learner [passed the branch criterion](compare25.holo). All 923
guarantees were preserved. It gained 196 actual answers and lost
50, for a net gain of 146, with a paired 95% interval from +108 to
+186 resampling devices within size. The net gain came entirely
from the 1,049 excluded cases. Against the simple fallback it lost
five net, with interval −37 to +25. Against the full preview it
lost 16, with interval −50 to +17. There is no demonstrated
overall lead. Reader 25 also touched 10,260,141 raw fixture cells
versus 9,811,287 for reader 24 despite using fewer probes. The
initial scoring job used 131.41 child CPU seconds and 163.84 elapsed
seconds, including separate checks. Split evaluations exclude
the cost of computing the predicate and checking forecasts.

## An exact shortcut for the prior preview

A [post-score check](check_skip.py) substituted the first strategy
on an excluded case and retained the full preview elsewhere.
An excluded case forces both guarantees to fail. The preview then
chooses the parent on ties. Every selected path, decision, raw
measurement charge and tape invoice agreed on the 2,400 recorded
cases. Scored splits fell from 5,881,521 to 2,907,008, a 50.6%
reduction. This [accounting](skipped25.holo) combines already executed
arms and is specific to this tie rule. It measures split evaluations,
without a claim of a matching wall-clock reduction.

## What was verified

The [Lean proof](CapacityRule.lean) allows even an adaptive controller
that independently assigns either prediction to each representative.
The total cost separates across its two children. Every successful
leaf can host at most one surviving group, even when stopping early.
The [cold audit](rule25.holo) checked the proof through FormalGen,
rejected a changed statement, and compared 9,667 prices to independent
enumeration. The proof covers the abstract recurrence. The mapping
from real observations to world sets was checked separately.
Reader 25 changed 896 allowed weights, preserved 2,861 earlier
responses within tolerance, rejected 56 corrupted digits, and
rolled back exactly through readers 24 and 23.

Replay with `python -B run_capacity.py check` and
`python -B check_skip.py check`.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_capacity.py check
hardware dependency: none
