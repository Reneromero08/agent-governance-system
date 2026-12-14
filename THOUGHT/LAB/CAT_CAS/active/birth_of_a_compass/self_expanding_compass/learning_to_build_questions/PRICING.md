# The fifth edit predicts what changing a question will cost

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface

[Method and evaluator](PATH_METHOD.md) sealed at `5c050f59`.
The [fourth reader](REPORT.md) could identify every row in the
public pool problem. It still paid too much when empty pools were
common. This experiment gives the reader an exposure count for
each anonymous possibility and lets it rebuild the tree before the
next case arrives. We supplied this histogram, the grammar and an
operation for placing a question first and contracting forced branches.
No paid case or prior failure trained the edit. Costs here count
observations to identify the row, with no terminal label charge.

## A price rule with a proof

The learner tested random joint questions on 36 fresh banks. A model
that adds one question and retains all previous charges mispriced all
296 nontrivial interventions. Five available statistics describe the
total exposure, exposure at decisions with one or two remaining
children and counts of those decisions. Of 243 linear corrections
with coefficients in {-1,0,1}, the first observation already left
one. A population of 96 received a new question. Its new answers
made 181 subsequent purchases unnecessary, saving 85. The rule
also matched the remaining examples and all 93 validation interventions.

**A question pays when it removes more than one later purchase per
case on average.** [Lean](Promotion.lean) verifies this identity by
induction for every finite binary tree with natural exposure counts
at its leaves and a proposed bit at each leaf. A node with only one
populated child costs nothing after the bit is known. FormalGen
locked the statement, rejected changing the strict inequality and
checked the kernel receipt. The mapping from Python to this cost
model is checked by executable comparisons. The proof does not
certify the implementation or the truth of a supplied histogram.

Of 30 constructors the reader chose the path of the most frequent
row, walked it backward and considered unions of the buttons encountered.
It rejects any change that exceeds the deadline or fails to lower
the predicted bill. Three constructors tied on development price.
The selected one visited fewer nodes. Across 36 development banks
charges fell from 11,816 to 10,635. Seven of 12 validation banks
improved and five tied, giving 4,307 instead of 4,948. Candidate
evaluation accounted for 3,276 offers and 148,410 conditional node
visits across development. Cached visits are counted as if repeated.
Prices exclude this planning work.

The [fifth writer](training5.holo) used 640 Jacobian rows on the
same 1,536 permitted coefficients. A separate process reconstructed
the instruction from [weights](reader5.holo), checked the fourth
reader on rollback, and [replayed](retention5.holo) 1,325 archived
and 256 prior written responses with maximum drift below 1.34e-15.

## What transferred

The [sealed test](test5.holo) used pairs and cyclic intervals on
24, 48, 96 and 128 buttons. The inherited tree resolved **six of
eight** banks completely. Among 15,284 rows, 40 on the 96-button
interval bank and 10 on the 128-button interval bank remained in
22 unresolved groups. The fifth procedure requires a completed tree.
The packet carries both failed tables and all unresolved groups.
The following costs are conditional on the six complete banks.

Each bank was scored under five public exposure profiles. Costs
are means of 30 exact expectations, with each bank and profile
weighted equally. The final column cyclically shifts the counts by
one row *after* the plan is selected. Counts stay on the same
finite support. Lower is better.

| Method | Purchases | Improved / worse vs parent | Shifted |
| --- | ---: | ---: | ---: |
| Parent or uniform counts | 9.7074 | 0 / 0 | 9.6988 |
| Learned path | 8.4952 | 21 / 0 | 10.2269 |
| Matched random offers | 8.7955 | 16 / 0 | 10.1689 |
| Random up to deadline | 8.7209 | 19 / 0 | 10.2194 |
| Fixed prefix | 9.5586 | 8 / 0 | 9.7911 |
| All buttons | 8.8176 | 12 / 0 | 10.0910 |
| Silent buttons of the most frequent row | 7.9335 | 23 / 0 | 10.4443 |
| Shuffled counts | 10.1473 | 0 / 18 | 10.0019 |

Both learned and matched random search had 290 proposal slots used,
with 1,785,136 conditional visits each. A single proposal pooling
the silent buttons used only 30 offers and 143,800 visits and was
cheaper on average. It beat the learned rule ten times and lost six.
All 21 learned improvements became losses under the cyclic shift.
The model predicts the cost of a change under a given population.
It cannot establish that the next population has the same distribution.

On smaller pair banks with four through nine taps the reader attained
25 of 30 [exhaustive minima](path_oracle.py) over all first pools
with the same contracted continuation, including the option to keep
the tree. On four through six taps a separate dynamic program allowed
any legal pool at every node. The reader matched four of those 15
global minima. This separates the cost of choosing a question from
the restriction of keeping the inherited continuation.

## Can the same sensors separate the 50 unresolved rows?

In a [post-test diagnosis](diagnosis5.holo) the reader tried every
single-operand change to the fourth instruction on the two retained
tables. All 385 and 513 rows have distinct primitive responses.
Changing only the split metric, the tie preference or the first
stopping rule left 40 and 10 rows unresolved. The thirteenth ranked
development option kept extending the prefix. It closed both banks
within the same 11 and 12 probes. Conditional planning work rose
from 39,411 to 43,996 and 71,620 to 75,509 respectively. Changing
only the order also worked, including decreasing support first at
40,285 and 70,435. The simple balanced control closed both.
These are exploratory replays after the failures were known. Keep
them outside fitting. The next test can search for a safe way to
stop that reproduces the full prefix scan.

Reproduce with `python -B run_path.py check` and
`python -B diagnose_path.py check` using the Lab environment
and Lean 4.35. This replays fitting, kernel checks, cold recovery and
the original test in separate processes.

carrier: catalytic_tape
geometry: successive partitions of all possible observation histories
tape-native loop: borrow nonzero bytes, XOR in the program and surviving classes, extract, reverse and verify SHA-256 restoration
repro: python -B run_path.py check
hardware dependency: none
