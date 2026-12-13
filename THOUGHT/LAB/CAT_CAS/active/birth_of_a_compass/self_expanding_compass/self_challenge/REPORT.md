# The Compass got better at finding errors and kept finding the same one

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software

The learned ranking exposed **67 errors in 192 first attempts**. A
random first probe exposed 12. The first learned probe eliminated
240 of the 309 rules that had fit the original development evidence.
**The next 66 refutations eliminated no further possibilities.**
The [one-trial criterion](PROTOCOL.md) passed at the two larger sizes
and failed at the smallest. Keep this strategy as evidence about the
objective. It does not earn a general promotion.

## What was learned

The [parent](../choosing_procedures/REPORT.md) could choose the wrong
procedure even when both archived planners worked exactly as before.
The new learner recovered both planners and the incumbent condition
from inherited EIGEN_BUDDY weights. It kept the 309 rules consistent
with the parent’s original 24 training outcomes. It received no
previous test failures or correct decisions for fresh cases.

I supplied the generator, address recombination, accessible features,
search grammar, outcome measure and training procedure. For each
unit the learner could select one of 48 public menus made by drawing
sequences of available questions with replacement. A trial compared
both old planners on the selected menu. Only a failed incumbent choice
with a successful alternative counted. A joint failure provided no
evidence about which to use.

On 16 development units, 44 of 768 proposals exposed a mistake.
Both procedures failed on 545 proposals. Training ran both for every
proposal, spending 26,365 planning scores and 21,360 tape queries.
The learner evaluated 380 signed rankings. Eleven tied at five
refutations in 16 first attempts. The best single feature got three.
Stable syntax order selected **prefer longer menus, then fewer votes
to wait**. The [descendant packet](strategy.holo) carries this ranking,
the intact parent, all rivals, the observations and the scores.
The ranking runs as code in the packet. This study deliberately
leaves the neural weights unchanged.

## Fresh first attempts

| 64 pairs per level | Learned | Random | Largest minority | Oppose incumbent | Direct disagreement | Some probe available |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 contexts | 11 | 5 | 11 | 11 | 16 | 61 |
| 6 contexts | 32 | 4 | 4 | 4 | 23 | 64 |
| 12 contexts | 24 | 3 | 1 | 1 | 30 | 64 |
| Total | 67 | 12 | 16 | 16 | 69 | 189 |

Largest minority picks the most balanced predicted split over all
309 rules. Opposition maximizes the count that disagree with the
incumbent. Direct disagreement uses a supplied analytic test for
whether a fixed pair would work. It can recommend waiting on an
unsolvable menu. The analytic control found two more errors overall.
The last column is a retrospective bound across all 48 probes in
the pool. No selector received it.

The paired gains in percentage points over random were 9.38
(95% bootstrap interval −1.56 to 20.31), 43.75 (31.25 to 56.25)
and 32.81 (20.31 to 45.31). Against minority they were 0 (−12.5
to 12.5), 43.75 (31.25 to 56.25) and 35.94 (25 to 48.44).
The small test misses the registered ten-point advantage. No level
separates the learned strategy reliably from direct disagreement
by these intervals. The [full scores](results.json) retain failed
trials and all paired comparisons.

One trial was allowed per arm on each pair. Each trial allowed two
plans and at most two readings per executed path. Realized costs
differed. The learned arm spent 28,730 planning scores and 23,088
tape queries. Random spent 13,730 and 5,664. Minority spent 5,126
and 2,832. Direct spent 12,184 and 24,336. The ranking also
evaluated 309 votes for each of 9,216 proposals. A random choice
does not need these votes. A gain per trial need not save computation.

## Why the score can mislead

The strategy made its first cut on trial 1 and then repeatedly
refuted waiting in favor of committing. Every learned refutation
removed the same 240 of the original 309 rules. The ranking remained
fixed throughout the test. Its votes were always drawn from the
initial family, even after a trial contradicted them. Tracking the
remaining set after each trial gives a different picture.

| Evidence accumulated | Rules left | Distinct comparisons after simplifying costs and copies |
| --- | ---: | ---: |
| Learned | 69 | 13 |
| Random | 48 | 9 |
| Minority or opposition | 33 | 7 |
| Direct | 54 | 10 |
| All selected trials combined | 27 | 6 |
| All proposals, including unselected | 9 | 2 |

The [retrospective checker](ceiling.py) used conflicts between
pairs of rows to find every opportunity. Choosing the first longest
menu alone would find 4, 8 and 11 errors. Among menus of maximal
length the ceilings were 33, 34 and 24. At the largest size the
learner found every error accessible under its first preference,
which also excluded 40 available opportunities.

A second [independent audit](aliases.py) recomputed every surviving
set. Every question here gives the same reply on rows sharing both
a receiver context and an answer. Concatenating those replies keeps
them identical. Thus a term scoring splits of such copies always
contributes zero, whatever its coefficient. Also each question costs
one and a pair costs two. With price exponent e and multiplier k, the
comparison reduces to 32 times the best unpriced pair score versus
k times 2 to the power (e + 1) times the best single score.
Only effective thresholds 46 and 47 on within-context separation
remain after considering every proposal. The [simplified counts](aliases.json)
are upper bounds on behaviorally different rules. They do not show
that both thresholds have different consequences on these particular
menus. Neither audit feeds back into fitting.

## Next boundary

Can the learner infer from its own trial history that a decisive
mistake may already be explained? Test the value of the next probe
against the family still alive, and verify whether shrinking that
family improves a later decision on an unfamiliar menu. Distinguish
an inability to choose a good question from an inability to generate
one. Keep the existing evidence for assessment only. The
[long-term goal](../RECURSIVE_BOUNDARY_EXPANSION.md) stays active.

## Reproduction

Protocol `378d3838`, frozen code `9c0bd178`, learned ranking
`d552d98d`, sealed [probe choices](choices.holo) `cb5b4c47`.
With Lab Python and Lean 4.35.0 run `python -B run.py check`, then
`python -B aliases.py check`. Training, choices and assessment
restart in separate processes. Each selected trial has independent
tree reconstruction, spectral checks and a tape replay over every
state of every successful tree, including four follow-ups. Identical
choices reuse the same receipt and incur the full charge for each arm.
[FormalGen and Lean](Challenge.lean) verify the refutation and
inconclusive cases and the equality preserved by rewiring. Those
three implications do not certify the empirical rankings.

carrier: catalytic_tape
geometry: survival of rival policies under chosen interventions
tape-native loop: borrow, read, reverse and compare restored bytes on every deployed branch
repro: python -B run.py check
hardware dependency: none
