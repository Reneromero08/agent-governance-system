# The Compass learned to seek a refutation of its entire rule family

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data

The new strategy solved **739 of 768** later tasks, against 585
with the inherited strategy. Seven choices nominated an unsuccessful
procedure and 22 deferred. **The zero-error criterion failed.**
Starting directly in the expanded language solved 750. A supplied
fixed-pair check solved all 768 using the same public calibration
information. Keep the candidate and the negative result.

## What it changed

The [earlier learner](../self_challenge/REPORT.md) got credit for
each error it exposed. Replaying its own training archive triggered
a new search. The trials it had chosen left 69 plausible rules.
Using every training result it had already paid for left 57.
All procedures started from the same evidence.

I supplied an alternative grammar, a test for exhaustion, the search
features and the scoring procedure. The learner compared **7,568**
strategies on later deployments. It could change both how it ranked
a proposed test and whether it would expand the language after all
rules failed. It had three purchases per episode. Each selected one
of eight possible calibration menus and tried both stored procedures.
A separate follow-up required choosing which procedure should run.

The winning strategy first minimized the number of initial rules
recommending a wait. Among ties, it maximized the number of copies
of the same answer separated by a single question, counted as
unordered pairs in the same context. It enabled expansion. It kept
the initial votes for ranking further trials. Its final decisions used
the evidence from every purchase. Six fixed rankings and six
history-dependent ones tied on all 64 development tasks. Stable
ordering chose the fixed one. This is evidence for the effect of
acquiring a counterexample and changing the available rules. It gives
no advantage to updating the search ranking after each reply.

The original two procedures either waited for the first answer to
choose the next question, or chose both in advance. If no rule for
choosing between them survived, the enabled reader considered
19,440 comparisons of the public counts, including those **before**
a split. The older archive ruled out all but six. Their intersection
with new receipts was cached in parallel. Only an empty original
family permitted their use in the winning strategy.

Validation improved 33 to 47 of 48, with failed nominations falling
from six to one. The [new field](learning.holo) stores the policy
index in 13 phase responses. Fitting changed 2,096 native parameters
using 1,298 derivative rows. The inference process selected the
policy first and wrote it to EIGEN_BUDDY. There is no evidence here
that the parameter optimizer invented the search.

## Frozen transfer

| Each level has 256 fresh deployments | 8 contexts | 16 | 32 |
| --- | ---: | ---: | ---: |
| Learned | 249 | 253 | 237 |
| Selection history off | 249 | 253 | 237 |
| Expansion disabled | 5 | 9 | 9 |
| Inherited ranking with expansion | 203 | 192 | 190 |
| First available probe | 185 | 165 | 199 |
| Maximum live disagreement | 163 | 147 | 149 |
| Start with the second language | 252 | 254 | 244 |
| Original controller | 151 | 149 | 162 |
| Majority of the 57 initial rules | 102 | 109 | 104 |
| Use all 24 trials | 254 | 256 | 251 |
| Direct fixed-pair test or exact search | 256 | 256 | 256 |

The unit was an episode of four decisions. Paired 95 percent
bootstrap intervals use 64 independent episodes per level.
The gains over inheritance were 17.97 points (11.33 to 25.00),
23.83 (17.19 to 30.86) and 18.36 (10.94 to 25.78). Over first
available they were 25.00 (18.36 to 32.03), 34.38 (27.73 to
41.41) and 14.84 (7.41 to 22.27). There were two failed nominations at eight contexts, zero at 16
and five at 32. All 384 impossible controls were refused. A failed nomination
never released an unresolved answer.

The winning policy triggered expansion after one, two or three probes
in 116, 152 and 179 episodes cumulatively. The inherited strategy
reached 61 and maximum disagreement reached three. In all 179
episodes that switched, the learned arm solved all four subsequent
tasks. This conditional observation is descriptive. The paired
comparison with expansion disabled is the intervention.

The training and validation stages together used 784 complete menu
trials, 26,284 planner scores and 91,008 tape readings. Searching
the program space replayed the training receipts. During transfer
the learned arm ran 576 diagnostic trials using 22,662 planner
scores and 258,048 tape readings, versus 30,075 and 257,472 for
the inherited one. Both also inspected public menus. Full information
required all 4,608 planning trials, with unselected plans scored
offline. Raw work and cold receipts are in [the trial packet](testing.holo)
and [deployment log](assessment.json). Comparisons have equal
purchase limits except for the explicitly exhaustive and no-probe
controls. They do not have identical CPU costs.

## Why the failures survived

In the row test let n be the number of contexts, r the number of
copies of each answer and q the number of contexts with a swap.
Let U = n r² and D = q (r − 1). The best single question separates
4U pairs that require different answers in the same context.
The best fixed pair separates 6U − 2D. Complete separation needs 6U.
The most stringent pure conflict comparison still chooses the fixed
pair if 32(6U − 2D) > 47(4U), or equivalently **16D < U**.

A small defect can leave all old rules confidently wrong. The
[direct bucket recount](bound_value.py) verified the counts, the
threshold and every surviving vote for all 192 row deployments.
With four copies, all 57 old rules were wrong when fewer than one
third of contexts were affected. This happened on 60 devices.
The new strategy solved 57 of them. [Lean](Bound.lean) checks the
arithmetic implication. Agreement with the physical tables is
empirical. [Detailed results](bound.json) separate these claims.

## The reset hid knowledge that was already available

I reset the initial family after each training episode in order to
compare the learned search strategies on equal starts. This measured
reacquisition. It also discarded a lesson the reader could have kept.

The [post-test audit](reset_value.py) checked all 24 probes in each of
the 13 unswitched episodes. In every one the same old rule, index
247, survived **all** available trials. Choosing a better subset could
never have caused exhaustion. Replaying just the purchases from the
first development pool eliminated all 57 and left three expanded
rules. The other 15 development pools left the same three.

Using those three rules directly solved 768/768 in a
[retrospective replay](reset.json). This observation does not
replace the registered result. The next test must carry paid
evidence across episodes and construct a fresh counterexample on
which the remaining explanations disagree. Keep transfer outcomes
outside fitting.

## Reproduction

Protocol and generator `b838b528`, implementation `dce29ebe`,
trained packet `fb57b3ef`, purchase and choice commitments
`44118415`. With Lab Python and Lean 4.35.0 run
`python -B run.py check`, `python -B bound_value.py check` and
`python -B reset_value.py check`. Cold fits and deployments reproduce
the sealed bytes. FormalGen checks [four logic claims](Value.lean)
and two arithmetic claims. Earlier native prompts, rollback, 384
earlier trees, 144 controls and 15 outside tasks passed replay.
The grammar and calibration worlds are supplied. This experiment
introduces no previously inaccessible measurement.

carrier: catalytic_tape
geometry: surviving and exhausted families of decisions on public partitions
tape-native loop: borrow, measure both branches, invert and verify restored bytes
repro: python -B run.py check
hardware dependency: none
