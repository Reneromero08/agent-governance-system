# Choosing a useful question when the answer is unpredictable

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels

**The Compass can steer an inquiry even when it cannot predict the
answer.** In simulated worlds with fair random signs, a policy using
only the present and past matched the best expected repair rate available
with advance knowledge of every public panel in **1,037 of 1,049** cases.
This measures agreement with the achievable optimum. The policy
actually repaired 444 of those 1,049 cases on the sampled answers.

The distinction matters. Knowing the best experiment does not guarantee
it will reveal the missing fact. Sometimes the only way to guarantee
success is for a second observer to tell the first what will be measurable
later.

![The two worlds share a first panel, yet only sites 11 and 4 respectively lead to certainty](paths.png)

## What counts as a repair?

The [previous observer](../anonymous_memory/README.md) could often
identify exactly what it needed to learn about its own memory. In a few
cases its proposed questions tied every site. Here each public panel
gives 96 candidate rules predicting a sign at each of 16 sites. A purchase
reveals one sign. A row's last ten matches and disagreements form a
ten-bit word, newest bit first when reading from bit 0. During calibration
the observer sees which rules its own memory currently accepts.

The observer knows that adding a disagreement cannot turn rejection
into approval. It tracks *all* response tables still possible under
this constraint. When exactly one of the 1,024 entries is unknown,
it has two possible tables. It must find a row with that history,
receive the missing feedback and identify its entire table in at most
four more purchases. A refusal is an unresolved trial. Every reported
repair must agree on all 1,024 entries.

Each arm keeps its first such opportunity between purchases 28 and 60
for each schedule, if one occurs. The remaining calibration readings
are withheld from that trial. The same stream can contribute multiple
schedules. Both studies use the same 96 sensor descriptions, a fresh
set of 384 streams each, private row names, changing site permutations
and changing local sign conventions.

## First test. Is forecasting enough?

The [training data](training.jsonl) contain 96 prior streams, with
twelve warmup readings and 48 subsequent purchases each. The [model](learner.py)
keeps competing explanations for a sign. It may come from a persistent
rule, a rule whose signs have been scrambled within the reference rule's
two groups, or an independent coin. It learns how strongly to trust
row agreement in the second explanation. The [fit](fit.json) selected
full strength from five options. This was a supplied model family with
one learned parameter. No regime flag entered the forecast.

The [first test](PROTOCOL.md) compared the probability of preserving
at least one way to expose the gap, prioritizing the earliest possible
observation. Equal weighting uses the old strategy. A split aims to
divide currently accepted rows evenly. Uniform choice averages over
all 65,536 four-site sequences. The last column gives the number of
cases in which at least one sequence would have worked in hindsight.

| Sign mechanism | Eligible fits | Forecast | Equal | Split | Uniform expectation | Hindsight |
|---|---:|---:|---:|---:|---:|---:|
| Scrambled | 625 | 248 | 250 | 235 | 240.93 | 584 |
| Stable | 704 | 642 | 304 | 282 | 286.26 | 667 |
| Fair | 632 | 229 | 251 | 239 | 231.20 | 596 |

**The primary scrambled test failed.** The difference against equal
weighting was −0.32 percentage points, with a paired 95% bootstrap
interval of −5.71 to +4.98. First-panel mean squared probability
error was 0.24981 versus 0.25 for one half. The slight gain was
uncertain. Under a stable rule, the error was 0.00036. In that
setting forecasts gave the observer substantial control.

The old 60-purchase endpoint is separate. Scrambled calibration left
60 refusals, including 51 single gaps. Forecasting repaired 12 of
those 51, equal weighting 22 and balanced splitting 17. Single gaps
accounted for 60 of 61 stable refusals and 47 of 51 fair refusals.
See the [full results](results.json) for those outcomes, reversed
predictions, intervals and ties. The forecast broke many ties in the
scrambled primary comparison. All-site ties fell from 1,573 of 1,998
decisions to 834 of 1,955. This alone did not improve repair.

## The geometry of possible answers

A missing history gives each eligible row a deadline and a required
sequence of future matches and disagreements. With r purchases left,
a row that can supply the gap after t more comparisons covers exactly
2^(r−t) of the 2^r possible answer strings. This is true even for an
adaptive policy. At every step along that route, only one answer can
realize the required comparison with that row.

[Paths.lean](Paths.lean) proves the count and its upper bound for a
union of routes. If many routes require the same initial answer, the
branch may have too few distinct continuations to accommodate them.
This suggested the following policy.

1. For each site, send each feasible row and deadline to the answer
   that keeps its required comparison possible.
2. Add the corresponding string counts on each side. Cap each at
   2^(r−1), the number of future strings available on that side.
3. Choose the largest sum of capped counts. Break ties by the larger
   minimum across sides, then local site order. Update after each answer.

The [implementation](cover.py) has no forecast model. Its inputs are
the surviving row sets, required comparison bits and current columns.
A second observer working in an independently relabeled chart found
the same set of best actions in 10,080 actual decisions. The check
transports membership between charts. An ordering used to break a
tie need not be shared.

## Second test. How close can present information get to foresight?

We [fixed this rule](COVER.md) before measuring the second bank.
The benchmark can inspect all four public panels in advance, choose a
site at each step and adapt to observed signs. Every future answer is
a fresh fair bit. The benchmark cannot inspect future answers. We
computed its optimum by backward recursion and integrated each causal
policy over all 16 answer strings per trial. The numbers below are
expected counts of successful repairs.

| Fair trials | Cases | Equal | Uniform | Cover | Optimum | Exact matches to optimum |
|---|---:|---:|---:|---:|---:|---:|
| Original schedules | 630 | 243.75 | 234.94 | 275.00 | 275.44 | 623 |
| New schedules | 419 | 155.94 | 150.54 | 174.63 | 175.06 | 414 |

**Both fair comparisons passed.** The mean shortfall was 0.069 and
0.104 percentage points respectively. Versus equal weighting the gains
were 4.96 points (95% interval 4.17 to 5.84) and 4.46 points (3.62 to
5.37). Cover improved the exact fair expectation on 402 cases, tied on
647 and lost on none. In 68 cases even the optimum was zero. All 12
shortfalls occurred on three streams, with the same gap, a disagreement
at age 1 alone. See [individual exceptions](cover_results.json).

The original schedules checked the last 3, 5, 7 or 9 comparisons, or
ages 0, 2 and 5. The new schedules checked the last six, ages 1/4/8,
ages 0/1/3/5/7/9 or only age 9. Only the first three new schedules
contributed single-gap cases. The fourth exposed a selection effect.

### Actual outcomes and a switch between strategies

| Mechanism | Schedules | Cases | Forecast | Equal | Split | Cover | Switch |
|---|---|---:|---:|---:|---:|---:|---:|
| Scrambled | Original | 703 | 280 | 312 | 295 | 343 | 343 |
| Scrambled | New | 448 | 177 | 189 | 178 | 188 | 188 |
| Stable | Original | 577 | 495 | 211 | 201 | 281 | 495 |
| Stable | New | 372 | 306 | 117 | 96 | 147 | 306 |
| Fair | Original | 630 | 216 | 259 | 238 | 279 | 279 |
| Fair | New | 419 | 145 | 153 | 150 | 165 | 165 |

**The scrambled transfer test failed.** Compared with equal weighting,
cover gained 4.41 points on the original schedules (0.57 to 8.35)
and lost 0.22 points on the new ones (−4.24 to +3.65). A successful
fair comparison cannot establish a gain on scrambled observations.

The observer could choose its strategy from paid evidence. It used
forecasting when the persistent-row hypothesis carried more than half
the posterior weight, otherwise cover. It chose forecasting in all 949
stable trials, five of 1,151 scrambled trials and none of 1,049 fair
trials. The five exceptions left the same repair outcomes as cover.
These regimes are deliberately distinct. The switch needs a harder
test under gradual or hidden changes within a challenge.

## Exploratory findings after scoring

### The same row can matter at several times

In stream 3696, only rows 17 and 79 could expose the missing entry.
Each could do so in two, three or four steps. The simple count liked
sending the rows down opposite branches. That choice covered 12 of 16
strings at best. Keeping them together on the first question allowed
14. Each row emits one prediction, which constrains all its deadlines.

The [revised observer](shared.py) groups the deadlines of each row.
It imagines being able to choose any partition of the rows on every
later question. It computes the best achievable count with that extra
freedom, chooses a first site and repeats from the actual next panel.
[Relax.lean](Relax.lean) proves the menu inclusion bound and why matching
it certifies optimality. An independent solver tried all partitions of
individually named rows.

The [exploratory replay](relaxation.json) matched the public-foresight
optimum in 1,049 of 1,049 fair cases on the bank where we had examined
the misses and 630 of 632 in the earlier bank. The remaining shortfalls
were streams 3164 and 3319. These results need a new prospective test.

### Opposite rows force paired gaps

For a memory checking just one age, complementing a history reverses
its membership. Every rule has an opposite row. Whenever a history
is observed, its complement is observed too. [Partners.lean](Partners.lean)
proves that monotone inference leaves complementary gaps together.
A single open entry is impossible.

In the [paired challenge](AFTER.md) we checked all ten single-age
memories in the second bank. There were 711 qualifying pairs across
the three arms. An observation exposing either member gave feedback on
both. For age 9 alone, 35 scrambled cases and 30 fair cases qualified.
The revised rule repaired 20 and 14 respectively. No stable case met
this stopping condition. Across all ages it matched the optimum in
235 of 235 fair trials. This analysis changes the selection rule and
remains outside the prospective scores.

### Exactly one bit can be necessary for certainty

The opening diagram uses a [constructed history](two_futures.json)
of 28 comparisons, a last-five filter and real public columns from
the second simulated bank. The missing word is 8. Exactly eight rows
could supply it, each requiring three consecutive agreements. The
first and third panels are shared. We searched for a pair of middle
panels forcing different initial choices. This is a deliberately
selected counterexample with three purchases.

[Limit.lean](Limit.lean) recomputes both value tables on the eight
projected rows and proves the shared first-action bound, including
finite mixtures. With equal prior on the two worlds and fair answers,
the best shared first action wins 15 of 16 outcomes. Knowing which
panel comes next allows 16. [The verifier](proofs_steering.py) checks
the projection against the recorded columns.

One observer receives advance access to just the next public panel.
It already knows the two groups left by site 4. It sends whether
both groups can each be split evenly on that next panel. The first
observer asks at 4 if yes and 11 otherwise. The later choices balance
the remaining candidates. [All 16 trajectories](signal.json) succeed
with this bit. Neither observer needs a future sign. Group registration
and advance public access are separate resources.

We also substituted all 384 available middle panels into this same
constructed task. Both first sites allowed certainty on 381 panels.
The one-bit rule won 3,072 of 3,072 outcomes and the best fixed first
site won 3,071. The separation is exact and rare in this collection.

## Scope and reproduction

This is a finite test of the Compass as a feedback system. The observer
can represent what it lacks, change what it asks and benefit from
another observer's knowledge of available interventions. For Generative
Platonism the transferable object here is the relation between a
question and the future distinctions it permits. These studies do
not establish that all learners must recover the same geometry.

[Bank one](tape.json) and [bank two](panels.json) together used
2,415,919,104 shared reads. Each restored its borrowed state with
zero ambiguous or incorrect decodes. One purchase uses 256 conditional
restarts. Calibration, controls and copies for simulation cost additional
work. No speed advantage is claimed. Intervals use 20,000 paired
whole-stream bootstrap samples, retaining all schedules of a stream
together. Their interpretation is conditional on this simulation.

The [independent audit](audit.json) rebuilt calibration histories,
training likelihoods, stopping events, sign probabilities, site choices
and 67,627 decision steps. It checked fixed-site counts with a different
enumeration and fair bounds with an independent recursion. The
[proof report](proofs.json) records FormalGen source audits and locks
and direct Lean kernel checks of 29 declarations. The empirical counts
come from replay. The FormalGen temporary-file wrapper was not used.

Use Python 3.14, NumPy 2.3.5 and Lean 4.35.0 on PATH in this directory.
The optional plot uses Pillow 12.1.1 and DejaVu Sans.

```sh
python3 -B run_steering.py check
python3 -B run_steering.py audit
python3 -B run_steering.py replay
python3 -B -m unittest -v test_steering
python3 -B draw_paths.py
sha256sum -c SHA256SUMS
```

Check repeats the scores from frozen logs, validates dependencies and
proofs, verifies the counterexample and signals and runs 14 tests.
Audit also reconstructs the two studies independently and checks the
exploratory search. Replay also regenerates both banks and decisions.
All modes compare with saved files without rewriting them.

## Next step

Can the Compass decide *when to ask another observer* before it knows
whether that observer will help? Test a fee for the message. Keep the
choice of requesting it separate from delivery. Include equal histories
with incompatible best first actions, cases where every first action
is equally good, and cases where the other reader has no useful view.

carrier: catalytic_tape
geometry: attainable comparison histories and future choices of measurement
tape-native loop: borrow, compare, restore, select a question, learn and repeat
repro: python3 -B run_steering.py check
hardware dependency: none
