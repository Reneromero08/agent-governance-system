# Learning which hidden source is active

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar

**The reader learned predictive states from one-bit purchases. It
lost the full-session comparison with a simple online policy.** The
[protocol](PROTOCOL.md) was frozen at fb48fb09. Code and weights
were fixed at aab0620d. Both [cold](locked0.holo) [cohorts](locked1.holo)
were sealed at d3c4fe55 before scoring.

## What crossed the boundary

Previously the reader was given the source laws and the switching rate.
Here only one bit returns from each chosen order. The reader estimates
rival partitions of response histories, response rates and transitions.
It tries to predict which orders will succeed next. It can choose an
order with a lower predicted chance of immediate success when it
expects a better second choice after seeing the response.

On 16 fresh development installations the machine compared 96 rules
on common purchased data. It chose windows of two and four balanced
rounds, up to four states and zero complexity surcharge. Mean future
squared error was 0.15979 against 0.24245 for a constant model on the
development data used to choose the rule. The [training packet](learning.holo)
retains the losing models and all paid replies. Development used 129,600
observations, including 18,432 future observations for model selection.

The [neural descendant](learner.holo) carries that rule, six search
addresses and one fitted three-state example in 204 base-four digits.
The first write failed the rank test. I extended the [allocation
search](READOUT.md) before transfer. The writer chose views 4 and 5
together. It adjusted 2,096 existing parameters, added zero and
preserved 1,116 earlier target responses. Peak residual was below
3e-12. The earlier programs, training example, rollback address and
borrowed regions were checked during recovery. Local fits on the 80
new installations live in working memory. The new weights encode a
way to construct those fits. They do not contain the held-out fits.

## Paid performance

The [scores](scores.json) use 48 persistent installations, equally split
between binary banks and graph routes. Each has 6,948 initial purchases
and another 8,192 decisions. The last three controls start acting at the
first purchase. The first five share the initial data and pay for them
in full. Differences below are learner minus comparator, in percentage
points, after calibration. Intervals are descriptive 95% paired
bootstrap intervals over installations.

| Policy | After calibration | All purchases | Difference after calibration |
| --- | ---: | ---: | ---: |
| Learned rule and two-step choice | 78.62% | 65.50% | |
| Same states, immediate reward | 77.30% | 64.78% | +1.32 [0.83, 1.90] |
| Search every window | 78.69% | 65.53% | −0.07 [−0.28, 0.12] |
| Best calibrated constant | 64.79% | 58.01% | +13.83 [11.01, 16.74] |
| Discounted recent performance | 70.24% | 60.96% | +8.38 [7.36, 9.01] |
| Inherited order | 40.10% | 39.80% | +38.52 [33.98, 42.96] |
| Fixed shuffle | 58.14% | 57.93% | +20.48 [16.59, 23.38] |
| Stay on success, switch on failure | 70.89% | 70.84% | +7.73 [3.32, 11.55] |

The declared test against a fixed choice passed with 309,156 versus
254,760 hits over 393,216 purchases. Both cohorts gained, from 67.73%
to 81.30% and from 61.85% to 75.94%. Brier loss on the policies' own
selected actions was 0.13379 versus 0.22510. The two-step choice
differed from the immediate choice on 7,308 histories. The unrestricted
search effectively tied the learned construction rule. There is no
evidence of a reward advantage from the restriction in the weights.

Charging the whole session gives 475,973 versus 514,835 hits over
726,720 purchases against stay-on-success. That difference is −5.35
points [−8.87, −2.14], with 21 wins and 27 losses. On binary banks
the corresponding rates were 66.82% versus 66.09%. On the unseen
graph family they were 64.17% versus 75.59%. The graph cases share
two topologies. The seeded installations are the units of analysis.
The same experimenter supplied both families. Independent authorship
and general transfer remain open.

## What the model missed

* All 48 persistent streams selected temporal models. The inferred
  state count was two on 15, three on 23 and four on 10. It matched
  the generator's count in 31 cases. Different sources can remain
  observationally equivalent and one source can be split.
* With the true state known, choosing by expected success across all
  65 orders would give 93.43%. Restricting that reference to the six
  selected orders reduces it to 83.99%. This localizes a second cost
  in the early elimination of possible searches.
* Three of 16 independent-redraw controls selected temporal models.
  The reader scored 70.10% against 70.19% fixed. One of eight blind
  controls selected a temporal model, with the two policies equal
  overall at 92.55% on the blind set.
* On eight installations the source began redrawing independently
  halfway through evaluation. Performance went from 82.39% to 59.34%.
  A fixed choice went from 65.26% to 64.36%. Updating a state belief
  inside a frozen model can leave the model itself obsolete.

## Independent checks and cost

Run `python -B run.py check` in the Lab environment. It replays
training and the neural write, runs each cohort in a new process,
checks the two receipts and compares the full records byte for byte.
Each arm was charged 3,315,054,400 logical fragment visits over all
80 installations including calibration. The fast instrument inverts
the order. These are simulated visits, separate from processor time.

The [physical check](raw_check.py) used the original binary coordinates,
checked 8,323 target entries across installations against all 65 orders
and made 5,200 direct lookups. The [scalar check](challenge_traces.py)
verified 655,360 learner forecasts, independently optimized 4,480
actions and rejected 16 record changes. Four receipt mutations were
also rejected. [Lean](Inference.lean) checked uniqueness given a
distance gap, conservation, the value of branchwise optimization and
the independent-redraw bound. The [integer example](exact_step.py)
starts from a uniform prior on the learned example. Its best action
is index 1 with total expected hits 3,122,359,569 / 2,322,722,304.
Both branches happen to favor the same continuation here. The
[linked](evidence_source.json) [receipts](evidence_continuation.json)
bind conditional arithmetic and replay. They do not prove hidden
model fidelity, Python correctness or a strict gain on any instance.

Recorded development took 3.52 seconds elapsed. The successful neural
write used 88.17 seconds elapsed and 66.72 user CPU seconds. The two
recording processes took 120.22 and 120.51 seconds elapsed in parallel,
91.53 and 92.98 user CPU seconds, each below 925,000 KiB peak RSS.
The records occupy 2,389,788 and 2,409,630 bytes. Cold transfer checks
took 141.31 and 141.01 seconds and the final verification took 11.91
seconds. These measurements exclude exploratory failures, the first
rank rejection and earlier lineage costs. The model grammar,
survey, filter, search operators and scoring objective are supplied
machinery, with up to four states allowed in a fit.

Next test whether a learner can revise the cost and duration of its
own calibration and abandon a failing temporal model on new streams.
Keep every installation and switch point here outside training.

carrier: catalytic_tape
geometry: probabilities on rival predictive states and alternative models of measurement placement
tape-native loop: encode unresolved forecasts and paid traces in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
