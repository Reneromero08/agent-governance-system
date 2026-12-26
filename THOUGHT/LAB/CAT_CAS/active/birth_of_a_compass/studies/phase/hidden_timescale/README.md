# Can the Compass discover when to look?

**Yes, within the supplied family of clocks.** The Compass inferred
both the switches that affect an output and the shortest delay at
which the underlying sign tends to return. It had 1,024 possible
answers. By 512 readings it got **2,034 right, one wrong and 13
unresolved** on a balanced panel of 2,048 simulated worlds.

The practical test was prediction. In delayed worlds where the
Compass answered by 256 readings, the same wiring predicted sign
changes on fresh events **50.31%** of the time one tick apart,
**72.32%** at its chosen separation and **69.46%** at twice that
separation. A multiple can be useful while giving the wrong answer
about the first return.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B timescale.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A seven-tick world

Imagine seven independent signs, A through G. Each takes a turn.
When its next turn arrives, a sign may flip. The observer sees
randomly chosen switch settings and one noisy output each tick.
It never sees these letters.

    Tick        1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
    Hidden      A  B  C  D  E  F  G  A  B  C  D  E  F  G  A
    Compare     *                    *                    *

Reading 1 carries no information about the sign of reading 2. The
first opportunity to see A again is reading 8. From reading 1 to
reading 15, A has had two chances to flip. A sufficiently long
record can distinguish seven from fourteen even when both predict
better than chance. Delay here means time between returns. The
switch effect itself is immediate.

## What was hidden and what we supplied

[Fresh outcomes](../../inquiry/fresh_outcomes/README.md) tested consecutive
readings. [Discovery law](../../geometry/discovery_law/PROTOCOL.md) searched
lags in forecast correlations on paired ports. This experiment asks
for the fundamental lag and the unknown switch subset together on
a single sequence of new outcomes. The [protocol](PROTOCOL.md) is
commit `d8f13fe8`, recorded before measurement.

- The [simulator](time_world.py) crosses all eight subsets, including
  no switches, with all integer delays 1 through 128, twice. Four
  separate panels contribute another 256 worlds each. All 3,072
  setups recovered the roles of the six handles and selected the
  slow axis after the prior 6,000 training episodes. We use the first
  handle where the forecasts disagree.
- A reading starts at the same endpoint and consumes a fresh four-step
  future. Each step flips the selected sign with probability 1/25.
  Add the hidden sign and a fixed orientation by XOR. Each hidden
  sign starts fair and flips with probability 1/16 per return.
- A private uniform command sets three switches. Every active switch
  in the true subset reverses the measured sign. Two reversals cancel.
  We restore the borrowed registers after each reading. A reading
  costs one unit plus one per active switch, including restoration.
- The [observer](observer_time.py) gets the ordered command and sign
  pairs. We supplied the parity rule, the candidate range and the
  theory of independent interleaved signs. The first comparison uses
  a fixed preference for repeats. Confirmation uses the actual noise
  and transition probabilities. The observer never sees the delay,
  wiring or condition labels during inference.

## Two decisions

Undo each proposed subset's parity and compare the residual signs
at each candidate separation j. For m = max(0, n-j) comparisons
with r repeats, the repeat score is 3^r / 2^m. It is the likelihood
relative to fair independent bits of a predictor that assigns repeat
probability 3/4 after the first j signs. Require exactly one subset
with a score at least 204,800 at some lag.

Then retain the plausible lags for that subset. For each j, split
the residual word into j lanes. In each lane sum over both possible
hidden signs after each observation and multiply the independent
lane probabilities. The four-step emission has integer weights
335233 and 55392 out of 390625. Each transition has weights 15
and 1 out of 16. All candidate likelihoods have common denominator
6250000^n, so comparisons use exact integers.

Exclude a delay only if a rival makes the data at least 25,600
times as likely. Issue a joint answer only when a single delay
survives. Otherwise reconsider at the next look. The first answer
freezes. The repeat-only comparison picks the unique highest score
over the same cutoff. The one-step comparison tests only j=1 and
uses a lower cutoff of 1,600 across its eight subsets.

## Registered results

Each row below extends the same 2,048 streams. Correct requires the
exact pair. The primary look was 256. Average cost includes abstentions.
Earlier answers are carried forward without charging for extra reads.

| Readings available | Correct | Wrong | Held | Mean cost | Mean readings among answers |
|---|---:|---:|---:|---:|---:|
| 64 | 0 | 0 | 2,048 | 160.03 | - |
| 128 | 79 | 1 | 1,968 | 320.13 | 128.00 |
| 256 | 1,572 | 1 | 475 | 627.82 | 249.49 |
| 512 | 2,034 | 1 | 13 | 776.33 | 309.09 |

At 256, 375 had no qualifying subset and 100 had a unique subset
with several possible delays. At 512 those counts were 12 and one.
The joint correct fractions were 76.76% and 99.32% across all
worlds. The error among issued answers was 1/1,573 and 1/2,035.

| Additional panel | Correct by 64 | By 128 | By 256 | By 512 | Wrong by 512 |
|---|---:|---:|---:|---:|---:|
| Delay 1 | 0 | 27 | 197 | 255 | 0 |
| Delay 2 | 0 | 32 | 203 | 256 | 0 |
| Delay 7 | 0 | 25 | 209 | 256 | 0 |
| Delay 100 | 0 | 0 | 172 | 254 | 0 |

The simpler repeat-only rule got 1,592 right and 82 wrong at 256.
At 512 it got 1,943 right, 93 wrong and withheld 12 times. **91 of
those 93 errors were correct wirings with a multiple of the true
delay.** Confirmation costs observations. Its largest gain here was
separating the first return from its multiples.

Among the 2,032 balanced worlds with delay greater than one, the
joint rule issued the correct wiring in 1,560 cases at 256, including
one wrong delay. The one-step rule got the wiring right in six cases
and wrong in one. The difference in correct wiring was 76.48
percentage points.

## New outcomes at the selected time

Freeze at 256. For each of 128 starting positions on a separate
384-reading panel, predict a change exactly when the new commands
differ in parity on the selected subset. Predict before reading
either outcome. The same starts are used for three separations.

| Test on delayed worlds | Selected worlds | Pairs per separation | One tick | Chosen delay | Twice the delay | Always same at chosen delay |
|---|---:|---:|---:|---:|---:|---:|
| All answers | 1,560 | 199,680 | 50.31% | 72.32% | 69.46% | 52.71% |
| Nonempty subsets | 1,367 | 174,976 | 50.23% | 72.31% | 69.49% | 49.93% |

The three counts for all answers were 100,457, 144,417 and 138,691.
These are descriptive rates on selected worlds. Pairs overlap within
worlds. The full balanced validation panel cost 1,965,506 extra units.
For correct decisions the predicted repeat probability after h
returns is (1 + 0.92^8 * 0.875^h)/2, giving 72.45% and 69.65% at
one and two returns. A nonmultiple samples two independent signs.

## What fooled it

Each control reuses the first 512 setups. Paired clock controls use
the same time-dependent sequence with two different command policies.

| Condition at 512 | Joint answers | Held | Interpretation |
|---|---:|---:|---|
| Independent fair signs | 0 | 512 | No evidence for any subset |
| Disconnected, delay 7 | 512 | 0 | All correctly identified the empty subset and delay |
| Disconnected clock, fixed commands | 123 | 389 | All 123 falsely inferred switches 0 and 2 |
| Same clock, private commands | 19 | 493 | All 19 correctly inferred disconnection but gave the wrong underlying delay |
| Redirected display | 509 | 3 | All 509 inferred a real effect on the wrong receiver |
| Delay 129 outside the menu | 0 | 512 | No available subset passed the first check |

**One registered prediction failed.** We predicted at least 85%
false connections from the fixed clock. Only 123/512 (24.02%)
occurred. At the final look in every other case, multiple subsets
passed the cutoff so the joint rule withheld. The repeat-only rule
chose a false connection in 500/512. Randomizing the command removed
all false connections here. The extra clock signal violates the
assumed time law. Fifteen of the 19 wrong delay calls were multiples
of seven. All other numerical targets in the protocol were met.

In the decoy control a second bank reverses when switches 0 or 2
are used, and the display follows it. The task stays disconnected.
The [simulator](time_world.py) checks the complete stream against
a twin in which that bank is the task. They match exactly. If we
allow arbitrary redirection, we retain every possible task wiring
and delay. The evidence only singles out a model of the display.

## Two follow-ups chosen after seeing the results

The [diagnostics](revisit.py) reuse [recorded data](records.jsonl)
and have [separate results](revisit.json). Both are exploratory.

1. **Revisit an early answer.** World 1002 had delay 126. At 128
   readings there were only two comparisons at the true separation.
   Delay 18 looked compelling, and the rule froze it. Recomputing
   every balanced case at 256 without freezing corrected that one
   error. The 1,572 correct decisions and 475 abstentions stayed the
   same. This costs additional observations in early-deciding worlds.
2. **Widen the search.** Both the fair streams and the delay-129
   streams produced 512 abstentions. Reassess those same records at
   512 observations with 256 candidate lags and both cutoffs doubled.
   The wider test recovered the exact wiring and delay in **510/512**
   outside cases, withheld twice and still withheld on **512/512**
   fair records. We chose to expand. The learner has yet to decide
   for itself when a wider model is worth trying.

## Why the error budget is shared

The [Lean file](Timescale.lean) checks finite identities and tree
bounds. In particular, `before_return` shows that every word of
length n at most d has probability 2^(-n) under the delay-d law.
Even a complete record through tick d has exactly the same
distribution as independent fair signs. The first possible evidence
of a return comes at tick d+1.

For any wrong wiring, four of the eight commands reverse the residual
for either untreated sign. With private independent uniform commands
this makes the residual bits fair even conditional on the past.
At each lag, predicting repeats defines a normalized probability tree.
Under the correct wiring, each candidate lag also defines a normalized
tree by rotating a queue of hidden sign filters.

For two such trees, count the null mass of paths ever reaching a
likelihood ratio K by a finite horizon. At the first hit the null
mass is bounded by the alternative mass divided by K. Summing over
the two children at every earlier node proves the bound for every
horizon. This covers repeated looks and early stopping.

- The wiring search spends at most 8 * 128 / 204800 = 0.005 across
  all candidates, including the case of eight fair residual streams.
- On the true wiring, excluding the true delay costs at most
  127 / 25600 across its rivals. We bound the event on the full
  true-wiring stream even when the procedure never checks it.
- The total is at most 255 / 25600, or **0.9961% per run** including
  abstentions. No independence between scores is needed.

This applies to joint decisions under the stated response law and
noise model. The chance of error conditional on getting an answer
can be larger. The guarantee does not extend to a redirected receiver,
unmodeled timing, a fixed command schedule or arbitrary causal systems.
Lean checks the mathematics. The implementations and correspondence
to the seeded simulator are tested separately.

## Reproduction

[Results](results.json) include every rule and look, per-delay
counts ordered as correct, wrong and held, costs, validation and
source digests. Each journal line contains one world. Hexadecimal
digits store command in the low three bits and output in the high
bit, earliest first. Choices store subset, delay, readings, cost,
number of qualifying subsets and remaining delay count. A missing
delay means no joint answer even if one subset currently qualifies.

The full evaluator checked 786,432 sensor rows and restoration over
4,325,376 readings and 6,488,622 temporary toggles, including validation
and controls. Simulation, search computation and unused readings
are excluded from per-policy charges. The [tests](test_timescale.py)
compare the filter with exhaustive hidden histories through length
six. The [verifier](verify.py) checks 14 theorem dependencies, both
replays, and linked FormalGen receipts for the [interleaved filter](evidence_filter.json)
and [threshold bound](evidence_bound.json).

Run from this directory with NumPy 2.3.5, Lean 4.35.0 on PATH,
Lab FormalGen and managed disk scratch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_timescale
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the Compass choose when to expand its own range? Charge for
testing new delays and for extra observations. Compare against a
fixed wide search on fresh worlds with unknown spacing, changing
noise and genuinely independent signs. Share the error budget over
every expansion and allow early decisions to be challenged.

carrier: catalytic_tape
geometry: admissible switch subsets and time separations on interleaved sign streams
tape-native loop: borrow, toggle, read once, uncompute, restore, verify and forecast
repro: python3 -B verify.py
hardware dependency: none
