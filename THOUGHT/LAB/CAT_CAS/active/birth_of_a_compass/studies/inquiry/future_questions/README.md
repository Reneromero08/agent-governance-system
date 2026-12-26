# Can an observer predict the blind spot its question will leave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds

**Yes for a narrow prediction task.** The Compass learned which first
questions tend to leave more alternatives hidden two or three answers
later. The learned scores did not reliably improve the questions it
chose. A separate test showed where anticipation helps. Among questions
that preserve exactly the same rivals now, favoring the one that lets
fewer old rivals return reduced future ambiguity from **25.21% to 22.79%**.
When all 16 sites were available the existing challenge policy did better.

![Two first questions, the effect of expiring evidence, and the prospective tie comparison](future.png)

## Why two apparently equivalent questions lead to different futures

Consider [stream 2100](forgetting.json), panel 62. The stored rule 83
needs seven consecutive matches to take over. It has five. Just one
other rule, 3, agrees with the last five purchases. The reader can
choose which hidden sign to buy on the current panel. It will then
choose a site that divides the remaining rules as evenly as possible.

* Site 0 returns a one under both rules. When the oldest observation
  expires, the pair remains alone. The next question at site 7 separates
  them. If 3 is true, the streak resets.
* Site 3 returns a zero under both rules. This time, removing the oldest
  observation also admits rules 16 and 53. The next question at site 8
  splits the larger set but leaves 3 and 83 together. If 3 is true,
  memory takes over incorrectly.

The first readings differ in value. Each tells us exactly the same thing
about the two existing candidates. **The difference lies in what each
reading will still rule out tomorrow.**

The [first Compass construction](../../birth_of_a_distinction/README.md)
already showed that two instruments can agree on every state while only
one leaves enough budget to build the next instrument. Here the two
questions cost the same. What changes is how long earlier evidence can
still influence later questions.

## What can be known at the moment of commitment?

Let B be the stored rule. At a point d answers short of activation, let
S be the other signed rules matching the last five purchases. The
question policy can adapt to each answer. Follow the hypothetical path
on which B answers every question. Write jᵢ for the site selected at
step i on that path. The exact set of persistent rivals that could
still trigger the earliest activation is

```text
H(d) = { h in S such that h(i, jᵢ) = B(i, jᵢ) for every i from 1 to d }.
```

Until the first disagreement the two histories are identical, so the
same question is asked. A single disagreement makes reaching the
threshold in the remaining steps impossible. The [Lean proof](Horizon.lean)
covers arbitrary deterministic policies on the answer history with
fixed public inputs. The [independent implementation](independent_future.py)
runs the actual rival paths, including what they do after a disagreement.

The fraction |H(d)| / |S| measures ambiguity for a uniform choice from
S. We count zero for empty S and report those cases. This quantity is
distinct from forecast error when the true new rule lies outside S.

### What the next reader needs to remember

Number the five observations from oldest (1) to newest (5). For each
rule, record the position of its most recent disagreement, or zero if
it fits all five. After k old observations expire, the rule fits the
remaining old evidence exactly when that number is at most k. New
purchases are checked separately.

For a horizon of d purchases, values at least d can share the code d.
[Lean](Horizon.lean) proves that two such codes coincide exactly when
the rule's membership agrees at every old-evidence expiration through
d − 1. For d ≤ 3 this takes two bits per rule, **24 bytes for 96 rules**.
This equivalence concerns the old constraints. It gives no universal
lower bound on the size of an observer's state.

In the [exploratory transfer](clock.json), a second reader received
this packet and the remembered rule label. We renamed the rules and
sites and independently flipped the signs of site readings. We supplied
the correspondence for encoding the message, the translated tie order
and the public prediction tables as the panels arrived. The recipient
reconstructed all **9,216** adaptive paths and final rival sets on the
B trajectory. This demonstrates a sufficient representation under a
known transformation. The recipient did not independently discover
the correspondence.

As a control, we exchanged only the oldest two observations in the
question selector where B had matched all five. The current set and
streak stayed fixed. Among 4,608 paths the next questions changed in
2,404 and the number of final rivals changed in 959. In stream 2300
the same initial site 5 was followed by site 14 or site 1. Rule 33
survived only in the second case. The perturbation changes the policy's
order of forgetting while holding the instrument and panels fixed.

## First experiment · learning the consequences of a choice

The [protocol](PROTOCOL.md) follows the [failed timing test](../commitment_distance/README.md).
There the largest threshold gave only 17 chances to prevent a mistaken
return on stable replacements. We now start from a common observed
reset. After genuine confirmations of B, we introduce a controlled
change exactly one, two or three answers before activation. Every
eligible history contributes once to each threshold and distance. This
intervention does not estimate natural exposure rates.

We trained on 64 archived histories at thresholds 4, 5, 6 and 8. We
held 3, 7 and 9 out of this fit and used 64 fresh histories. All 128
histories qualified. Each branch pays for the 48 public signs and one
hidden sign per panel, with 256 conditional restarts per sign. The
simulator supplies the outcomes of separate interventions during
training. The reader on each path receives only its own answer.
It knows d. It learns the relationship between the present partition
and later cost from five public features, using exact ridge regression.

We considered all 16 first questions in 768 training and 576 test
contexts, then followed the rolling five-answer split. For ambiguity
we scored the rival sets above, with 31 empty S among the 576 test
contexts. For forecast error we averaged the next six forecasts across
a genuine return of B, a new shift, a new face and continued scrambling.
The Brier score averages squared probability error. The weighted version
adds the same error again on forecasts issued from memory. In this design
a genuine B always reactivates after d answers, so no method can delay it.

### Prediction passed for ambiguity only

We centered costs within each set of 16 choices. This prevents a model
from winning merely by recognizing a difficult panel. With two or three
answers remaining, mean squared prediction error was as follows.

| Predictor | Hidden fraction | Weighted forecast cost |
|---|---:|---:|
| Constant across sites | 0.027741 | 0.001700597 |
| Pooled training fit, distance withheld | 0.026863 | 0.001699401 |
| Immediate matching fraction halved at each later step | 0.020139 | — |
| Separate fits by distance | **0.019723** | 0.001699411 |
| Wrong distance supplied | 0.051799 | 0.001699699 |

The distance-aware ambiguity fit beat halving in 48 of 64 paired
histories. Its difference in squared error was −0.000416 with a
descriptive 95% interval of [−0.000579, −0.000248]. It beat pooling
in 62 histories. For the second target, the difference from pooling
was close to zero and in the wrong direction.

### Neither learner passed its full control test

| First action | Rivals hidden | Brier | Weighted | False uses on both stable replacements | Uses on shuffle |
|---|---:|---:|---:|---:|---:|
| Uniform | 23.60% | 0.22573 | 0.26904 | 727 | 474 |
| Split | 18.40% | 0.22545 | 0.26724 | 726 | 430 |
| Challenge only at one remaining | 8.16% | 0.22542 | 0.26731 | 728 | 429 |
| Always challenge | 2.68% | 0.22515 | 0.26690 | 727 | 432 |
| Learn ambiguity | 2.56% | 0.22435 | 0.26401 | 711 | 396 |
| Learn forecast cost | 31.01% | 0.22315 | 0.26199 | 636 | 462 |

The ambiguity policy changed the site on 193 decisions relative to
challenging, but tied on its pooled target in 55 of 64 streams. It
won six and lost three. The forecast learner beat challenge on its own
target by 0.00491 on average, with a paired interval spanning zero.
It missed the comparison with the pooled fit and did slightly worse
than rotating the distances. The [full scores](results.json) include
both objectives for every policy, thresholds, distances, control
comparisons, changed future questions and hindsight minima.

### Why look at forgetting?

In [an exploratory replay](forgetting.json) of the two- and three-step
decisions, 3,407 of 16,973 question pairs that left equal numbers
of immediate rivals led to different counts at activation. Even when
the immediate rival **identities** agreed, 1,028 of 10,379 pairs led to
different counts, across 217 of 384 contexts. Keeping the original
five constraints and all new answers throughout the short rollout
removed every discrepancy in that subset. The same surviving set
then suffices for every deterministic continuation that depends only
on it and common future inputs. Keeping evidence still helped on 686
individual sites and hurt on 557 compared with rolling the window.

## Prospective test · can anticipating expiration improve choices?

We [specified the test](FORGETTING_TEST.md) and fixed the
[chooser](imagine.py) before measuring 96 further streams. We
[locked the decisions](probe_lock.json) before scoring 27,520 rival
trajectories. The histories and thresholds were paired as above with
d = 2 or 3. Every stream qualified.

For each set of sites that left **exactly the same nonempty subset**
of immediate rivals, we asked what fraction of those rivals would
remain at activation. There were 1,607 eligible groups of at least two
sites in 536 of 576 contexts. In 464 groups the choice could affect
the count. Groups receive equal weight within a context. The 40
contexts with no group contribute zero to every policy.

| Selection rule inside each tie | All contexts | Supported only | Two steps | Three steps |
|---|---:|---:|---:|---:|
| First site in cyclic order | 25.21% | 27.09% | 35.70% | 14.71% |
| Earlier learned ambiguity score | 25.36% | 27.25% | 37.57% | 13.14% |
| Fewest rules in the next split | **22.79%** | **24.49%** | **33.90%** | **11.68%** |
| Simulate 256 possible futures | 23.49% | 25.25% | 34.16% | 12.83% |
| Uniform within the tie | 26.03% | 27.98% | 37.63% | 14.44% |
| Best in hindsight | 15.97% | 17.16% | 26.08% | 5.85% |

The simple count anticipates the next candidate set on an answer
consistent with memory. It won 51 histories against cyclic order,
lost 22 and tied 23. The reduction was **2.42 percentage points**
[1.07, 3.85]. Against the earlier model it won 51, lost 26 and tied
19. The reduction was 2.57 points [1.05, 4.16]. Both comparisons held
in direction at all three thresholds. Simulation also beat both controls,
but it failed to improve on the count. Simulation with the five old
constraints retained tied exactly with cyclic order.

**Unrestricted choice changed the result.** Here the denominator is
the full initial rival set. The challenge policy left 0.94% hidden,
the count 1.10%, simulation 1.02%, the earlier learner 1.13%, ordinary
split 10.39% and hindsight 0.15%. Nothing new beat challenge. The two
tables use different conditioning and are not directly comparable.
Neither the tied result nor the transfer result implies better general
forecasting. See [all paired tests](probe_results.json).

All intervals resample whole streams 20,000 times and describe the
given templates and fitted policies. Sites and paired variants are
dependent. Each experiment used a separate bank of histories, with the
same 96 sensor templates. These are simulated finite inference tasks.

## What transfers in Generative Platonism?

In these worlds two observers can agree on which rules are currently
possible and still disagree about what they will be able to distinguish
next. Sharing when each ruled-out alternative can return is sufficient
to reconstruct the short adaptive inquiry under the stated correspondence.
This is a testable claim about observers with bounded memory. Whether
mathematical forms have observer-independent existence remains open.

## Evidence and reproduction

The two protocols, the fitted model and the second chooser were fixed
by SHA-256 before their respective tests. The registered inputs appear
in [the fit](fit.json) and [the second bank](probe_bank.json). The
[new first bank](tape.json) and second bank reproduced byte for byte
with 503,316,480 shared reads, restored borrowed state, and zero
ambiguous or incorrect readings. Offline measurement and multiple
counterfactual branches are separate from a single observer's budget.

The [training audit](train_audit.json) and [test audit](test_audit.json)
reconstructed 438,415 purchases, 516,096 scored forecast vectors and
137,424 rival trajectories using signed margins and set intersections.
The [follow-up audit](probe_audit.json) independently rebuilt all
preparations, simulated scores, rankings and paired tests. The
[eight Lean statements](Horizon.lean) cover activation, fixed-pool
equivalence, two-rule separation and the expiration code. The empirical
gains and transfer counts come from replay.

Use Python 3.14, NumPy 2.3.5 and Lean 4.35.0 on PATH in this folder.
The plot additionally uses Pillow 12.1.1 and DejaVu Sans. All commands
below check existing evidence without rewriting it.

```sh
python3 -B run_future.py check
python3 -B run_future.py replay
python3 -B -m unittest -v test_future
python3 -B draw_future.py
```

The quick check recomputes both comparisons from the recorded decisions,
checks the training equations and evidence hashes, verifies Lean and
runs the tests. Full replay additionally regenerates both fresh banks,
reconstructs the blind decisions and repeats all independent audits.
Use `sha256sum -c SHA256SUMS` to check all 43 original files in this
folder against the [snapshot](SHA256SUMS).

## Next step

Give a new receiver only the current partition and anonymous observation
histories, withholding the expiration schedule and the shared labels.
Can it discover the missing time information, transfer its predictions
to another memory length, and improve unrestricted decisions when a
change of regime makes retaining old evidence costly?

carrier: catalytic_tape
geometry: old constraints that still determine future partitions
tape-native loop: borrow, compare, restore, predict the next partition, buy and revise
repro: python3 -B run_future.py check
hardware dependency: none
