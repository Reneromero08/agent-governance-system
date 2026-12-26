# When do prediction and control discover the same bit?

**In these worlds, waiting one extra step changes the answer.** With
all four signs controllable, the best forecast and the best action
split the states differently at one step. From two steps onward the
same distinction is optimal for both. Two separately trained learners
found that common distinction in 31/32 worlds at step two and 32/32
at steps four and eight.

The [previous experiment](../../instruments/independent_instruments/README.md) paid
both observers for persistence. Here one predicts the entire passive
future. The other chooses a single intervention to earn reward. They
share dynamics, a one-bit output limit and access to the same latent
signs through different sensors. Neither learner sees the other's
observations, objective labels or code during fitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What was measured

The [registration](PROTOCOL.md) is commit `708045f0`. All its numerical
predictions passed. The [report](results.json) includes every seed,
split, bit pattern, task score and source digest. The 32 paired seeds
change sensor coordinates, goals, starting splits and episode noise.
They all use the same four flip rates. Counts describe this design.

Each learner gets 6,000 episodes over 12 starting states. Four starts
are withheld. The old instrument confuses opposite corners of a
four-dimensional cube. Each new bit must separate every opposite pair
and remain stable across all 16 loans, including 11 absent in fitting.
Both bits passed in all 256 paired fits. For comparison the evaluator
can reverse one bit globally using training starts only. It chooses
the polarity with fewer training errors and breaks ties at the first
training start. A match requires identical readings on **all 16**.

| Condition | Match on training starts | Match on all 16 | Test disagreements | P found slow sign | C found optimal policy |
|---|---:|---:|---:|---:|---:|
| 1 step | 3/32 | 0/32 | 28/128 | 32/32 | 25/32 |
| 2 steps | 32/32 | 31/32 | 2/128 | 32/32 | 31/32 |
| 4 steps | 32/32 | 32/32 | 0/128 | 32/32 | 32/32 |
| 8 steps | 32/32 | 32/32 | 0/128 | 32/32 | 32/32 |
| 4, slow sign cannot be changed | 0/32 | 0/32 | 94/128 | 32/32 | 32/32 |
| 4, shuffle action and reward together | 4/32 | 4/32 | 32/128 | 32/32 | 1/32 |
| 4, eight even starts | 32/32 | 17/32 | 90/192 | 17/32 | 32/32 |
| 4, add one odd opposite pair | 32/32 | 32/32 | 0/192 | 32/32 | 32/32 |

Test disagreements use the polarity fixed on training starts.
The two right columns use the known generating process
after training. The two-step exception was seed 1212300. Its policy
was wrong on two new states despite exact training agreement.

## Why the optimum changes

Each sign flips independently with probability .04, .15, .27 or .40
per step. Write `r = (.92, .70, .46, .20)`. A current sign contributes
its value times `r_i^h` to its expected future at horizon h.

**Prediction.** The evaluation population is uniform on the 16 starts.
Write S for the k states receiving bit one and s_i for the sum of sign i
over S. The two optimal forecasts are the two conditional means. Their
gain over zero, averaged over four signs, is

```text
sum_i s_i^2 r_i^(2h) / (4 k (16 - k)).
```

The four sign columns are orthogonal and each has squared length 16.
Projecting the centered indicator of S onto them gives
`sum_i s_i^2 <= k (16 - k)`. Only splitting along the first sign uses
the entire budget on that sign. Since it has strictly largest weight,
this uniquely maximizes gain up to polarity for any positive h.
[The census](population.py) checks the projection bound and unique
saturation over all 32,767 nonconstant cuts modulo reversal. It also
scores all cuts with rational arithmetic at each registered horizon.

**Control.** Let m_i be +1 if sign i currently matches its goal and
-1 otherwise. C can stay or reverse the actuated signs before drift.
Expected reward for staying minus reversing is

```text
sum_{i actuated} m_i r_i^h / 4.
```

For the first sign to determine the unique action on every state, it
must be actuated and its weight must exceed the sum of the other
actuated weights. Necessity follows by making all the others oppose it.
Sufficiency follows because no combination can overturn it.

* At one step the decision follows the majority of the first three
  goal matches. Four states per goal disagree with the first sign.
  Over all 16 starts the optimal reward is .630. The best policy using
  the forecast bit alone gets .615.
* At two steps .8464 exceeds .4900 + .2116 + .0400 = .7416.
  Each later step increases the relative advantage. The absolute
  reward advantage over .5 still shrinks with time.
* At four steps with the first sign disabled, the second sign wins.
  Both learners achieved their respective optimal cuts in all 32
  worlds and disagreed in every one.

Across 16 goals and 15 nonempty actuator subsets, 96 of 240 optimal
policies shared the forecast partition at step one. Exactly 128 of
240 did at each later tested horizon. These are enumerated choices,
not independent replications.

## Can one learner use the other's distinction?

After freezing both encoders and their native outputs, the evaluator
gave each task 1,200 new episodes from training starts. For each task
the same records fit a two-entry decoder for each bit. P estimates
conditional means and C estimates the preferred action in each bin.
The evaluator can apply the donor sensor to recipient starts. Transfer
requires that correspondence and fresh calibration. The two learners
do not get this correspondence during discovery.

Scores are expectations over all possible futures of the held-out
starts, averaged over seeds. Native uses the original fitted outputs.
Self and borrowed use new decoders. Lower forecast error is better
(zero forecast gives 1). Higher reward is better (constant action
gives .5). Equal partitions force equal recalibrated scores up to
renaming. That equality is a consistency check.

| Condition | P native | P self | P using C | C native | C self | C using P |
|---|---:|---:|---:|---:|---:|---:|
| 1 step | .8542 | .8532 | .9805 | .6317 | .6317 | .6155 |
| 2 steps | .8465 | .8482 | .8592 | .6055 | .6055 | .6059 |
| 4 steps | .8776 | .8787 | .8787 | .5900 | .5900 | .5900 |
| 8 steps | .9347 | .9362 | .9362 | .5644 | .5644 | .5644 |
| Slow disabled | .8776 | .8787 | 1.0347 | .5304 | .5304 | .4880 |
| Shuffled | .8776 | .8787 | .9715 | .4761 | .5386 | .5900 |
| Even only | 1.1122 | 1.1141 | .8735 | .5903 | .5903 | .5083 |
| Added pair | .8749 | .8750 | .8750 | .5903 | .5903 | .5903 |

The shuffled controller gets real rewards again at calibration. That
explains how its recalibrated output can improve on the shuffled
native policy. In the report, positive cost means borrowing hurts.
Gain is the borrowed decoder's improvement over the constant baseline.
The population census covers all starts. The table uses withheld starts.

## A failure you can inspect

Write the four latent bits as a, b, c, d. On the even half of the
cube, a equals b XOR c XOR d. Everywhere on the odd half they disagree.
Both parities fit the predictor's eight training starts equally well,
even with perfect future statistics. It breaks ties in its own local
coefficient order. The controller fits a linear contrast in a dense
mixture of the signs. Its model singles out the first sign here.

In seed **1210100**, the two trained bits agree after reversing C's
labels on starts 0, 1, 4, 5, 10, 11, 14, 15. They disagree on **every**
test start (2, 3, 6, 9, 12, 13). Adding 7 and 8 to the training starts
breaks the tie. The episode budget and six test starts stay fixed.
The raw bit masks change from P=61680 and C=15555 to both 15555.
Bit x of a mask gives the reading at physical start x.

In the 15 reversed worlds, using C's bit for prediction lowered mean
error from 1.387 to .873. Giving P's bit to C lowered reward from
.587 to .413. This subgroup was selected after measurement. The
registered comparison is the full 32-world table. The intervention
added two starting states with many observations each. It did not
test learning from just two noisy episodes.

## Verification and scope

The [apparatus](apparatus.py) reuses the previous coordinate generator
and old sensor. It disturbs four borrowed phases, copies into a meter,
reads both channels, uncomputes the meter and restores every phase.
The audit covers 8,192 cached sensor rows and 2,048 old phase trials
with SHA-256 before and after. Stochastic environment episodes run
in software. Neither the drift nor the learning computation is claimed
to be reversible.

The [binary observer](forecast.py) enumerates invariant parities and
minimizes empirical squared error. The [real observer](control.py)
projects away loan differences and fits a linear action contrast.
These model classes supply useful prior structure. The experiment
tests reuse under specified dynamics, sensors and tasks. It leaves
open whether different learners can discover this structure without
a common sign decomposition.

[Lean](Objectives.lean) checks the one-step rule, exact dominance
criterion, induction to all later horizons, disabled actuator, parity
ambiguity, tie-breaking information, decoder reversal and the weighted
projection inequality given its hypotheses. Python checks those finite
projection hypotheses, runs the learners and enumerates the tasks.
[FormalGen](verify.py) links the one-step and later rules with
[one-step](evidence_one.json) and [later](evidence_persistent.json)
receipts and
checks the replay. The numerical fits are empirical. An independent
[transition matrix test](test_objectives.py) sums over possible futures
for the 15 reversed worlds.

From this directory use Python 3 with NumPy (run with 2.3.5), the
repository FormalGen package and Lean 4.35.0 on PATH. Use the Lab's
managed disk scratch for temporary output.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_objectives
python3 -B run.py --check
lean Objectives.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the predictor choose a start that distinguishes its two tied
explanations using only its sensor, without the evaluator supplying
an odd pair? Leave an even pair unseen as a decoy so that a random
new pair can fail. Compare at the same episode budget on separate
held-out odd pairs.

carrier: catalytic_tape
geometry: forecasts, action partitions and equivalence on held-out states
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and fit
repro: python3 -B verify.py
hardware dependency: none
