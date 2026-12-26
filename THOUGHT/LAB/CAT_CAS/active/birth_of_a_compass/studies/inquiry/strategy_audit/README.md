# Can the Compass learn when to audit a question?

**The selector learned to use a random check every time.** It never
learned a confidence threshold for switching strategies. The registered
test failed. A fixed 50/50 mix produced slightly lower average prediction
error and beat the learned choice in 18 of 24 held-out streams.

A second finding matters for the next experiment. When just two of the
16 hidden answers changed, audits found the change in 24 of 24 streams.
The Compass abandoned a rule that still got 14 of 16 answers right in
23 streams. Its forced accuracy fell from 87.50% with targeted checks to
77.84% with random checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B strategy.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A question that mattered 19 sensors later

The [previous experiment](../../memory/prior_revision/README.md) showed how to
hide changes from a deterministic buyer. We built those worlds again,
before drawing any private test actions. They conceal changes at the site
chosen by the original buyer following its own stationary history.

Consider the [first change in stream 401](records.jsonl#L136). Both
buyers use identical warmup checks. The second makes a random check
with probability 1/16. At [sensor 20](records.jsonl#L117) it asked about
site 11 when the targeted rule would have picked site 15. Both sites
supported the original rule. They gave different evidence about its
competitors, affecting which future questions looked most disputed.

| Sensor | Always targeted | Occasional audit |
|---|---|---|
| 20 | Site 15, 186 votes for one | Site 11, 183 votes for one |
| 21 | Site 10 | Site 12 |
| 39, first changed sensor | Site 7, 191 votes in both worlds | Site 6, 80 votes in A and 176 in the changed world |

At sensor 39 both buyers chose the most disputed site given their own
history. In a [controlled replay](test_paths.py), changing just the
decision at sensor 20 and using targeted questions afterward reproduces
both paths through sensor 39.

Of 24 first discrepancies under this sparse audit schedule, seven came
from an audit. The other **17 came from subsequent targeted questions**.
In 13 of those 17, the last audit that changed the chosen site occurred
before the world changed. This path analysis was exploratory. The
counterexample is designed against one particular history. Its fragility
to a different history need not generalize to other shifts.

## Learning from paid evidence

We [registered the design](PROTOCOL.md) at `9df50700` and froze the
[training fit](fit.json) and [training journal](training.jsonl) at
`de8b03c5` before evaluating any held-out stream. The 64 training
streams and 24 test streams have disjoint random draws. They reuse the
same 96 physical templates. Each has 16 warmup sensors and 80 decisions.

Each device shows 48 of 64 positions. A paid comparison at exactly one
of the remaining 16 either targets the probability nearest a tie or
samples one site uniformly. The belief update over 96 signed-copy rules
and a fallback comes from the previous experiment. We supplied these
two actions, the largest signed rule's probability as a confidence
feature, the candidate thresholds, and the meaning of a good question.

During training a fair coin selected the action. Whenever the next
sensor received a uniform check, the learner compared two predictions
of that one answer. One used the evidence just collected. The other
skipped that update. Their squared error difference estimates the
benefit of the previous action on the next sensor. The validation
purchase counts against the same one-site budget. Neither the hidden
truth table nor the test score was available to the selector.

Of 5,120 decisions, 2,513 had a subsequent uniform check in the same
stream. A uniform check samples the average gain for that next face
before rounding. This training signal measures one-step improvement
under the exploratory training histories. It cannot directly measure
the longer consequences of changing the policy.

| Candidate | Estimated reduction in next-sensor error |
|---|---:|
| Always targeted | .001983 |
| Best split, audit below 80% and target above or at 80% | .005766 |
| Always audit | .007165 |

Both actions were tried on both sides of all five thresholds, with
at least 100 scored samples per cell. As a subsequent stability check,
refitting after omitting each training stream in turn selected the
same constant 64/64 times. That stability says nothing about optimality.

## Held-out results

The primary score is Brier error on the 16 hidden positions before
buying. Smaller is better. The four registered conditions have equal
weight across all 80 test sensors. They cover stationary A, A changing
to B and back, independent balanced faces, and a matched world with
eight changes. The last column scores the additional two-change stress
test only after the change. It is excluded from the primary comparison.

| Audit probability | Primary | Other 15 after buying | Confident errors | Abstentions | Two changes |
|---|---:|---:|---:|---:|---:|
| 0 | .153294 | .158218 | 12,737 | 27,539 | .118716 |
| 1/16 | .122821 | .119652 | 3,438 | 46,415 | .160670 |
| 1/8 | .118320 | .114052 | 2,372 | 48,381 | .157342 |
| 1/4 | .116737 | .112301 | 1,882 | 49,447 | .157815 |
| 1/2 | .115022 | .110511 | 1,652 | 49,759 | .165204 |
| 3/4 | .115826 | .111676 | 1,680 | 49,945 | .173414 |
| 1, learned | .116642 | .112382 | 1,886 | 49,736 | .169056 |

The learned choice, fitted constant, rate control and uniform policy
are identical. Their comparison is a tie on all 24 streams. The reverse
policy is identical to targeting. The learned choice beat targeting on
every stream and reduced pooled Brier error by 23.91%. Its forced
accuracy was 79.38% against 79.48% for targeting. It issued fewer
confident predictions (59.52% coverage against 77.59%). The 90% cutoff
leaves 71,258 confident correct calls, 1,886 confident errors and 49,736
abstentions out of 122,880 predictions. Post-purchase scores exclude
each policy's purchased site, so they cover different subsets. The
fixed half-audit policy is the retrospective winner in this finite grid.
The stream is the comparison unit. Repeated observations within a
stream and duplicate methods are dependent.

### Which worlds benefited?

| Segment | Targeted Brier | Half-audit Brier | Learned Brier | Learned median to first mismatch with A |
|---|---:|---:|---:|---:|
| Stationary | .000809 | .000875 | .000960 | No mismatch |
| B active | .077338 | .079078 | .084566 | 1 sensor |
| A returns | .064818 | .063995 | .070675 | Back to A |
| Independent faces | .274400 | .269274 | .267770 | 1 sensor |
| Eight hidden changes | .472385 | .272455 | .276303 | 2 sensors |
| Two hidden changes | .118716 | .165204 | .169056 | 6.5 sensors |

All three policies got every stationary sign right. Under the learned
choice the simulated votes exposed 728 of 1,437 eight-change sensors
and 174 of 1,437 two-change sensors. Targeting alone exposed zero of
each by construction. The uniform buyer detected both kinds in every
stream. Under eight changes its forced accuracy was 50.49%, and
confidence coverage fell to 6.68%. An uninformative probability of .5
everywhere would have scored .25, better than any tested policy in
this segment.

The learned policy dropped A in all 24 streams under eight changes
(median 5 sensors) and in 23 under two changes (median 28 among
completed events). It never falsely dropped A on stationary data.
It acquired B and recovered A in all streams, both after a median 12
sensors. The fallback was acquired on 23 independent, 23 eight-change
and eight two-change streams. Dropping requires three consecutive
posterior weights at or below 20%. Acquisition requires three at or
above 80%. Delays end with the third qualifying update. [All scores
and censoring counts](results.json) include the individual streams.

## What a contradiction tells us

Here is a post-hoc calculation. Suppose A is wrong on k of 16 positions.
Predict the sign from A with the same probability q at every position.
Its average squared error is

```text
(q - (1 - k/16))^2 + (k/16)(1 - k/16).
```

For two changes the best shared confidence is 7/8, with error .109375.
For eight changes it is 1/2, with error .25. [Lean checks the identity
and bound](Reliability.lean) using integer numerators and a common
denominator. These are illustrative benchmarks given k. We never gave
the learner that count. Location-specific probabilities may do better.

A discrepancy tells the Compass that A is imperfect. One discrepancy
alone does not distinguish a mostly reliable rule from a worthless one.
Both the 127-to-1 evidence multiplier and the fallback were supplied.
Changing those assumptions could alter the result.

## Cost, receipts and reproduction

Each policy uses 49 sites at 256 conditional restarts per sensor,
or 12,544 restarts. The training run cost 77,070,336 restarts. Each test
policy per condition across 24 streams costs 28,901,376 including
warmup. The [evaluation journal](records.jsonl) shares potential
outcomes across arms and policies. It records 384 common warmup
purchases and 105,600 post-warmup purchases. Calls follow the method
order in the results. Each records site, votes for one, audit flag,
floored confidence percent and targeted site. Counterfactual zero counts
allow reproducing either sign. Each buyer sees only the chosen count.

The evaluator used 201,326,592 training and 75,497,472 test tape reads,
the same numbers of borrowed packet bytes, and zero active tape toggles.
Every loan was restored. All votes passed the cutoff and agreed with the
simulated signs. Coupled evaluator reads and the per-policy comparison
budget count different operations.

[Independent training](review.py) and [test replay](audit.py) reproduce
the rewards, fit, world construction, choices, timings and 77 score
rows. [Strategy.lean](Strategy.lean) checks eight finite results on
one-step scoring, thresholds, mismatch exposure and budget. The
[FormalGen verifier](verify.py) uses the Lab's shared checker to link
the [gain](evidence_gain.json) and [exposure](evidence_exposure.json)
receipts. It replays the recorded votes. The physical regenerators
below independently require byte equality. The separate reliability
calculation and [path checks](test_paths.py) are post-hoc diagnostics.
The proofs do not establish empirical performance or learned optimality.

Use managed disk scratch, Python 3.14.4, NumPy 2.3.5, Lean 4.35.0
on PATH and the local Lab FormalGen checkout. Run here with

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_strategy test_paths
python3 -B train.py
python3 -B strategy.py --check
lean Reliability.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the Compass estimate how much of a rule survives? Use independent
spot checks to estimate a rule's error rate. Test partial trust against
the current update on fresh streams with unannounced changes of varying
sizes. Keep one purchase and score confidence before each purchase.
Separate sparse exceptions from a coherent alternative rule that
deserves to replace A.

carrier: catalytic_tape
geometry: observation histories and residual reliability across a hidden face
tape-native loop: borrow, compare, restore, choose one question and revise
repro: python3 -B verify.py
hardware dependency: none
