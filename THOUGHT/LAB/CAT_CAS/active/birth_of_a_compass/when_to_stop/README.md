# When should the Compass stop observing?

**The Compass answered correctly in all 512 clean worlds. It withheld
506 of 512 answers when the feedback was shuffled. When the two
responses were systematically swapped, it answered incorrectly in
all 512 worlds.** A second, honest world can produce exactly the same
evidence as the misreporting world. More repetitions of this experiment
alone cannot establish which world supplied the answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What changed

[Active inquiry](../active_inquiry/README.md) picked the right
experiment, but one noisy observation at each endpoint could leave a
single wrong winner. Here the predictor keeps both tied explanations
and can request another observation, issue an answer or abstain. We
supplied the stopping rule. The predictor learns the two competing
forecasts and which observable best distinguishes them.

The [protocol](PROTOCOL.md) was committed as `ee4aaf47` before
measurement. All registered thresholds passed. The 512 fresh seeds
vary coordinate systems, starting splits, goals, sensors and noise
within a single four-sign process. Each row uses the same paired
worlds. Budgets count additional observations after the common 6,000
training episodes.

## Results

| Feedback | Right | Wrong | Weak evidence | At limit | Mean observations | Median | 90th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| Honest | 512 | 0 | 0 | 0 | 22.42 | 22 | 33 |
| Uniform shuffle | 2 | 4 | 503 | 3 | 50.32 | 45 | 75 |
| 30% random reversals | 249 | 0 | 136 | 127 | 80.96 | 76 | 128 |
| Systematic swap | 0 | 512 | 0 | 0 | 22.32 | 19 | 33 |

Weak evidence and reaching the limit both count as abstentions.
No case failed setup. Correctness means finding the slow sign's
partition on **all 16 states** up to a single global bit reversal.
Every correct issued partition also agreed with the independently
fitted controller. No controller outputs were used in the decision.

| Feedback | Answered | Errors per world | Errors per answer | Forecast loss when answering | Loss with abstentions |
|---|---:|---:|---:|---:|---:|
| Honest | 100% | 0% | 0% | .8735 | .8735 |
| Uniform shuffle | 1.17% | .78% | 66.67% | 1.2188 | 1.0026 |
| 30% random reversals | 48.63% | 0% | 0% | .8737 | .9386 |
| Systematic swap | 100% | 100% | 100% | 1.3867 | 1.3867 |

Forecast loss averages expected squared error over the four targets
and six unseen starts. Predicting zero when abstaining gives loss 1.
Of the six answers on shuffled labels, four were wrong. A low rate
of issuing answers on noise provides no guarantee about those few
answers individually.

## Alternatives on the same observations

Each cell gives **right / wrong / withheld** out of 512.

| Rule | Honest | Shuffle | 30% reversals | Systematic swap |
|---|---|---|---|---|
| First unique fit | 450 / 62 / 0 | 280 / 232 / 0 | 322 / 190 / 0 | 62 / 450 / 0 |
| Majority at 16 | 512 / 0 / 0 | 259 / 253 / 0 | 449 / 63 / 0 | 1 / 511 / 0 |
| Fixed test at 24 | 447 / 0 / 65 | 1 / 4 / 507 | 40 / 0 / 472 | 0 / 447 / 65 |
| Fixed test at 32 | 490 / 0 / 22 | 1 / 4 / 507 | 68 / 0 / 444 | 0 / 490 / 22 |
| Fixed test at 128 | 512 / 0 / 0 | 0 / 2 / 510 | 360 / 0 / 152 | 0 / 512 / 0 |
| Sequential | 512 / 0 / 0 | 2 / 4 / 506 | 249 / 0 / 263 | 0 / 512 / 0 |

A forced vote at 16 was cheaper on clean cases and also made zero
observed errors there. It always answered, including on noise.
At a fixed 32 observations the selective test answered fewer clean
cases and more often withheld answers on the intermediate channel.
At 128 it answered more intermediate cases and spent more. The
sequential rule is useful when coverage, mistakes and cost all matter.

The first unique rule refits the previous parity learner after each
complete pair. On clean feedback it spent 2.07 observations on average.
The fixed tests use one exact two-sided binomial test at level .01
at the designated budget. [Full results](results.json) include every
budget and channel, conditional scores and stopping probabilities.

## How a vote is made

The learner sees six even-parity starts through anonymous binary
sensors. Two parity forecasts agree on those starts. The learner
chooses the offer where they disagree, then takes the target coordinate
with the largest separation between the first forecast's two means.
The signs predicted by the two forecasts are opposite at the chosen
endpoints. Alternate endpoints. A new noisy future sign votes for
the forecast that predicted it.

The evaluator confirmed the chosen coordinate was the slow sign in
all 512 cases. This matters for interpreting the clean calculation.
It was checked after decisions and never supplied to the learner.
The [simulator](trials.py) preserves the same initial training, choice
and underlying noise in all four channels. The shuffle is one uniform
permutation of the 128 target vectors. Random reversals negate an
entire future vector independently with probability .30. The
systematic swap exchanges full vectors within each adjacent pair.

## How the rule stops

After k votes for A in n observations, compare two likelihood ratios
to independent fair votes. Each explanation assumes its predictions
win three times out of four. This is a design choice.

```text
A = 3^k / 2^n
B = 3^(n-k) / 2^n
```

Answer once either reaches 200. Abstain if both fall to .01 or below.
Otherwise keep sampling up to 128, then abstain if undecided. The
[rule](stopping.py) compares integers and consumes one vote at a time.

For any finite horizon, [Lean](Stopping.lean) proves at most 1% of
equally likely binary paths ever issue an answer. The proof counts
all unused suffixes after stopping. Each numerator triples on one
branch and stays unchanged on the other while the denominator doubles.
The two initial units of evidence can cover at most 2/200 of all
fair paths at the answer boundary.

Lean separately bounds weak-evidence abstention by 1% at design
reliability 3/4 for A. The opposite orientation follows by relabeling.
The reciprocal ratio of the correct explanation has expected
one-step multiplier `p*(2/3) + (1-p)*2 <= 1` when conditional accuracy
p is at least 3/4. Weak-evidence abstention requires that reciprocal
to reach 100. Cap abstentions are separate.

### Exact probabilities and observed frequencies

[Path counting](exact_paths.py) accounts for every binary transcript
of length 128 by collecting first passages. For independent votes it
weights paths by the appropriate probability. Under the clean model
the correct vote probability is `(1 + .92^4)/2 = .85819648`. Conditional
on correct initial alignment, mean cost is 22.04 and error probability
per world is about 4.01e-12. The clean result of 512/512 is a sample,
not a universal guarantee.

Independent fair votes produce an answer with probability .8138%.
For an actual uniform shuffle, sign labels are sampled without
replacement. Condition on the total M of labels matching the sign
predicted by A at the first endpoint. A terminal prefix with m such
labels at time n has exactly `choose(128-n, M-m)` possible completions.
Divide by `choose(128, M)` and sum over terminal prefixes. The largest
answer probability across all 129 histograms is **.8476%**, at M = 64.
The observed 6/512 is a finite random frequency. The bound describes
the probability over permutations, not a maximum count in a sample.

## After measurement, can more votes fix systematic reversal?

We checked this separately after seeing the inverted results. For
each admissible latent map, construct its partner by keeping the
even half fixed and reversing all four signs on the odd half. This
is invertible and preserves the opposite pairs. There are 672 such
pairs among 1,344 allowed maps.

The training starts and binary sensor previews are identical. On
the informative pair, the honest partner's starting signs are the
other world's opposite endpoint. Exchange adjacent independent
noise vectors in the honest partner. This leaves their law unchanged
and gives exactly the misreporting world's swapped target vectors.
[The check](reversal.py) reproduced **65,536 four-component vectors**
across 512 paired runs and matched the saved vote streams.

The correct partitions agree on even starts and disagree on odd
starts, so no global bit reversal reconciles them. Lean checks the
partner identities and that any common issued answer must fail in
one of two worlds with opposite truth values. The enumerated maps,
noise coupling and matching transcripts are [separate numerical
evidence](reversal.json). The obstruction concerns this predictor's
available observations. It need not survive an independent reference.

## Verification and replay

[Records](records.jsonl) store each seed, offer, chosen coordinate and
two frozen scores. Each channel entry contains the hexadecimal vote
stream (earliest observation in the least significant bit), sequential
decision, first-unique decision and the latter's refitted score.
Decisions store model index or null, cost and reason. First-unique
indices refer to the refitted singleton. Scores store correctness,
controller agreement and forecast loss.

The sensor audit checks disturbance, uncomputation and SHA-256
restoration for 131,072 cached rows and 32,768 old phase trials.
The noisy simulation runs separately in software. [FormalGen](verify.py)
links the [mass bound](evidence_mass.json) to its [fair-vote
consequence](evidence_fair.json) and checks the numerical replay.
[Tests](test_stopping.py) include all 65,536 shorter 16-vote strings,
a second shuffle calculation by drawing without replacement and
checks that future votes cannot change a stopped decision.

Use NumPy (tested with 2.3.5), the repository FormalGen package, Lean
4.35.0 on PATH and managed disk scratch. Run from this directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_stopping
python3 -B run.py --check
python3 -B reversal.py
lean Stopping.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Does an occasional repeat of a familiar pair through the same channel
let the learner detect a reversal before answering the unknown question?
Test both a channel-wide reversal and one limited to novel starts.
Charge the calibration observations to the same budget.

carrier: catalytic_tape
geometry: two parity forecasts and stopping along noisy vote paths
tape-native loop: borrow, disturb, read, uncompute, restore, verify and decide
repro: python3 -B verify.py
hardware dependency: none
