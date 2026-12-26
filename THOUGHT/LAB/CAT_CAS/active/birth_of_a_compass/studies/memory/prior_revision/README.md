# When the Compass has to change its mind

The Compass learned which rule to trust, switched to a second rule and
learned the original again in **16 of 16 streams**. It also made **7,768
confident errors** in a paired test designed to leave the evidence it
chose unchanged. A preference over explanations can be revised only if
the measurements give the learner a reason to revise it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## One sensor, three possible worlds

In [stream 0 at setup 37](records.jsonl#L593) the first 48 readings were
identical across worlds. The Compass expected rule 49, a shifted,
inverted copy of the second observed face. It chose position 15 on the
hidden face. Each string below runs from position 0 to 15, left to right.

```text
position       0123456789abcdef    votes for 1 at site 15    weight on 49 after
original A     0100111010001110          75 of 256               97.30%
new rule B     1010110101001001         181 of 256               18.61%
matched twin   0010010100111110          75 of 256               97.30%
```

The original and its twin disagree at positions 1, 2, 4, 6, 7, 8, 10
and 11. The random buyer picked **4** on this sensor. That one reading
exposed a difference the preferred question could never reveal here.

We constructed the twin knowing the deterministic policy. Before the
purchase we calculated the site it would choose in A, then swapped four
zeros and four ones elsewhere. Both histories start together. Each
shared answer gives the same update and the same next question on
the next shared view. This is a limit for this policy and this
construction. The rate of such cases in nature remains unknown.

## Registered test

The [protocol](PROTOCOL.md) was committed at `7b06521b`. The previous
[language experiment](../../instruments/language_growth/README.md) could extend its
formulas, yet a good fit left many possibilities for unseen positions.
Here each new six-bit sensor exposes three 16-position faces. A learner
sees noisy comparisons at those 48 sites and may pay for one more.

We supplied a family of 96 ways to copy one face to the fourth
(three faces, 16 XOR shifts, two signs) and a fallback with no stable
rule. Each stream randomly selects a rule A. We gave the learner
sixteen training sensors with random checks, followed by eighty test
sensors. It sees no labels for the stream, change times, new rule or
outcome scores. The 16 streams share 96 physical templates. All arms
and policies for each sensor share potential comparison noise.

All **147,456** candidate corrections relative to the old readings were
distinct within each sensor and of Boolean degree five. The full
parity was even and at least one five-variable coefficient was odd.
The previous fitter produced degree four on the 48 readings in every
test. Its unconstrained extrapolation was balanced on only 517 of 1,280
test sensors. Degree on its own fails to choose among the 96 candidates.

Each rule starts with unit weight and the fallback with 32. On test
sensors the adaptive learner replaces 1/32 of its belief with this base
distribution. It asks where the predicted probability is closest to
one half. A match, miss and fallback multiply weights by 127, 1 and 64
respectively. We supplied these constants, the family, the update
and the selection rule. The learned component is the weight given to
each explanation from past comparisons. This is a finite experiment
in revising a preference. It leaves discovery of the hypothesis family
and self-directed revision of the update algorithm open.

## What changed before the next purchase?

The primary score is mean squared probability error (Brier score) on
**all 16** withheld sites before the current purchase. Lower is better.
The random buyer uses the same refresh. Cumulative retains all evidence
without refreshing. Frozen carries only the original training. The
last three columns show a fair coin, the earlier fitter and the old
readings. Scores are pooled by site and rounded to five decimals.

| Condition | Adaptive | Random | Cumulative | Frozen | Fair | Minimum degree | Old |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stationary A | .00081 | .00096 | <.00001 | <.00001 | .25000 | .49873 | .50234 |
| Replacement B | .07419 | .09739 | .33333 | .49920 | .25000 | .49751 | .50887 |
| Return to A | .05974 | .07511 | .25000 | <.00001 | .25000 | .49639 | .50673 |
| Entire A-B-A sequence after training | .05060 | .06504 | .21901 | .17589 | .25000 | .49570 | .50840 |
| Independent balanced faces after change | .27211 | .27235 | .30445 | .49550 | .25000 | .50631 | .49961 |
| Matched twins after change | .47236 | .26952 | .30208 | .49950 | .25000 | .50257 | .50129 |

Across the 451 sensors under B, adaptive beat frozen in 16 streams,
cumulative in 16 and random in 14. The random comparison was exploratory.
The unit for comparing policies is a stream. The 7,216 positions in
this interval are dependent predictions. Frozen had the advantage when
the original rule returned. Refreshing costs some precision in a stable world.

A forced prediction uses the more likely sign with ties going to one.
At 90% confidence the learner may instead abstain. During B it got
6,502/7,216 forced predictions right (90.11%). It made 5,090 correct
and 218 wrong confident calls and abstained 1,908 times (73.56% coverage).
Of 3,672 positions changed from the old readings, forced predictions
got 3,309 right. At the confidence threshold it caught 2,566 changes,
missed 123 and withheld judgment on 983.

On the first B sensor of each stream it was confidently wrong on
128/256 sites. On the first sensor back under A it missed 118/256.
It made no confident errors on the 20,480 stationary predictions.

## How long did revision take?

The end of training requires at least 80% weight on A. Subsequently
an acquisition requires three consecutive posterior weights of at
least 80%. Abandonment requires three at or below 20%. Delays count
from the first sensor in the changed segment through the third
qualifying update. Medians use completed events only. The protocol
set success thresholds before the run.

| Adaptive event | Streams | Median sensors | Range |
|---|---:|---:|---:|
| A learned by end of training | 16/16 | - | - |
| A abandoned during B | 16/16 | 5 | 3-8 |
| B acquired | 16/16 | 11 | 10-14 |
| B abandoned on return | 16/16 | 4 | 3-6 |
| A recovered | 16/16 | 11 | 9-12 |
| Fallback acquired on independent faces | 16/16 | 36 | 23-57 |
| False abandonment in stationary world | 0/16 | - | - |
| A abandoned on matched twins | 0/16 | - | - |

The registered predictions all passed. The cumulative buyer never
acquired B. The random buyer acquired B in all streams (median 13)
and dropped A in all matched streams (median 4). On independent faces
the adaptive buyer eventually trusted the fallback in every stream,
yet simply forecasting one half throughout gave lower average error.
Recognizing a change took time.

## What did one comparison buy?

On the **same 15 unpurchased positions** during B, adaptive Brier error
fell from .07325 to .05607. Frozen with a single transient update
went from .50223 to .49158. On the 6,348 sites neither adaptive nor
random purchased, the post-purchase errors were .05708 and .08159.

In the matched world, the adaptive buyer's answer always confirmed
the stable world. On 971 changed sensors its exact states, forecasts
and purchases remained identical to stationary. All 15,536 predictions
were confident and exactly half were wrong. After its extra observation,
its error on the other 15 positions worsened from .50379 to .51929.

A uniform probe has an 8/16 chance to land on one of the eight
disagreements with the original rule. It hit **491/971**, compared with
**0/971** for the targeted policy. Random probing mainly reduced
misplaced confidence. It made 331 confident errors and abstained on
14,885 sites. Forced accuracy was 49.60%. Finding a contradiction
did not reveal the remaining hidden answers. Error on the 13,645
common unbought sites was .51926 for adaptive and .26570 for random.

## Cost and evidence

Each site costs 256 conditional restarts. Across 16 streams each
trained policy spends 3,211,264 restarts on training. The 1,280 test
sensors in a single arm cost another 15,728,640 for the shared views
and 327,680 for the extra comparisons. A policy with both expenses
therefore costs 19,267,584 including training. Frozen before any
test purchase costs 18,939,904. The simple comparators use the same
test views with no training or extra comparisons. The fair forecast
can also be issued without reading anything.

The evaluator generated coupled potential outcomes once and exposed
only the observations each policy bought. It logged 20,480 test
purchases across policies and arms and 256 shared training purchases.
No vote was ambiguous or wrong at the 144/256 cutoff. The run used
24,576 phase rows, 50,331,648 tape reads, zero active tape toggles and
50,331,648 borrowed packet bytes. The simulator restored every loan.

- [Journal](records.jsonl) and [results](results.json) include all
  seeds via the protocol, truth words, hypothetical zero counts
  (one counts are complementary), actions, vote counts, degrees,
  scores, timings and censored cases. A call stores site, votes for
  one, leading rule and weights on A, B and fallback in billionths.
  Training stores the hidden word in place of the site, which is q.
  Decisions use exact integers. Squared loss sums are rounded to
  1e-12 per sensor for aggregation.
- [Independent audit](crosscheck.py) reconstructs the [checks](audit.json)
  using signed margins, subset parities, an explicit fourth-face
  extrapolation, regenerated controls and the logged vote counts.
- [Lean](Prior.lean) checks nine finite results, including identical
  histories and a bound on paired error. On a disagreement, a shared
  forced answer must miss one world and the average squared error is
  at least 1/4. The [FormalGen verifier](verify.py) separately replays
  the measurements and checks the [update](evidence_update.json) and
  [paired control](evidence_matched.json) receipts. The experimental
  success rates and the simulator are outside the Lean proof.

Reproduce with Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on PATH, the Lab
FormalGen checkout and managed disk scratch. From this directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_revision
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

The verifier requires byte equality on replay. For measurements alone
use `python3 -B revision.py --check`.

## Next step

Can a learner tell when it should audit its own choice of experiment?
Hold the budget at one site. Train it to choose between a disputed site
and an independent spot check. Compare it with fixed randomization
rates on fresh streams, including changes outside the supplied family.
Freeze each hidden world before drawing any private random query.
Score detection delay, confident errors, abstentions and the price in
stationary performance. This run does not establish an optimal mixture.

carrier: catalytic_tape
geometry: equal-degree continuations and pairs indistinguishable along a chosen path
tape-native loop: borrow, compare, restore, forecast, purchase one comparison and revise
repro: python3 -B verify.py
hardware dependency: none
