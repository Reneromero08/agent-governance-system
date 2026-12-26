# Can the Compass tell when its map of errors is useful?

**Yes, when the pattern persists long enough.** Two observers saw the
same public evidence, the same sequence of answers and the same hits
and misses against their starting rule. The sites of those answers
could differ. One paid answer per step was enough to learn how much
to trust predictions about *where* the rule would break.

Both [registered tests](PROTOCOL.md) passed on 32 new paired streams.
After the first 12 purchases of each segment, the Compass gave the
map **98.44%** weight under a consistent replacement rule and **23.02%**
under a shuffle. These are weights. Its balanced accuracy at predicting
whether the map would improve the next forecast was **65.33%**.
When a fresh coin chose the world at every step, that score was 47.77%.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B online.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A switch you can follow

In stream 800 the Compass learned rule 70 during warmup. At step 41
the first history switched from a coherent replacement to a shuffle.
Its partner switched the other way. Both observers then bought site 3
and got a one. They had already chosen their weights.

| Step | Forward history | Reverse history | Paid sites | Both answers |
| ---: | ---: | ---: | --- | ---: |
| 40 | 100.0% | 36.8% | 15 and 7 | 0 |
| 41 | 97.6% | 38.1% | 3 and 3 | 1 |
| 45 | 47.0% | 0.0% | 7 and 1 | 0 |
| 53 | 9.1% | 100.0% | 12 and 3 | 1 |
| 70 | 76.5% | 100.0% | 14 and 12 | 0 |
| 82 | 99.7% | 4.5% | 4 and 14 | 0 |

At 70 the two histories switched back. The old evidence sometimes
pulled in the wrong direction for several steps. The same delay
appears when we align every switch in the [decision log](decisions.jsonl).

![Average map weight by forecast number before and after a hidden change](switch_response.png)

The chart aligns the last three pre-change and first 20 post-change
forecasts to each boundary, with "Rule returns" covering any change
from shuffled to coherent. The shaded bands describe the observed
spread across events. Each stream contributes two events per direction.

| New pattern | Mean weight over first 4 | Mean after 12 in any segment | Third consecutive forecast on new side of half |
| --- | ---: | ---: | --- |
| Coherent | 22.03% | 98.44% | Median 10.5, reached in 64/64 |
| Shuffled | 75.18% | 23.02% | Median 8, reached in 63/64 |

One shuffled segment ended before this criterion was met. Medians
use events that reached the criterion. We used the first four forecasts
after a switch for the early window and included the initial segment
in the late window, as specified. In the first four forecasts pooled,
the adaptive rule scored 0.30644 Brier, worse than fixed half at
0.26508 or the mean at 0.24818. This is the cost of carrying evidence
through a change. The delay can come from both the map and the weight.

## What was hidden

We froze the [protocol](PROTOCOL.md) in `148cb057` before measuring.
For each of streams 800 through 831 we reused the 96 tape templates
with fresh seeds. We started with 16 examples of rule A, then froze
the top signed rule as the reference. All 32 matched A. Each step
revealed 48 sites and left 16 to forecast. A coherent world used a
consistent rule B to predict those 16 signs from the visible sites.
Its twin shuffled B's signs anew within each of the two A-sign groups.
That preserved the reference's total errors on every face.

We drew a uniform site after constructing the faces and used the
corresponding permuted site in the twin. Both draws are marginally
uniform. This preserves the purchased sign and whether A got it right.
The sites differed on 2,238 of 2,560 post-warmup panels. Agreement alone
cannot separate these twins. Identical rate-only forecasts provided
a check. Observers saw their own site and answer only after forecasting.

Each 80-step test had two unannounced changes. One history went from
coherent to shuffled and back. Its partner had the opposite history.
No resets or boundary signals entered either learner. Three controls
used the same observations with different schedules. Templates,
histories and nearby steps share evidence. The comparison unit is a
paired stream. We make no independence claim for the 81,920 primary
site predictions or inference about other environments.

## How the Compass chooses

The [partial trust learner](../partial_trust/README.md) tracks 96 signed
rules and 16 reliability levels. It keeps updating even when its
current map has little influence. Let p be its 16 probabilities of
matching the reference, m their mean, and V their variance. The new
forecast keeps the mean fixed and scales only the differences between
sites. Weight zero uses a common probability. Weight one keeps the
full map. At each step we start with the totals G and D from prior
steps, initially zero.

```text
w = clip(1/2 + G / (2*(D + 1/16)), 0, 1)
forecast at site j = m + w*(p_j - m)
purchase site j and observe reference agreement x
g = (m-x)^2 - (p_j-x)^2
G <- 3*G/4 + g
D <- 3*D/4 + V
```

A uniform observation estimates the gain of the map over its mean
on that face. For a blend of weight w, the exact gain averaged over
sites is w times the full gain plus w(1-w)V. Maximizing the discounted
estimate with penalty (w-1/2)^2/16 gives the rule above. Posterior odds
and history sums are exact. We round p to a billionth and w to 1/65536.
We supplied the model family, discount, penalty and sampling rule.
The learner chooses the weight. General discovery of a geometry or
automatic choice of a memory timescale remains open.

## Forecasts made before the purchase

Lower Brier error means better probability forecasts. All methods
shared the same purchases. The last column counts strict wins by the
online method against each comparison over the two histories per stream.

| Method | Primary Brier | Online wins out of 32 |
| --- | ---: | ---: |
| Online weight | **0.191221** | - |
| Best single constant in hindsight (0.88638) | 0.193561 | 32 |
| Full map | 0.194585 | 32 |
| Fixed three quarters | 0.195036 | 31 |
| Current map variance only | 0.196438 | 32 |
| Entire history with no discount | 0.197634 | 32 |
| Fixed half | 0.205404 | 32 |
| Fixed quarter | 0.225688 | 32 |
| Same mean everywhere | 0.255888 | 32 |
| Separate rate-only learner | 0.262064 | 32 |

The hindsight weight used all primary labels and was common across
streams. Online improved on it by 1.21% and on the full map by 1.73%.
The forecast criterion required lower pooled error and at least 24
wins each against full, mean and half. The improvement has limits.
Forced accuracy fell from 68.31% with the full map to 67.86% online.
At 90% confidence, wrong calls fell from 2,848 to 2,573 while coverage
fell from 35.03% to 34.08%. Both the confidence and coverage matter.

Tracking required a late weight gap of at least 20 points, positive
gaps in 24 streams and balanced direction accuracy above 55%. The gap
was 75.42 points, positive in 32/32. To score direction, a weight above
half predicts that the full map beats the mean on the current face.
A tie earns half credit. Of 5,120 forecasts, 3,179 favored the full
map (62.09%) and 1,941 favored the mean. There were 116 weight ties and
no gain ties. Recall was 65.90% on gains and 64.76% on losses. The
average paid gain was 0.06075 against the full-face value 0.06130.

## Where it breaks

| History | Mean weight | Direction, balanced | Online Brier | Full | Mean | Half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coherent portions of primary | 79.10% | 71.99% | 0.09616 | 0.09166 | 0.24841 | 0.13875 |
| Shuffled portions of primary | 33.23% | 41.78% | 0.28628 | 0.29751 | 0.26337 | 0.27206 |
| Always coherent | 93.43% | 68.59% | 0.03443 | 0.03193 | 0.24324 | 0.09189 |
| Always shuffled | 27.68% | 46.94% | 0.27126 | 0.27555 | 0.26431 | 0.26710 |
| Independent coin each step | 38.48% | 47.77% | 0.26202 | 0.26519 | 0.26167 | 0.25600 |

Distinguishing persistent conditions accounts for much of the effect.
Within shuffled segments the Compass struggled to predict which
individual maps would help. In the coin control the full map helped
on 1,189/2,560 forecasts (46.45%). The Compass favored it on 860,
with 58 ties. It gave 39.14% weight on coherent steps and 37.79% on
shuffled ones. A fixed half blend won there. Memory works best here
when past readings carry information about later readings.

## Cost and checks

Each trajectory used 49 sites times 256 conditional restarts per sensor,
or 1,204,224 comparisons over 96 sensors. The evaluation reused draws
across histories and forecasts. It recorded 512 shared warmup purchases
and 12,800 test purchases across five histories per stream. The [tape
receipt](tape.json) records 100,663,296 reads, the same number of packet
bytes, 24,576 phase rows, 9,312 stream keys, zero active toggles and zero
ambiguous or incorrect votes. Every borrowed state was restored. A fresh
generation reproduced the [sensor journal](records.jsonl) byte for byte.

- [Independent arithmetic](inspect_online.py) reconstructed 115,200
  forecasts across nine methods and matched 162 summary rows.
- [Blind replay](blind_replay.py) used the shared Compass predictor and
  [observations](observed.jsonl) stripped of schedules, unpurchased signs
  and scores. Each observer received only its own history. All 12,800
  choices and aggregate online losses matched. The [commitment](blind.json)
  also covers every blind online probability.
- [Lean](Online.lean) checked nine statements about the finite identities,
  optimization conditions, prefix dependence and sign coupling.
  [FormalGen](verify.py) linked two receipts into one strictly audited
  chain. The proofs cover the mathematics. The measured performance
  and Python implementation rely on the replays and tests.

### Reproduction

Use Python 3.14, NumPy 2.3.5 and the Lab's pinned Lean 4.35.0, with
managed disk scratch for temporary files and caches. Run in this folder.
The optional figure check used Matplotlib 3.11.2 and its bundled fonts.

```sh
python3 -B paired_views.py
python3 -B online.py --check
python3 -B blind_replay.py
python3 -B -m unittest -v test_online
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_response.py
```

[Results](results.json) include raw loss sums, per-stream comparisons,
control scores, window breakdowns and censored delays. The verifier
replays both [independent](audit.json) and [blind](blind.json) checks.

## Next step

Can the Compass learn **when to forget**? Test a rule that shortens
memory after surprising observations. Hold the budget fixed, score
the first four forecasts after changes and charge for unnecessary
resets during long stable periods. Vary the segment lengths on fresh
streams so the old change schedule cannot stand in for evidence.

carrier: catalytic_tape
geometry: variation in the predictive value of exception locations over time
tape-native loop: borrow, compare, restore, forecast, audit one site and revise
repro: python3 -B verify.py
hardware dependency: none
