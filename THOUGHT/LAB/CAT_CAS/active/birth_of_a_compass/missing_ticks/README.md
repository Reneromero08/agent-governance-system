# Recovering the present without recovering the past

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix

**The Compass can recover its current offset even when the missing
tick cannot be dated.** With a single hidden skip, the tracker got
the final count right on 221 of 240 streams. An offline reader given
the *true* clock, translation and the promise of one gap can name
the exact date only 38.96% of the time in expectation on these
clocks. The two readers answer different questions.

With repeated skips at probability 1/16, the tracker correctly settled
98 of 177 disputed moves. A reader counting arrivals settled 12.
A reader carrying the same initial uncertainty but ignoring responses
in its clock update settled three. All three saw identical pairs.

[Primary protocol](PROTOCOL.md) at `8c911511` ·
[Results](scores.json) and [alarm protocol](ALARM.md) at `9a2bf4ad` ·
[Fresh alarms](alarm_scores.json) · [Mathematical arguments](IDENTIFIABILITY.md)

## One case that separates the questions

In [case 1](trials.jsonl#L2) the reader already learned the correct
11-tick pattern and chart from 96 regular readings. Count subsequent
readings from one. A skip before 28 and one before 29 yield exactly
the same sequence of modes, however long the experiment continues.
The true gap was before 29. Even the ideal likelihood rule tied and
chose 28 by convention. The tracker was never told there was one gap.

| New reading | What happened |
|---:|---|
| 5–6 | The tracker briefly favored one skipped tick too early. |
| 29 | The clock advanced twice. |
| 35 | The tracker again judged one skipped tick most likely. |
| 43 | All 30 surviving translations agreed to wait. |
| 58 | Six surviving translations agreed on the game forecast. |
| 81–82 | The estimate briefly rose to two before returning to one. |
| 90 | The full map was released correctly. |
| 93 | A later, stricter test applied to this record rejected regular timing. |

The fixed reader never released a move in this case. Across the 240
single-gap trials, 137 ended with the tracker counting correctly
while the separate fitted offline rule chose the wrong date. In 85
of those, the tracker also settled a previously disputed move during
the run. [Audit](audit.json)

## Setup

Reuse the [previous study](../hidden_phase/README.md)'s 240 game
messages and the chart and binary word inferred from the first 96
regularly spaced calibration pairs. These fits are known, including
their mistakes. Both components were correct in 167 cases. The tests
below use **fresh continuations**. They evaluate tracking after an
initial regular interval. They do not test acquisition from an
irregular start.

Each observer has private names for the twelve edges of a three-bit
cube. A known target star and two trusted matches leave 151,200
translations. The underlying 20-draw game asks whether a hidden
four-card box contains the three neighbors of a target corner. The
move is whether to use the one remaining purchase now or wait under
a fixed policy. A separate game forecast concerns repetitions of the
offered symbol. In 63 cases every map initially recommended waiting,
leaving 177 disputed cases.

Each paid probe has a uniform first symbol and a different partner.
Four adjacent partners get 15 tickets each in the high mode and one
each in the low mode. The other seven get one each in high and nine
in low. Each mode has 67 tickets. The primitive pattern has a period
of 11, 22 or 33 with high fraction 4/11. The mode of a missed tick
is never observed. The [generator](elapsed.py) couples the schedules
using the same first symbols and noise tickets. Every reader on a
given schedule gets the same 96 new pairs.

* **Fixed** advances the learned word by one every reading.
* **Open** carries a mixture of skip rates and possible offsets.
  It advances that mixture without letting replies change it.
* **Tracking** uses the same mixture and updates it after each reply.
* **Timed** sees the actual interval before the reply. It still has
  to use the same previously inferred word and translation.

For Open and Tracking the six possible skip rates start equally
weighted at 0, 1, 2, 4, 8 and 16 parts in 64. For rate r/64, mass
at count k advances with weights 64−r to k and r to k+1. For each
possible count, index the fitted pattern by arrival number plus
count. Predict the high probability rounded to the nearest 1/88,
commit the implied partner weights and only then see the reply.
Tracking multiplies each latent path's integer weight by its own
ticket count. Rounding never enters the clock update.

All maps start the new block alive. [The conditional test](../phase_confidence/RISK.md)
challenges a candidate when the predictions keep distinguishing
partners inside that candidate's groups. Any move, game forecast or
map requires unanimity on a nonempty surviving family. The probability
of any false release in one preselected run is at most 1% if replies
are uniform inside the true groups given the past and first token.
This guarantee does not require a correct fitted clock. It does not
cover the clock estimate or its diagnostic alarm.

## Decisions on the same paid observations

The table counts correct moves out of the **177 disputed cases**.
Every remaining case was deferred. There were no wrong actions,
game forecasts or maps across the five schedules and their applicable
readers. The true map was excluded once by Open in the independent
control, in case 212 at probe 159. This is finite evidence.

| Calibration schedule | Fixed | Open | Tracking | Timed | Tracking before full map | Tracking bits per partner |
|---|---:|---:|---:|---:|---:|---:|
| Regular | 150 | 87 | 149 | 150 | 127 | +0.463 |
| One gap | 50 | 25 | 137 | 152 | 114 | +0.406 |
| Independent gap chance 1/16 | 12 | 3 | 98 | 148 | 92 | +0.278 |
| Independent gap chance 1/4 | 0 | 0 | 17 | 149 | 17 | +0.116 |
| Independent random positions | 0 | 0 | 0 | — | 0 | −0.194 |

The primary comparison passed. At 1/16 Tracking preserved every
correct move of Fixed and added 86. It also beat Open by 95.
Of 98 correct moves, 92 came while multiple maps were possible,
including 28 purchases. Counting deferrals at 192, mean cost was
173.8 probes. Tracking settled 90 game forecasts and 51 full maps.
The earlier two- or three-byte message, shared 264,954,282-byte
policy atlas and 22,487 sender registration pairs remain separate
costs. Each calibration probe charges the first symbol and partner.
The full record is generated even after an early decision.

Of the 129 disputed cases with a perfect initial fit, Tracking
settled 90 on Sparse. It settled eight of the 48 with an imperfect
fit. Its final cumulative count was correct in 176 of 240 Sparse
runs, versus zero for both Fixed and Open. There were 1,520 skips
across 23,040 Sparse intervals and 5,741 on Dense. On Dense Tracking
ended with 130 correct counts. Unconstrained independent positions
destroy the predictive relationship in the new block.

On Single the tracker estimated one skipped tick for at least three
consecutive readings after the skip on 229 streams. Among those,
the median time to the third correct estimate was six observations
including the first impacted reading. Only 221 ended with the correct
count. On Regular it ended with zero estimated skips on 225 streams.
[Full results](scores.json) include timing, mistakes, paired gains
and losses, mode accuracy and squared error.

## When can it responsibly say the clock changed?

The first diagnostic signaled when the fitted model put at least
90% of its mass on one or more skipped ticks. It fired in 40 of
240 regular streams, including 17 with the chart and word exactly
right. On Single it fired *before* the skip 31 times. A useful
predictor can be a poor alarm.

We froze a [second experiment](ALARM.md) and collected a fresh
suffix of 384 paid readings for each of 240 fits on each of four
schedules. A broad test considers all fixed binary programs up to
40 positions with no skips. A separate informed test is given only
the true period. Both allow map errors. The numbers below count
first signals by the given number of new readings.

| Schedule | Original 90% signal by 96 | Broad by 96 | Broad by 192 | Broad by 384 | Informed by 96 |
|---|---:|---:|---:|---:|---:|
| Regular | 51 | 0 | 0 | 0 | 0 |
| Single | 240 | 134 | 181 | 182 | 163 |
| Sparse | 240 | 62 | 199 | 216 | 173 |
| Dense | 240 | 2 | 59 | 193 | 86 |

The original signals included 35, 19 and five early alarms before
the first actual gap on Single, Sparse and Dense. Neither conservative
test fired before the first gap in this panel. The broad test met
its prespecified Sparse criterion. Only 3 of its 62 detections at
96 on Sparse had imperfect initial fits. Its low early sensitivity
on Dense is a serious limitation. The alarm test buys no moves.

**Why the broad test is valid.** Convert each pair to one bit using
the fitted map, recording whether its edges meet. With uniform
independent first tokens let r count ordered pairs called adjacent
by both fitted and true maps. Each map calls 48 ordered pairs
adjacent. The symmetric relation makes r even. The hit probabilities
are (48+14r)/804 on high and (432−8r)/804 on low. This remains true
for an arbitrarily mistaken training fit, held fixed thereafter.

The numerator Q is a probability distribution on bit histories.
The reader commits the probability of the next hit before seeing
either token. It depends only on past bits and the fixed fit. For
each prefix let U be the largest likelihood under all even r from
zero to 48 and all allowed periodic words. Each residue independently
chooses its better mode for a fixed r and period. U bounds the
probability P of that prefix for any fixed no-gap model. The code
rounds log Q downward and the null log scores upward.

At first alarm Q ≥ 100 U ≥ 100 P. The first-alarm prefixes describe
disjoint events, so their total Q mass is at most one. Their total
P mass is at most 1/100, including all inspection times. This is
a per-run bound for each test separately under the stated regular
sensor model. It is conditional on prior training. Rejection can
also reflect changed response weights or other model failures.
The alarm and map guarantees are separate.

**Same-stream timing check.** We also applied the later rule
retrospectively to the original 96-reading panel. On Sparse 89
correct disputed moves came at or after the first affected reading.
Of those, 87 came before a broad alarm or with none by the end.
In 84 of those 87, Fixed never made a move. This comparison is
descriptive and independent of the fresh-panel test criterion.

## Exact limits and verification

[The mathematical note](IDENTIFIABILITY.md) derives the optimal
noisy timestamp probability and gives a separate population argument
for random gaps from the start. With independent skip probability
below 1/3, exact laws at pairs and triples of times still determine
the period, skip rate, map and pattern up to rotation in this family.
At a fixed step of two, two different 22-tick patterns can remain
indistinguishable forever. One interval of length one separates their
reply probabilities.

[Lean and FormalGen](proofs.json) checked 17 statements in
[Ticks.lean](Ticks.lean), including the finite-tree alarm inequality,
case 1 and the all-length alias. The spectral argument is written
mathematics. [The independent checks](audit_ticks.py) compared
all 4,560 true-map account histories to direct integer products,
with no difference in exclusion times. They also reproduced the
1,200 primary tracking paths with an alternative clock representation
and checked 4,025 fresh alarm checkpoints. Each panel borrows dirty
tape, measures the paid pairs, uncomputes and verifies restoration
by SHA-256. No efficiency or physical timing claim follows.

Run here with Python, NumPy and Lean 4.35.0. The full replay generates
both new panels in memory and compares the bytes. FormalGen's second
kernel call uses a writable managed disk TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_ticks.py check
python3 -B run_ticks.py replay --formalgen
```

[Primary records](trials.jsonl) use zero-based test offsets for
alarms and full probe numbers for releases. [Fresh alarm records](alarms.jsonl)
use one-based suffix reading numbers. In primary logs the high and
estimated fields are hexadecimal byte sequences, one byte per paid
observation. The former stores the numerator over 88 and the latter
the most likely cumulative skip count.

## Next step

Give the Compass control of sampling intervals. When two explanations
make identical predictions under its usual cadence, can it choose
the cheapest timing change that reveals which way to act? Compare
to the [decision-directed probe](../../../../_refactor/DECISION_PROBE.md)
which selects a first symbol. Choosing first symbols would change
the uniform-input assumption of the timing alarm.

carrier: catalytic_tape
geometry: uncertain clock offsets and all 151200 anchored cube translations
tape-native loop: borrow, disturb with pi shifts, extract paid readings, uncompute and verify
repro: python3 -B run_ticks.py check
hardware dependency: none
