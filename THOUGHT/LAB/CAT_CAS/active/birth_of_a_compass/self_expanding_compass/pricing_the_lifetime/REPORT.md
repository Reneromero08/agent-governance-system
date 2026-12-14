# The price of learning depends on how long the reader gets to use it

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures

**The procedure chosen from earlier experience won four of five
budget comparisons. The longest extrapolation failed.** The
[preregistered](PROTOCOL.md) average gave equal weight to each
budget on each of 32 persistent installations. The selected
procedure scored 75.61%. The best of ten fixed procedures scored
69.29%. The difference was +6.32 percentage points. Its 95%
paired bootstrap interval was [3.44, 6.62] points with the best
fixed competitor reselected on every draw. The price model had
a public budget before making its first purchase.

## What the reader predicted

The [previous trial](../revising_the_learning_schedule/REPORT.md)
had already bought all ten trajectories on 16 binary development
streams at a cost of 2,422,400 purchases. Given those records, the
estimator found the envelope of cumulative hits up to 15,140 and
compared straight-line continuations using each policy's last
8,192 purchases. No new development measurements were required.
The [packet](prices.holo) retains the competing slopes and budgets.
A second and third estimate use tails of 2,048 and 4,096.

| Predicted lifetime | Choice | Calibration cost |
| --- | --- | ---: |
| 1–2,612 | Stay after success, change after a miss | 0 |
| 2,613–6,757 | One pass, 96 balanced rounds | 966 |
| 6,758–126,873 | One pass, 256 rounds, inherited | 1,926 |
| 126,874–131,072 | One pass, 768 rounds | 4,998 |

The last prediction is fragile. On the development data the longer
fit owed 12,971 hits after 15,140 purchases and earned 951 more
hits over the last 8,192 draws. To catch up, it needs the next
111,734 purchases to retain that rate advantage. Shortening the
slope window to 2,048 or 4,096 moves the predicted changeover to
77,941 or 110,525. All three laws make the same five choices.
I had inspected these training curves before fixing the budgets.

## Paid transfer

The inherited neural reader was reloaded for each cold cohort.
Its forecast grammar, calibration method, selected order and trust
decision remained fixed. Each of ten policies chose orders from
its own bit history. Knowing the lifetime selects one policy before
the first order. Once chosen the policy is independent of duration,
so a shorter session uses precisely a prefix of that policy's log.

| Purchases | Chosen | Inherited | Best fixed at this budget |
| ---: | ---: | ---: | ---: |
| 512 | 70.14% | 43.10% | 70.14% |
| 4,096 | 70.51% | 65.72% | 70.51% |
| 12,288 | 76.56% | 76.56% | 76.56% |
| 32,768 | 79.83% | 79.83% | 79.83% |
| 131,072 | 81.03% | 81.26% | 81.87% |

The first three budgets use observed development prefixes. The
other two require extrapolation. A large part of the gain comes
from the 512-purchase horizon, where the default cannot finish
calibrating. The inherited procedure is the best single choice
across the five budgets. Against that named policy the paired
difference was positive on 31 of 32 installations, with interval
[5.08, 7.53] points. Cohort averages improved from 69.41% to
75.94% and 69.18% to 75.29%.

At 131,072 the long fit lost 9,750 hits versus its parent over
4,194,304 purchases, winning eight installations and losing 24.
The mean difference was −0.23 points [−0.75, 0.39]. The predicted
gain was only +0.023 points. The observed winner used three passes
and 768 rounds. This does not support a sharp universal break-even
time or a statistically conclusive reversal.

On the eight independent-redraw controls the learned choice scored
59.93% against 59.21% for the inherited procedure. The interval
against the best single fixed policy includes zero there and on
the graph-only primary subset. The [scores](scores.json) include
all comparisons, seeds and costs. The units are seeded installations,
not the correlated prefixes or the individual observations.

## Reproduction and limits

The protocol was committed at b9f04184, procedures and prices at
852dbf8b, and both [first](first.holo) and [second](second.holo)
records at 7e6b902d before scoring. Run `python -B run.py check`
in the Lab environment. The first engineering trial found unsigned
subtraction in the vectorized survey. Converting to the original
byte sequence before ranking fixed it. Before transfer all 302,800
engineering decisions matched the original scalar procedure.
[Physical replay](read_prices.py) checked 6,000 possible target entries,
2,600 direct lookups and all 52,428,800 paid replies. No neural
parameters were added or changed. The horizon estimator, constant
tail assumption and list of admissible procedures were supplied.

The complete transfer cost 45,065,175,040 virtual fragment visits per
policy across the 40 streams. Each shorter session pays its corresponding
prefix. The two records occupy 6,711,542 and 6,749,620 bytes.
Recording took 158.95 and 159.16 seconds in parallel (118.30 and
119.04 user CPU seconds), peak RSS under 924,000 KiB per process.
Both cold checks were byte-identical in 176.52 and 176.77 seconds.
Scoring took 20.66 seconds, 17.51 user CPU seconds. These timings
exclude earlier training and debugging. [FormalGen and Lean](verified.json)
verified [three conditional statements](Payoff.lean) about prefix
reuse and paying off a deficit. The verifier also rejected seven
damaged requests and records. None of these checks proves that
future performance is stationary.

The next question is how the reader could recognize that the
difference between two extrapolated slopes is too uncertain to
justify switching. A known end time and a fixed ten-procedure
catalogue are still substantial help.

carrier: catalytic_tape
geometry: reward curves for competing learning procedures over a finite budget
tape-native loop: store competing schedules and forecasts in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
