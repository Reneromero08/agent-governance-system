# Can the Compass learn when to forget?

**The Compass learned to drop trust quickly. It was slower to regain
it. The experiment missed its overall target.** Over the first four
forecasts after a hidden change, the learned rule beat the old rule
in 16 of 32 paired streams. The [protocol](PROTOCOL.md) required 20.
Average Brier error improved by 0.54% in that window and by 0.34%
across the whole test.

The rule controls how much past evidence about a map's usefulness to
retain. The map itself keeps learning through every reset.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## The same bit in two places

Look at stream 1101, sensor 30 (zero-based). Until this point two
observers shared exactly the same history. Both gave their map full
weight. The reference rule predicted zero at both purchased sites.
Both observers got a one. One world had just switched to a shuffle.
The other continued the same rule.

| What the observer saw | Hidden shuffle | Unchanged rule |
| --- | ---: | ---: |
| Purchased site | 12 | 4 |
| Forecast probability of one there | 4.16% | 96.83% |
| Answer | 1 | 1 |
| Map gain against its mean on that answer | -0.6718 | +0.2457 |
| Previous evidence retained | 0% | 100% |
| Weight on map for the next forecast | 0% | 100% |

Both observations contradicted the reference. The second observation
was exactly where the map expected an exception. An observer that
only tracks hits and misses against the reference sees the same event
in these two cases. The site makes the difference.

This is an illustrative pair selected after evaluation. See row 127
of [the observations](test_paid.jsonl) and rows 95 and 96 of [the
actions](actions.jsonl), counting lines from one. The forward and
always-coherent histories are columns one and three.

## What changed in the Compass

The [parent](../online_map/README.md) predicted the benefit of using
the locations of exceptions. It kept 75% of the old evidence at every
step. Here the learner fitted four retention values from 10,240 paid
training answers. We supplied the four bins, five possible rates for
each bin, forecast family and objective. No ordering constraint forced
it to react more strongly to losses than gains.

| Sampled gain of the map over its mean | Fraction of old evidence retained |
| --- | ---: |
| Below -0.25 | 0% |
| From -0.25 to below 0 | 75% |
| From 0 to below 0.125 | 100% |
| At least 0.125 | 100% |

One large loss clears accumulated evidence and includes that loss as
the new starting point. On a run of nonnegative gains, the starting
deficit persists until the new gains add up to more than it. This is
one reason that trust can recover slowly. The partial tracker can
also take time to reconstruct a useful map.

More precisely, p gives the probabilities of matching the reference
at the 16 hidden sites. Let m and V be their mean and variance. G
and D start at zero. The map weight w is fixed before the purchase.
The retention r can use the answer and affects only later forecasts.

```text
w = clip(1/2 + G / (2*(D + 1/16)), 0, 1)
forecast at site j = m + w*(p_j - m)
buy uniform site j and observe agreement x
g = (m-x)^2 - (p_j-x)^2
r = learned table[bin(g)]
G <- r*G + g
D <- r*D + V
```

The 96 signed rules and 16 reliability hypotheses still use the
parent's prior refresh of 1/32. Map probabilities round to billionths
and w to 1/65536, both half up. Training and comparison use integer
losses with common denominators. We keep the accumulators exact.

## Response to a hidden change

![Map weight over the first eight forecasts in each direction](memory.png)

There were 64 switches in each direction across the two mirrored
histories per stream. For each switch we counted forecasts until the
third consecutive weight on the new side of half. The median includes
only switches that reached this criterion before the next boundary.

| New condition | Learned median | Reached | Old median | Reached |
| --- | ---: | ---: | ---: | ---: |
| Locations shuffled | 4 | 63/64 | 6 | 57/64 |
| Consistent rule | 12 | 55/64 | 10 | 61/64 |

An average weight can cross half at a different time from this
individual three-forecast criterion. For example, after eight
forecasts in coherent conditions the learned rule gave the map 26%
weight on average, against 53% with the old rule. The chart shows
the eight steps shared by every post-change segment.

### Hold the past fixed

At each first change we compared the switched trajectory with a
continuation of exactly the same past. All 64 pairs issued identical
forecasts up to and including the switch. Forecast two was the first
that could use feedback from the new condition.

| First change | Immediate resets with change | Without change | Mean retained over four updates with change | Without change |
| --- | ---: | ---: | ---: | ---: |
| Rule to shuffle | 18/32 | 0/32 | 69.53% | 100.00% |
| Shuffle to rule | 2/32 | 2/32 | 86.52% | 83.79% |

A shuffle reduced retention by 30.47 percentage points against that
continuation. In the other direction retention rose by 2.73 points.
The learned response is asymmetric. The reset signal is also imperfect.
After the first 12 steps of a stable shuffle it reset 80 times in 2,176
updates (3.68%). Under a stable coherent rule it reset zero times in
2,176. Every rapid-forgetting action here was a complete reset.

## Registered results

The protocol was committed in `713148bb`. We froze the [policy](policy.json)
and [search](search.json) in `e4e31584` before generating test observations.
We searched 625 tables and fitted the best constant on a finer grid
of 17 values, for 637 distinct candidates. The best training constant
retained 81.25%. Only the uniform purchased site contributed training
loss. All candidates could reuse those samples because retention has
no effect on sampling or the underlying map.

| Test | Measured result | Decision |
| --- | --- | --- |
| Recovery vs old 75% | 16/32 early wins, below 20. Lower early and all-step mean error | Failed |
| Stability | Mature error fell in both stable controls. Allowed increase was 0.002 each | Passed |
| Timing | Nonconstant table, 21/32 early wins vs fitted constant, lower mean early and full error, lower early error than delayed table | Passed |

The overall test required all three. The timing control uses the
previous gain bin to set retention while still applying the current
gain and variance. Delaying by one answer cost 0.00594 early Brier
error. The learned table beat that delay in 27/32 early comparisons.
It beat the parent over the whole stream in 22/32.

Lower Brier error means better probability forecasts. Each row uses
the same public information, purchases and underlying map across
methods. Rows marked mature start after 12 purchases.

| Window | Learned | Old 75% | Fitted 81.25% | Delayed | Always clear | Always keep | Map weight zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 5,120 primary forecasts | 0.186132 | 0.186769 | 0.186828 | 0.187749 | 0.189425 | 0.188186 | 0.254718 |
| First four after changes | 0.289176 | 0.290733 | 0.291136 | 0.295114 | 0.283911 | 0.284762 | 0.249150 |
| Forecasts two to four | 0.278771 | 0.280494 | 0.280978 | 0.285031 | 0.276137 | 0.277559 | 0.250514 |
| First four toward shuffle | 0.327719 | 0.327712 | 0.329095 | 0.332943 | 0.309956 | 0.316216 | 0.243503 |
| First four toward rule | 0.250633 | 0.253753 | 0.253177 | 0.257285 | 0.257867 | 0.253309 | 0.254797 |
| Mature rule | 0.002745 | 0.003700 | 0.003272 | 0.002574 | 0.012483 | 0.002586 | 0.234375 |
| Mature shuffle | 0.260700 | 0.263065 | 0.262554 | 0.263901 | 0.263908 | 0.257787 | 0.256491 |
| Fresh coin per step | 0.260690 | 0.261301 | 0.261060 | 0.261821 | 0.261225 | 0.258958 | 0.260633 |

Fast loss of trust does not guarantee lower forecast error. In the
first four steps toward a shuffle, learned and old errors were nearly
identical. Ignoring locations was best in the first four overall,
and lost to the learned policy in every stream over the full run.
Among the 17 constant retentions in hindsight, 75% minimized primary
loss and zero minimized early loss. The best mature constant for
both stable controls and for the coin control was 100%. A fixed
half map weight scored 0.256022 on the coin control, beating learned
retention. [Full results](results.json) include all 22 methods.

### Exploratory check on the source of the gain

After scoring we replayed the histories using the true change times
to fork the two incoming memories. For each memory we ran both update
rules on identical post-switch answers and scored forecasts two to
four, where feedback can matter. No such boundary information was
provided to the deployed policies.

| Evidence on entry | Continue with old update | Continue with learned update |
| --- | ---: | ---: |
| From old policy | 0.280494 | 0.280363 |
| From learned policy | 0.281315 | 0.278771 |

The new update helped by only 0.000131 starting from old evidence
and by 0.002544 starting from its own. In the shuffle direction,
faster updating roughly offset the cost of carrying over strong trust.
In the coherent direction most of the small early gain was already
present in the incoming state. The [four-way replay](carryover.json)
averages the two orders of changing those factors. This diagnostic
uses hindsight and leaves the primary verdict unchanged.

## Evidence and limits

We used disjoint stream IDs 1000..1031 and 1100..1131 and new tape
seeds. The first two segment lengths in evaluation each came from
ranges excluded in training. The final segment filled the remaining
steps. Each stream had a 16-step warmup followed by 80 scored steps.
Both splits shared 96 tape templates, the same kinds of rules and a
shuffle preserving reference agreement. Results apply to these
synthetic histories. Overlapping windows, sites and mirrored histories
are dependent. Our consistency counts use the paired stream as the unit.

The observer receives 48 public sites, then a single paid answer
per sensor. This costs 49 x 256 conditional restarts per sensor and
1,204,224 comparisons per trajectory. Training added 512 shared warmup
purchases and 10,240 fitting purchases. Testing used 512 warmup and
12,800 scored purchases across all five histories. Each [training](train_tape.json)
and [test](test_tape.json) tape used 100,663,296 shared reads and the
same number of packet bytes. Each recorded 24,576 phase rows, 9,312
stream keys, zero active toggles, full restoration and no bad or
ambiguous votes. Both journals reproduced byte for byte.

The [blind driver](public_run.py) commits forecasts from public views
and purchased pairs before opening the evaluation faces. The
[independent check](audit.json) reconstructed the panels, the entire
training search, all 281,600 test forecasts and 726 summary entries.
All 32 references matched A in each split. [Lean](Retention.lean)
checked ten finite statements, including erasure after a large loss,
recovery during a run of nonnegative gains and prefix equality.
FormalGen linked [reset](evidence_reset.json) and [rebuild](evidence_rebuild.json)
in a strict audit. These verify the identities and evidence chain.
The observations and registered failure remain empirical.

## Reproduction

Use the Lab's Python 3.14, NumPy 2.3.5 and Lean 4.35.0 with managed
disk scratch. The optional figure check uses Matplotlib 3.11.2.
Run from this directory. The commands compare against the sealed
files. The verifier repeats the fit, blind run, audit and diagnostic.

```sh
python3 -B panels.py train
python3 -B fit.py
python3 -B panels.py test
python3 -B public_run.py
python3 -B forget.py --check
python3 -B -m unittest -v test_memory
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_memory.py
```

## Next step

Can the Compass relearn trust without discarding its old map? Give
positive and negative evidence separate memories. Test whether fresh
successes should retire old failures, and charge for false returns
to trust during persistent shuffling. Keep the same purchases and
measure both directions separately on fresh histories.

carrier: catalytic_tape
geometry: retention of evidence for and against a map of exceptions
tape-native loop: borrow, compare, restore, forecast, buy one site and revise evidence
repro: python3 -B verify.py
hardware dependency: none
