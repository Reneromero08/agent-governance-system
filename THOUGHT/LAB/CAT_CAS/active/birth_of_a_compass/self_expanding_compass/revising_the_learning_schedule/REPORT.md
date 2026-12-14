# The reader shortened its training and rejected its new rule for trust

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators

**Full-session hits rose from 65.23% to 72.17% across 72 new
installations.** On average the changed schedule recovered more by
starting to exploit earlier than it lost through poorer late decisions.
The new trust rule had different effects when persistence disappeared
and when it returned. Its proposed deployment failed the paid check.

The [protocol](PROTOCOL.md) is at 65519f98. The [development record](experience.holo)
and [neural revision](revision.holo) were fixed at 06132280. All orders,
predictions and responses on [first](first.holo) and [second](second.holo)
were committed at 8c20ab2e before scoring. Full [results](scores.json)
include seeded installations, wins, losses, event times and controls.

## Two edits with different evidence

1. The reader compared its inherited prefix of 6,948 purchases with
   stay-on-success across 16 fresh binary installations. It saw 57,665
   hits versus 71,126. That deficit of 13,461 triggered a search.
   It paid for eight other schedules. One survey pass and 256 balanced
   rounds won with 178,405 full-session hits versus 153,716 for its
   parent. At 1,926 purchases it saved 5,022 per installation.
2. Every predictor was scored on the chosen order. The reader searched
   its own record of 211,424 post-calibration decisions. It preferred
   whichever of a constant and temporal model had lower squared error
   over the last 256 observations. The predicted reduction was
   30,868,199 units of 1/65,025 squared loss. On 12 new paid trials it
   gained 284 hits where it helped and lost 645 where it hurt. The
   net loss of 361 triggered rejection. Both the proposal and rejection
   survived restart. The transfer suite includes that rejected branch.

The weights carry five new base-four digits representing the chosen
duration pair, proposed trust rule and adoption bit. The writer found
rank 1,322 on views 1 and 2 separately, then full rank 1,325 on view 6.
It changed 2,096 of 2,097 parameters and added none. The largest final
absolute error was 2⁻⁵⁰. The 1,320 earlier constraints include the
prior three-state example and model construction procedure. Recovery
retests both, the earlier search and sensor programs and the ability
to reopen the parent with an empty revision. The local fitted response
models and live histories remain in working memory and records.

The experimenter supplied the duration grid, six-order selection
heuristic, forecasting grammar, loss windows, tests, optimizer and
decision to compare prefix reward. The reader found the deficit,
selected both edits, tried the trust change and rejected it. The edited
duration is common to all new installations. It cannot yet decide
during one installation how long its own training should last.

## The price of learning

All nine arms bought the same 15,140 searches per installation. The
72 primary installations comprise 48 persistent and 24 changing
streams. The other 16 are controls. Intervals are descriptive 95%
paired bootstrap intervals from 10,000 resamples of installations,
in percentage points, deployed minus comparator. The comparisons
share observations and are not adjusted for multiple testing.

| Policy | Total hits out of 1,090,080 | Rate | Difference |
| --- | ---: | ---: | ---: |
| Deployed schedule | 786,744 | 72.17% | |
| Inherited reader | 711,064 | 65.23% | +6.94 [4.35, 9.38] |
| Preset 3 passes and 256 rounds | 778,632 | 71.43% | +0.74 [−1.43, 2.95] |
| Stay after success, 65 orders | 754,861 | 69.25% | +2.92 [0.03, 5.58] |
| Stay after success, retained six | 706,701 | 64.83% | +7.34 [6.31, 8.42] |
| Constant calibrated choice | 612,147 | 56.16% | +16.02 [13.48, 18.53] |
| Both proposed edits | 786,557 | 72.16% | +0.02 [−0.19, 0.23] |
| Trust edit on inherited schedule | 711,192 | 65.24% | +6.93 [4.35, 9.35] |
| Immediate choice with proposed trust | 775,183 | 71.11% | +1.06 [0.46, 1.88] |

The primary threshold against the parent passed, with 58 wins and 14
losses. The first cohort rose from 65.13% to 70.40% and the second
from 65.33% to 73.94%. Across the same purchases, the signed contributions
to the 75,680-hit gain are exactly additive.

| Purchase indices, zero based | Deployed | Parent | Difference |
| --- | ---: | ---: | ---: |
| 0 through 1,925 | 66,645 | 55,911 | +10,734 |
| 1,926 through 6,947 | 281,433 | 187,531 | +93,902 |
| 6,948 through 15,139 | 438,666 | 467,622 | −28,956 |

The parent scored 79.28% over that last segment versus 74.37% for
the descendant. This matters for longer horizons. The full-session
gain over the online reference has a lower bound just 0.03 points
above zero. The descendant leads that control on binary banks
(68.38% versus 61.18%) and trails on graphs (75.97% versus 77.32%).
The preset shorter design is statistically unresolved. The results
support charging for training. They leave open how often learning a
schedule beats a good short default.

## Evidence that the reader used at the wrong time

Changing streams began with persistence, redrew the source independently
for an unknown interval, then returned to the prior dynamics. Compare
the rejected proposal against the deployed schedule at identical costs.
Rates are means over 24 installations with each phase weighted equally
across installations. The first phase starts after both calibrations.

| Phase | Deployed | With proposed trust | Difference | Time trusting history under proposal |
| --- | ---: | ---: | ---: | ---: |
| Persistent | 77.82% | 77.88% | +0.06 [−0.04, 0.20] | 89.47% |
| Independent | 56.16% | 58.98% | +2.82 [1.30, 4.45] | 29.31% |
| Persistent again | 80.29% | 79.36% | −0.93 [−1.71, −0.37] | 85.57% |

After the first change, 22 of 24 used the constant model at least
once, with median delay 193.5 among those 22. All 24 used the
temporal model after the second change, with median delay 50.5.
A zero delay includes already being in the desired mode. These are
times to first use, not proof of identifying the change. The proposal
also switched 2,018 times in 48 persistent streams, 2,292 times in
eight independent streams and 491 times in eight blind streams.
On independent streams deployment scored 63.38% against 63.46% fixed.
On blind streams both scored 91.21%.

A [replayed validation witness](expiry.py) isolates one cause. At
purchase index 11,625 in installation 3, temporal and constant
predictions were 238/255 and 166/255. The paid outcome was success.
The advantage of the temporal forecast rose by 7,632 units, leaving
−8,402 if all old scores remained. Expiring a contribution of −40,040
moved the total to +31,638 and reversed which model was trusted.
The response contains enough information to score both forecasts of
that order. It says nothing direct about the reward of a different
order chosen by either policy.

## Checks and scope

The source is independent of actions. Each policy sees only the bit
it buys. A supplied process boundary separates policies from the
instrument and the algorithms use their own histories. This is a
protocol check on the code, not adversarial isolation. The same
experimenter constructed the tasks using masked binary banks of
widths 50 and 64 and subdivided Frucht and Florentine families graphs
of widths 72 and 80. Public graph structures are shared across
installations. Training saw no graph instances. The data do not
establish transfer to independently designed tasks.

[Physical verification](../learning_the_hidden_sources/raw_check.py)
recomputed response maps for 12,752 target entries across installations
and made 5,720 direct lookups. The [transcript check](receipt_audit.py)
first failed because canonical object keys are alphabetized and
the pipe uses the frozen suite order. The scorer now reconstructs
that order before matching hashes. No reader, response or record
changed. The [independent calculation](trust_audit.py) checked
2,325,664 pairs of forecasts, 13,200 sampled decisions, every
model switch and 16 damaged records. The [Lean statements](Revision.lean)
cover additive accounting, history prefixes, removing a window term
and comparing two errors on a single purchased action. The
[paired](evidence_difference.json) [receipts](evidence_expiry.json)
bind these conditional laws to exact evidence. They cannot certify
the unknown source process or all Python implementation details.

Run `python -B run.py check` from this directory in the Lab environment.
Development spent 2,785,760 purchases or 1,633,242,640 simulated visits.
The 88 transfer installations cost 1,332,320 purchases or 11,451,956,560
simulated fragment visits per arm. The two cold trace packets occupy
4,543,970 and 4,725,577 bytes.

| Recorded operation | Elapsed seconds | User CPU seconds | Peak KiB |
| --- | ---: | ---: | ---: |
| Development | 108.19 | 91.70 | 921,104 |
| Neural write and recovery | 109.16 | 88.05 | 921,600 |
| First transfer | 206.45 | 155.35 | 901,428 |
| Second transfer | 205.91 | 155.02 | 899,780 |
| Full scoring | 47.29 | 35.55 | 144,528 |
| Proof and receipt creation | 44.42 | 38.90 | 710,548 |

Cold replays of those first four records matched byte for byte in
124.83, 124.20, 183.64 and 175.62 seconds. Read-only verification
recomputed scoring, compiled the proof and checked the receipts in
47.36 seconds, rejecting four forged receipt variants. Timings include
startup and concurrent load. Earlier lineage costs, debugging and the
failed 16.88-second transcript audit are outside the table.

The next test should use paid development traces to estimate when a
longer calibration becomes worthwhile. Supply a search budget before
the first draw and test interpolation and extrapolation separately.
Do not fit that estimate to these comparisons.

carrier: catalytic_tape
geometry: paid response histories with competing temporal and constant forecasts
tape-native loop: store competing schedules and forecasts in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
