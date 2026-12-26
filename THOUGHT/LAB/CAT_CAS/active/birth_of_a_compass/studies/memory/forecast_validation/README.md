# When is a shared shape worth acting on?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

**One reader can send another useful knowledge without sharing a
coordinate frame.** In a synthetic clock with a known family of faults,
the sender can describe a pattern in seven bits. Those bits alone
give no signed prediction. After some local measurements, they help
the recipient predict the effect of new interventions.

On the last 256 events, 32 readers shared one such message. A rule
trained on earlier events recovered **61.29%** of the available
prediction improvement, compared with **55.76%** for distributing
the same number of readings equally without communication. The team
won 217 of 256 paired events. Its individual forecasts did worse than
keeping the healthy law 203 times out of 8,192, versus 238 for equal
allocation. A simpler fixed rule reduced that count further, at a
cost in mean gain.

## What actually traveled

In [the previous study](../repair_geometry/README.md), eleven hidden
offsets could each favor even or odd switch patterns. The unknown
parameters form an eleven-dimensional cube. Each reader here learns
a local version of that cube. The order and positive directions of
its axes can be different for every reader.

Take two directions and ask how their effects on future predictions
overlap. Each direction has two especially strong neighbors. Connect
them and a **cycle of eleven sites** appears. Orient each axis to make
neighboring effects oppose each other. The remaining freedom is to
choose the starting site, the direction around the cycle and which
overall sign counts as positive.

For the transfer experiments we supply the narrower hypothesis that
five positions have one sign, five the other and one is neutral. This
gives 2,772 possible patterns in a local frame. Grouping equivalent
patterns leaves 71 classes. For example, the following are the same
class written with different starting sites.

```text
-----0+++++
++-----0+++
```

A seven-bit index can identify the class. Depending on its symmetry,
the class still contains 22 or 44 possible local patterns. The receiver
uses its own readings to reweight all of them. **Without a local
observation, every pattern and its negative have equal weight.**
The unchanged average prediction conceals a much smaller set of
possible laws.

The two readers share a model, codebook construction and calibrated
hardware assumptions. No shared site labels, known coordinate matches,
hidden fault identity or oracle alignment are transmitted. The
[derivation and audits](METHOD.md) show exactly what was supplied.

## First, check the direction of a proposed change

The [first protocol](PROTOCOL.md) followed a noisy alarm with fresh
measurements. The reader can test whether the proposed forecast
improves on the healthy law by estimating just one projection, even
though the uncertainty has eleven dimensions. It can also test
smaller steps along that direction.

Of 128 single-offset faults with a supplied calibration, 108 triggered
alarms. Nine of those full changes would have been harmful. With 2,048
additional trials per alarm the reader certified only two as harmful.
It withheld the other seven at full size too. The evidence supported a
smaller helpful move in seven of the nine cases. Two kept the baseline.

| Rule on the same 128 faults | Helpful | Harmful | Recovery |
|---|---:|---:|---:|
| Deploy at alarm | 99 | 9 | 43.54% |
| Fixed half at alarm | 108 | 0 | 52.09% |
| Certify full change | 39 | 0 | 21.80% |
| Certify largest admissible fraction | 106 | 0 | 51.75% |
| Continue estimating | 108 | 0 | 72.80% |

The first two rows use only the alarm prefix. The other rows cost
396,198 sensor bits on average including misses, versus 168,102 at
alarm. More estimation beat testing a frozen direction. The result
held with a paid calibration in a separate small cohort. The
[full table](gains.json) includes healthy controls, inconclusive tests
and all six fault conditions. The 507 groups suggested by
[COMPRESS-01](../../../../_refactor/COMPASS_COMPRESSION.md) matched the
full detector's decisions on all 864 sessions.

A second problem appeared when the relationship between offset and
parity changed just after the alarm. Across all eleven rotations of each
of 128 balanced cases, including unchanged ones, 1,168 of 1,408 frozen
changes were harmful. The negative test identified 1,034 of these.
After 2,048 trials the fractional rule still hurt 11 times and recovered
only 8.89%. Starting fresh recovered 98.50%. The rotations are paired
branches within a chart. They explain why learning to realign prior
experience might be more useful than deciding how far to trust one
frozen guess.

## Then, give the message to a stranger

In the [two-reader study](TRANSFER.md), a sender trained for 2,048
trials named the correct class in 128 of 128 supplied-calibration
pairs. A sender with 256 trials did so in 108. There were no paid
calibration failures in eight further pairs.

| Local trials | Local only | Trained sender | Unrelated sender |
|---:|---:|---:|---:|
| 0 | 0% | 0% | 0% |
| 8 | 16.33% | 27.70% | 4.19% |
| 16 | 30.55% | 48.97% | 8.48% |
| 32 | 48.61% | 71.90% | 13.83% |
| 64 | 71.57% | 90.83% | 17.64% |
| 128 | 88.71% | 98.74% | 20.38% |

At the registered 32 local trials, the trained message won 112 of
128 comparisons. The shorter source also helped, recovering 69.37%.
Giving the local reader all 2,080 trials reached 100% at scoring
precision. **For one reader with the combined allowance, local
observation won.** See [pair scores](transfer.json) for the smaller
paid cohort and additional controls.

## What changes when a team can reuse the message?

In the [fleet comparison](TEAMS.md) one team member got 288 readings
of the clock, each costing 132 sensor bits, while all others got
32 trials each. The sender's own forecast counts. The alternative
distributes the same number of trials equally. We used the same paid,
independently named devices, the same hidden shapes and paired
sensor draws. Each team size faced the same 256 events.

| Readers | Trials per team | Equal allocation | Concentrated, silent | Concentrated, shared | Shared wins |
|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 70.29% | 53.84% | 70.07% | 133/256 |
| 16 | 768 | 61.01% | 51.05% | 68.68% | 204/256 |
| 32 | 1,280 | 55.08% | 49.56% | 67.69% | 228/256 |

The eight-reader difference in mean gain was small and negative.
The 32-reader difference was +0.000014818 Brier units with paired
standard error 0.000000674. Giving each equal-allocation reader a
bonus trial raised recovery to 55.83%. Stale messages reduced the shared
result to 20.60%. These three team sizes do not establish a universal
team-size threshold.

The sender got 206 of the 256 shapes right. Even when right, recipients
could infer a poor local alignment. Of 545 harmful individual forecasts,
417 occurred in those 206 events. Equal allocation produced 228 harmful
forecasts. These [results](teams.json) motivated two separate attempts
to manage that risk.

## Two attempts at self-regulation

On **events 256–511**, the [posterior rule](GUARD.md) shrank a change
until at most 2.5% of its assumed probability favored keeping the
healthy law. It treated the packet as reliable three quarters of the
time, otherwise unrelated. It cut harm to 76 from 265 for equal
allocation but recovered 52.93% versus 54.38%. It withheld changes
573 times. The joint target failed. The [new scores](guarded.json)
include the guard applied to the unassisted reader, stale messages,
and fixed steps. This heuristic has a different basis from the
conditional 5% measurement test in the first study.

For **events 512–767** the [trained policy](POLICY.md) used eight
ranges of predicted effect size, measured in the same geometry that
revealed the cycle. It learned on the original fleet events 0–255,
using the simulator's labels. The guard events were excluded. Each
recipient used the original half-weight mixture of the full alphabet
and the packet's class, then took the learned fraction of its forecast.
The sender retained its own estimate. No new labels entered the readers.

| Third cohort, 32 readers | Mean Brier gain | Recovery | Harmful / 8,192 | Team wins vs equal |
|---|---:|---:|---:|---:|
| Equal allocation | 0.000065936 | 55.76% | 238 | — |
| Unscaled mixture | 0.000076585 | 64.76% | 369 | 238 |
| Fixed 11/16 step | 0.000068124 | 57.60% | 177 | 176 |
| Learned step | 0.000072483 | 61.29% | 203 | 217 |
| Learned step with stale packet | 0.000050450 | 42.66% | 325 | 10 |

The learned rule met both registered targets in this cohort. Compared
with the fixed step it won 254 of 256 paired events but produced 26
more harmful predictions. Compared with equal allocation, the mean gain
difference was +0.00000655 with standard error 0.00000046. The observed
harm rate fell by 0.427 percentage points with standard error 0.205
points. That second estimate is less precise. The training cap is
not a population guarantee. [Exact results](policy_results.json)
record both tradeoffs.

## Reading the numbers

Recovery is the fraction of the possible reduction in expected
unhalved Brier loss relative to a healthy clock. We integrate over
the true hidden output laws of all 1,254 untried inputs of sizes
5–7, counting all settings equally. A harmful change has a worse
expected score than the healthy forecast. A team win compares the
averages of two policies on one event. No percentage is classification
accuracy. Independent events conditional on the fleet are the unit
for paired comparisons.

Every 32-reader policy pays 955,908,096 sensor bits once for calibration,
then 168,960 per regular event. Sharing adds a seven-bit broadcast or
217 bits if sent separately. The codebook and computation are assumed
available. The learned and fixed rules also use the first fleet's
recorded data and simulated losses. The [method](METHOD.md) gives
the historical costs. These results concern calibrated finite clocks
with exactly matching underlying shapes. They leave open how to
learn the relevant shapes, errors and reliability from ordinary
experience.

## Replay

Run here with Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on PATH and
managed disk Scratch in TMPDIR. The first runner checks validation,
transfer, teams, the fixed guard and proofs. The second checks the
supervised policy, including exhaustive optimization and its new events.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B run_validation.py check --formalgen
python3 -B run_policy.py check
```

The [audit](audit.json) and [16 Lean statements](Validation.lean)
check different parts of the argument. The [proof receipt](proofs.json)
binds the checked constants. See [verification scope](METHOD.md#verification-scope)
before interpreting these as a theorem about behavior.

## Next step

Can the team learn how far to trust a message without the simulator's
private losses? Use the first experiment's scalar measurement on
fresh, separately charged outcomes to label gain. Compare that learner
with the supervised policy and the fixed step on new events, including
unannounced changes in message reliability.

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
