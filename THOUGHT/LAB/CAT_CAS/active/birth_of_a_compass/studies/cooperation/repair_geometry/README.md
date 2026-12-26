# What a phase reference makes knowable

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring

Two clocks can give the same answers to every one-, two- and three-site
experiment and have the same overall frequency of even switches. They
can still disagree sharply about the next four-site experiment. The
difference is **which switch patterns occur at which offsets**.

This extends [the two hidden-stride witnesses](../hidden_stride/README.md).
In this finite model the full set of possible wiring laws is an
**eleven-dimensional cube**. A Compass that learns that cube can
choose a measurement, infer where it is in the cube and predict the
response to interventions it never tried.

## A pair of worlds

Each trial, four switches independently rearrange four disjoint pairs
in the healthy clock. The result rotates by one of eleven equally likely
offsets. A faulty clock can prefer even or odd numbers of switches
conditional on the offset. Compare these two versions.

* The healthy clock chooses either parity with probability one half
  at every offset.
* The second clock uses even parity at five offsets, odd parity at
  five others and fair parity at the last. Within a parity, every
  pattern remains equally likely.

Both have uniform offsets and a 50–50 split of parity. Take one site
from each switch. In the example in [geometry.json](geometry.json),
the resulting blind mask distributions differ by **71/352** in total
variation before sensor noise. Allow each output to rotate to a
canonical orientation before reporting it and the distance becomes
**zero**, even across the entire intervention menu. There is no
corresponding loss from just consistently renaming the sites.

This is a concrete sense in which a phase relationship can generate
different predictions with the same marginal frequencies. The random
wiring law generates observations. Retaining the reference makes that
relationship measurable. The clock is freshly randomized on each
trial. There is no assumed continuous oscillation or learned law of
time evolution.

## What the Compass found

| Evidence or action | What remains identifiable |
|---|---|
| All 231 exact distributions on inputs of sizes 1–3 | 176 of 39,916,800 bijections can have positive mass. Eleven parameters remain free. |
| All experiments with output rotations identified | Only the average of the eleven parameters is visible. |
| An uninformative four-site input | 314 of 330 inputs provide no new information. |
| One well-chosen four-site input, repeated | Any of 16 good inputs identifies all eleven parameters from its response law. |

The constraint graph contains eleven disjoint four-dimensional cubes.
Each component admits one independent signed bias. Their joint feasible
set is the larger cube \([-1,1]^{11}\), with 2,048 vertices.
These objects are distinct from the [earlier confidence tetrahedron](../geometry_of_knowability/README.md)
and the signed permutations of four ports. The dimension here follows
from this clock and these observations.

The learner received anonymous site names. We supplied the class of
bijections, the sensor law, the intervention rules and a method to search
for alternating signs on pairs of maps. The code inferred which maps,
components and settings worked. See [the derivation](METHOD.md).

## What it predicted under noise

With the exact small-set calibration supplied, compare two policies on
the same 32 private charts and paired random draws. The primary test is
the balanced fault above. Both arms pay for 2,048 trials of 132 binary
readings, using the same decoder and stopping rule.

| Policy | Alarms by cap | Mean trials to alarm, misses charged to cap | Mean Brier gain at cap | Available gain recovered |
|---|---:|---:|---:|---:|
| Choose by rank | 32/32 | 127 | 0.000113139 | 98.48% |
| Fresh random four-site choice | 20/32 | 1,696 | 0.000052012 | 45.27% |

Gain is the reduction in expected squared prediction error relative
to keeping the healthy distribution. The denominator is the gain of
knowing the true law, averaged across the same charts. The percentages
measure recovery of that small improvement. Every input of size five,
six or seven gets equal weight. Only
112 of the 1,254 inputs can change. No outcome on those inputs trains the
observer. At the first alarm the designed arm recovered 72.90% on average,
with the center retained for any miss.

## Paying for the starting knowledge

We removed the calibration table on **16 fresh charts**. The new
structural assumption was a uniform healthy distribution over the maps
compatible with the true small-set supports. The learner measured all
55 pairs. Together they left 352 maps possible. Using those maps and pair supports,
it selected one triple. Eight of the 13 eligible triples distinguish
the two orientations, and all eight tie for the highest predicted number
of possible responses. The other five would leave all 352 maps.

On every chart the chosen triple cut the set to the correct 176 maps.
Uniform mixing then predicted **all 2,624 unmeasured triple distributions**
exactly across these charts. All eleven singleton distributions per
chart also matched. This depends on the uniform prior and successful
support recovery.

The balanced fault triggered 16/16 alarms at an average of 124 trials.
At the fixed cap every chart improved at each held-out size. The mean
Brier gain was 0.000115203, or **98.83%** of the available gain. The
two cohorts use different charts. The small difference between 98.83%
and 98.48% is no evidence that paying for calibration improves accuracy.

| Item | Binary readings |
|---|---:|
| Calibration per chart, including refusals of noisy replies | 29,872,128 |
| One complete diagnostic session | 270,336 |
| First use with calibration | 30,142,464 |
| Six sessions sharing one calibration | 31,494,144 |

Calibration costs **110.5 times** a full diagnosis. Across 1,357,824
calibration trials, only 586,887 replies passed the strict decoding rule.
There were no chart refusals or wrong supports in this run. An analytic
union bound gives at most 0.1141% calibration failure per chart under
the specified source and independent sensor model.

## When the alarm misleads

On the supplied baseline, a change at a single offset triggered 29/32
alarms in the designed arm. **Five of the 29 immediate replacements
made the forecast worse.** At 256 trials that case had negative average
gain. At 2,048 trials all 29 replacements improved the forecast and
three charts still used the baseline. On paid calibration, one of 15
early replacements for a single changed offset did harm.

There were zero healthy alarms in the first 32 designed runs, one in
the 32 random controls and **one in 16** fresh paid runs. The model-based
1% bound is a per-session probability with a correct baseline. It is
neither a limit on observed proportions in a small batch nor a guarantee
that replacements help. Including uncertainty in a new calibration gives
a conservative per-session bound of 1.1141% in this fixture.

## Evidence and replay

[Geometry protocol](PROTOCOL.md) at `1299bbe1`, [noisy protocol](NOISY.md)
at `cc60ba40`, [first forecast lock](frozen.json) at `78d75185`,
[first scores](scores.json) and [calibration protocol](CALIBRATION.md)
at `bab99542`, [new forecast lock](support_lock.json) at `02e1a120`.
The [paid scores](calibrated.json) report every chart and every case.
The labels are reproducible from source. The Git locks establish the
order of the records, with no independent blinding authority.

The [audit](audit.json) counted the maps another way, replayed 16,722
block comparisons and checked 1,440 forecasts against direct sums over
outcomes. [Lean](Repair.lean) and [FormalGen](proofs.json) checked 14
statements. The [method](METHOD.md) identifies their scope.

Run here with Python 3.14.4, NumPy 2.3.5 and Lean 4.35.0 on PATH.
Use a writable managed disk Scratch TMPDIR for FormalGen.

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B run_repair.py check --formalgen
```

Omit `--formalgen` to keep direct Lean and FormalGen's static audit.
Replay compares existing records byte for byte.

## Next step

Can the Compass tell when its proposed correction will do more good
than harm? Freeze the proposed forecast at alarm, spend a separate
budget testing its expected gain and allow the reader to retain the
old law. Compare with simply updating longer at the same total cost.
The single-offset case is the critical test.

carrier: catalytic_tape
geometry: probability laws on bijections agreeing on small unordered images
tape-native loop: borrow, disturb by pi, extract observations, reverse and verify
repro: python3 -B run_repair.py check
hardware dependency: none
