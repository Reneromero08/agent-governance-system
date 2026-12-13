# Can the reader give a false-alarm guarantee for a clock it may have learned wrong?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix

Follow-up after [the primary results](scores.json). The posterior
mass alarm rang in 40 of 240 regular streams, including 17 of 167
with both fitted program and chart correct. It tests several times
and assumes the fit. No nominal false-alarm guarantee was attached.
Freeze this follow-up before collecting its new readings. Leave the
original experiment and its decision filter unchanged.

## A composite no-gap test

Keep the original fit, including its errors. Convert each fresh
paid pair to one bit with the fitted map. A hit means that this
map calls it adjacent. Under any fixed true chart let r count the
ordered pairs called adjacent by both charts. Each has 48 adjacent
ordered pairs and r is even. With independent uniform first tokens,
the probability of a hit on a high tick is (48+14r)/804. On a low
tick it is (432−8r)/804.

Use the rounded tracking forecasts already specified in the
[protocol](PROTOCOL.md). For a high forecast h/88 the probability
of a hit is 4(88+14h)/(88 × 67), committed before seeing either
token. The product of those sequential binary probabilities gives
the numerator. For the denominator maximize the no-gap likelihood
over all even r from 0 to 48, every period from 1 to 40 and every
binary program. At each residue take whichever mode predicts the
hit and miss counts better for that r. Use conservative log bounds
at 4096 units per bit, denominator rounded up and numerator down.
Signal at a ratio of at least 100. Measure a separate informed
comparison given the true period alone, with all other freedoms
unchanged. Never combine alarms.

The target is at most 1% chance of a signal anywhere on a regular
stream per preselected test, conditional on the complete training
record, under the stated no-gap family. A signal challenges that
family, without identifying which assumption failed. It can detect
a stable pattern being disturbed but cannot on its own certify a
particular skip. Also compare the original 90% mass alarm.

## New test

Use seed 792319 for fresh continuations of the same 240 fits.
Repeat Regular, Single, Sparse and Dense, extending the suffix to
384 readings. Keep the Single gap range 8 through 63, thinning rates
and paired randomness. No new decisions or training. Inspect each
paid prefix and report signals by 96, 192 and 384, signals before
the first skip and failures. Count a signal on the first impacted
reading as after the change. Report by good versus imperfect initial
fit. An alarm has operational value here only if it records strictly
more post-gap detections on Sparse than total Regular alarms at the
same 96-observation budget. Report later horizons separately.

## Next step

carrier: catalytic_tape
geometry: uncertain clock offsets and all 151200 anchored cube translations
tape-native loop: borrow, disturb with pi shifts, extract paid readings, uncompute and verify
repro: python3 -B run_ticks.py check
hardware dependency: none
