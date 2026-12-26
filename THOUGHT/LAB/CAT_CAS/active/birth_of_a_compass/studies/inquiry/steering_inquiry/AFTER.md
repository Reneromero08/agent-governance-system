# Do different deadlines belong to the same row?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels

Exploratory analysis on the two existing banks. The first rule on the
second bank missed the fair optimum in twelve cases, all in streams
3477, 3696 and 3726 with gap 2. An exploratory calculation matched
the first-site values for each of these exceptions by allowing every
possible partition of the remaining rows on hypothetical future boards.
The age-nine schedule never had a single unknown bit. Direct inspection
found 35 scrambled and 30 fair streams in the second bank with exactly
two open entries for that schedule, always 511 and 512.

```text
fac4caaa15de5dd31f57c6eccd2d12ec9b0c401d360546c250f0f6e4b4ed58b1  audit.json
051f8284671ec1988dcbf6b5fa9e604f6fa95a8ff3f6fd9d9e4d6f7268c7fb6e  cover_results.json
```

## A stronger causal rule

The first score treats each eligible (row, deadline) independently.
Preserve the set of deadlines attached to each row. After the current
action, let a hypothetical observer specify any sign it wants for
each surviving row at each future step. Each row still predicts just
one sign at a time. Compute the exact best attainable fraction for
this more powerful observer under fair answers. Choose the current
site with highest such upper bound, then use the previous cover ranking
and local order. At the next observation discard the hypothetical
boards and recompute. Use no actual future columns in this selection.

Check every first single gap from both cohorts against the same
benchmarks. Report equality with the fair optimum on the actual four
boards and separately with the stronger upper bound computed at entry.
Independently verify the bound by labeling individual rows. Search
for a failure case on a small constructed task. This reuses observations
after seeing the scores and does not change either prospective test.

## A different unit for counting gaps

On the second bank test each one-age schedule from 0 through 9. Keep
the same 28 to 60 purchase stopping range. Verify that no single
unknown remains at any point. For the first exactly two unknown bits,
test whether they are complements and whether one purchase exposing
either also exposes the other. Aim at the lower of the two gap numbers
using the stronger rule. Check observed outcomes, uncertainty after
each purchase, and the exact fair expectation against the optimum.
Reuse the original four-panel challenge and all three mechanisms.
Require no false declarations and retain streams with no qualifying
event in the coverage denominator. These are exploratory trials.

## Next step

carrier: catalytic_tape
geometry: shared obligations across time and complementary histories
tape-native loop: borrow, compare, restore, retain shared rows and choose a measurement
repro: python3 -B run_steering.py check
hardware dependency: none
