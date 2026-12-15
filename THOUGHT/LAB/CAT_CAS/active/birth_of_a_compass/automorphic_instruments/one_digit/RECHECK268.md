# What did the one cyclic mismatch hide?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state

The fixed 1/10000 criterion on the first 76 cyclic swaps missed one.
This follow-up reuses the same data. It is exploratory. The original
score stands. No new bands, coefficients or paid readings.

Try all 76 by 76 assignments at the same cutoff. Evaluate y=1 first.
For rows with remaining ambiguity, try the other three allowed pairs
in increasing order. Stop evaluating a row once at most one fit remains.
Keep fits at equality or on an unresolved numerical interval. Select
without the correct binding, then compare the surviving sets to the
archive identities. Separately report how often the original minimum
residual selects the true label, even if the threshold admits rivals.

For a second proof of incompatibility, use only y=1, elementary bounds
on the shifted Bessel integral, and an independent tail sum. Do not use
the winner's computed Bessel values or any observed zero.

Carrier: catalytic_tape
Geometry: compatibility of finite prefixes with paired radial measurements
Tape-native loop: reuse the two sealed opposite-witness comparisons
Repro: bash ../compass_cpu.sh verify268.py --check
Hardware dependency: none
