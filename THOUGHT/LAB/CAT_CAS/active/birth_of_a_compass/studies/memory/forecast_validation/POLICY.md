# Learn the step size from the earlier fleet

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

The fixed [guard](GUARD.md) missed its joint target. Keep that test
closed. Use events 0–255 only for supervised policy fitting and reserve
512–767 as a third untouched cohort. Never use the guard events 256–511
for fitting. The extra supervision is a real assumption. The simulated
truth supplies the first fleet's losses and their signs, which ordinary
readers would have to obtain separately.

## Train on old decisions

Keep the 32-reader setting, the sender's own unrestricted forecast
and the original **half-weight mixture** from [the teams](TEAMS.md).
Use only the rounded mixture forecast w at a recipient. Its squared
distance from the center in the held-out prediction metric is
proportional to w' G w. Reconstruct this from the recipient's learned
G without any matching labels. Put the training energies in eight
equal-frequency bins, using the last observation in each lower group
as an inclusive cutoff. Check counts on ties.

For each bin allow any step from 0 to 16 sixteenths of w. Fit a
nondecreasing sequence with larger energy permitting at least the
same step. Maximize the sum of exact realized training gains subject
to at most floor(4/5 times the equal allocation's count of harmful
forecasts), including the unchanged sender in both the objective
and constraint. Use dynamic programming, breaking ties by fewer
harmful forecasts then the lexicographically smaller tuple of steps.
Fit a single constant fraction on the identical grid and risk budget
as a control. Lock cutoffs and policies before any new event.

## Third cohort

Retain the original measured fleet. Use exactly [the same seeds and
generator](TEAMS.md) at new indices 512 through 767 with 288 and 65
raw trials per reader for pairing. Count only the prefixes allowed to
each policy. Use 40 local trials each or 288 sender trials and 32 per
recipient. Use seven bits as before. No new labels enter the observer.
Keep all team members. Pair the learned rule with equal allocation,
the unchanged half-weight mixture and its fitted constant step. Report
a stale control using the next fresh event cyclically with the learned
rule. Separately charge prior calibration and report the full cost
of the historical training data. No estimate of the physical cost of
obtaining labels is assumed.

Seal every forecast and step before scoring. Evaluate the same joint
target on all 256 events. Require both greater mean gain and fewer
harmful individual forecasts than equal allocation for the learned
rule. Report the effect relative to the constant control even if the
joint target passes. Price gains and harm differences in paired event
units. No further tuning or selection on the test set.

## Next step

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_policy.py check
hardware dependency: none
