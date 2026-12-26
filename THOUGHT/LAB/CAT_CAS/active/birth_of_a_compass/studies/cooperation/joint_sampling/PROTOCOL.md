# Can the Compass tell when to test actions together?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns

## Before sampling

In [the preceding experiment](../asking_for_help/README.md) two families
of panels gave identical histograms after any one score was dropped.
The learner received those histograms. Now hide them, all current panels,
their names and every answer string. Supply only paid binary outcomes.

Take the earlier eight archived sign columns, one representative per
attainable high or low score pattern. Keep the same first and last three
questions. A repair requires all three comparisons to agree with at
least one row. The last query splits the survivors as evenly as possible,
resolving ties by the earlier site. A test population has four distinct
patterns, equally likely. Include **every** such population. Randomly
relabel the actions within each run. The evaluator knows the actual
panel on each trial. The learner has the task definition, uniform prior
over four-element supports, and two possible single-trial probabilities,
6/8 and 8/8. It sees no population table, membership, parity condition,
reference label or noiseless single-panel score.

## What is at stake?

On a future panel an informed partner could choose the best of two
agreed actions or all three. An upgrade is useful when giving it the
third choice raises the expected number of repairs over the best fixed
pair. The support determines a gain of zero or 1/16 of a repair. A
standing upgrade fee of 1/32 makes the decision strict. The evaluation
below rewards a correct recommendation, including a recommendation
to retain two choices. It allows deferral.

## Paid experiment

One request selects a nonempty subset of A, B and C on a fresh panel
drawn with replacement. Each requested action costs one packet of four
independent attempts on that panel. The reader learns one bit per
packet, whether any attempt failed. Pay for all attempts. All requested
actions share the panel and have independent fair answer strings.
The next request draws a new panel. There is no returning to a past one.

Use 64 independent replicates for each of the 70 populations. Couple
policies by precomputing the same panel and potential outcomes for each
request index, without exposing the other outcomes. Use fresh random
seeds in the range starting at 6000000000. Fix the acquisition and
policy hashes before scoring. The sign columns are reused. The coins
and sequences of panels are new simulated draws.

Update posterior weights by each observed packet result. Choose the
menu with the largest expected reduction of posterior variance of
the upgrade indicator per packet. Round this ranking to eleven decimal
places, preferring fewer packets and then the smaller bit mask. The
comparison policies apply the same ranking within single actions or
within singles and pairs, or always measure all three. In all arms,
issue an answer at posterior probability at least .99 for it. Defer
if the 72-packet cap prevents further purchases or all available
rankings round to zero. The fixed triple policy continues through
zero one-step gain. Count where and when joint tests are purchased.

## Criteria and controls

Score +1 correct, −9 wrong, zero deferred, minus one unit per 160
packets. Also report raw outcomes, cost and the cost sensitivity.
Primary test requires a positive lower endpoint of a paired 95%
percentile interval against the best-menu policy restricted to pairs
or singles. Separately test against always measuring all three.
Use 10,000 resamples of entire replicate blocks containing all 70
supports, NumPy seed 6100000000. Interpret these as simulation intervals
over the random draws for these fixed populations. Report the two
previously ambiguous supports separately, regardless of aggregate score.
Audit action posterior thresholds by integer arithmetic and check the
pair restriction for arbitrary adaptive histories.

A separate exploratory intervention will let a second action reuse
the first action's random answer string. Inspection of the archived
masks has already revealed a difference for one pair. Keep this
out of the independent-attempt comparison. Test whether the reader
can locate it from noisy outcomes under hidden coordinate changes
and whether it survives an independent reset.

## Next step

carrier: catalytic_tape
geometry: populations with identical partial observations and different decisions
tape-native loop: borrow, play hidden comparison paths, restore, choose the next menu
repro: python3 -B run_sampling.py check
hardware dependency: none
