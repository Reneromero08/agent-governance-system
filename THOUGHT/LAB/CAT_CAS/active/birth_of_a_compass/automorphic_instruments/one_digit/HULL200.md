# Can a third spacing help?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B hull200.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A separate mathematical control for the [pair study](TRANSFER200.md),
written during panel generation, before running the placement rule on
the new band. The original comparisons, waves and prime forecasts
stay fixed. This supplement uses the same eight sensitivity rows for
each scalar target. It scores only $r$ and $c_{37}$.

**Question.** Does the best pair already attain the smallest response
norm over all convex combinations? For a point $p$ on the selected
segment, any row $v$ with $p\cdot v<\|p\|^2$ provides a direction of
strict improvement. Moving a sufficiently small amount toward that
row helps. Conversely, if all rows satisfy the opposite weak
inequality, so does every convex combination, and expansion about
$p$ proves optimality. This is a criterion on predicted risk, with
no access to true errors.

Apply this test to both targets of every packet using exact rationals
for the stored sensitivity entries and blend weights. Where needed,
solve over the convex hull. Certify nonnegative weights summing to
one, all eight inequalities and equality on support. Report a
failure explicitly if no certificate can be found. Use increasing
support size and then increasing spacing tuple for ties.
Freeze these choices before grading, separately from the main
selection. Apply the same exact convex combination to the local
point estimates, rounding once on output. Charge the anchor and
the distinct selected fits. A combination can reduce error in a
linear model and still be worse on a true state.

Predict at least one pair on each target admits a strict improvement.
Predict lower median predicted variance than Pair for $r$, and lower
observed mean squared error on $r$. Report both quantities for $w$,
any counterexamples, the largest support, and whether any full-hull
weights worsen the .0001 or .01 pass counts. No results from this
supplement may be used to select or revise a primary forecast.

carrier: catalytic_tape
geometry: certify the least sensitivity over the convex hull of shared response vectors
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B hull200.py score --check
hardware dependency: none
