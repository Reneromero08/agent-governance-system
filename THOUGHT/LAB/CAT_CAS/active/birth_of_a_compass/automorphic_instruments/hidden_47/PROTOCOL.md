# Does modelling 47 improve estimates of 41 and 43 on unseen states?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

Freeze before scanning 182 <= r < 184. The [three-weight replay](../hidden_41/EXTENSION.md)
was designed after observing the error pattern through r < 182.
Its worst miss at 47 was .009272. All earlier states are development
data. This test asks whether the rule transfers at the same precision.

1. Use the same paired search grids, 1/400 mesh with padding, checks
   and duplicate rejection as [the 180–182 trial](../hidden_41/PROTOCOL.md),
   translated by another 2. Retain all local minima and rejection
   reasons. Require at least ten accepted numerical candidates.
2. Give only twelve six-decimal prime coefficients at 2 through 37
   from grid one to the arithmetic reader. Use the exact same
   reflection fit on 8 to 184, refining both endpoint cells.
   Flag either defect above 1e-6. Never drop a poor fit.
3. Keep the previous 17 sites and 96-term rule. Apply the frozen
   [three-column solver](../hidden_41/third.py) unmodified. Compare
   to the previous optimal pair, the previous 17-site two-column
   least-squares fit and zero filling. Use raw errors for each
   measured coefficient and report all within .01. The first
   two controls solve for 41 and 43 only. Use zero at 47 for them.
4. Freeze estimates and first three predicted zeros before matching.
   For zeros only, clip inferred values to [-2,2], retain width 8
   and the prior scan. Use a shuffled, rescaled third-grid wave
   from rounded first r. Match by unique reciprocal nearest neighbor
   of first triples at nine decimal places, maximum difference <= .03.
   Freeze matches, then forecast fourths. Grade against a second-grid
   direct Mellin evaluation in PARI/GP 2.17.3 on the two previous
   meshes. Keep the 1e-6 mesh and .001 wave gates. Re-extract 47
   on both grids and require agreement to 1e-5 and the first 45
   entries to 1e-10 with the archived values. Use grid two as target.
   Keep failures visible. A failed numerical gate invalidates the test.

## Explicit predictions

* At least 95% recover all three weights within .01. Report whether
  this holds for every state as a separate, stronger question.
* The three-column fit reduces mean absolute error for each of 41
  and 43 versus both two-column methods. Report each comparison.
* The three-column method matches every state and passes every
  independent fourth check at .03. Also predict every fourth is
  accurate within **.001**, with zero filling passing that tighter
  check on at most 75%. Report the number of states where including
  47 improves the fourth error over the chosen pair. No required
  sign for that last comparison.

The .001 check was chosen after seeing earlier states. Use it as a
new prospective test here, alongside the unchanged .03 identity and
fourth criteria. A success describes this numerical population only.

carrier: catalytic_tape
geometry: seventeen sites and three omitted prime modes
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
