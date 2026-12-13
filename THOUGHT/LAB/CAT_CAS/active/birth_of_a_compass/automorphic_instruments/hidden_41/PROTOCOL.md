# Can two reflection sites distinguish 41 from 43?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

Freeze before searching 180 to 182 or fitting any 41 estimates. The
[previous trial](../hidden_37/README.md) used the true values at 41
and 43 in its error analysis. All 497 previous states are development
controls even when their hidden weights are removed from estimator
inputs. The prospective test is a new scan on 180 <= r < 182.

## Question

Each inversion check at log height u gives a scalar equation

    y_i = A_i x + B_i z + e_i

for weights x at 41 and z at 43. Here y is minus the even part of
the profile built from the known prime weights. A and B are the
even responses to one unit of the two missing weights. With only
one site a shift of x can be hidden by z whenever B is nonzero.
For two sites i < j, let d = A_i B_j - A_j B_i. Estimate

    x = (y_i B_j - y_j B_i) / d
    z = (A_i y_j - A_j y_i) / d.

With a box of possible residuals |e_i| <= h_i, use the radii

    Rx = (h_i |B_j| + h_j |B_i|) / |d|
    Rz = (h_i |A_j| + h_j |A_i|) / |d|.

Choose the pair minimizing Rx. The primary target is 41. Report 43
from the same pair even if less precise. Also minimize max(Rx,Rz)
for a separate joint estimate. Skip zero determinants, break ties by
lexicographic pair order. Report degeneracy as failure. Keep raw
estimates and use clipping to [-2,2] for point scoring and roots.
Check coverage of the raw estimates by the putative radii.

The proposed general result for unrestricted x,z and **all** errors
in a known box is that the best pair achieves the same worst-case
error for x as access to the entire finite list. Test and prove
this separately. A narrow box may be wrong for actual waves.

## Frozen instrument

* Supply twelve six-decimal prime coefficients from 2 to 37, with
  labels and order. No state ID, band, radius, higher weight,
  wave or reference zero enters estimation. Fit r from those twelve
  alone on the narrow nine-site .02 grid. Use the existing odd
  inverse Mellin transform through n=512, +/-192, on the 8 to 184
  quarter grid with bounded local refinement. Refine **both**
  endpoint cells on every row. Keep all fits, flag defects above
  1e-6 on the fit or interleaved checks.
* For the placement calculation use the direct radial sum
  y^(3/2) sum n a_n K_(ir)(2 pi n y) through n=96 at heights exp(+/-u).
  Add the two heights. Scale the kernel by exp(1.535 r) throughout.
  Use a shifted contour, spacing 1/192 from 0 through 7. Candidate
  offsets from log(2 pi 41 / fitted r) are -.10 through +.06 in
  steps of .01. The 17 equations are synthesized from the same
  inputs. Computing all sites for design costs work. We claim no
  saving in raw-data acquisition relative to the other twelve-weight
  arms. No observed residual y_i enters pair ranking.
* Factor each integer by the Hecke recurrence. Through 96, each
  omitted prime q enters linearly with known multipliers. For
  site i write F for the known contribution, and Dq for the
  response per unit of q, so A=D41, B=D43. For the placement
  score use the sum of these four terms for h_i.

      2 sum_(47 <= q <= 96, prime) |Dq|
      0.5e-6 sum_(p <= 37, prime) |partial F / partial a_p|
      5e-6 (|partial F / partial r| + 2 |partial A / partial r| + 2 |partial B / partial r|)
      1e-8 (1 + sum of absolute known term contributions)

  Differentiate at fixed sites. The last term uses both heights
  before summation. These are nominal budgets, including a first-order
  response to rounding and an assumed radius error. They do not bound
  all neglected terms or establish the Ramanujan conjecture. Check
  the actual residual against h at every site after unblinding.
* Compare single-site estimates y/A at the turning point, at -.02
  (the previous successful offset) and at the site minimizing
  (h + 2 |B|)/|A|. Set z to zero in these controls. Compare also
  a fixed two-site solve at -.02 and 0, the pair maximizing |d|,
  unweighted least squares on all 17 sites and zero filling of
  both weights. Score the joint arm separately from the primary.

## Data and predictions

Generate new numerical odd level-one candidates by translating the
[previous two-grid algorithm](../hidden_37/discover.py) by +2 in r,
including padding, mesh, consistency filters and duplicate handling.
Record all minima and rejections. Require at least 10 accepted candidates.
Keep the two collocation solutions separate. Give rounded first-grid
weights to the arithmetic reader. Generate the comparison wave by the
previous third-grid method from rounded first r alone. Grade against
second-grid weights and independently integrated fourth zeros using
the two existing direct PARI/GP meshes. Keep 1e-6 mesh and .001
wave gates. These are numerical candidates with no completeness or
certification claim. Also replay published 140 to 178 and the 28
previously generated 178 to 180 candidates, separately.

Freeze estimates before matching. Compare the primary, joint, -.02
single and zero arms to the waves using the first three positive
zeros only and strict reciprocal closest matches at maximum coordinate
error <= .03, ties unresolved, nine decimal places. Keep width 8
and the prior sign-change scan. Freeze matches before forecasting
fourths and comparing to answers. Require a fourth error <= .03.
Record failures and abstentions, the three scores separately and
the intersection. Zero-fill is a check on whether the node test
can discriminate coefficient recovery at this tolerance.

Predictions on the new panel, scored separately:

1. The primary pair estimates 41 within .01 on at least 95% and
   has smaller mean absolute error than the -.02 single, fixed
   pair and maximum determinant pair. Report the best single and
   all-site results regardless of relative performance.
2. The joint arm recovers both weights within .01 on at least 90%.
3. At least 95% of primary raw 41 errors are at most Rx. Count
   failures of the assumed per-site budget separately.
4. The primary matches every state and passes every independent
   fourth check. This alone cannot validate the hidden weights.

Use the concentrations of errors, any violations of the proposed
bounds and the negative controls to decide what to change next.
No post-hoc choice replaces a registered prediction.

carrier: catalytic_tape
geometry: two reflection sites with different responses to the next prime
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
