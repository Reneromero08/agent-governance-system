# Where would you spend one decimal?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Register before searching $188\le r<190$. The earlier
[exploratory replay](../node_guard/README.md) suggested paying
for the coefficient at 2. Its seven-place value disagreed between
grids for 11 of 30 states. That reader also rounded twice. The
second answer could have **eleven** possible values, including a
carry in either direction. Here the main price is exactly ten
possible replies for a given coordinate and coarse cell.

## Prediction and choice

We are estimating $x_{47}$ from the twelve coefficients through 37.
The fitted spectral parameter $r$ changes with the inputs. Let
$g_j$ be the derivative of the estimate with respect to input $j$
including the change in $r$. In a linear approximation the radius
of possible answers under independent coordinate bounds $h$ is
$h\sum_j|g_j|$. Subdividing one interval into ten equal parts
removes $.9h|g_j|$ from this radius. Independent uniform errors
also predict the greatest expected squared-error reduction on the
coordinate with largest $|g_j|$. Neither the uniform model nor the
linear approximation is guaranteed for these states.

For a six-place input centered at $c$ take the half-open interval
$[c-h,c+h)$ with $h=5\cdot10^{-7}$. Round nearest with ties to the
right. Reply with the index 0 through 9 of the equal subinterval
containing the input. Replace $c$ by that subinterval's midpoint.
Choices must be saved **before** extracting any such replies. Use
the lower prime to break a tie.

* **Refit** is primary. Fit the radius from the six-place packet.
  For each coordinate perturb by $\pm h$, rerun the local wide fit
  centered at the original narrow radius, and solve again for all
  three hidden weights. Choose the largest absolute difference at
  47. This makes 24 extra local fits per state.
* **Fixed** is the [older selector](../node_guard/precision186.py).
  Keep the wide radius constant when ranking the same perturbations.
* **Two** always asks about 2. Include no refinement, all twelve
  digits, and the expected loss of a uniformly random single choice.
  Enumerate all twelve one-digit outcomes in a separate audit. The
  retrospective best is an oracle. It cannot choose for the reader.
* Compare the previous seven-place rounding at 2 as a separate
  control with up to eleven answers. It is ineligible for the
  one-digit comparison. Report disagreements between the two
  collocation grids on six-place readings and refined cells.
* Each actual revised packet gets a full new radius search and
  local wide fit. Reuse the 8 to 188 search extended to 190,
  ±192 global, both endpoint checks, and ±224 local within .01,
  all at 1/8 spacing. Include all fit flags. Use the raw estimates
  for grading, with clipping only to construct the wave. Count all
  public inputs, separate one-digit costs from computation and
  require a changed then restored catalytic loan.

## Fresh catalogue and independent checks

Use the [earlier two-unit scan](../node_guard/find186.py) translated
to 188–190 with its padding, step 1/400, duplicate and minimum rules.
For more accurate coefficients use trapezoidal integration along
the shifted contour over 0 through 7 with adaptive angle as in the
previous contour. In order, use

* heights .63 and .70, 66 terms, 156 samples, angle 1.532, density 224
* heights .65 and .72, 65 terms, 172 samples, angle 1.537, density 248.

After interpolated minimization, take one least-squares radius
correction from the normalized exact residual vector and a forward
step of 1e-7 on each grid. Retain all minima and reasons for
rejection. Reuse agreement within 1e-6 in radius, residual at most
1e-6, coefficient difference through 47 at most 1e-5 and Hecke
defect through 45 at most 1e-5. Require ten accepted states.
Report the worst disagreements. These numerical changes were
piloted on a previous 186–188 state. No fresh predictions or
grades have been seen.

Use shuffled first-grid packets stripped of labels and radii,
and score against second-grid coefficients. Seal the reader's
choices, then release digit replies, then seal weight estimates
and first triples. Compare refit, fixed, two and no refinement
to the independently reconstructed third wave on the 1/128 mesh.
Use reciprocal unique matching at .03. Seal matches before
refining the fourth. Keep the [bounded scans](../node_guard/PROTOCOL.md)
and the separate integer audit. Use independent PARI/GP integrations
of the second grid **through term 47** at 192 and 208 bits,
orders 104 and 120, caps 38 and 42, Bessel cutoffs 320 and 352,
meshes 1/128 and 1/192. No forecast brackets in the reference.
Require two-mesh agreement within 1e-6 and third-wave agreement
below .001. Record any unresolved counts or invalid comparisons.

## What would change our view?

1. Predict lower mean squared error at 47 for refit than for
   fixed, two, and uniform separately. Report ties and changes
   of choice. No advantage claim on a tie. Also report median,
   maximum and mean absolute error, and full denominators.
2. Predict two will get every state within .003 at 47 as in
   the exploratory replay. Predict refit at least 95% within
   .003 and all three weights within .01 on every state.
3. Predict the refit finite counts close on every state, all
   identities and fourths pass .03 and at least 95% pass .001.
   Give separate weight and zero results even on a failed test.
4. Across the twelve single-coordinate interventions on every
   packet, predict the refit linearization beats fixed in mean
   squared error for the **signed change** in the estimate at 47.
   This tests the response model separately from the hidden label.
   Report an error if a single-digit output differs from its replay
   in the complete enumeration.

This is a finite calibration of the modular model. New numerical
predictions, post-score diagnostics and rational theorems have
different scopes.

carrier: catalytic_tape
geometry: sensitivity after estimating the spectral parameter
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B grade188.py --check
hardware dependency: none
