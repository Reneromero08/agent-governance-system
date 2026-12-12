# Fresh Maass panel and numerical error audit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

This is a prospective extension of the [seven-state result](../README.md).
The known results and both receipts remain fixed at b0ad13fe. None of
those seven states enters the new panel. Use every odd level-one form
in the 2025 LMFDB release with 20 <= r < 30. Select by published
metadata only. This gives 14 states. The release slice contains all
level-one rows. The zero predictions of the new states are unopened.

## Independent inputs and comparison

Generate the wave samples by solving the odd modular boundary
condition at the published rounded eigenvalue. At two training
heights Y=.46,.54 use 64 equally spaced x midpoints on the strip
and pull them back to the fundamental domain. Fit the 24-term
Bessel-sine expansion by normalized least squares, fixing a_1=1.
Refine r over the interval within 7.5e-7 of the published value
using training residual alone. Check the fit on interlaced x
positions at Y=.49,.59, and rerender with quadrature order 384 and
a 30-term spectrum. Compare reconstructed low coefficients with
the published values only after fitting. If the accuracy check
fails on a state, report the failure and score its predictions
normally.

The wave observer receives the 257 standard profile samples, with
independent random order and signed scale. The prime observer
receives the 15 weights through p=47. The wave solver receives
neither those weights nor any catalogued coefficients. The prime
observer receives no r. Confine it to the previously registered
reflection method, fitting the same five inverse Mellin points
with the same noise assumptions. Widen only its parameter search
from [8,22] to [8,32]. Use the same frequency interval [.125,36]
and .03 acceptance margin. Seed independent observation order
and signed scale using PCG64 streams spawned from 48082.
Compare the first three roots and the fourth separately. Freeze
local predictions, then unblind for all 196 pair comparisons.
Predict at least 12/14 true matches on each target and at most
one wrong acceptance among 182 distinct pairs.

## Falsifiers and error checks

- Use r alone, with the actual catalogue r and only the n=1
  Dirichlet term. Use a second baseline that interpolates the
  other 13 wave fingerprints as a function of r. Report nearest
  rank as well as thresholded agreement. Report the panel's
  closest-r pair and what happens when their weights are swapped
  with r held fixed. Forecast no acceptance for that pair after
  the swap. Include the same fixed-r swap for every target and
  its nearest other true r, retaining failures or abstentions.
- Repeat the hidden-parameter prediction at prime budgets 1, 3,
  5, 8 and 15, using prefix order. Apply fixed independent
  normalized wave noise with standard deviations 1e-6, 1e-4 and
  1e-3. Use fresh seed 48083. Report both match rates and losses
  without tuning the .03 threshold.
- Scan reported positive nodes on two finer, offset grids with
  maximum spacing 1/32 as a check on missed sign changes. Use
  both inputs on the original seven and fresh fourteen. A report
  must say if any early nodes are found before the original scan
  start. For the original wave fingerprints independently check
  all 28 root brackets using high-precision intervals on the
  measured finite sine sum. Isolate a signed crossing and prove
  nonvanishing derivative in a tight bracket via a Taylor bound
  with an absolute derivative remainder. A failure to validate a
  bracket must be visible. This concerns the finite sampled
  transform, with no analytic zero census for the full L-function.
- Test the scorer on empty and incomplete signatures, repeated
  zero coordinates, nonfinite numbers, and exact threshold ties.
  The original frozen integer checker accepted equal empty lists
  while its Python scorer abstained, and the decimal audit had no
  defined outcome for two empty lists. Add a strict scorer and a
  separate Lean theorem. Check all 49 original matches again.
- Keep the dirty sample readout and correctness audit from the
  original run. The numerical methods and physics assumptions
  remain distinct from bytewise restoration.

This prospective panel uses catalogue parameters to specify wave
states, but computes wave coefficients by modularity. Matching to
15 six-place catalogue coefficients tests a stronger observation
boundary than rendering both views from tabulated coefficients.

## Next step

carrier: catalytic_tape
geometry: odd modular reflection and independently observed zeros
tape-native loop: borrow, encode samples, copy, uncompute, restore and compare
repro: python3 -B audit.py --check
hardware dependency: none
