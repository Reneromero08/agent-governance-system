# Does the prime budget move when only the summation weights change?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate arithmetic truncation from wave resolution
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite odd Maass panel

## Prediction before the new band

The 120–130 panel was exploratory. Holding its fitted parameters and first
16 prime coefficients fixed, changing the Gaussian from $G_2$ to $G_4$
reduced the largest first-three error against direct Mellin roots from about
0.04238 to 0.00062. Here $G_A(z)=\exp((z/A)^2)$, so higher $A$ gives a
wider Gaussian along the imaginary axis and a sharper cutoff in coefficient
index. Varying the auxiliary function with few coefficients has precedent.
[Farmer and Ryan](https://arxiv.org/abs/1211.4181)

On the 101 catalogue odd level-one forms with $130\le r<140$, predict
that **16 primes with $G_4$ will recover all identities and fourth roots**
and will lower the maximum first-three error against the independent zeros
by at least a factor of five relative to $G_2$ at the same budget. Run both
weights at 13, 16 and 19 primes. The 13-prime comparison stresses the
shorter input, and 19 carries the last full pass forward. These are three
fixed budgets. Report every outcome. The previous third-root-only
prediction already failed.

As a separate, reference-blind diagnostic, flag an original 16-prime
first-three prediction if the two weights disagree on any ordinate by
more than 0.03. Score the flags against the original prediction's errors
relative to the direct reference. Compare to the same number of alerts
ranked by spectral parameter and by closest spacing. Report precision
counts and misses, including the zero-alert case.

## Fixed instruments

- Use the [pinned public release](https://doi.org/10.5281/zenodo.15490636).
  Sort labels numerically and verify non-overlap. Keep the 1,537-point
  48-mode wave solve from 120–130. It receives the rounded spectral seed.
  Require first-three agreement with the direct reference within 0.001
  on every state for interpretation of the wave comparison.
- The arithmetic instrument receives only its prime prefix. Fit the spectral
  parameter once per prefix over [8,142] with the same ±144 reflection
  window. Hold the fitted radius and Dirichlet expansion through 512 fixed
  across the two weights. Use the prior root contour, step 1/8 from −18
  to 18, and scan. Check the sharper weight again with the contour extended
  to ±36. This is a quadrature check, separate from the reflection window.
- Freeze first-three decisions before scoring. Require a unique row and
  column within 0.03 in every coordinate, zero wrong pairs, and independent
  fourth-root error at most 0.03 after identification. Report fourth-root
  accuracy on true labels as a separate diagnostic.
- Use direct PARI/GP Mellin integration with two rules, 160 and 192 bits,
  80 and 96 Gauss orders, caps 32 and 36, argument cuts 224 and 248, and
  root scans at steps 1/40 and 1/48. Require agreement within 1e-6 on
  the four roots and check the four published benchmark forms.
- Check whether the root errors concentrate where the truncated function
  has a small derivative. Estimate derivatives by symmetric differences at
  the predicted roots with step 0.0001. This diagnosis cannot affect the
  predictions or cutoff.

carrier: catalytic_tape
geometry: the same odd critical zeros computed by three numerical routes
tape-native loop: borrow samples, read and restore, verify hashes, score pairs
repro: python3 -B probe.py score --check
hardware dependency: none
