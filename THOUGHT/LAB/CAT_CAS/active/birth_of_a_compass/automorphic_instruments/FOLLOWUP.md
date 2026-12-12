# Can modular reflection recover the missing parameter?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B followup.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The registered result was 5/7 correct at .03 with zero false matches
among 42 genuine wrong pairs. The SHA-256 of results.json is
04bf11b44fbce7346d2b4bf965fe7ef07aea2564c77114b639e70900cfd69eff.
The two errors are .095607421 and .048423837. Providing the spectral
parameter repaired both. A spectral-parameter-only control retrieved
the nearest profile correctly 7/7, while all seven absolute
predictions were outside tolerance. Report both scores.

This follow-up was designed after those results. Leave the original
results intact. Use the same seven states, disjoint observations, and
15 prime weights. Replace the real-axis fit with an inverse Mellin
test of odd modular reflection. At fixed Re(s)=2.5, use ordinates from
-72 to 72 in steps of .125. Cancel the common Gamma scale and compute
the odd reflection defect at u=0,.08,.16,.24,.32. Minimize the ratio of
squared even signal to total squared signal over the same quarter-step
grid and all bracketed minima. Infer r only from the prime readings and
the expected symmetry. Predict both missed pairs now pass and all
wrong pairs still fail. Run one and three prime budgets separately.

As another test, predict the fourth positive root on each state before
reading it out of the published table. Freeze the first four lists
before scoring, including the four new externally tabulated roots.
Compare maximum absolute errors at .03, first versus fourth roots,
and the same all-pairs checks. Wave uses its original observations.
The changed parameter fit uses the same Gamma-smoothed continuation
for prediction, with an independent inverse Mellin computation for
parameter fitting. Report this as a diagnostic on the original seven
states, with the fourth root held out as a target.

## Next step

carrier: catalytic_tape
geometry: modular reflection and critical zero fingerprints
tape-native loop: borrow, copy, uncompute, restore, verify and compare
repro: python3 -B followup.py --check
hardware dependency: none
