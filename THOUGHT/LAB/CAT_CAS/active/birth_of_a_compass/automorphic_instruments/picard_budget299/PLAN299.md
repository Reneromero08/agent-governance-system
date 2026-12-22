# Study 299. Can arithmetic forecast the combined error?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions

Research-Gate: diagnostic frozen protocol, no optimization or promotion. No fitting to prior wave data. No retries with different parameters. Stop on an invalid control or location test. Retain failures. One low priority CPU thread, one two-unit band [62.30,64.30), three locators, one byte replay. Charge geometry, scans, solves, controls and replay.

## Intervention and forecast

Use the 15 simultaneous masks of Study 298 (norms 29,101,137,149,173,197,229,257,293,337,373,401,449,509,541). Omit every multiple and conjugate in variables and test rows before searching. Reuse its measurement and dual, including the 1e-10 singular cutoff, heights, two resolutions and numerical gates. Shift the 16-node bank by +2. Use only shape matrices, never solve for a wave at preflight. Freeze all numeric budgets before any acquisition. Never send them to acquisition or readout. Seal all masked estimates before the other locators run. No phase may read older data.

At nine equally spaced public r including endpoints, both grids, both parities, budget the mean C and the **scaled** odd component g=aW in branch units. Assume a≥1/16, |C(2,1)|≤2, |g(p)|≤2, hidden magnitudes bounded by the divisor count of their norm (a working envelope). Allow absolute L2 defects η=1e-10 each in projected fit equations and fresh equations, chosen equal to the reader's singular cutoff. These assumptions do not follow from arithmetic. Test their resulting forecast, without claiming an unconditional bound.

Let M=P Afit[:,1:], L=M⁺, J=P Hfit, D the fresh dual, F=Aread[:,1:], H=Hread and S the selector. With first coordinate fixed, error from the fit is −L(Ju+e). Propagate hidden contributions jointly through K=DH−S−DFLJ. For each output budget |K|τ + η(‖D‖₂+‖DFL‖₂) row by row. For each retained anchor coordinate j use |L[j]J|τ + η‖L[j]‖₂. If their errors at (4,3) and (2,1) are b,c, take t=(b+4c+c²)·256. Bound |â/a−1| by t/(1+sqrt(max(0,1−t))) via rationalization. Stop at t≥1. Use E=Emean + Egap + (2+Egap)·relative. Use the maximum E over nodes and grids per prime. Predict success iff E<1e−5. A larger allowance is a prediction of risk, not an impossibility. Finite nodes, unverified defects, anchor and hidden envelopes, roundoff and location drift make this a falsifiable forecast. No residual values used.

Compare the arithmetic turning radius |p|≤63.30√2/(2π), Study 298's two component rules recomputed here, and removing the fit path and anchor correction entirely. Also compare max instead of sum of mean and adjusted gap. Test numeric coverage E≥worst realized error separately from labels. Useful budget requires coverage on all 15, at least three yes and three no, zero false yes, ≥12 correct. Require a strict improvement in correct labels to claim value over the radius. Report slack and all overshoots. One correlated panel. No independent sampling claim.

## Independent coverage

Locate every strict local minimum with Brent (tol 1e−12) including exterior guard points. Retain all in-band minima below the stated squared cut. No center transfers or follow-up searches.

1. Masked odd, Study 298 projected bank (26,54), step .001, squared cut 1e−10. Require all original masked gates. Read every target including predicted failures.
2. Independent full odd contour Scan(26,54,1.32,.026), step .00125 shifted by half a step, squared cut 1e−10. Reference solves and checks as in Study 298.
3. Independent full odd search, no anchor normalization. Minimize smallest singular value after normalizing columns, radius 26, grid 55, heights .507,.591,.645, 18 Chebyshev matrices, step .0008, squared cut 1e−12. Recompute retained minima with direct kernel, require singular value <1e−6. Shared Fourier assumptions remain.

Require ≥6 unique candidates and bijection among all three lists at 1e−7 across resolutions. Reject even equal counts with a displaced location. No restricted overlap score on failure. This checks coverage numerically and cannot establish completeness. For each prime take the worst absolute error over levels, both weights and all fit/reference combinations. Verify max branch error = absolute mean error + absolute half-gap error. Reuse reversal, zero and cyclic controls. Require preflight reversal response change >.1 for all yes at every node and grid, projected leakage <1e−8. Require realized reversal motion >1e−4 at each level and grid on positives and each control to fail at least once per positive prime. Verify forbidden read traps, input hashes and exact replay.

Carrier: software_orbit
Geometry: projected fit and read sensitivities in mean and half-gap coordinates
Tape-native loop: seal before independent acquisition and byte replay
Repro: bash ../compass_cpu.sh -O -W error verify299.py --check
Hardware dependency: none
