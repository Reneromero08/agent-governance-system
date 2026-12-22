# Study 297. Withhold an interior prime before finding any levels

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries

Research-Gate: diagnostic one prospective test of a fixed annihilator and a dual linear identity. No optimization. Stop after this panel even on failure. Study 296 failed its deletion control. Here the mechanism, live controls, prime and band change.

## Claim and limits

Fresh 58.25 ≤ r < 60.25. No seeds, old spectra, observed wave samples, or synthetic nuisances. Use Gaussian p=5+2i and a=2+i. Remove every address whose norm is divisible by 29, including conjugates and unit orbits, from all fitted variables and all test frequencies before locating r. Public basis shapes of forbidden slots are allowed solely as geometric templates to null before fitting and to design readout contrasts after sealing. No forbidden coefficient value is available. No solving a full system and censoring its output. A ban on even knowing the omitted addresses or their basis functions would be a different experiment.

On coprime test rows, automorphy gives A(r)x = H(r)u, where x are retained odd coefficients W normalized to W(a)=1. The folded images of missing modes contribute H and their unknown amplitudes are u. For each height independently project out the span of H sampled at 16 Chebyshev nodes spanning [58.24,60.26]. Discard directions with singular values above 1e-11 in this bank, retaining the orthogonal complement. No coefficients or fitted spectral locations inform it. This intentionally discards more equations than profiling out one common u. Fit only projected A. Bound residual template coupling at public check points and at the actual fitted r. This is numerical annihilation.

## Before search

Use (radius, quadrant grid) (26,54) for location, (27,60) and (29,66) for refinement. Fit heights .52, .575, .61. Fresh read heights .493, .547, .637 with grids increased by 3. Check geometry only at nine equally spaced r including both endpoints, before any spectral objective. Stop if fewer projected rows than free columns, any retained frequency violates the mask, or any projected H entry exceeds 1e-8. The three dual rows D pick W(p), W(pa), W(p conjugate(a)) with correct orientation from the fresh residual. Construct them by SVD with absolute cutoff 1e-10. Require max entry error on D H against their signed selectors <1e-6 and max row norm <1e4. Reverse the order of coprime equations inside each fresh height block only on the residual. Require the resulting D R H changes each selected diagonal response from its signed unit value by >.1. Test these geometry gates also on the fitted points. A failed preflight stops the trial.

## Seal twice

Use the same 16-node interpolation of the projected locator, .005 step with one guard step, Brent-refine all strict local minima, retain each interior minimum with squared relative residual <1e-10. Refine twice independently using a linearized center correction at step 1e-6 and direct kernel evaluation. Require center correction <1e-6, drift, kernel error and relative projected residuals <1e-7. Require at least six levels, no unreported drops, and no duplicates. Commit the two coprime reconstructions before decoding. No coefficient or center feedback. On the same r, also refit with A alone, which assumes the omitted amplitudes vanish. To call the hole consequential require its best normalized residual >1e-5 on every level at both resolutions.

Then compute D A x from the sealed rows. This infers exactly three missing amplitudes as outputs. Use m_a=W(a²)/2 and d_a=sqrt(W(a³)+2−3m_a²)>0. Predict m_p=[W(pa)−W(p conjugate(a))]/2 and d_p=d_a W(p), then m_p±d_p and C(p), C(pa), C(p conjugate(a)). Require the mixed mean to agree with W(p)m_a within 1e-5. Freeze all forecasts, including reversal control, before independent measurement.

## Independent test and controls

In a separate process after sealing, locate from scratch by the ordinary full sine scan at (26,54), same interval, steps, cutoff and Brent rule, contour (1.32,.026). Refine independently at (29,66,288). No centers cross. Require one-to-one ordered agreement within 1e-7. Compare against the full odd coefficients and independent even cosine solves at (27,51) and (30,57), heights as in 296, at these independently located centers. Even anchors satisfy d_a²=C(a²)+1−C(a)². Infer d_p by differencing the two mixed coefficients and dividing by 2d_a. Require odd, even, kernel and resolution checks <1e-6. The ordinary full solve is the strongest reference with more access. No efficiency claim.

Require worst absolute error <1e-5 for both branches, all three even products and three decoded odd coefficients at every level across all resolution pairings. Reverse control must change predicted weights by >1e-4 on every level in both fits. Reversal, zero prediction and cyclic next-level assignment must each fail on every level. Inability to activate controls invalidates a positive result. Require guarded replay, report all failed cases, no second intervention. Report induced two-factor discrepancy at s=1/2+i only as a derived diagnostic.

One low priority CPU thread, one fixed band plus replay. Account for geometry, locator, both projections and fits, decoding, controls and independent full solve. No completeness, infinite product or learning claim.

Carrier: software_orbit
Geometry: annihilating projections and coprime Fourier equations
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh verify297.py --check
Hardware dependency: none
