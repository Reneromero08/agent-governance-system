# Study 295. Can square-free data predict the prime powers?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation

Research-Gate: diagnostic prospective cross-sector arithmetic identity and specified random controls

## One fresh test

Use 54.15 ≤ r < 56.15, beyond [294](../picard_transfer294/STUDY294.md). No reused levels or nuisance layers. Freeze before acquisition. Apply the same .005 sine locator with one guard step, radius 25, grid 50, shifted contour (1.32, .026), Brent on every interior minimum with squared score below 1e-10 after refinement. Require two odd refinements at (26,60,256) and (29,66,288), all checks including center drift below 1e-8. Record failures. Require at least six stable levels. No additional band or tuning. Use one low-priority CPU thread.

Predict the normalized **even** coefficients C(p^k) for Gaussian primes a=2+i, b=3+2i, c=4+i. Target exponents 2 and 3 at each, and 4 and 5 at a. Unlike 294, the predictor sees no prime squares or cubes. Supply only odd prime amplitudes, W(ab), W(a conjugate(b)), W(ac), W(a conjugate(c)), and four versions of W(abc) with b and c independently conjugated. Read the four triple products by folded sine projection at the turning height with quadrant orders 64 and 72. The underlying odd eigenfunction solver is unrestricted within its truncation. The predictor has a square-free interface. None of the even targets is in the odd solve.

Compute the means by symmetric sums and differences of the mixed products. The alternating quarter sum across the four triple products predicts d_b d_c, hence d_a² after division by W(b)W(c). Predict the two local weights m_p ± d_p and their power averages using H0=1, H1=x, H(k+1)=x Hk−H(k−1). Seal forecasts before even fitting. Zero denominator or nonpositive anchor is a failure. No fit to answers. This is a supplied arithmetic model.

Only the spectral centers cross to an even fit. Use radius 27 and 30, grids 51 and 57, height triples as in 294. Read native low modes and independently project all targets outside that basis from the folded field at their turning heights using quadrant orders ceil(1.75 radius)+3 and ceil(2 radius)+3. No recurrence in that reader. Require both residuals, Bessel spot checks and every target's two-resolution spread below 1e-6. Require absolute error below 1e-5 across every pairing of odd and even resolutions, every level and exponent. Separately inspect the extra information beyond C(p), including whether omitting the Hecke subtraction or setting the local gap to zero works.

## Which randomness?

Use the sum of squared errors across squares and cubes for both controls with 9,999 panels and seed 295. Preserve all forecasts. For each level rotate both measured target triples by the same independent Haar orthogonal map fixing the even prime vector. This conditional orientation null preserves all lower-order inputs, lengths and mutual dot products, with no reassignment of levels. Expect the observed error below the 1% lower tail. Also draw six independent real traces of Haar SU(2) per level via twice the first coordinate of a uniform unit quaternion. Build compatible square-free inputs and power targets. Expect the recurrence to work there too. Compare mean squares of the six inferred traces to this explicit ensemble, panel as unit. No claim about spectral spacing. Report the strongest trivial comparator. No tuning on outcomes.

## Infinite-series diagnostic

For each local branch at s=0.55+i check the infinite generating function against a 32-term truncation with the characteristic-root tail bound. In addition, compute a global completed Mellin integral from the two even fits at s=4 and s=1/2+i, folding the lower half by inversion. Use the full even Fourier basis of each fit and log-height Gauss quadrature at 256 and 384 nodes through height 20. Compare the s=4 result with a direct Gaussian Dirichlet sum through radius 16 and a conditional tail estimate. Record critical-line stability and failures, without claiming rigorous enclosures, a complete spectrum, functional equation verification or an infinite Euler product on the critical line.

Carrier: software_orbit
Geometry: odd and even Fourier sectors of the same spectral candidate
Tape-native loop: read the sealed square-free forecasts and check the input digest after independent even fitting
Repro: bash ../compass_cpu.sh verify295.py --check
Hardware dependency: none
