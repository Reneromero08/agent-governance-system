# When does spectral location survive an unknown gain and dilation?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments

Research-Gate: diagnostic mathematical corollary after the theta experiment, independent of its scores. One fixed test.

## Prediction

Use all seven previously occupied Study 301 windows, with radii 10⁻¹⁰, and h=0,4,8,12,16. Include the other nine centers as conditional forecasts only. Test every pair without changing any constants. Under the [Picard harmonic normalization](../picard_twist/LAW.md), a nonzero scalar gain and positive height dilation give

    J(s) = C D^s H_h(s,r) L_h(s)
    H_h(s+2,r)/H_h(s,r) = ((s+h)²+r²)/(4π²).

The supplied model has leading coefficient 1. It allows changing the prime weights by unit-bounded twists and erasures away from the unit, provided the same radial factor applies. Use the real arguments 82, 84 and 86. Require disjoint enclosures even with an extra complex relative error of 10⁻¹⁰ on each J. Leave all overlaps unresolved. These are theoretical precision requirements. No physical measurements are being claimed.

## Analytical certificate

Take K = J(82)J(86)/J(84)². The gain, dilation and exponential normalization all cancel. Ignoring the arithmetic factor for one line, the radial ratio is

    R = 1 + 4(83+h) / ((82+h)²+r²).

For a fixed h it is strictly decreasing in r>0. The [absolute growth bound](../picard_transport/TRANSPORT.md) gives |cμ|≤√2 |μ|². With at most √m representatives of norm m, angular factor of unit magnitude and s≥82, the entire nonunit Dirichlet contribution has modulus bounded by

    ε = 2 Σ_{m≥2} m^(−39) ≤ 2 · 2^(−39) · (1+2/38).

Here the exponent has been rounded toward zero. Include relative measurement error δ by taking t=ε+δ+εδ. Each relative factor of K is then a product of two numbers in the complex disk centered at 1 of radius t and two reciprocals of such numbers. Its distance from 1 is at most (1+t)²/(1−t)²−1 by the absolutely convergent geometric series. This also bounds the error of the real part. Evaluate R at both ends of each spectral interval with rational arithmetic, inflate, and require a positive gap between every two resulting real intervals.

For two readings there is a real obstruction in the allowed model. For any two candidate waves with positive real Mellin values at those two points, a free positive dilation and gain match them exactly. The ratio determines a positive dilation and then the first value fixes the gain. This applies to the untwisted real h=0 channels at these arguments. Three is therefore the minimum number of such real-axis point samples for the stated uniform test with those nuisances and at least two such candidates.

For exact functions the argument generalizes. Two equal Mellin responses up to gain and dilation must have identical K(s) for all sufficiently large s. Their radial ratios are rational in s with an exponentially small correction from the tail. A nonzero rational difference cannot have exponential decay. Its expansion at infinity first forces equal h and then equal r². No change to the arithmetic tail under this bound can disguise a different radial parameter. This conclusion concerns single pure harmonics with a nonzero unit term. It need not hold for arbitrary mixtures, a canceled unit term or unrestricted frequency-dependent gain.

Carrier: software_orbit
Geometry: intersection of two restricted Mellin spans and transfer of coefficient norms
Tape-native loop: select witness from visible readings, open one return, recover relations, check fresh values
Repro: bash replay.sh
Hardware dependency: none
