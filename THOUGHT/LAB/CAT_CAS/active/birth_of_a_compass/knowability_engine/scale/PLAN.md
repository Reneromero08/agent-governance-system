# E6 · Does the phase identify the arithmetic partner?

Research-Gate: diagnostic theory with one bounded arithmetic falsification. No tuning, promotion or resource advantage claim.

* carrier: software_orbit
* geometry: reflection of real heat traces in log scale and the finite span of integer dilations
* tape-native loop: read immutable traces, infer the scale and dilation vector, check independent responses, verify unchanged inputs
* repro: bash replay.sh
* hardware dependency: none

## Claim at risk

A phase that reveals the order conductor might also tell us whether a wave is the right partner. Try to break that inference. A single wrong character with the right scale defeats it. Then check the stronger hypothesis that an exact finite dilation relating a parent and child requires both pullback and a simultaneous Hecke eigenvector at the conductor primes. Any mismatched order character satisfying that identity refutes the stronger statement. Investigate whether even infinite phase information can give a false positive.

The investigator derived the reflection hypothesis, proposed the filter family, the energy center and the dilation test. This is a test of what an executable observer can infer within these choices. It is not evidence that it invented the family or an improvement over a model with privileged labels.

## Frozen access

Release only pairs of raw real heat traces $S(y)=\sum_{n\ge1}a_n e^{-ny}$ on $y=2^{k/8}$ for integers $-144\le k\le48$, and a public order-conductor cap 35. Use the same scale on both sides. Count each lattice vector up to sign. Compute from the raw quadratic forms by positive-temperature sums. No critical-line phase, volume, completion, functional equation, prime labels, form data, character, cutoff metadata or field identifier reaches the receiver. No order-dependent choice of sample grids. Reuse observations within each panel. The first input is a maximal order. Normalize the coefficient at 1 to one. Pair entries can represent entirely different waves.

Fit the shortest primitive integral filter of length 1 through 4 with taps bounded by 4 at dyadic shifts which kills the lower tail to $10^{-7}$ absolute error across dyadic scales $2^{-12}$ through $2^{-9}$ on two calibration rectangles $x^2+ky^2$, $k=2,3$. Derive the log weight by balancing the outer taps. Compare CatOS coefficients on those rectangles independently. Use the square of the centered filtered signal for the log centroid, requiring nonnegative weights even for signed waves. Round the exponential of the parent-minus-child center to its nearest integer and refuse outside the cap. Compare the absolute-value centroid, the original unfiltered energy, a raw small-scale density ratio and one relative phase modulo sign at $\pi/(2\log 35)$. The phase test compares to the nearest admissible phase on the circle. Treat a normalized Fourier amplitude below $10^{-10}$ as unreadable.

Fit a real linear combination of parent dilations for **all divisors of the inferred conductor squared**, without giving the observer the coefficients or the splitting types. Use the sampled Fourier transform of the centered filtered signal at $t=j/4$ for even $j=0,2,\ldots,24$. Reserve odd $j=1,3,\ldots,23$ for checking. Relative Euclidean residuals at fit and test must both be at most $10^{-7}$, with full rank. Infer the numerical coefficients of the unfiltered dilation. Compare to the exact polynomial independently. This is a model check, not a proof from finite samples. Include a float32 transport control that rounds the *inputs* before the same readout and a direct Fourier check of the critical-line phase identity. No thresholds change on failure. The two Fourier subsets are computed from common readings. Use direct lattice counts on withheld indices as an independent arithmetic check.

## Panels and stop

Use the fixed list $(|D|,f)$ equal to (47,5), (47,7), (79,5), (103,7), (127,11), (131,5), (179,7), (227,7), (47,25), (47,35). Every fundamental field has class number five. The investigator inspected the parent classes and local types to design the controls. Some fields recur from E5. No target heat traces were examined. The two last orders test a repeated prime and a product. Use the total and both distinct nonreal character pairs, plus the primitive principal row. For each, form its actual lifted sum at the child order by independent class descent. Also include the single child principal row, omitting its siblings. Check all 4 by 5 pairings. Thus each panel includes wrong pairings between cusp waves with matching leading coefficient and vanishing density. Establish the classifications mathematically before interpreting the diagnostic score.

Prediction: scale agrees even on wrong pairs. Expect all thirty matched character cases to admit the operator, plus principal lifts only when every conductor prime acts scalarly on the principal row. Require recovery of every integer scale, no incorrect relation calls, and coefficient error below $10^{-5}$ on admitted cases to describe a full numerical success. Inspect direct counts up to 128 and at the support of each polynomial. Report failures, costs of producing and reading the traces, and a simple competitor even if it ties. One low-priority CPU process, single-threaded numerical libraries, one panel, at most 600 seconds for generation and scoring. Stop on a failed condition and retain the negative result without fitting another rule. No new Picard scan or synthetic nuisance series.
