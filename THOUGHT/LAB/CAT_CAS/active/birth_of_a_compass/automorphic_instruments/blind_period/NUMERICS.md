# Bilateral integration and verification

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values

Research-Gate: diagnostic numerical enclosures. No optimization.

## Physical readout in the mathematical model

For a base f of weight k and level B, take d=qp for the character and deletion, or the squarefree product of deleted primes for the cube. All d are prime to B. Set U(n)=χ(n)1_(p∤n) or U(n)=1_(gcd(n,d)=1). For u_l the DFT of U divided by d,

    D(z)=Σ_{l mod d} u_l f(z+l/d).

The multiplier at n is exactly U(n) by finite Fourier inversion. Each |u_l|≤1. Neither the local Euler polynomial nor the target functional equation is used to generate observations. The first sensor uses the DFT directly, the real cube uses the product of local Ramanujan sums and pairs conjugate translates. This is arithmetic cancellation, not a claim that the source cannot access the original wave.

For b=1/(d√B), integrate D(ib exp u) times b^s exp(su) over the real u-axis. The first sensor removes Γ(s)(2π)^(−s) after integrating. The second returns the Mellin integral itself. [Table 1](https://link.springer.com/content/pdf/10.1007/JHEP01%282014%29113.pdf#page=7), the base modular laws, [eta transformations](https://dlmf.nist.gov/23.18), Hecke eigenform status and |a_n|≤τ(n)n^((k−1)/2)≤2n² for k≤4 are inputs.

## Bounds

Write c=2πb, a=c cos(1), v=exp(|Re u|). For Re u≥0 and |Im u|≤1 the base Fourier sum for each translate is bounded by 4 exp(−av)/(1−exp(−a))³ by summing 2n² times the geometric weight. For the other side, reduce l/d=A/D₀. The base transformation in [the previous proof](../cusp_twins/LAW.md) maps the translate of z=ib exp u to a real translate of −1/(B D₀² z), whose imaginary part is at least b v cos(1). The modulus of the multiplier is (√B D₀ |z|)^(−k)≤d^k v^k. This also covers the zero translate. These are individual base bounds. They do not evaluate or enforce reflection on the masked answers.

Exclude the constant b^s for now. With h=8 in the anonymous test and h=2 in the cube, Re s≤h and k−Re s≤h. Thus on either strip edge the absolute integral is bounded by

    8 d^(k+1) exp(|Im s|) (h−1)! / (a^h (1−exp(−a))³).

This follows by integrating v^h exp(−av) in dv/v twice and enlarging to v>0. The [whole-line trapezoid bound](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf#page=16) at step 1/40 contributes twice this bound divided by exp(80π)−1. At the first omitted real grid point cv≥260 the bound uses c instead of a and (1−exp(−cv))³>1/2. Both discrete tails together are bounded by

    16 d^(k+1) v^h exp(−cv) / (40 (1−r)),
    r=exp(h/40−cv(exp(1/40)−1)).

The ratios only decrease. Both errors are added to the real and imaginary intervals. Restore b^s and any gamma scaling. Every decimal rounding must isolate a unique nearest integer. The readers inflate these by one unit in the last place. Precision is 300 bits throughout.

## Independent intact check

[grade.py](grade.py) generates an independent coefficient sequence by Euler's pentagonal expansion of the balanced products. It uses a separate character implementation and the Gauss sum phase in [the derivation](LAW.md). Split the Mellin integral at reciprocal height one in the coordinate y multiplied by √N. Each of the two half sums is expressed with upper incomplete gamma at argument c' n, c'=2π/√N. The second uses the coefficient conjugate and exponent k−s. For either power on y≥1, |y^(z−1)|≤exp(4(y−1)). Hence the two tails together after H=ceil(155/c') cost at most

    4(H+1)² exp(−c'(H+1)) / ((c'(H+1)−4)(1−r')),
    r'=exp(−c')((H+2)/(H+1))².

The checker verifies this before converting to the uncompleted L-value. It compares the masked predictions to fresh direct spatial integrals. The comparisons require both interval overlap and the absolute error threshold.

## What failed

The first anonymous source lost the 36th decimal to interval widening during complex Horner summation. A wider analytic strip failed to improve that arithmetic problem. Direct evaluation of each exponential at the original strip width, precision, sites and grid fixed it before calibration data were released. The random order was retained. The outside checker initially allocated coefficients only through 9 and stopped at 13. Extending the independent reference array through the requested index fixed it after the blind decisions were sealed. [records.py](records.py) checks the three earlier hashes in memory. The displaced Picard bracket failure and separate polynomial evaluation are both preserved. The source generator and the deeper theory share mathematical premises.

Carrier: software_orbit
Geometry: imaginary translation periods, conjugate channels and missing local polynomials
Tape-native loop: integrate translated waves, scramble two banks, infer compatible assignments, ask for a sign and verify
Repro: bash replay.sh
Hardware dependency: none
