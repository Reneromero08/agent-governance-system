# Two independent ways to compute the gas

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar

Research-Gate: diagnostic source derivation and numerical error budget.

## Arithmetic and conventions

Write −D for the discriminant and ω=(1+i√D)/2. We use ordinary ideal factorization and the correspondence of primitive positive binary forms and proper ideal classes. For background see [Males, §8.2](https://www.mi.uni-koeln.de/~jmales/topics-in-modular-forms.pdf#page=69) on weight-one theta forms. Enumeration of |b|≤a≤c with b≥0 on a tie and b²−4ac=−D gives these representatives up to inverse classes. A nonprincipal form also has its inverse.

| D | Class number h | Principal | Class ±1 | Class ±2 | Class ±3 |
|---|---:|---|---|---|---|
| 23 | 3 | [1,1,6] | [2,1,3] | | |
| 47 | 5 | [1,1,12] | [2,1,6] | [3,1,4] | |
| 71 | 7 | [1,1,18] | [2,1,9] | [4,3,5] | [3,1,6] |

Each class number is prime. The prime above 2 generates since 2 splits and the principal norm cannot represent 2. For 71 the form [4,3,5] represents 4 primitively, giving the square class up to sign. The rest follow by elimination. For each l from 1 to (h−1)/2 take the character with value exp(2πil/h) on the generator. Inverse characters give the same rational-index coefficients. The Euler factors are those of an ideal character, indexed here by rational primes. For split class ±k the trace and determinant are 2 cos(2πlk/h),1. Inert gives 0,−1. The ramified ideal squares to a principal ideal and has trivial class since h is odd, giving 1,0. This identifies the Euler denominator at s=1/2+it as 1+Bz+Cz² with B=−trace/√p and C=determinant/p.

## Lattice source before any class prediction

Let Θ_Q(y)=Σ exp(−2πyQ(x)) over integer pairs. The full wave is half the principal theta plus Σ cos(2πlk/h) Θ_Q for the other columns k. Its constant cancels. The factor 1/2 accounts for the two units, and the two inverse forms have the same theta series. Its Mellin transform is J(s)=Γ(s)(2π)^(−s)L(s). The spatial inversion of the full series is F(y)=F(1/(Dy))/(√D y), giving scale D and sign +. This follows from two-dimensional Poisson summation on the unrestricted Gaussian. The dual quadratic [c,−b,a] is the same form under a quarter turn.

For a deletion, [lattice.py](lattice.py) excludes every vector with p dividing Q(x) before forming the upper sum. It never computes the missing coefficient. Below y₀=1/(p√D) the allowed residues are transformed independently. Put

    S_Q(m,n) = Σ_{Q(x,y) nonzero mod p} exp(2πi(mx+ny)/p).

Each allowed projective line contributes p−1 when orthogonal and −1 otherwise. Poisson summation on cosets of pℤ² gives the lower sum with prefactor 1/(p²√D y), coefficient S_Q and exponential exp(−2π Q*(m,n)/(Dp² y)). All Q have the same allowed count, checked in code, so the dual constant cancels too. For the intact case take p=1 and the ordinary dual. The lower sum is the transform of the retained residue indicator. The transform includes the origin of the dual lattice even though no deleted Fourier coefficient was supplied.

Set R=p√D, u=log(Ry). At positive u evaluate the upper polynomial at exp(−2π exp(u)/R). At negative u evaluate the dual polynomial at exp(−2π exp(−u)/R) with coefficients S_Q/p and multiply by exp(−u). Multiply by exp(su)R^(−s) and integrate on the line. The two formulas analytically agree near the join, so the full integrand is analytic throughout |Im u|<π/2. All observations use the same unshifted physical Mellin convention. Giving the reader R instead would reveal hidden information.

## Detector enclosures

Use Arb at 320 bits with step 1/32, |u|≤8, norms n≤3072. The ellipse identity 4aQ=(2ax+by)²+D y² bounds each representation count by 4√n for n≥1. Summing the absolute weights and allowing |S_Q|/p≤23 gives an envelope 500n on each side. [Bounds](bounds.py) use the following estimates.

* Put a=2π/(23√71). On |Im u|=0.6 use b=a cos(0.6). For w=|Re u| the integrand is bounded by 500 exp(2.22+6w−b exp(w))/(1−exp(−b))², including the two validation arguments. Its integral on both half lines is at most 2·500 exp(2.22)·120/(b⁶(1−exp(−b))²). Fourier contour shift and geometric summation cost twice this divided by exp(2π·32·0.6)−1.
* For n≥3073 the majorant with exp(6w−an exp(w)) decreases for w≥0. Sum the integer tail geometrically with the factor n and charge length 17 including endpoints. Beyond w=8 integrate the decreasing envelope using log slope c−α exp(8), with c=1/2, α=a on the line and c=6, α=23a on the unmasked validation grid.
* Total absolute error is below 10⁻²⁷. [Numerical enclosures](bounds.json) use units of 10⁻⁵⁵. Every transmitted direction encloses the projective quotient in a radius below 2·10⁻¹⁸ after rounding. All denominators exclude zero. The receiver carries a rectangle of twice the last unit in each coordinate. No relative guarantee at arbitrary zeros follows.

## Prediction without spatial data

[classes.py](classes.py) computes split prime classes independently of the theta tables. For odd split p, class ±k is the first k up to h/2 for which p·2ᵏ is a primitive norm of x+yω. Primitivity prevents a pair of conjugate factors over 2. Thus principalization requires precisely the claimed class cancellation. Conversely the appropriate product of the split ideal and a kth power over 2 is principal and primitive. Use k=1 directly for 2. Build every coefficient by its prime recurrence.

[forecast.py](forecast.py) splits the unmasked integral at 1/√D. Write xₙ=2πn/√D. Each coefficient contributes the sum of xₙ^(−v) Γ(v,xₙ) at v=s and 1−s, multiplied by (2π/√D)^s / Γ(s). The coefficient bound τ(n)≤n and log slope ≤6−xₙ give the stated [tail](bounds.json) after n=160. The sender independently integrates the unmasked spatial series at both withheld arguments, after the predictions are locked. Measurement and predictions share the underlying mathematics. Only the evaluation paths differ.

[The audit](audit.py) also multiplies rational-prime factors through 1000 at 6+3i. The omitted absolute logarithm is at most 4 Σ_{n>1000} n⁻⁶≤4/(5·1000⁵). Multiply the retained magnitude by exp(bound)−1. This last comparison reuses the predicted factor law. There is no finite Euler-product evaluation on the critical line.

Carrier: software_orbit
Geometry: complex directions under reflection and a prime deletion
Tape-native loop: infer scale and local polynomial, distinguish unresolved characters by one new direction, predict complex gas
Repro: bash replay.sh
Hardware dependency: none
