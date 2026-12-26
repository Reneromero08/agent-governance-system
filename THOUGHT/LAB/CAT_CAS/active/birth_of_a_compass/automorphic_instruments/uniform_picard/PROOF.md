# A positive-real polynomial turns a line into two inequalities

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock

Research-Gate: diagnostic proof of exclusion and counterexamples. No optimization. Read with the [frozen question](PLAN.md), [follow-up](RIVALS.md) and [scores](REPORT.md).

## The physical input

We use the [translated spatial construction](../picard_translates/METHOD.md) with the critical normalization and deletion law of the [clock argument](../picard_compass/LAW.md). The two charts are the [first occupied window](../picard_occupancy/OCCUPANCY.md) and [seventh](../picard_registration/WINDOW.md) around r = 64.45547594040859 and 64.96503204830037. All existence, parity and normalization assumptions of those arguments remain. The spatial integration accesses the full charts. There is no withheld-prime claim about the source. The reader receives independently relabeled, separate direction sequences. The spatial source measures the deletion with translates, direct vertical coefficients, seam checks and modular inversion. It never multiplies a fitted local response into the intact integral.

For the [extension to norm 37](acquire.py) the minimum strip height for direct summation is 1/√37. On the strip of half-width 0.6 we have 2π cos(0.6)>4.8. The normalized Bessel integral prefactor is bounded by exp(65π/2)√(π√37/9.6)<10⁴⁶. From shell 32 the geometric ratio is at most (34/33)⁸ exp(−4.8/√37)<0.6. Use the same integrated fifth power, spectral motion, folded jet remainder, endpoint and step bounds. The alias and endpoint sum remains below 10⁻²⁰. The inherited integrator sums the radii of all input disks before evaluating the midpoint polynomial. No independence assumption across integration points.

At each time the true local response has the form

    H(t) P(t),   H(t) real,
    P(t) = 1 + a z + b z²,    z = exp(−ift),   f = log(q)/2.

For the reference Gaussian ideal, w = exp(−4i arg π), a = −cw/√q and b = w²/q. The reader only assumes |a|≤2, |b|≤1, a unit constant, a real carrier and the frequency domain. It needs no trace, determinant phase, conjugate pairing, inventory or prime mask. For the separate [check](grade.py) calculate d² = (1+C(4,3)−C(5,0))/2 by the square at 2+i instead of using C(2,1)²−C(5,0) as in the spatial source. Compare all four real coefficient intervals with the registration c = C ± dW. These references share spectral data, normalization and Hecke relations.

## A continuous outer test

A complex disk of center u and radius r<|u| gives line angle arg u modulo π with error asin(r/|u|). The input rounds outward to ticks of 10⁻¹⁴ half-turn, then up to a power-of-two radius in ticks. A possible zero becomes a blank. This coarsening is part of the stated measurement operator. The results do not bound an observer with unrounded spatial disks or cross-height error correlations.

For one closed frequency interval choose its midpoint g and radius δ. Write x=exp(−igt), d=exp(−iθ) for the reported line and ε for its angular radius in radians. A compatible polynomial satisfies

    |Im(d (1+a x+b x²))| ≤ ε |1+a x+b x²| + |t| δ (|a|+2|b|).

To see this, measure the central polynomial using the true line, then rotate the line to the measured one. Bound both changes by the chord inequality. At the true frequency the perpendicular projection on the true line is zero. The four coordinate columns for the unknowns are Im(dx), Re(dx), Im(dx²), Re(dx²). Use row weights 1/(ε+|t|δ+10⁻⁶), invert the weighted normal equations with Arb and apply the enclosed left inverse to the full allowable right side. Intersect each component with its existing interval and repeat five times. A rank failure supplies no exclusion. Intersecting these necessary conditions can leave impossible alternatives.

[Continuous search](read_clock.py) starts on [0.34,2.08], which contains log([2,64])/2. Bisect surviving intervals to depth 13, recording surviving adjacent cell runs and every integer norm intersecting that cover. The [direct baseline](read_clock.py) checks all 63 integer points separately. They are both outer approximations. Dependence of weighting and inversion on the center can make their survivor sets incomparable. A real-compatible row triggers abstention. It does not prove absence of a mask.

A separate [integer witness](dual.py) uses a numerical least squares residual to propose integer multipliers λ. An integer is excluded whenever

    |Im Σ λ d| > 2 |Σ λ d z| + |Σ λ d z²| + 4 Σ |λ| ε.

The triangle inequality and the two coefficient bounds prove this independently of any interval inverse. Arb checks the inequality with the proposed integers. The weaker check independently eliminates 1,109 of 1,240 false integer choices on the real records. Eleven records alone receive all 62 exclusions from it.

## Which surviving alternatives actually exist?

We froze the original forecasts and scores before analyzing surviving direct rivals. If |a|+|b|<1, then Re P>0 on the closed disk, so the sign of the line is fixed. This bound holds throughout each of the five unresolved rows' direct survivor boxes. Choose angles in the right half-plane. For each measured sector [l,u] inside that half-plane impose

    −Im(exp(−il) P) ≤ 0,    Im(exp(−iu) P) ≤ 0.

These are affine constraints on four real variables. [LP proposals](propose.py) target the maximum common slack without a coefficient bound. [Verification](adversary.py) accepts a positive witness only if rational coefficients with b≠0 give |a|+|b|<1 and put every line strictly inside its arc, checked by Arb. For exclusion, use integer nonnegative multipliers of the inequalities. Sum the affine forms first and bound the result over the entire coefficient box. A strictly positive lower bound contradicts their simultaneous nonpositivity. No floating-point optimizer verdict is trusted. The [extra-site comparison](separate.py) repeats this existence test on all 19 positions, allowing a fresh fit per rival. Thus a wrong integer ruled out here loses the entire class under these bounds. A witness is a local quadratic under the line-interval contract. It need not have the correct determinant magnitude, a Gaussian realization, common underlying spatial chart or global counterpart.

## What arithmetic contributes

Squares are 0 or 1 modulo 4. The sum of two squares, when odd, must therefore be 1 modulo 4. For two distinct integers in that class the distance is at least four. [FormalGen](kernel.json) checked [these three statements for natural numbers](Residue.lean), including a rejected statement mutation. Take absolute values of Gaussian components. It does not check the analytic or numerical proof.

The twelve wrong integers with witnesses all differ from their corresponding reference by at most three. Filtering those sets by the odd Gaussian rule suffices here. In general a separation condition is that the set of compatible integers have no two distinct elements of the required residue class. A diameter below four is sufficient but unnecessary. The norm-37 row with witnesses at 35 and 40 already has diameter five. No general three-unit error guarantee follows from sixteen readings.

Carrier: software_orbit
Geometry: projective angles and interval exclusion of real frequencies
Tape-native loop: translate spatially, hide labels, separate rival frequencies, predict, compare with a square registration
Repro: bash replay.sh
Hardware dependency: none
