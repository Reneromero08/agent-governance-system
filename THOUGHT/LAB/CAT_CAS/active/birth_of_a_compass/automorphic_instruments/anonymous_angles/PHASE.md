# What two observers can and cannot distinguish

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model

Research-Gate: diagnostic theorem and retrospective control. No optimization.

The [theta reflection](SOURCE.md) is supplied here. Assume two positive integer shifts a>b with a common field, identical conductor and sign. At s=1/2+it write R=L_a/L_b. The completed values are real, so wherever the quotient is finite and nonzero its direction modulo a real factor satisfies

    H(t) = conjugate(R)/R = exp(2i S(t)),
    S(t) = sum from j=b to a−1 of atan(t/(j+1/2)).

This follows by cancelling the common scale and using the gamma recurrence. At a zero the right side defines the regularized direction only. Every sampled quotient excluded zero and poles. All fields with these shifts have the same H. This is a genuine loss of information even with exact phases at every height.

## Removing the unknown turn count

Let c(t)=arg(H(t)²/H(2t))/2 on the principal branch. Write d(x)=2 atan x−atan(2x). For x>0,

    d'(x) = 6x²/[(1+x²)(1+4x²)],    0 < d(x) < 2x³.

By convexity each midpoint value of x⁻³ is bounded by its unit interval integral. Hence the infinite sum of d(t/(j+1/2)) from j=b is below t³/b². For t=1/4 and 1/2 twice that bound is below π. The phase difference never wraps, even when S itself wraps many times. Thus c(t) is exactly the sum of d over the interval.

**Two curvatures identify any finite positive interval in exact arithmetic.** The ratio d(2x)/d(x) strictly decreases with x. It is a weighted mean on (0,x) with positive weight d'(v) of

    2 d'(2v)/d'(v) = 8(1+v²)/(1+16v²),

which strictly decreases. Consequently each summand's ratio at heights 2t and t increases strictly with j. If two distinct intervals give equal first sums, neither can strictly contain the other. Cancel their intersection. All remaining indices on one side precede all remaining indices on the other. Their strictly ordered weighted averages force different second sums. This proves uniqueness from three directions t,2t,4t. There is no uniform precision bound as b tends to infinity.

[The interval reader](curvature.py) charges 10⁻¹⁸ in each coordinate. Exclude starts when t³/b² is below the observation. For a fixed start stop when the partial sum exceeds the observation or even adding t³/a² cannot reach it. A guard of 4096 causes abstention. No guard fired. A single curvature already isolated one pair per record here. The second gives the exact general theorem. Only 13 distinct pairs occur. Grouping by shifts alone gives 44 possible ordered triples. Shared detected gas support leaves eight.

## Bounding the field without a fixed menu

[The three-observation check](THREE.md) uses H(1/4), H(1/2) and the real gas log contrast at 12. These observations have different precisions and costs. Put p=(D+1)/4. The norm is j²+jk+p k². Its minimum for k≠0 is p, by completing the square and handling |k|=1 separately. Earlier coefficients of L_a and L_b coincide. Since |a_j(n)|≤n and |L_j(12)−1|≤Σ_{n≥2} n⁻¹¹<0.001, the mean value theorem gives

    |log L_a(12) − log L_b(12)| ≤ 3/[10(p−1)^10].

A measurement separated from zero gives a finite upper bound on D. [minimal.py](minimal.py) keeps even composite candidate discriminant magnitudes in the search, without asserting that they define members. It sums the lattice through N=32,128,2048 with error ≤1/(10N¹⁰) for each genuine member. Discard a candidate only on disjoint intervals. The proof only needs the error bound for genuine members of the promised class. The reader saw 852 candidate records in total, then 418, 28 and 28. The largest inferred upper bounds were D=383 and b=20. No row abstained. One record may correspond to more than one possible role in a group. The independent grouping check uses the recovered labels after solving each record separately.

## Why finite gas precision alone has a problem

Hold the field fixed. On any half-plane Re s≥σ>1 the log Euler tail can be made uniformly small by absolute convergence. For the finitely many remaining prime phases, even increments of the order can simultaneously approximate the identity arbitrarily closely. The orbit lies in a compact torus. Finitely many translates of an identity neighborhood by orbit points cover its closure, so return times have bounded gaps for each fixed tolerance. Even increments also preserve the ramified sign. Thus arbitrarily high angular orders imitate the finite-precision gas in the interior of any positive error allowance.

Even one regularized direction at fixed t>0 can be approximated along with the gas if both positive indices are unrestricted. Choose r>1 with exp(2it log r) equal to the target direction. Shift each index independently by an even return time close to rM and M respectively, using bounded gaps as M grows. The new S tends to t log r by the harmonic sum estimate, and the gas errors remain small. This concerns finite precision and a regularized phase. It assumes no fixed spacing and makes no assertion about extra evidence supplied by zeros. The two-height curvature removes this specific escape to large orders for the observed records. Neither this argument nor the experiment establishes a universal minimum number of readings.

Carrier: software_orbit
Geometry: angular recurrence on a common split prime and reflection of a quadratic theta wave
Tape-native loop: observe anonymous gas contrasts, seal groups, predict a missing angular channel, check through spatial sums
Repro: bash replay.sh
Hardware dependency: none
