# The missing prime is also a clock

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access

Research-Gate: diagnostic theorem and audit of the [two-observer experiment](REPORT.md). The period calculation needs critical-line access. It does not infer the critical line from finitely many gas readings to its right.

## A finite reflection invariant

Assume nonzero real-coefficient Dirichlet series L and Hₚ with meromorphic continuation, with Hₚ obtained by deleting all multiples of p. Multiplicativity across p and p-free integers gives L=Hₚ Eₚ on a right half-plane. The local quotient Eₚ=L/Hₚ has period iT, T=2π/log p, there and therefore everywhere. No rationality, degree, or trace is needed for this cancellation.

Assume a scalar reflection with a positive scale D, a nonnegative integer gamma shift r and a constant sign ε,

    Λ(s)=(√D/(2π))^s Γ(s+r) L(s)=ε Λ(1−s).

For s=1/2+it, set Bᵣ(t)=(2π)^(−it)Γ(s+r)Hₚ(s), Vᵣ(t)=Bᵣ(t)/conj Bᵣ(t). Reality of the coefficients gives

    Vᵣ(t) = ε D^(−it) conj Eₚ(s) / Eₚ(s),
    Vᵣ(t) / Vᵣ(t+T) = exp(i T log D).

The second equality extends by continuity through isolated local zeros or poles whenever both H readings are regular and nonzero. A common complex gain on this pair cancels as well. The observable is unchanged by D ↦ D p^k. Its phase is exactly the fractional part of log D / log p in turns.

### Shift without scale, then scale without the local factor

For tⱼ=0.4+jT take three readings. The true shift makes V₀V₂/V₁²=1, where subscripts now index readings. For each trial r compute

    gᵣ = Γ(1/2+r+it₀) Γ(1/2+r+it₂) / Γ(1/2+r+it₁)².

The points gᵣ/conj(gᵣ) for r=0,...,12 have minimum pairwise chord greater than 0.1179 for p=3 and 0.0802 for p=5, by the 78 ball comparisons per mask in [audit.py](audit.py). Thus in exact arithmetic the second difference selects the shift in this family regardless of D. This is an optional guarantee. The first two readings already isolated the shift on every tested trace using the integer scale bound.

Distinct p-orbits of integers in [1,M] have chord distance at least 4/(√p M log p). Indeed choose the nearest integer k to log(D/D′)/log p. The unequal integers after multiplying one side by p^|k| differ by at least one and the larger is at most √p M. Use |log a−log b|≥|a−b|/max(a,b) and 2|sin πx|≥4|x| when |x|≤1/2. For M=10⁶ this gives over 10⁻⁶ on either mask. For example at modulus ≥0.03, complex error ≤10⁻¹⁸ changes each doubled unit phase by at most 4·10⁻¹⁸/0.03, using the triangle inequality twice. Even the second difference error is below 10⁻¹⁵. Near a zero no such guarantee follows.

[observe.py](observe.py) uses interval arithmetic instead. For each r and ratio W it encloses the possible scales as p^(arg(W)/(2π)+k). A chart switch avoids crossing the negative real axis. The angle in turns lies between −1 and 1 and 3¹⁴>M. Integer wraps −1 through 15 suffice. Intersect the integer lists, retaining the shift. The separate processes read neither the class key nor the other sensor. The join reads only lists.

Two distinct primes have trivial intersection of their multiplicative power groups. Therefore a common source fixes D. In fact if each local orbit is known, the only additional information the first reader needs is vₚ(D) from the second. The other needs v_q(D). At this scale bound a fixed four bits per direction suffice, since 3¹³>10⁶ and 5⁹>10⁶. On the constructed panel each exponent is zero or one. The exponent exchange presupposes agreement on the rest and does not check it. The primary experiment transmits lists and checks compatibility.

## Independent arithmetic challenge

For this stage assume a base L₀ of scale d prime to 15, intrinsic sign ε₀, and local inverse polynomial Pₚ(z)=1+a z+b z² with real unknown coefficients. Allow terms of lower degree. Let u₃,u₅ each be 0 or ±1 and multiply L₀ by both 1+uₚ p^(1/2−s). On normalized spatial waves this adds signed copies at p times the height. A nonzero uₚ multiplies the scale by p and the sign by uₚ, since (1+u z)/(1+u/z)=u z. Scale divisibility detects which copies are present under these assumptions.

When p is hidden and q is the other prime, the measured gas is

    Hₚ(s)=L₀(s) Pₚ(p^(−s)) (1+u_q q^(1/2−s)).

Set dₚ=D/p^vₚ(D), ηₚ=ε₀ times the surviving sign (one if absent). Then Vᵣ(t) dₚ^(it)=ηₚ Pₚ(z)/conj Pₚ(z). For t=0.4,0.85,1.4 and each sign, [factor.py](factor.py) solves the six real linear equations

    Pₚ(z) − ηₚ Vᵣ(t) dₚ^(it) conj Pₚ(z)=0.

Multiply by the transpose of the midpoint design, certify nonsingularity, enclose both coefficients and test every original row. Neither trace nor determinant is assigned. Three distinct cosine values also explain why this works on a true quadratic with no unit-circle roots in the critical coordinate. With w=p^(−it), two rival polynomials C(w),B(w) of degree ≤2 and constant 1 would require the imaginary part of C(w)conj B(w) to vanish for equal signs or its real part to vanish for opposite signs. The former is sin(t log p) times a linear polynomial in cos(t log p), the latter quadratic in cosine. On the chosen three nonreal points the cosines are distinct for both primes. The wrong-sign identity cannot hold for the true polynomial against a nonzero rival of degree ≤2: the true quadratic in w has both roots of modulus √p, while its reciprocal has roots of modulus 1/√p. They are coprime. The identity after clearing w² forces the true quadratic to divide the rival. Equal constants give equality and rule out the minus sign. This argument is about the constructed bases. The numerical rejection needs only the interval tests.

If both copies are present, the two η values leave two choices of (u₃,u₅,ε₀). For those 24 cases only, compare

    |Hₚ(s)(1+uₚ p^(−it))/Pₚ(p^(−s))|

between the two readers at t=0.4. One sign combination survives. This step uses cross-reader amplitudes. It is outside the scale-only protocol. At t=1.91 the inferred law predicts the doubled phase of each H without seeing it. After exposing that held-out value the same formula without absolute bars reconstructs the complex L, compared to an unmasked calculation. The full amplitude was not predicted from the earlier phases alone.

Carrier: software_orbit
Geometry: local periodicity, gamma curvature and reflection scale
Tape-native loop: two phases remove a missing prime, then separate signs with a second invariant
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
Hardware dependency: none
