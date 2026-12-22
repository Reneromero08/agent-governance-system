# A finite noise certificate for the missing factors

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant

Research-Gate: diagnostic analysis and uniform extension after the run. No optimization.

## What is observed

Use a real, self-dual Dirichlet series with completion proportional to (√N/(2π))ˢ Γ(s) L(s) and sign ε about Re s=1/2. The experiment uses products of primitive quadratic Dirichlet L-functions with opposite parities, so gamma duplication gives this completion. These are reducible automorphic examples. See [Dirichlet functional equations and Euler products](https://dlmf.nist.gov/25.15) and [gamma duplication](https://dlmf.nist.gov/5.5#E5).

Delete at most four good degree-two factors. With s=1/2+it each deletion multiplies L by (1−α b⁻ˢ)(1−β b⁻ˢ), where both roots have modulus one, a=α+β is real and d=αβ is ±1. Write D for the deleted series. The sensor takes Z=(2π)^(−it) Γ(s) D(s) and reports the angle of Z/conjugate(Z) to within η=0.0002 radians or leaves it blank. It never emits the modulus. The source rounds both parts of D to millionths, skips rounded modulus ≤0.02 and rounds the final doubled angle to ten-thousandths. The two-stage angle error is bounded by 2 asin(0.00000071/0.02)+0.00005 < η. [The encoder](units.py) checks each disclosed angle against its input ball.

Critical zeros interrupt the observations. The doubled phase still has a continuous model through a zero. [The primitive reflection](../hidden_level/LAW.md) cancels its sign changes. Since b≥2, the local logarithms have absolutely convergent expansions and the model is

    θ(t) = constant − t log N + Σ c(b,j) sin(j t log b),
    c(b,j) = 2 (αʲ + βʲ)/(j b^(j/2)).

For an absent base use zero coefficients. Distinct bases have disjoint harmonics if none is a perfect power, by unique prime factorization. The reader keeps all 24 such integers between 2 and 31. Thirteen are composite. It does not enumerate prime subsets.

## What a silent fundamental means

At each candidate b define

    A = √b c(b,1)/2,     D = (A² − b c(b,2))/2.

Here D is a scalar diagnostic. It is zero when absent, and **exactly the product of the two roots** when present, since (α+β)²−(α²+β²)=2αβ. When A=0, the first harmonic cannot distinguish absence from opposite roots. The second records their product including its sign. In the transfer family each local root is ±1, so a zero trace always gives product −1. This mechanism uses a supplied degree. A degree-one multiplier at b² can reproduce the opposite-root quadratic at b if arbitrary degrees and perfect powers are admitted.

## Reading increments on separate islands

The phase slope for one root is 2 log b times Re(z/(1−z)), with z=α b⁻ˢ. On its circle the real part lies between −1/(√b+1) and 1/(√b−1). For the two roots together the upper slope is at most 4 log 2/(√2−1)<6.7 by monotonicity. The negative contribution is less than 2.5 in absolute value, since 8 log x < 2.5(x+1) for x≥1 (check the maximum at x=3.2). Including up to four bases and 1≤N≤1024 puts θ′ between −17 and 27.

The largest adjacent time gap is 1/8. The admissible difference interval, including the errors at both ends, has width at most 44/8+4η < 2π. Thus each pair of consecutive usable readings has a unique lifted increment. Drop edges touching a blank. Every run may have an unknown integer offset and these offsets cancel. No model value or interpolation at a missing reading enters the solve.

## A bounded infinite remainder

Build the matrix H with drift column −t and sine columns through j log b ≤21. This gives 213 columns in total. Let w₀=7 and w(b,j)=4/(j b^(j/2)) bound the absolute coefficients. At the first omitted index J per base, the omitted phase is bounded by w(b,J)/(1−1/√b). The four largest such bounds sum to less than 0.000063. Call this sum T.

Let R take just the retained adjacent differences. From B=R H diag(w), [the estimator](sieve.py) proposes rows P from diag(w)(BᵀB+0.002² I)⁻¹ Bᵀ in double precision. The regularizer has no evidentiary role. For any proposed row targeting column k, write E=P R H−eₖ. The absolute coefficient error is at most

    7 |E₀| + sum of the four largest base charges
         + (η+T) ‖P R‖₁,
    charge(b) = Σⱼ |E(b,j)| w(b,j).

The fee is on the original angles. This accounts for both endpoints of a difference and the reuse of readings across differences. The reconstruction charges additional rounding when differencing weights. Every exact sampled model phase can be taken below 10,000 in magnitude by the slope bound and choice of the initial representative. The independent [uniform calculation](uniform.py) instead differences the Arb columns directly and recomputes the induced row. No singular-value estimate is used as a guarantee.

## Uniform conclusion

Fix one of the 19 distinct observed schedules of usable readings, or the complete grid. Suppose any two admissible models explain the same angle boxes. They share every lifted increment of the observed centers. Thus each true coefficient difference is at most twice its certified error radius. For two traces the difference is bounded by √b times the first radius. For the determinants, |A+A′|≤4 gives

    |D−D′| ≤ 2 |A−A′| + b × second radius.

[All 19 schedules](uniform.json) give log-conductor diameter <0.000875, trace diameter <0.002315 and determinant diameter <0.01605. The first is below log(1024/1023), the tightest spacing of allowed log conductors. The third is below one. Thus the conductor, erased support and determinant signs are unique across the entire specified class. **No integrality of the traces is needed for support.** If traces are integral they too are unique, which fixes the sign from any one usable phase. The complete grid has still smaller bounds. These are upper bounds on diameters of consistent explanations. Existence is separate. The statement is conditional on the usable slots, not a guarantee that every source will illuminate those slots.

## Why a size bound matters

Add a good prime q to a source with at least one free deletion slot. On the critical line each linear factor changes the argument by at most asin(1/√q). The doubled direction changes by at most 4 asin(1/√q), **uniformly for every t**. For large enough q this is below 2η. An adversary can return the midpoint at every possible query. This defeats even an adaptive observer with unbounded sample count in the bounded-error phase model and no size bound. The two worlds share primitive zeros, and one may use the same valid slots. This obstruction concerns phase-only observations with adversarial uncertainty. It does not claim that a deterministic apparatus always rounds to the same number, or that amplitude-dependent censoring supplies no side information.

[Lean](Harmonics.lean) verifies the determinant identity, difference identity and cancellation at zero trace. Analytic estimates and the executable Arb bounds are outside that kernel proof.

Carrier: software_orbit
Geometry: doubled phase drift and two harmonics per base
Tape-native loop: release directions, lift phases, certify local determinants, seal a challenge, open the reply
Repro: bash replay.sh
Hardware dependency: none
