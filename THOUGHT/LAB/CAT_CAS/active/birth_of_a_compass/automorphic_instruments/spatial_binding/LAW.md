# Which changes can survive two complete gases?

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection

Research-Gate: diagnostic proof with a counterexample and independent rational rank check.

## The space and the boundary

Fix a known real normalized cusp series L₀ with first coefficient 1 and scalar reflection at scale D₀. Use a known positive integer M and real weights

    L(s) = L₀(s) Σ_{h|M} cₕ h^(1/2−s),      c₁ = 1,
    c_{M/h} = σ cₕ,                         σ ∈ {+1,−1}.

These are dilations of the same spatial wave. In the completion at D₀M the new factor, up to a constant, is Σ cₕ(h/√M)^(1/2−s). Substitution s → 1−s exchanges h with M/h. The sign is the base sign times σ. M is the multiplier of the reflection scale, with no assumption it is the primitive conductor. These combinations can lack an Euler product at the selected primes. No claim about arbitrary primitive forms follows.

Consider **one source**, with access to all of its individual prime-depleted series for primes in a nonempty finite set S. Write P for their product. Call a coefficient visible if a gas retains it. In this section a whole gas means all its Dirichlet coefficients or its exact function on an open right half-plane, not five readings. A multiple of every prime in S is absent from all gases. Substituting the expansion gives

    Aₙ = Σ_{h|gcd(n,M)} √h cₕ a_{n/h}.

At n=h, the diagonal is √h. Every proper divisor of a visible h is visible too. Ascending substitution therefore determines exactly the cₕ with P not dividing h. Conversely each term with P dividing h vanishes from all gases. This equivalence does not need base multiplicativity.

## A sharp rule

**A degree of freedom survives exactly when both ends of a reflection pair are erased**, except that negative reflection kills a fixed point. A pair with a visible end is known. To prove necessity, perturb a missing pair by t and σt, or a missing even fixed point by t alone. This preserves normalization, reflection and every gas. At the smaller index its coefficient changes, so this is an actual distinct wave. Distinct orbits have disjoint parameter support.

There are no such pairs unless P² divides M. Otherwise set R=M/P². The double erasure is exactly h=Pj with j dividing R. Indeed M/h=P(R/j). Reflection now sends j to R/j. With τ the divisor count, the **real dimension left unknown** is

    ( τ(R) + σ · [R is a square] ) / 2.

For each surviving orbit, measure one signed spatial coefficient at its smaller index, in increasing order. Triangular substitution recovers every missing weight. This is optimal for exact scalar real linear observations, even adaptively. On the transcript with zero missing weights fewer equations leave a nonzero common null vector. Following it reproduces every adaptive decision. The largest of these smaller indices is also the sharp Fourier cutoff for any projection restricted to a prefix. Omit it and the corresponding perturbation vanishes on the entire prefix. The cutoff is at most √M. Equality holds for positive reflection whenever P divides √M. Count and cutoff are zero for an empty missing space.

[Lean via FormalGen](Spatial.lean) verifies the abstract orbit condition in both directions for integer differences on an arbitrary involution, including fixed points and a counterexample constructed when coverage fails. The same witness is real and the forward argument needs only cancellation and no 2-torsion. The analytic representation, dimension, triangular argument and precision estimates here are mathematical derivations outside Lean.

## Why eight modes cannot be universal

For the two masks 3 and 5 choose H=105, M=H² and positive reflection. Put z=H^(1/2−s). The family

    Lₜ = L₀ · (1 + t z + z²)

has identical scale, sign and both masked series for every real t. It first differs at n=105. Both projections in the [experiment](REPORT.md) for d=19 have maximum mode 60. They give identical values for this entire family, even with perfect precision. At t=0 they see the same low modes as the undilated base. The two-mask inference of the base scale assumes a copy grammar which these alternatives violate. Even being told the true common scale does not reveal t.

Given any finite Fourier cutoff B, choose a multiple H of 15 above B. This defeats a universal fixed cutoff. When M is unbounded and withheld, even a terminating adaptive finite-mode observer on the undilated base has a maximum queried index on that transcript. The same construction reproduces its answers. With M supplied, the bound √M applies instead.

For H=105 all the doubly erased indices are 15, 105, 735. Reflection exchanges 15 with 735. The central 105 survives only for positive reflection. The [exact check](inversion.py) constructs the measured Fourier matrix from the actual order-four harmonic on discriminant −19 using rational arithmetic. Use √h cₕ for h≤H, so its partner has multiplier σH/h. All 12 sign and scale cases had the predicted rank, and where nonempty the prefix one short missed exactly one dimension. See [dimensions](dimensions.json).

## Predict a gas that reaches the missing space

Choose a prime outside M. No dilation term is lost from the polynomial multiplying this third masked base. Divide by that known nonzero base at s=1/2+it, subtract all known contributions, then multiply by exp(it log √M). Every surviving pair with h<√M contributes

    2 cₕ cos(t λₕ)   for positive reflection,
    2 i cₕ sin(t λₕ) for negative reflection,     λₕ = log(√M/h).

A positive central term contributes c_{√M}. These are the two quadratures. Each complex response now carries only one independent real scalar about the missing parameters. If the dimension is k, sample t=jΔ with 0<Δ log √M<π. Use j=0,...,k−1 for positive and j=1,...,k for negative, provided the needed masked base values do not vanish. For the former the columns evaluate cosine polynomials of consecutive degrees in distinct cos(Δλₕ), including 1 for a fixed point. For the latter divide out each nonzero sin(Δλₕ), obtaining consecutive sine quotient polynomials. The angle-addition recurrence gives nonzero leading terms in both cases. Both evaluation matrices are invertible. A base zero at t=0 would require a different design. Exact rank alone gives no finite-noise guarantee.

At H=105 the extra gas erases multiples of 2. For Δ=π/(2 log 105), the two masked base moduli exceed 0.745 and 0.885 at 0 and Δ respectively. The positive determinant exceeds 0.416 and the negative one exceeds 1.22. [Inversion](inversion.py) checked the response on the −19 base, with test weights 1/3 at 15 and −2/5 at 105 when allowed. Starting from componentwise uncertainty 10⁻¹⁸ in the third gas, all recovered intervals contained the targets with radius below 1.2 × 10⁻¹⁷. This reconstructs a known missing subspace conditional on exact visible parameters. The total cost of learning them is separate.

Carrier: software_orbit
Geometry: independent erasures, coherent Fourier projection and a shared missing subspace
Tape-native loop: fit masked gas, broadcast a null filter, return two alarms, verify source association
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
Hardware dependency: none
