# Why positive rank loss selects one determinant law

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions

Research-Gate: diagnostic mathematical argument after the [experiment](REPORT.md). No optimization.

## From one waveform to an exact prefix

Let F(z)=d⁻¹Σ fᵢ(z) over the normalized weight-two newforms at a prime level N, counting every field embedding. Let F_S use signs sᵢ constant on each rational orbit. The packet covers F(z)+r F_S(rz) for all allowed r and S at once. The first Fourier coefficient is one. The q-series at height 1/128 has ratio x=exp(−2π/128). [Emission](donor.py) samples the degree-1024 prefix of F at horizontal coordinates j/1024. Complex components are rounded to 10⁻¹⁷. This is a bounded-error measurement model. Common readings need not be identical under every possible exact rounding convention.

Use the supplied bound |aₙ|≤n² for the base and signed averages as in [the trace theorem](../trace_return/LAW.md). For m≥1 the sum from m is bounded by B(x,m)=m²xᵐ/(1−x(1+1/m)²) when the denominator is positive. The distance to every permitted actual lift is at most the rounding charge plus B(x,1025)+r B(xʳ,1). The [extractor](extract.py) charges both the measurement and omitted series when inferring a degree-1024 prefix. It computes only the 512 selected Fourier projections. The discrete summation has no alias within the retained polynomial. Even after division by x⁵¹² the total coefficient error is below 1/500. Distinct reduced rationals of denominator ≤16 have separation at least 1/240, larger than twice that charge. Each observed interval contained exactly one.

There is a deliberate distinction between the raw sensor and the inference boundary. Products of 23,29,31 and 37 all exceed 512. Of the ten unordered products with repetition, only 1073, 1147 and 1369 exceed 1024. The raw packet contains seven target modes, inaccessible to the rank reader. The three higher modes occur in neither the discrete synthesis nor the prefix. Any true infinite-wave contribution from those modes lies inside the omitted tail. The common base is itself selected from a known model family. Recomputing the entire spectrum after inferring its label is possible.

## A rank certificate for the prime correction

Take I={1,...,m}. Let a₁=1. For a completely multiplicative function b with b(1)=1 define

    G(b)ᵢⱼ = Σ_{t | gcd(i,j)} b(t) a_{ij/t²}.

The zero correction b₀ has b₀(t)=0 for t>1. The other candidates have b(t)=tᵉ. The reader supplies this grammar and tests the exponent. When the good-prime determinant is b(p), the formula follows by multiplying the two local recurrences and expanding across coprime primes. On a normalized positive mixture it gives Gram products of the coefficient vectors uᵢ. Positive semidefiniteness and rank ≤ number of components are necessary. The experiment uses only indices coprime to the unknown level in this test.

**Proposition.** If c(p)>b(p)≥0 for every prime p≤m, and G(b) is positive semidefinite, then G(c) is positive definite.

Write c=h*b by divisor convolution. For prime powers h(pʲ)=c(p)^(j−1)(c(p)−b(p)), j≥1, and extend multiplicatively. Thus h(1)=1 and h(t)>0 through m. On expanding the sums,

    vᵀG(c)v = Σ_{t≤m} h(t) v[t]ᵀ G(b)_{1:floor(m/t)} v[t],
    v[t] = (vₜ, v₂ₜ, ..., v_{floor(m/t)t}).

Every term is nonnegative. Take t the largest nonzero index of v. Its term is h(t)vₜ², since G(b)₁₁=1. This proves strict positivity. Consequently **at most one** member of this strictly ordered family can be positive semidefinite and singular. A singular admissible matrix excludes every lower correction by contraposition and every higher correction by the dimension cap. This proof applies at any m. Equal corrections on some primes can defeat strictness, and a signed mixture need not be positive. With no dimension cap one cannot reject all larger positive definite matrices by this argument. The [finite checks](model.json) obtained rank 8 to 12 at e=1. Both smaller candidates failed positivity. All seven larger choices had rank 22. The prime-indexed grammar was supplied, not discovered in an unrestricted function space.

## From the metric to a field decomposition

Choose the independent columns B in order. Let G be the B block. For each j, G⁻¹(gᵢⱼ)ᵢ∈B gives uⱼ in that basis. Compute multiplication by a prime p via

    ⟨uᵢ, Tₚ uⱼ⟩ = g_{ip,j} + [p divides i] pᵉ g_{i/p,j}.

Indices through 3·12² suffice here. If X=T₂+cT₃ has square-free characteristic polynomial, a cyclic basis from 1,X,...,X^(d−1) expresses every coefficient vector as a polynomial in X. The inverse exists on every case. This is how the [reader](infer.py) reconstructs the operators without calibrated triples. Its complete metric agrees with independent path actions. The [checker](audit.py) uses T₃+jT₅ and kernels of irreducible factors to obtain the same rational sign choices. Since each factor is a field, the only rational involutions there are ±1. A repeated factor or invisible multiplicity could break this inference.

The reader is conditional on the small actions spanning the true algebra. The post-score direct dimension check certifies coverage on these spaces. Positive rank alone could not rule out extra components that agree on every training mode. The root operator E is the sign of the primitive functional equation, equal to minus Fricke. It acts by a rational involution. At h=40 the base relation is

    F(i/h) = (h²/N) F_E(ih/N).

Test all rational sign choices and N from 100 to 160 by overlapping the low scalar sum through 512 and the upper one through 22, charging both tails. This comparison is derived from the prefix, not a new acquisition. All eight cases were unique. The oracle compares the recovered traces against a Fricke path and T_N. The analytic continuation and group action use the established [weight-two correspondence](../trace_return/REPORT.md).

## What is, and is not, fixed by the signs

For an individual eigenform with root ε, f(z)+s r f(rz) has root εs at level Nr. This follows from the exchange of the two old copies under Fricke as in [the oldspace calculation](../trace_return/LAW.md). The signed average is a superposition. A single common sign need not exist. For the three allowed primes, the early terms and the low packet have a common admissible outcome for every sign assignment. The still-hidden question is which lift was chosen. Even a perfect catalogue of the eight base levels does not settle that question.

Carrier: software_orbit
Geometry: rank of the scalar Hecke trace pairing, opposite-sign lifts and spatial return
Tape-native loop: acquire scalar samples, infer pairing and return, commit binary questions, audit exact path actions
Repro: bash replay.sh
Hardware dependency: none
