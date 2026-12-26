# A sign family outside a complete theta bank

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family

Research-Gate: diagnostic theory and explicit falsification. The mirror argument follows the frozen sign experiment. No optimization.

## A source of actual modular forms

Fix D=12451, K=ℚ(√−D), and the order-five ideal class character ψ of [wave 1](../hidden_euler/LAW.md). The class group is C₅ × C₅. Use one of the two orientations with ψ at the prime ideal (5,(3+√−D)/2) equal to exp(2πi/5). The starting wave is the weight-one theta series of ψ.

For an auxiliary rational prime q split in K, q ≡ 1 mod 4, fix an order-four character ρ_q of the multiplicative residues, and label the two reductions to the field of q elements by + and −. If an ideal I is coprime to q, write I⁵=(α). Set

    X_q(I) = ρ_q(α₊/α₋).

The unit ambiguity ±1 cancels, and the definition is multiplicative. On (z) this reduces to ρ_q(z₊/z₋) because 5 ≡ 1 mod 4. This is a ray character trivial on rational generators. Its square equals the Legendre symbol of Norm(I) modulo q, since the ratio differs from the product by a square and Norm(α)=Norm(I)⁵. At primes over q both components of each nonzero power mod 4 are nontrivial, by varying one coordinate in the Chinese remainder theorem.

Take θ=ψ times the product of X_q to exponents e_q in {0,1,2,3}. Write f for the product of q with nonzero exponent. Its exact conductor ideal is fO, by the preceding local test. Conjugation in K sends θ to its inverse. It cannot fix θ because θ⁴=ψ⁴ on the ideals coprime to f, still nontrivial. Every class has representatives coprime to f by ideal approximation. Thus the [primitive Hecke theta theorem](https://www.math.mcgill.ca/~darmon/theses/lee/hao-lee-thesis.pdf#page=23) gives a normalized holomorphic cuspidal newform of weight one, level H=D f², and character the quadratic character of K. Its coefficient at n is the sum of θ(I) over integral ideals of norm n prime to f, zero at multiples of any q dividing f. The coefficients are real. This uses ideal arithmetic, with no numerical model for spectral noise.

## Why the reflection sign stays fixed

Here is a direct check. For each ordinary ideal class choose a basis for an integral representative I coprime to f. For z in I let Q(z)=Norm(z)/Norm(I). The partial theta sum for ideals (z)/I has the constant factor θ(I)⁻¹/2 and a periodic weight W(z) on the residue lattice modulo f. It is a product of χ(u)χ⁻¹(v) on the two coordinates modulo q, where χ=ρ_q raised to e_q, extended by zero. The origin has zero weight for f>1.

The normalized finite Fourier transform with alternating pairing fixes this weight. In local coordinates the pairing has the form c(uv′−vu′) with c a unit. The two Gauss sums give

    χ⁻¹(c v′) χ(−c u′) G(χ) G(χ⁻¹) = q χ(u′) χ⁻¹(v′).

Indeed G(χ)G(χ⁻¹)=χ(−1)q by summing by the ratio of the two nonzero arguments and using additive orthogonality. Zero coordinates give zero on both sides. Chinese remaindering only changes the units c. On the real side the matrix of 2Q/√D has determinant one, so rotating the dual lattice by a quarter turn restores the same quadratic form. Poisson summation on residue cosets for exp(−2π y Q/(f√D)) now gives Θ(y)=y⁻¹Θ(1/y). The factor f from the finite transform cancels the coset normalization against the Gaussian transform. Mellin transformation gives

    Λ(s) = (√H/(2π))^s Γ(s) L(s) = Λ(1−s).

Hence every constructed rival has sign +1. The old unramified wave has the same sign by ordinary planar Poisson summation and cancellation of the constant terms. Its scale is different.

## Why the observed dimension is exact

Let the rows of M be the visible split primes p and its columns the selected auxiliary q. The entry is the quartic phase of X_q(P) in quarter turns at an oriented ideal P over p. Reverse orientation negates the whole row. Reduction modulo two is the binary Legendre pattern (p/q), independent of that orientation. The construction solves Me=0 mod 4, so the entire visible split part is unchanged. Inert primes have a single rational ideal of norm p² with trivial character. The ramified prime D is beyond the prefix. This proves equality of every coefficient through 4096 by ideal multiplication. The old form and all constructed forms pass exactly the same 36 earlier tests.

On the odd entries of e choose any subset b to negate. This multiplies the coefficient at every n coprime to f by the product of (n/q) over the chosen q. Multiples of bad primes vanish in both forms. **Every absolute coefficient at every index is unchanged.** At each visible split prime the base trace of an order-five character is nonzero. Prefix agreement is therefore equivalent to the binary equations on b, with matrix M restricted to its odd columns and reduced modulo two. Rank 301 on 464 columns gives exactly 163 binary freedoms. The visible equalities alone would only count parameter choices. The combined rank 464 and nonzero traces on the later probes prove all 2¹⁶³ waves are distinct.

For a split probe with nonzero fifth phase the trace is twice the cosine of a sum of a nonzero fifth turn and a quarter turn. It cannot vanish. This is why the reader can preselect informative signs. A zero fifth phase permits a quarter turn to land exactly at zero. We recorded 14 such zeros among 25 selected potential failures. Treating them as signs would invent information.

Given this family and the unflipped reference, one coefficient at any integer has at most two possible values. A binary decision tree of worst depth d has at most 2^d leaves. The 163 questions attain this lower bound even allowing adaptive choices of the index. An exact complex value is a different measurement type and is outside that bound.

## General construction for any finite prefix

For this same K and ψ, fix a finite initial segment and any desired k. Add k new split directions where ψ is nontrivial. Such primes remain after any finite exclusions, since a class with ψ nontrivial has an integral representative avoiding the excluded primes, and some prime ideal factor must have nontrivial value. Inert primes and the ramified class cannot supply it.

Choose one auxiliary q per row of the enlarged split list, with q ≡ 1 mod 4 and mod D, and prescribed Legendre signs giving the identity matrix over two elements. All listed split primes are odd and distinct from D. The Chinese remainder theorem, quadratic reciprocity and Dirichlet's theorem on primes in progressions allow all q beyond the list. If D lies in the prefix, its prime ideal is principal with generator √−D, having coordinate ratio −1. Choose q ≡ 1 mod 8 as well, so the quartic character of −1 is one. The enlarged phase matrix is invertible mod 4 because its determinant is odd. Choose exponents to give zero phases on the prefix and a quarter turn on each new row. The exponents at the k added columns are odd. Their independent reversals preserve the prefix and flip exactly the assigned signs on these k directions. This gives at least 2^k actual forms sharing one larger level. This argument varies the common level with the requested observations. It implies no failure of fixed-level uniqueness. The recorded experiment used consecutive admissible auxiliaries and measured rank instead of specifying a desired k.

## How the extra magnitude changes the answer

Assume a normalized primitive holomorphic weight-one cusp form. We allow unknown level H, character and unit root number. Use the standard [newform functional equation](https://www.math.canterbury.ac.nz/~f.voloch/Pdfs/nzmri_booher.pdf#page=41) with the conjugate dual, and the coefficient bound |a(n)|≤τ(n)≤n, as supplied by the weight-one [Artin correspondence](https://algant.eu/documents/theses/ferraguti.pdf#page=48). The local reciprocal roots have modulus at most one, including the lower degree factors at bad primes.

Take s=7/2+5i/4 and w=1−conj(s)=−5/2+5i/4. The right-hand series truncated at M has an absolute tail bounded by the integral of x^(−5/2) from M to infinity, or 2/(3M^(3/2)). The gamma recurrence gives

    g = |Γ(s)/Γ(w)| = (29·61·125)/4096,
    H³ = (4π²)³ |L(w)| / (g |L(s)|).

The exponent 3 comes from Re(s)−1/2. On the critical line it is zero, and this ratio supplies no level. This statement concerns the ratio only.

To obtain the left reading for the original wave, [the source](mirror_source.py) integrates both sides of its spatial theta series split at 1. It evaluates the completed sum with incomplete gamma integrals, using α=2π/√D, then removes the completion at w. The omitted terms have x=αn>5. For t≥1 use t^(5/2)≤exp(5(t−1)/2) and t^(−7/2)≤1. The two integrals are bounded in sum by 3 exp(−x)/x. Multiplying by n and summing gives a tail at most 3 exp(−α(M+1))/(α(1−exp(−α))). The reader receives a rounded magnitude interval. The source uses its own scale. This models access to a measurement across the continuation boundary and does not produce it from the prefix alone.

The resulting interval for H³ lies strictly between 1930048000000 and 1930445000000. [FormalGen](kernel.json) verifies that 12451 is the unique natural number whose cube can fit there. Since it is prime, 2 and 3 are good primes. In the exact coefficient field t²=1−t, t=2 cos(2π/5), compute ε(p)=a(p)²−a(p²). Both values are −1. Multiplying residues by 2 reaches 4150 units. Including 3 reaches all 12450. Hence the entire character is forced. The [weight-one Sturm bound](https://www.lmfdb.org/knowledge/show/cmf.sturm_bound) is floor((12451+1)/12)=1037, since both constant terms are zero and the level and character coincide. Thus every form in this wider primitive class consistent with the data equals the original, with no class group or theta bank supplied to the inference.

[Independent check](audit.py) evaluates the right side using the old prime factors, the complex gamma functions directly, and an omitted log-product bound 2 M^(1−σ)/((σ−1)(1−(M+1)^(−σ))). This follows by bounding the two local logarithmic series by geometric sums and including all integers beyond M. Double that bound for the ratio of two products with identical prefix factors, then apply exp(bound)−1. The displayed decimal summaries are rounded. The level and separation comparisons use balls. No evaluation at the huge rival level is needed.

The [Lean file](Bounds.lean) covers the integer bracket, a paired product identity and the binary leaf inequality. All analytic inputs, the Fourier argument, rank calculations and Sturm application remain outside the kernel.

Carrier: software_orbit
Geometry: a space of sign choices invisible to all absolute coefficients
Tape-native loop: construct genuine rivals, choose signed probes, infer a hidden wave and compare with lattice vectors
Repro: bash replay.sh
Hardware dependency: none
