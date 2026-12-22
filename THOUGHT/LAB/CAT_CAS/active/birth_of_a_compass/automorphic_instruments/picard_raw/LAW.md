# What one vertical line certifies

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws

Research-Gate: diagnostic argument, analytic bounds and counterexamples. No optimization.

## Contract

Use a finite convex combination of normalized unit-invariant spherical Hecke cusp eigenforms at full Gaussian level, one common angular order n divisible by four. Write E for averaging over components with the mixture weights. Use the angular series and Euler normalization of [De Clerck, Hartnoll and Yang, equations 81–95](https://arxiv.org/pdf/2507.08788#page=21) divided by the Gaussian unit factor four. For one atom let

    b(m) = Σ_{|μ|²=m mod units} cμ exp(−i n arg μ),
    L(s) = Σ_{m≥1} b(m) m^(−s/2).

The sum in b runs over one representative per unit orbit of norm m. The measured function is E L. A mixture need not itself have an Euler product. This is a complex primon gas observation in the region of absolute convergence. The weights define a superposition of normalized functions, not a probability distribution of black hole microstates.

## Paying for an infinite value at the sender

[Source](source.py) · [Numerical costs](account.json) · [Spectral provenance](../picard_unpaired/REPORT.md)

Each occupied odd eigenline gives two joint branches C ± d W. At a=2+i for the first two and 4+i for the third, W(a)=1. Use d²=(1+C(a²)−C(a ā))/2 and check overlap with C(a)²−C(a ā). Here a ā denotes the rational product. At 1+i intersect C with W(a(1+i)) by coprimality and reflection symmetry. Evaluate every shell up to norm 484 directly, including axes and diagonals. This uses spatial coefficient enclosures. No target powers beyond 2 are synthesized by recurrence. Use linearity to combine the two reflection orientations before summation.

For the absolute tail let q be a Gaussian prime norm. The two roots in the local factor have product one and modulus at most √q by the [earlier growth argument](../picard_transport/TRANSPORT.md). At each q≤484 the actual two oriented traces have modulus below 2 by intervals, so both roots have modulus one. This is a finite check. At real part seven, bound the factor coefficientwise by two geometric series with ratios q^(−7/2). In the unneeded fallback if a trace test fails, use ratios q^(−3) and q^(−4). For roots of reciprocal modulus u≥1 and 1/u, the coefficient majorant at degree k is proportional to Σ u^(k−2j), 0≤j≤k. Pairing opposite exponents proves monotonicity in u. Thus u=√q gives the stated fallback even when the smaller root has modulus greater than 1/√q.

Let P be the scalar product of the majorants at all q≤484 and A the sum of its coefficients indexed by norm at most 484. Multiplying a new geometric series with ratio r and norm q uses ascending updates a[m] ← a[m]+r a[m/q] for q dividing m. This includes all prime powers. The omitted primes contribute at most exp(H), where H sums (1+1/q)/(q³−1) per Gaussian prime above cutoff. This follows from −log(1−r) ≤ r/(1−r). Enumerate rational primes through 100000, counting split primes twice and inert primes at q=p². Beyond that, charge 4 Σ p⁻³ over all integers above 100000, bounded by 2×10⁻¹⁰. The entire omitted absolute sum is at most P exp(H)−A, below 7.395×10⁻⁷. Subtracting the **majorant's own prefix** is essential.

Add the sum of uncertainty radii around the retained scaled shell midpoints. Rotate the midpoints using complex balls, restarting every 32 positions. Pay the maximum enclosure cost between the computed value and the stored decimal center. The largest total allowance covers every point of every case. The reader uses no correlation of errors. A separate [Euler check](euler.py) evaluates the local products at nine heights, retaining all powers at 93 Gaussian primes and paying a larger absolute log-tail bound. It uses an alternative normalization formula and explicit arguments of symmetric representatives. It shares the spatial inputs.

## From any compatible gas to shell intervals

[Reader](read.py) · [Split extension](split.py)

Use sⱼ=7+ij/2. Let wⱼ be the distribution of the sum of eight independent discrete uniforms on −600,…,600. Its exact numerators are coefficients of (1+z+…+z¹²⁰⁰)⁸, normalized by 1201⁸. At norm m accumulate

    m^(7/2) Σⱼ wⱼ exp(ij log(m)/4) E L(sⱼ).

Each unwanted norm l has kernel (sin(1201 u)/(1201 sin u))⁸ with u=log(m/l)/8. At equality the kernel is one. Bound the contribution of all unwanted norms without knowing the emitter's spectrum. The general envelope |cμ|≤√2 |μ|² from [the transport proof](../picard_transport/TRANSPORT.md) and at most √l representatives imply weighted shell size at most √2/l². Its total is below 3. For l>10⁹ this costs below 2×10⁻⁹ using kernel magnitude at most one. Below that cutoff |u|≤log(10⁹)/8, bounded away from π.

* For m≤16 the nearest other integer gives |u|≥log(17/16)/8. Use this sine floor on the full mass.
* For the extension m=10,20,25 use log(26/25)/8 within a factor two, where l≥5 and the total is ≤√2/4 by integration. Outside use log(2)/8 and the full mass bound.

These are bounds before scaling by m^(7/2). Add the point error once, since the nonnegative weights sum to one. Charge both real and imaginary coordinates independently. The source tail and the reader leakage answer different questions. The first proves that a true infinite function fits the points. The second covers any admissible function fitting the points.

## The moment obstruction at 2

The only prime over 2 has phase ±1. Put x=b(2), real. Write hⱼ=E b(2ʲ), where h₀=1. The prime recurrence gives the first five polynomials

    1, x, x²−1, x³−2x, x⁴−3x²+1.

The Gram matrix of 1,x,x²−1 is

    [ 1       h₁       h₂        ]
    [ h₁      1+h₂     h₁+h₃     ]
    [ h₂      h₁+h₃    1+h₂+h₄   ].

Let v=1+h₂−h₁², e=h₁+h₃−h₁h₂, g=1+h₂+h₄−h₂²−e²/v. When v>0 the determinant equals vg. Each distinct x contributes rank at most one, so g>0 forces at least three. A two-response rival necessarily predicts h₄=h₂²+e²/v−1−h₂. In fact two real nodes can always match these first moments through h₃ if v>0 for positive data. Compress multiplication by x to the span of 1,x in the orthonormal basis 1,(x−h₁)/√v. Its symmetric matrix has first column (h₁,√v) and lower diagonal entry E[x(x−h₁)²]/v. Its spectral measure at the first basis vector has the same moments through degree three since both 1 and x lie in the subspace. This local quadrature need not extend to two automorphic forms.

Reflection preserves the entire sequence at 2. Its prime and conjugate differ by a unit. A fourth wave formed by redistributing mass between reflection partners of an active component is invisible even with exact infinite precision at this prime.

## What a split prime adds

Write Z=b(5)=X+iY for each atom. Let Π be orthogonal projection onto the three columns above. The gas gives A=E Z, B=E[xZ]−h₁A and C=E[(x²−1)Z]−h₂A−eB/v using norms 5,10,20. Coprime multiplicativity holds per atom. An orthogonal basis consists of 1, x−h₁ and x²−1−h₂−e(x−h₁)/v, with squared norms 1,v,g. Consequently

    P = ‖ΠX‖² = (Re A)² + (Re B)²/v + (Re C)²/g,
    Q = ‖ΠY‖² = (Im A)² + (Im B)²/v + (Im C)²/g,
    T = Re A Im A + Re B Im B/v + Re C Im C/g.

For phase z=((2−i)/√5)ⁿ let u=(Re z)² and s=(Im z)². For the six candidate orders neither vanishes. The two real local traces a,d satisfy X=(a+d)Re z and Y=(a−d)Im z. By the prime-square identity in [the earlier law](../picard_unpaired/LAW.md), D=E b(25) obeys

    Re D = α E X² + β E Y² + 2(s−u),
    Im D = 2 E XY,          α=1−1/(4u),   β=1/(4s)−1.

With only three components the three independent columns span every response, so replace the three expectations by P,Q,T. The separate box check also uses P/u+Q/s≤144/5 from |a|,|d|≤6/√5. In [split.py](split.py) a positive error is a lower bound on the larger real or imaginary discrepancy after the trace test. An empty survivor list at an order rejects three components. Survival does not prove existence.

## A bound even if there are many components

[Fraction verifier](residual.py) · [Certificate](residual.json)

Define R=E|Z−ΠZ|², the minimum mean squared error of a complex quadratic predictor of Z from x. Suppose R≤ε. The true second moments differ from P,Q by two nonnegative residual norms whose sum is ≤ε. The cross moment differs from T by at most ε/2 by Cauchy–Schwarz. The corresponding additive real-square correction lies between ε min(0,α,β) and ε max(0,α,β).

For a sharper bound put P₀,Q₀,T₀ equal to P,Q,T omitting the C term. The last projected column is one-dimensional, hence

    (P−P₀)(Q−Q₀) = (T−T₀)² ≤ (|Im D/2−T₀|+ε/2)².

Split Q at 1.55. On the high side, if Q₀ is smaller than 1.55, divide the upper bound by 1.55−Q₀ to bound P−P₀. On both sides compare the resulting real prediction with Re D. The fraction verifier starts at the exported integer boxes and performs these implications with rational endpoints, without the subdivision search. Its constants ε=3/100 and 1.55 were chosen **after** the run. They are valid witnesses, not an optimum.

A positive gap rules out R≤ε at that order for any finite number of components. With g>0 a positive residual forces at least four independent real functions of the component index, so at least four active atoms. R>0 need not imply a reflection pair or a fourth energy. Even a deterministic cubic dependence on four different x values can leave a quadratic residual. The projection uses the supplied positive weights through the measured moments. For signed mixtures this norm argument fails.

[FormalGen and Lean](kernel.json) checked only the [Gram determinant, two-node obstruction and one-dimensional closure](Moments.lean). Positivity, gas enclosures and analytic arguments are separate.

Carrier: software_orbit
Geometry: local Hecke moments extracted from a vertical line of the full gas
Tape-native loop: enclose unfiltered values, infer rank, test direct modes, replay sealed observations
Repro: bash replay.sh
Hardware dependency: none
