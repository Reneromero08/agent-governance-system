# What survives the loss of one Euler factor?

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products

Research-Gate: diagnostic theorem after the [blind transfer](REPORT.md). This statement concerns equality of entire depleted series. The finite experiment below uses inequalities instead.

**One deleted prime leaves the gamma shift invariant and determines the scale up to powers of that prime.** The remaining freedom has to be rational in one exponential coordinate, even if rationality of the unknown local series was never assumed. Two separately interpreted masks at distinct primes fix the scale if their underlying scale is common. They need no common choice of alternative wave.

## One-prime rigidity with variable scale

Let two nonzero Dirichlet series have identical normalized coefficients away from p, including throughout the half-plane of absolute convergence. Assume multiplicativity between p-powers and numbers prime to p, first coefficient 1 and meromorphic continuation to the plane. Assume each satisfies

    Λᵢ(s) = (√Dᵢ/(2π))^s Γ(s+rᵢ) Lᵢ(s) = εᵢ Λᵢ(1−s)

with positive scale Dᵢ, nonnegative integer shift rᵢ and constant sign εᵢ. These are scalar self-reflections. For a general conjugate pair or another gamma family a separate argument is needed.

Write R=L₂/L₁. Near the right end it is a quotient of the local series in z=p^(1/2−s), regular at zero with value one. Hence R has period T=2πi/log p everywhere by meromorphic continuation. Let B(s)=Γ(s+r₂)/Γ(s+r₁), a rational function. Division gives

    R(s)/R(1−s) = (ε₂/ε₁) (D₂/D₁)^(1/2−s) B(1−s)/B(s).

The left side is periodic. The quotient between the rational part at s+T and at s tends to 1 along the real axis at infinity. Thus exp(−T log(D₂/D₁))=1, i.e. D₂/D₁=p^m for m an integer. Now the rational part is periodic, hence constant. If the shifts differ, uncanceled zeros or poles from the rising factorial lie at nonpositive integers and their reflections lie at positive integers. So r₁=r₂.

Periodicity descends R to a single meromorphic function Q on the punctured z-plane. It is regular at zero and by

    Q(z) = (ε₂/ε₁) z^m Q(1/z)

meromorphic at infinity. It is therefore rational on the sphere, normalized by Q(0)=1. In reduced form its numerator degree minus denominator degree is m. Conversely any such multiplier preserves the formal reflection with the indicated scale and sign and is invisible on all p-free coefficients, provided it yields an admissible series. A multiplier need not preserve cuspidality, local bounds or a chosen automorphic class.

This extends the Lab's [fixed-completion argument](../global_compatibility/GLOBAL.md) in a different direction. The question is which completions survive when the scale is unknown and a rational factor is not promised. The result is related to [multiplicity one for L-functions](https://www2.math.ou.edu/~apitale/multiplicityone_CMJ.pdf). No priority claim.

### Two consequences

1. If the reduced multiplier has no zeros or poles on |z|≤1, reciprocity excludes them outside too. Thus Q=1, m=0 and the signs coincide. Two reciprocal Euler polynomials with parameters of modulus strictly below √p meet this condition. Allowing zeros on the circle changes the conclusion.
2. Suppose a second observer loses q≠p instead. Each observer is promised a valid completion at the same unknown scale D. Any alternative scale D′ compatible with both is in D p^ℤ ∩ D q^ℤ={D}, by unique factorization. Even if each observer selects a *different* rival function at D′, their scales must agree. This says nothing about recovery of all local data at that scale. For example Q(z)=(1+az+z²)/(1+bz+z²) has m=0 and the positive sign for distinct a,b. Such algebraic multipliers need not produce allowed sources.

Neither argument converts finitely many values into an infinite identity. In particular the second-mask conclusion has not been tested on finite data here.

## The exact alternative found by the reader

For a normalized height signal F(y)=ε F(1/(Dy)), the wave

    Fσ(y)=F(y)+σ F(py),     σ=±1

has sign σε at scale pD. In normalized Dirichlet coefficients this is multiplication by 1+σ√p p^(−s). The extra zero is on |z|=1. Its coefficients away from p are unchanged, so **even all frequencies, derivatives and arbitrary precision of the same masked gas cannot decide between these waves**. This is the classical dilation of a cusp form viewed at a larger level. It preserves the coprime products used in the scan. It need not be a primitive eigenform at the deleted prime. See the earlier [spatial kernel](../cusp_return/RETURN.md).

For p=3 every radial example admits both signs under the reader's bound |a(n)|≤n because a(3)=−1. For each angular example at least one sign works since |a(3)|≤2. For degree j≥2,

    |a(3ʲ)+σ√3 a(3ʲ⁻¹)| ≤ j+1+√3 j ≤ 3ʲ.

Use coprime products for the remaining indices. Thus **all four fields have scale rivals in a wider range**, including the six apparently unique records. Only 3·23=69 lies in the declared search. One angular sign at D=23 fails the coefficient cap at 3. The [audit](audit.py) checks that every finite survivor, with its first three local coefficients, matches exactly one of these explicit constructions per trace. This is a classification of the surviving parameter triples in the grid, not of all their realizations. Separate per-channel fits never required a shared ideal character for a rival.

## Two ways to break the tie

**Change the model.** Under the additional assumption of an inverse quadratic Euler polynomial, its first three coefficients x,y,t at p,p²,p³ obey t−2xy+x³=0 even with unknown determinant. This follows by multiplying by 1−xX+(x²−y)X². Under dilation write c=σ√3. The new coefficients are x+c, y+cx, t+cy. The defect becomes c(x²−y+cx+c²). For the actual split prime x²−y=1 and |x|≤2, so the false defect has magnitude ≥√3(4−2√3)>0. This argument uses information beyond the original observer.

[extra.py](extra.py) tests the relation on the sealed intervals alone, without opening the class key. All seven extra hits counted with mirror records fail. One hit remains per trace. This is retrospective, and a zero-containing defect does not prove an infinite recurrence.

**Change the measurement.** If the instrument can expose the undepleted value at s=16, divide by its already observed depleted counterpart. The latter is nonzero by the coefficient bound and dominance of 1. The ratio is in

    1 + x 3⁻¹⁶ + y 3⁻³² + t 3⁻⁴⁸ ± 3⁻⁶⁰/(1−3⁻¹⁵).

The [computed boxes](extra.json) for distinct surviving laws on the same trace are separated by at least 4.0235·10⁻⁸. Absolute ratio error 10⁻⁸ suffices. These are predictions for a new observation, not input to the grade. In the three-way case, finding the particular law needs at least three symbols or two binary questions in the worst case. If only the scale matters, one membership bit distinguishing the central interval from the outer two suffices. This is the [Compass capacity question](../../../../../_refactor/handoffs/COMPASS-20261222093941.md) with the target specified.

Carrier: software_orbit
Geometry: vertical periods become a reciprocal local multiplier
Tape-native loop: compare allowed scales and design a distinguishing response
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
Hardware dependency: none
