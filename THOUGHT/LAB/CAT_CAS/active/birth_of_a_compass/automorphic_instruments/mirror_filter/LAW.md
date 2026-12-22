# Reciprocal dilation is the missing filter

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet

Research-Gate: diagnostic theory. Exact symmetry law and finite information bounds.

## One primitive wave

Write f(z)=Σ aₙ exp(2πinz), a₁=1, for a normalized weight-two eigenform of prime level N and trivial character. Put c=2π/√N and F(t)=t f(it/√N). Then F(1/t)=εF(t) for the functional equation sign ε, and the central line in this arithmetic normalization is Re(s)=1. Write UⱼF(t)=F(jt). The scale t is real and positive. The reader receives the reflection template, not its sign.

At a good prime p, aₚₙ=aₚaₙ−p aₙ/ₚ where the last term vanishes if p does not divide n. Deleting every multiple of p therefore produces

    D(t)=t Σ_(p∤n) aₙ exp(−cnt)=P(Uₚ)F(t),
    P(X)=1−(aₚ/p)X+X²/p.

The coefficient of X² is 1/p because Uⱼ includes a factor j on this wave. Applying reflection to a dilation inverts its scale. Deletion generally destroys scalar reflection. Applying the same filter in the other direction gives

    J(t) = P(Uₚ⁻¹)D(t) = P(Uₚ⁻¹)P(Uₚ)F(t),
    J(1/t)=εJ(t).

This is a product of a filter and its reversal. It also explains the [previous scalar failure](../hidden_level/REPORT.md). In particular at p=2 the correction has coefficients 1, −a₂/2 and 1/2 on the scales 1, 1/2, 1/4. At a₂=0 the middle scale disappears. The last scale remains.

## Why another finite one-sided answer is impossible

The statement extends to deleting any finite set of good primes. Use commuting indeterminates Xₚ for the dilation operators. Write P for the product of the deletion factors and star for inverting all variables. Suppose Q is any nonzero polynomial in integer dilations, allowing extra primes. Assume Q*D has exact scalar reflection with sign σ. Then

    Q* P = σε Q P*.

This is a Laurent polynomial identity. To see faithfulness, in a nonzero finite sum of distinct rational dilations of F, take the smallest dilation with nonzero coefficient. Its first exponential term dominates all others as t tends to infinity, using a₁=1. The sum cannot vanish identically.

Each deletion factor has its two zeros of modulus √p by the good-prime bound. Its reverse has zeros of modulus 1/√p. Factors in different variables are coprime, so P and P* are coprime in the Laurent polynomial ring. Thus P divides Q. The quotient H=Q/P is an ordinary polynomial, since P has nonzero constant term and no variable divides it. The displayed identity gives H*=σε H. A polynomial and its reverse have disjoint supports except at the constant monomial. Hence H is constant and σ=ε. Setting the coefficient at j=1 to one fixes Q exactly.

The argument requires the one-sided alphabet of integer dilations before reversal. If rational dilations in both directions are permitted, multiplying by an arbitrary symmetric Laurent factor preserves reflection. The proof assumes a genuine primitive eigenwave and a finite erasure. It does not establish those premises from a fit. The work on [unrestricted finite data](../global_compatibility/GLOBAL.md) remains relevant.

## A finite upper bound for arbitrary mixtures

For **every odd prime N**, the odd coefficients aₙ with n≤N−4 determine every f in the whole complex space S₂(Γ₀(N)). This includes arbitrary mixtures. For N=3 the space is zero. The argument here combines standard dimension and operator facts. No priority claim is made.

Let g(z)=Σ_(n odd) aₙ qⁿ. By the Hecke formula,

    g(z)=f(z)−(T₂ f)(2z)+2 f(4z) ∈ S₂(Γ₀(4N)).

By the [index, elliptic point and cusp formulas](https://www.wstein.org/books/modform/modform/dimension_formulas.html), X₀(4N) has index 6(N+1), no elliptic points, six cusps and genus (N−3)/2. A nonzero [holomorphic differential](https://wstein.org/books/modform/modform/weight_two.html) g(z) dz has total zero degree 2 genus−2=N−5. Its order at infinity is one less than the first nonzero q index. Consequently a nonzero g must start by index N−4.

It remains to prove that g=0 forces f=0. Define F(t) as above even for a mixture. Let Fʷ(t)=F(1/t), the scaled wave of the negative Fricke transform of f. That transform commutes with T₂ at odd level. Put B(t) for the corresponding scaled wave of T₂ f. Then

    2F(t)−B(2t)+F(4t)=0.
    2Fʷ(4t)−Bʷ(2t)+Fʷ(t)=0   by substituting 1/(4t).

The second identity forces all odd coefficients of the transformed form to vanish by comparison at odd powers. Thus the first identity applies also to Fʷ and Bʷ. Subtracting yields Fʷ(t)=Fʷ(4t). Iteration and cusp decay give zero. This proves injectivity. The same proof works for an erased prime p coprime to the level with 2,4 replaced by p,p² and the corresponding genus. If the erased prime divides the level, oldforms f(pz) can be entirely invisible.

The bound is sufficient. On the eight tested spaces exact rank already reaches the dimension d at index 2d−1. A proper prefix leaves a specific ambiguity changing a₂, even if the observer is allowed nonlinear processing. No universal claim about 2d−1 is needed.

## Sources and formal scope

Modular symbols, Hecke paths and their relation to holomorphic differentials follow [Stein, chapters 3 and 8](https://wstein.org/books/modform/stein-modform.pdf) and [the general symbols chapter](https://www.wstein.org/books/modform/modform/modular_symbols.html). The [newform recurrence and Fricke action](https://math.mit.edu/classes/18.786/2024/LectureNotes15.pdf#page=4) and the usual weight-two bound are inputs. The sign at the level is independently checked as the exact matrix identity U_N=−W_N. [Lean](Filter.lean) checks the reversal expansion, subtraction and local cancellation. It does not formalize the modular-form theorems or the interval computation.

Carrier: software_orbit
Geometry: null directions of forbidden reflection derivatives in the reciprocal dilations
Tape-native loop: withhold every even coefficient and level multiple, recover a filter, grade against path operators
Repro: bash replay.sh
Hardware dependency: none
