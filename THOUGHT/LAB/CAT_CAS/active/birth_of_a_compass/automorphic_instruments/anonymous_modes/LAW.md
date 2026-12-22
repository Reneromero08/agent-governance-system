# The difference between a missing wave and a missing prime

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access

Research-Gate: diagnostic theory and explicit arithmetic counterexamples. No optimization.

## What ranks can identify

Suppose rows form a torsor X for an unknown odd finite abelian group G. Pick row 0 as origin. Each column has the form

    x(g) = Re(C χ(g)),

where χ is a character of G. Allow constants. For each nonconstant column assume distinct image phases have distinct real projections. To recover the whole table we also need the characters of the calibration columns to separate the rows.

If the image has order m, the phases lie on a regular m-gon with equal multiplicity. Starting at its largest projection, move alternately to the closer neighbor, the other neighbor, the next point on the first side and so on. Indeed the nearest vertex has angular offset of absolute value δ between 0 and π/m. The absolute angles then run δ, 2π/m−δ, 2π/m+δ, 4π/m−δ, ... up to π. Endpoint degeneracies would violate the promise. Consequently the descending tied ranks can be labeled 0,1,−1,2,−2,... modulo m. The only uncertainties are a translation and a reflection. Subtract the coordinate of row 0. Reflection preserves addition.

The tuple of these coordinates is an injective homomorphism. Addition in the tuple gives the **unique row table** in this model with this origin. Without separation we obtain a quotient. Changing origin translates the coordinates. Taking products of the recovered characters gives all characters, since any proper subgroup of the finite dual has a nontrivial annihilator. The method supplies the folded-circle rule. It learns the table, including how many generators are needed. Closure alone cannot prove this is the true family.

## How to complete a new column

Take a shortest generating tuple of length d. Ask for row 0 and these d rows. Assume x(0)≠0 for nonconstants. If they all agree the column is constant by the projection promise. Otherwise select a generator u with x(u)≠x(0) and if needed request −u. Then

    cos θ = [x(u)+x(−u)] / [2x(0)],    exp(iθ)=χ(u).

Choose the positive sine convention. The nonzero sine follows from odd order. With x(g)=A cos θg + B sin θg, A=x(0), recover B from x(u). On the finite roots of unity of order dividing the group exponent, require injectivity of this real projection for decoding across candidate orders. This holds on the primary panel by the phase argument below. For the earlier angular sources, an ideal power becoming principal with unequal valuations at conjugate primes rules out a root of unity at a split prime, as in the [previous proof](../prime_return/LAW.md). Each purchased generator value now has one phase. Multiplication predicts every row. Reversing all phases leaves every x unchanged.

The reader enumerates the finite dual up to inversion and uses interval interpolation. It buys the inverse only when several fits survive. The claim is d+2 as an exact upper bound with these hypotheses. A pair of competing real fits need not both be modular. For exponent three, d+1 already suffices. The two possible nontrivial values sum to −A, so observing one determines the other. Distinct values fix the relative phases on every generator. A constant is recognized in the same way.

## Why the rival is an infinite function

Use the weight-12 discriminant form Δ with coefficient τ(n) from the [discriminant product](https://dlmf.nist.gov/27.14). For a primitive character ψ take λ(n)=τ(n)ψ(n)/n^(11/2). This is a genuine cusp-form twist with the usual local recurrence away from the conductor. See [MIT 18.786, Theorem 15.12 and §15.2](https://math.mit.edu/classes/18.786/2024/LectureNotes15.pdf#page=4). We only require the common modular level bound M² when ψ has conductor M. The nebentypus may change.

Use a full order 262 character at 263, a quadratic character at each independent axis modulus and at each of 64 auxiliary primes, and the row character of odd order at each axis. The product is primitive at every factor by CRT. For p≤199 the phase at 263 has order divisible by 131 since p is neither 1 nor −1 modulo 263. All remaining orders divide twice 675. Thus the real projection of any two distinct allowed odd phases is different, and none is zero. The squared common phase cannot be canceled by these roots. The τ values here are independently checked nonzero. This is a proof on the selected primes, with no general nonvanishing assumption.

Let Q be the first 64 primes above 401 congruent to 1 modulo 675. For m=25 and 27 choose at each q in Q a character ρq sending the specified primitive root to exp(2πi/m). On the 46 primes write E(q,p) for its exponent mod m. [challenge.py](challenge.py) verifies W E = I modulo m, by direct multiplication after unit-pivot elimination. [The two matrices](rivals.json) specify actual characters

    ηp = ∏q ρq ^ W(p,q).

On the panel ηp is 1 at every prime except p, where it is exp(2πi/m). This is an exact finite certificate. For smaller axis exponent e dividing m raise ηp to m/e. Multiplication by this character to an affine exponent c+ℓ(g) changes only the requested column on the panel. Here c is a constant and ℓ is a homomorphism into ℤ/e. Outside the panel the entire twist changes coherently. The quadratic factors keep all character conductors fixed. The axis factors retain the row group. Coefficients supported entirely on the other 45 primes, including all their powers, stay identical. This freedom holds simultaneously and independently across all 46 primes.

## An exact cost of certainty

For a nonempty queried set S choose g₀ in S and let B be generated by S−g₀. A rival which preserves these observations must have zero affine increment on S by injectivity. Its linear part is arbitrary on G/B and its constant is then forced. **Exactly |G/B| assignments in this orbit survive.** With no observations there are e|G| options. In particular every adaptive policy that certifies the full column must have at least d+1 rows on every path. Together with the upper bound this is sharp on the elementary ternary banks. The 608 prefix tests count one concrete rival at each step through the generating set, across the seven banks and 32 target primes. The theorem covers arbitrary choices of rows.

With complex access the ratios λg(p)/λ₀(p) give the character directly and d+1 complex rows suffice in general here. Each costs two real coordinates. With unrestricted twists per row the situation changes radically. For any unmeasured row multiply just that wave by ηp, leaving **every** other entry of the finite matrix unchanged. This keeps genuine modularity and the modulus. It breaks the shared character law at p. No finite success on other columns can by itself certify the shared law on the next one. A low conductor or other independent global restrictions may remove this freedom. This finite construction makes no claim about a fixed small level.

## How real products bind phase

In a nonconstant column the imaginary coordinate up to a common sign is

    y(g) = [x(g−u)−x(g+u)] / [2 sin θ].

For distinct primes h and p, multiplicativity gives

    y₀(h)y₀(p) = x₀(h)x₀(p)−x₀(hp).

A single nonzero signed pivot therefore resolves even a constant column with unknown imaginary magnitude. Conjugating the family simultaneously preserves all real Dirichlet coefficients, so at least one orientation bit is necessary for the complex coefficients in the conjugation-closed problem. This necessity assumes no prior fixing the orientation at 263. Forty-five real products per bank are sufficient here. Their minimality was not tested. Lean verified [three polynomial identities](Modes.lean), leaving the representation and arithmetic arguments above to the mathematical proof.

## How far into the infinite function this reaches

For an unramified twist of Δ with nonzero local z=λ(p), the determinant is ψ(p)²=z/conj(z). Use the factor (1−zu+(z/conj(z))u²)⁻¹ with u=p^(−s). At Re(s)=5 the log of the missing Euler product beyond 199 is bounded absolutely by

    b = 2 / (4·199⁴·(1−200⁻⁵)).

This uses the two unit normalized local roots and a geometric majorant, then an integral comparison. A missing ramified factor contributes zero. Enlarge the partial product F by |F|(exp(b)−1). Separately [verify.py](verify.py) multiplies the integral q-product directly, enumerates residue phases and sums the ordinary series through 199. By [Deligne's normalized bound](https://bulletin.ssmr.ro/pdf/67-4/articol_6.pdf#page=1), |λ(n)|≤d(n)≤2√n. Its absolute tail is at most 4/(7·199^(7/2)). Both tests use outward-rounded rectangular enclosures. Requiring overlap and bounding the full interval difference includes both tails. No analytic continuation is used.

Carrier: software_orbit
Geometry: cyclic orders, affine generation and independently variable local directions
Tape-native loop: unfold ranks, infer addition, request rows, predict missing entries, challenge with twists
Repro: bash replay.sh
Hardware dependency: none
