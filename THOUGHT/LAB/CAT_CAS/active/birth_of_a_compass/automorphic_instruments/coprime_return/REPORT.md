# What the second visit to a prime tells us

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation

Research-Gate: diagnostic transfer, counterexample and post-test theorem. No optimization.

**The strongest result is an exact gap between fixed and adaptive observation.** One nonzero holomorphic cusp form at level one, even weight 12 through 94, requires 14 exact prime readings chosen in advance. Seven prime readings and one tailored question suffice and eight are necessary in the worst case. See the [proof and assumptions](EIGHT.md). A finite observation can identify an infinite object because the supplied space forces most continuations to agree. Changing that space can hide even a central zero.

![The last question changes on the collision pair](PRIMES.png)

## The frozen question

[Scalar return](../scalar_return/CERTIFICATE.md) supplied a divisor family. Here the local observer gets no such law. We asked what happens when one prime acts twice. [Plan](PLAN.md) and [hashes](design.sha256) predate the forecasts. The query bound above came later.

[Source](source.py) expands the eta product and Eisenstein series directly. The 50 genuine forms span ten spaces, using triangular basis vectors separately. Forty start later than q. They are signed eigenform mixtures, so a first Fourier coefficient of zero does not imply a zero wave. Labels were shuffled and withheld. This is a bounded holomorphic test with no new Picard occupancy claim.

* [Local reader](local.py) takes two disjoint prime lists plus the unit in each. Its 320 squarefree cells include the 18 individual primes. The cross table H has entries a(ij), with four slices Cₚ of a(ipj). Choose independent rows I and columns J and set R = H[I,J]⁻¹, Tₚ = R Cₚ[I,J], x = R H[I,:] and b = H[unit,J]. The row b Tₚʰ x predicts the result of h applications across eight contexts. The code checks full reconstruction and commutativity. In a normalized eigenbasis, H factors as U diag(c) Vᵀ by coprime multiplicativity. The slice inserts the diagonal of prime eigenvalues. At full rank the reconstructed action is similar to that diagonal by the restricted right factor. Without an upper bound on latent dimension this only identifies a minimal realization.
* [Spatial reader](spatial.py) takes just the 18 primes and knows the level-one family. It constructs all monomials Δ E₄ᵃ E₆ᵇ of the right weight using 1728Δ = E₄³ − E₆². The independent exact rank test covers all 820 pairs. It returns only eight a(4j) values computed from the uniquely compatible form. These are inferred calibration values. Both readers share some data, so they do not constitute independent observations.
* [Bridge](predict.py) interpolates those eight values as b P(T₂) x with d free coefficients through degree d−1. The d by d moment minor is invertible in all 50 cases. Every recovered polynomial is X² − 2ᵉ. The exponent turned out to be k−1. We supplied both the extrapolation pᵉ and the reciprocal quadratic continuation 1/(1−Xz+pᵉz²). The experiment tests these guesses and never establishes them as unique from a single square. It also supplies coprime composition. For standard identities see [Stein, chapter 2](https://wstein.org/msri06/refs/stein-book-on-modular-forms.pdf#page=36).
* [Grade](grade.py) unseals the keys after the [forecast](forecast.sha256), regenerates coefficients up to 16807, and forms the actual Tₚ independently in triangular coordinates. The first attempted grade imported another source module with the same name. Importing the sibling source before the common path fixed it before scoring. All 10,048 action entries and 300 mixed actions matched. Solving the unconstrained square interpolation separately at all four primes recovered the predicted polynomial 200/200 times. Direct series agreed on 1,200 transferred square contexts, 600 higher powers and 300 products of two squares. See [counts](audit.json). None of the eight calibration values per form count as holdouts.

## The control that changed the interpretation

The raw second moment differs from a(p²j) by p^(k−1) a(j) at these coprime contexts. At j=1 the uncorrected prediction looks right in **160/200** cases because the input first coefficient vanishes. Across eight contexts it passes **0/200**. Raw iteration gets 120/1,200 held-out contexts. A wrong exponent fails all 200 full rows. Naively squaring a(p) matches the unit target just 12/200 times. A zero response can hide a nonzero operator. This connects the [earlier rank argument](../picard_mixture/LAW.md) to the Canon question of which distinctions survive a boundary.

Calibration here reveals a known law inside a supplied global family. The simpler spatial reader already determines every target from a subset of the same measurements. There is no measurement advantage for the 320-cell route. The information advantage of choosing the last prime is a separate theorem with a different cost model. The bound counts exact scalars, with unrestricted computation, index and precision. The large integer signals are not estimates from a physical instrument.

## What a change of level can hide from every squarefree index

For a level-one form F of weight k define Dₘ(z) = m^(k/2) F(mz). Under the Fricke operator at N, Dₘ goes to D_(N/m) for m dividing N by direct substitution. Use ambient level N=p⁴. Every wave

    G_c = D₁ + c D_(p²) + D_(p⁴)

has the same positive Fricke sign and identical coefficients at every index not divisible by p². In the common level-N completed L-function the additional factor multiplying the level-one completion at s=k/2+it is

    2 cos(2t log p) + c.

This follows by multiplying each dilation's Dirichlet series by m^(k/2−s) and including N^(s/2). For F=Δ the original central value is positive by the Mellin integral of the positive eta product on the imaginary axis. With p=2 the choices c=0 and −2 have a₄ = −1472 and −9664 respectively. The second completion has a double central zero while the first stays nonzero. They are old combinations in the same ambient sign space. Neither the assumption of local eigenform status at p nor primitive conductor 16 is made. Cf. [Fricke kernel](../prime_interactions/FRICKE.md).

**The loss can grow without bound as the ambient level grows.** For any r ≥ 1 use N=p^(4r) and the dilations D_(p^(2j)) for j=0,...,2r. Their central multipliers are x^(j−r) with x=p^(k−2s). Choose coefficients of (x+x⁻¹−2)ʳ in that Laurent basis. This symmetric combination has the same squarefree readings and sign as the sum of just the two end copies. Its central order for Δ is 2r since x+x⁻¹−2=(x−1)²/x. The end sum has order zero. At fixed r this is a pair at the same level. This gives a direct falsifier for any universal prime-only central-order claim over such spaces.

## Reproduction and limits

Run bash replay.sh here with python-flint, Pillow, the Lab FormalGen module and Lean available. Single-thread arithmetic with reduced priority. File guards restrict observer reads after imports and check denial of the key. They are protocol checks in a shared checkout. Replay compares outputs to saved JSON, including the numerical values, so it is not an external blind replication. [FormalGen receipt](kernel.json) covers three [field identities](Return.lean) only. The rank certificates and number-theoretic argument require independent review. OpenCode review was unavailable because managed Scratch could not identify the active turn.

The next challenge for Primon is to test the simultaneous-separation mechanism on an unfamiliar arithmetic family with actual measurement errors. A sufficient gate is a prime whose candidate prediction regions are pairwise disjoint. A counterexample must defeat the entire allowed menu. A theoretical separator might be unusably weak after gas attenuation. No inference to physical black holes follows.

Carrier: software_orbit
Geometry: coprime tensor slices, polynomial interpolation and fixed-sign old copies
Tape-native loop: observe coprime indices, reconstruct action, request square calibration, predict powers, audit against spatial coefficients
Repro: bash replay.sh
Hardware dependency: none
