# The angular order survives finite erasures

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures

Research-Gate: diagnostic mathematical argument, no optimization.

## What the infinite gas remembers

Fix full Gaussian level and the oriented unit-invariant spherical cusp eigenforms with real spectral parameters r≥0 of the [preceding law](../picard_mixture/LAW.md). Use unit coefficient one, counting associates once. Allow the positive angular order n to be **unknown**, any multiple of four. An atom now means a pair (form, n). Allow a different order for each term in a finite complex linear combination. Delete every rational norm sharing a factor with any fixed positive integer B.

**Claim.** The remaining infinite coefficient series determines the reduced list of atoms and weights up to permutation. The largest coprime row by column rank equals the number of distinct active atoms, even across orders. There need not be a common angular channel. Repetitions of one spatial form at two orders count as two atoms here.

This extends the earlier fixed-order deduction. We use the real traces, angular completion, reflection and Euler laws of [De Clerck, Hartnoll and Yang, equations 79 and 89–95](https://arxiv.org/pdf/2507.08788#page=21). These are supplied mathematical structure. We make no priority claim.

## Proof

Suppose two single atoms (f,n), (g,m) have the same deleted coefficients. The negative orders also agree after deletion by complex conjugation of coefficients. Write Hₙ=PₙLₙ for deletion, with the form understood. The polynomial Pₙ is the product over Gaussian primes π above the rational primes in B of

    1 − cπ z + z²,      z = exp(−i n arg π) |π|^(−s).

Far to the left the finite P cannot vanish because the highest powers dominate. Reflection gives

    Gₙ(s)Lₙ(s) = Gₙ(2−s)L₋ₙ(2−s),
    Gₙ(s) = π^(−s) Γ((n+s+ir)/2) Γ((n+s−ir)/2).

The right side is finite and nonzero sufficiently far left. Thus H has precisely the zero ladders −n−2j±ir there, doubled at r=0. This fixes r but **does not fix n**. Shifting by four only removes finitely many initial rungs.

Assume n≥m. With r now common, the gamma recurrence gives

    D(s) = Gₙ(s)/Gₘ(s)
         = ∏_{j=0}^{(n−m)/2−1} ((s+m+2j)²+r²)/4.

Let Q(s)=Pₙ(s)/Pₘ(s). Dividing the two reflection laws and using equality of the deleted functions at both signs gives

    D(s)/D(2−s) = Q(s) P₋ₘ(2−s)/P₋ₙ(2−s) = Q(s)/Q(s−2).

Indeed P₋ₙ(2−s) equals Pₙ(s−2) times ∏ exp(2i n arg π)|π|^(2(s−2)). The phase product is one by split conjugate pairs, real inert representatives and multiples of four at 1+i. The same multiplier applies at m. These are meromorphic identities, so isolated zeros in a division cause no problem.

For real s→+∞ the right side is 1+O(exp(−c s)) for some c>0. The left is rational. A rational function approaching one exponentially must be identically one, by its leading nonzero term after subtracting one. But for s>1 each factor in D(s) exceeds its reflected factor by (m+2j+1)(s−1). Hence the product can agree identically only if empty. This recovers n=m. Now Q is two-periodic and tends to one on rightward translates, so Q=1. The undeleted coefficients agree. At split primes the sine and cosine are nonzero because π and its conjugate are nonassociate and their ratio cannot be a Gaussian root of unity. Thus the two real traces are recovered. Inert and ramified primes have one representative each. The Hecke recurrence and normalized Fourier expansion recover the form.

Consequently any distinct atoms must differ at a rational **prime power** outside each finite ban. Otherwise multiplicativity gives equality of the deleted series just ruled out. Different orders need not first disagree on the prime itself. Use one such power per rival at distinct fresh underlying rational primes in the [elimination and disjoint rank proof](../picard_mixture/LAW.md#step-3-a-finite-certificate-against-any-fixed-finite-list). Each target can be isolated by a product of at most K−1 such difference operators against K−1 rivals. Two disjoint full rank evaluation families follow by banning the first family's primes before constructing the second. This proves both assertions.

## Counterexamples and the finite instrument

* Simultaneously reflecting a form and negating its angular order preserves every coefficient. Sign requires a convention. At zero order reflection partners already agree. Neither ambiguity is removed by taking more readings of the same kind.
* For split p write z=exp(−inθ)=c+is and b(p)=a z+d z̄ for real traces a,d. Each nonzero candidate order can formally fit arbitrary complex prime data by taking a,d = Re b/(2c) ± Im b/(2s). This also fits all coprime products across those primes. Such formal traces can violate Hecke norm bounds and need not extend to global forms.
* The square breaks that freedom selectively. The three terms at p² are (a²−1)z², ad and (d²−1)z̄². Therefore

      b(p²) = b(p)² − ad − 2 Re(z²).

  Once b(p) is fixed, only the real part tests the order for a given atom. The imaginary part is fixed even in a real-weight mixture of resolved atoms. With complex weights this last inference fails. One square need not separate every order. No uniform finite cost for unrestricted identification follows.

[Lean](Angular.lean) and [FormalGen](kernel.json) verify the real and imaginary square identities and the reflected polynomial difference. The analytic argument, spectral enclosures and experiment are outside that check. The link to [The Final Polytope](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) is a specific extension obstruction. A finite Euler correction becomes exponentially small to the right. Changing angular order leaves a rational correction that cannot decay that fast.

Carrier: software_orbit
Geometry: disjoint prime observations and the conjugation involution
Tape-native loop: certify another energy, infer labels from odd norms, choose a withheld challenge, check spatial directions
Repro: bash replay.sh
Hardware dependency: none
