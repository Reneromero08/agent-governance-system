# What forces the gas to be one wave?

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B witness.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theory and a constructive obstruction using Gaussian Hecke characters
OFF-FRAME: a finite observation map on Euler data, no spectral search

Research-Gate: diagnostic mathematical counterexample and theory. No optimization, new band, or numbered study.

**Decision. Pause finite moment searches as a way to certify global compatibility.** An observer can be right about every sampled value, including complex phase, and still be wrong about whether the gas obeys reflection. The global equation itself has teeth. With the completion held fixed, even one nonzero paired angular channel forbids every nontrivial change to finitely many local factors. Those statements have different quantifiers.

| Information retained | What follows in the model below |
|---|---|
| A finite prefix and finite complex samples, even with finitely many derivatives in the stated domain | A locally admissible impostor can reproduce them exactly. |
| Magnitudes at the two reflected arguments on the critical line | Equality follows already from real coefficients and conjugation. |
| A single nonzero angular pair satisfying reflection as a meromorphic identity | Uniqueness against **finite changes** of a given Euler system. |
| All angular identities, common Fourier data and analytic bounds | The spatial inversion law follows by Mellin inversion and the eigenfunction equation. |
| Two genuine automorphic competitors, or unbounded changes at infinitely many places | The finite-change argument alone gives no test of their equality. |

## What the lab had and what it still needs

[The Final Polytope](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) asks which local descriptions have a joint continuation. [The Geometry of Knowability](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Geometry%20of%20Knowability.md) gives a test. If two worlds can produce the same record but have different answers, the record does not settle the question. [Semiotic Wave Mechanics](file:///home/reneshizzle/Documents/Shizzle/CCC/%E2%99%A5%20Formula/Updates/%E2%99%A5%20Semiotic%20Wave%20Mechanics.md) emphasizes the phase lost by an intensity sensor. Here those ideas distinguish three objects. The record is what the observer kept. The admissible worlds depend on which global laws are assumed. The target is whether reflection itself holds.

* [270](../one_digit/STUDY270.md) already derived an odd angular identity from spatial inversion. [273](../one_digit/STUDY273.md) used the prime operators and a coherent determinant. These are consequences of geometry supplied to the observer.
* [301](../picard_tail301/STUDY301.md) was the decisive global step. Assuming a nonzero odd wave, inversion and the stated bounds, it controlled **every** unmeasured coefficient at once and excluded all 48 sign alternatives. It bounded the dimension at each fixed spectral parameter by one. Empty windows still pass. Existence is the missing half.
* [302](../picard_gas302/STUDY302.md) recovered 108 withheld terms using a supplied grammar. The direct two-branch answer tied. The gas readings came from a spatial model. [305](../picard_phase305/STUDY305.md) used a supplied Hecke dictionary. It distinguished two proposed supports at 17 of 18 levels. Neither result establishes global existence.
* The AGS graph surfaced [KBQA's equal-record example](../../../../../_refactor/handoffs/KBQA-20261220071112.md). Its extra measurement used a known length. Here a forged Euler product can move the discrepancy beyond any specified finite prefix. The [305 handoff](../../../../../_refactor/handoffs/PRIMONSWARM-20261222062137.md) motivates keeping association, order and precision separate. Even exact precision leaves the obstruction below.

## Set-up and relation to known mathematics

Follow [De Clerck, Hartnoll and Yang, equations 73–95 and Appendix A](https://arxiv.org/pdf/2507.08788#page=17). Take one Hecke branch over the Gaussian integers, real prime traces cπ, unit invariance, determinant one. Each prime ideal occurs once, including each split conjugate. Write rπ=|π|=√Nπ and θπ=arg π modulo π/2. For n divisible by four, suppress the common unit factor. Set

    zπ,n(s) = exp(−inθπ) rπ^(−s)
    D(c,z) = 1 − cz + z²
    L_n(s) = product over π of 1/D(cπ,zπ,n(s))
    Ξ_n(s) = G_n(s) L_n(s),       Ξ_n(s) = Ξ_−n(2−s).

The product is taken first in a right half-plane of absolute convergence. Elsewhere we discuss meromorphic continuation. G includes the Archimedean data and is unchanged between systems. For a Picard cusp eigenvalue 1+τ², it is proportional to π^(−s) Γ((s+|n|+iτ)/2) Γ((s+|n|−iτ)/2). The odd wave uses a difference of two branches. Its own series need not factor. Every product argument here concerns the individual branches.

This is in the territory of [strong multiplicity one](https://arxiv.org/abs/math/0210299) and [converse theorems](https://www.math.toronto.edu/arthur/pdf/arthur-the-work-of-robert-langlands.pdf#page=51). The derivations below specify the local model and the exact observer. No claim of priority, general Langlands equivalence, or new black-hole physics.

## One identity rules out any finite repair

Suppose a second real trace system differs at a finite set S. For both angular signs define the meromorphic multiplier

    R_n(s) = L'_n(s)/L_n(s) = ∏_{π in S} D(cπ,zπ,n(s))/D(c'π,zπ,n(s)).

Here the prime on L denotes a competitor. The finite ratio is valid after continuation. If both satisfy the same reflection law then R_n(s)=R_−n(2−s). But zπ,−n(2−s)=1/zπ,n(s−2). Since D(c,1/z)=D(c,z)/z², the same ratio also gives

    R_−n(2−s)=R_n(s−2), hence R_n(s)=R_n(s−2).

Translate a regular point by positive even integers. Each factor tends to 1. Thus R_n is identically 1. Cancellation of meromorphic functions does not require dividing pointwise at zeros.

Take the smallest changed norm and compare the leading term as real s tends to +∞. One prime at that norm gives a nonzero multiple of its change. At a split norm there are two real changes a,b contributing a exp(−inθ)+b exp(inθ). For nonzero n neither sin(nθ) nor cos(nθ) vanishes. Otherwise π/conjugate(π) is a root of unity in Q(i), hence a unit, which contradicts splitting into distinct prime ideals. Real and imaginary parts force a=b=0. This proves the claim. The zero-angle counterexample is swapping unequal traces on a split pair. The entire radial product stays fixed. No finite product manipulation of this kind is justified for arbitrary infinite changes.

**Critical-line falsifier.** For the standard real completion, Ξ_−n(1−it) is the complex conjugate of Ξ_n(1+it), with or without reflection. Matching their magnitudes tests nothing about that identity. Reflection requires reality of the completed branch on this line. A nonzero imaginary part away from singularities refutes it. Exact reality on an interval suffices by analytic continuation. The ratio R obeys the same conjugacy. A finite set of perfect phase checks still has the next problem.


## Why finite answers cannot certify this law

Here is a more general obstruction than the ten-place certificate below. Assume cπ=O(rπ^β) with β≥0. Permit arbitrarily small independent real changes at any sufficiently large finite set of split prime ideals. These are candidates for testing the global law. They are not assumed to be automorphic. A strict bound with room around the chosen coordinates suffices. The explicit example keeps all |cπ|≤2. The general argument does not require that conjectural bound on Picard forms. For a unitary cuspidal GL₂ realization in the standard unramified normalization, the exponent 7/64 in [Blomer–Brumley, Theorem 1](https://annals.math.princeton.edu/wp-content/uploads/annals-v174-n1-p18-p.pdf) corresponds to β=7/32 in radius units because Nπ=rπ². Alternatively take the growth hypothesis directly.

Fix a finite prefix and finitely many probes (n,s) with Re s>β and any finite derivative orders. Assume the baseline is regular at the probes, with meromorphic continuation there. **There are nonzero finite changes outside the prefix that keep all these answers exactly.** One may include reflected points if they too lie in the domain. The critical line is included for β<1. Negative real parts below −β can be handled by reciprocating the multiplier, R_n(s)=R_−n(−s), without using the functional equation. The strip |Re s|≤β is outside this assertion.

1. Require log R_n and its derivatives through the largest requested order at each point to vanish. Use the local log near multiplier 1. This is sufficient even for samples at zeros. Remove redundant conjugate rows (n,s) ↔ (−n,conjugate(s)). At a fixed point of this involution keep only the real component. Let m be the remaining number of real equations.
2. With x=log rπ, the Jacobian column for one edited trace is given by the real and imaginary parts of the derivatives of z/D(cπ,z). At derivative order j these equal the corresponding parts of

       (−x)^j exp(−sx−inθπ) + O((1+x)^j exp(−(2 Re s−β)x)).

   This follows by expanding the denominator near 1 at large radii. It is a derivative of the **finite multiplier**, with no differentiated infinite product in the strip.
3. These columns span all m rows arbitrarily far out. Suppose a real linear combination annihilates every sufficiently large column. Among terms with nonzero coefficients take smallest σ=Re s and then largest derivative order j at that σ. Multiply by exp(σx)/x^j. This leaves a real trigonometric polynomial P(x,θ) with frequencies (Im s,n), plus a term tending uniformly to zero. Its leading coefficients cannot cancel identically because the conjugate duplicates were removed.
4. [Hecke equidistribution in fixed angular sectors, as recalled by Huang, Liu and Rudnick, (1.1)](https://www.math.tau.ac.il/~rudnick/papers/aa190331-23-7.pdf) gives split prime angles in every fixed sector in sufficiently large fixed-ratio annuli. For the thinner fixed-ratio version used here, sum the dyadic asymptotic downwards to get the cumulative sector count asymptotic to a constant times X/log X, then subtract at X and λX for any fixed λ>1. Inert primes contribute only O(√X). Thus for every fixed mesh in log radius and angle, all sufficiently distant boxes contain a prime. Bounded derivatives of P imply P tends to zero uniformly as x tends to infinity. Its mean square over the angle period and long x intervals must then be zero, contradicting orthogonality of distinct frequencies.
5. Choose m independent far-away columns plus one more distinct prime. The real implicit function theorem solves all m equations exactly as the last trace varies near zero change. All other local coefficients are filled by the usual prime-power recurrence and multiplicativity. If a specific large prime is to vary, reserve it first and take all the compensators still farther out. The argument supplies no useful lower bound for the permitted size of change. By the finite-change proof, at least one unsampled place in the functional identity fails for every nonzero edit.

This also defeats a deterministic adaptive procedure that stops after finitely many such probes on the true input. Freeze its actual questions and all individual coefficients it opened. Choose the prefix beyond those coefficients. The alternative gives identical replies, so by induction it is asked the same questions. The argument is about exact acceptance of a universal identity. It leaves room for probabilistic falsification, distributional inference, a promised finite catalog, or an oracle for a global bound. It does not give one alternative working for all random seeds. The competitor may acquire poles elsewhere and cannot be presumed to satisfy a global entireness promise.

## A checkable infinite example

Use the elementary angular Hecke characters of Q(i). Let cπ=2 cos(4θπ) and Ξ_k^H be the completed ideal character series for exp(4ikθ). [Huang, Liu and Rudnick, (2.1)](https://www.math.tau.ac.il/~rudnick/papers/aa190331-23-7.pdf) gives the completion and reflection for nonzero k. For n=0,±8 the baseline is the product

    Ξ^H_(1−n/4)(s/2) Ξ^H_(−1−n/4)(s/2).

Neither index vanishes. Opposite characters have equal series by conjugating ideals. The baseline satisfies the paired reflection exactly. This is a reducible product of two genuine infinite Hecke series, with their own gamma factors. It is **not** a numerical Picard cusp eigenstate. At values with removable gamma singularities use the completed continuation.

The [rational certificate](witness.py) and [record](witness.json) give ten distinct split primes, the smallest of norm 51,517. Change one ideal at each, leaving conjugates unchanged. Every coefficient through norm 50,000 agrees, as does every local Hecke rule. Write x for the ten additive changes, and P_n=1/R_n for the product of the new denominators divided by the old. Then

    P_n(s)=∏(1−x_j a_j),    a_j=1/(z_j+1/z_j−c_j).

For s=2k and n=0 or 8 the real and imaginary components are rational. For k=1,2,3 collect the real radial value and both parts of the angular value of 50000^k(P_n(2k)−1). Append the radial row with k=4. This ten-vector F has rational derivative M at zero. Set the first nine target entries to zero and the last to 1/4194304. Real conjugation gives n=−8 for free. Reciprocity gives the matching negative points.

| Check | Result |
|---|---|
| n=0,±8 at each of s=−4,−2,2,4,6 | All 15 completed values preserved exactly |
| n=0 at s=8 vs −6 | P₀(8)−1 = 1/26214400000000000000000000 while P₀(−6)=1 |
| n=0 at s=3 vs −1 | 2.69165 × 10⁻⁹ ≤ R₀(−1)−R₀(3) ≤ 2.69172 × 10⁻⁹ |
| n=8 at 1+i vs n=−8 at 1−i | Absolute multiplier difference ≈5.01052 × 10⁻⁹ numerically. Magnitudes agree exactly. |

The baseline is nonzero at 3 and 8 by absolute convergence, so both radial mismatches violate the completed equation. At 1+i the numerical check concerns the multiplier, without a baseline nonvanishing claim.

**Existence versus decimal agreement.** The program verifies M⁻¹M=I and ‖M⁻¹‖∞≤2048 by fractions. On the closed sup ball ρ=1/1024 each trace stays inside (−2,2) at the ten places, and |a_j|≤2/50000^k. The map T(x)=x+M⁻¹(target−F(x)) sends zero within ρ/2. By the product rule the Lipschitz bound is

    q = 2048 × 20 × ((1+2ρ/50000)^9−1) < 1/4.

Thus T is a contraction into the ball. Its fixed point solves the equations exactly. The exact first iterate and the next step divided by 1−q enclose every edited coordinate within 2⁻⁴⁰ of the first iterate. Every interval excludes zero. Rational square-root brackets at positive s=1,3 then enclose the radial discrepancy above. The [100-digit cross-check](numerical.py) evaluates complex powers directly, using the certified inverse to iterate, and reproduces the 15 ratios to within 10⁻⁷². A single uncompensated change alone gives a detectable nonzero denominator difference at (0,2). [Decimal results](numerical.json) are approximations. The fixed point defines the witness.


## What would actually recover the spatial law?

Here is a conditional two-way calculation specific to the unit-invariant Gaussian Fourier model. It generalizes the axial argument of 270 to every angular index. It also locates exactly where extra information enters. This part uses the Picard gamma factors, separate from the illustrative product above.

Let f(z,y) have no constant term and a common Fourier expansion with polynomially bounded real coefficients cμ invariant under units, height factor y K_{iτ}(2π|μ|y) and horizontal phase exp(2πi Re(μz)). Take L summed over all nonzero Gaussian integers including the four associates. For n divisible by four put k=|n| and let H_n(y) be the leading coefficient of the nth angular component around the vertical axis,

    H_n(y) = lim_{u→0} u^(−k) ∫ f(yu exp(iφ),y) exp(inφ) dφ/(2π).

The Taylor expansion of the horizontal phase gives π^k y^(k+1)/k! times the sum of cμ |μ|^k exp(−in arg μ) K_{iτ}(2π|μ|y), since i^k=1. In a right half-plane the [Bessel Mellin integral](https://dlmf.nist.gov/10.43.E19) gives exactly

    ∫ H_n(y) y^(s−1) dy/y = Ξ_n(s)/(4 k!).

The generator I(z,y)=(−conjugate(z),y)/(|z|²+y²) preserves u, sends φ to π−φ, and sends y to 1/[y(1+u²)]. Taking the leading term gives H_n(y)=H_−n(1/y) for an invariant wave. Exponential decay at large height now gives rapid decay at small height. The Mellin transform obeys reflection. **This direction uses inversion.** Reversing it without importing a hidden assumption is essential.

Conversely suppose all these completed functions are entire, satisfy paired reflection and decay sufficiently on each closed vertical strip to justify Mellin inversion and shifting the line (rapid decay suffices). Reverse the contour argument to obtain H_n(y)=H_−n(1/y) for every n. The difference f−f∘I is a real analytic eigenfunction of the hyperbolic Laplacian, with vanishing leading coefficient in every angular mode. For a fixed n write that mode at ordinary horizontal radius t as a series in t^(k+2j) with coefficients b_j(y). The radial part of the horizontal Laplacian sends the next power to the current one with factor 4(j+1)(k+j+1). Thus

    4y²(j+1)(k+j+1)b_{j+1} = −[y² b_j'' − y b_j' + (1+τ²)b_j].

The leading coefficient is zero, so all coefficients vanish. Other angular indices vanish by unit symmetry. Analyticity propagates the equality from the axis neighborhood throughout connected upper half-space. This yields inversion, with translations supplied by the Fourier lattice. The argument uses a common eigenvalue and compatible coefficients at every order. It does not infer the analytic hypotheses from finitely many gas values. A reciprocal local factor gives the shift by two in the ratio argument. The inversion of a spatial wave gives the center and gamma factors. They are different pieces of information.

## Where to direct the Compass

The way past the obstruction is to constrain **all** unobserved freedom at once. The most consequential missing certificate in this lab is existence in a [301 window](../picard_tail301/STUDY301.md). A proof of occupancy there would turn a conditional sign into a constraint on an existing eigenmode. First check that a proposed wave belongs to the correct odd cuspidal subspace and operator domain. Then bound the global residual relative to its norm and compare the resulting spectral enclosure with that window. A small error on a finite collocation grid is insufficient. Even occupancy plus simplicity at fixed r does not show a window contains exactly one eigenvalue. No such occupancy computation is claimed here.

An independent arithmetic route would supply a uniform continuation or growth bound, or an independently justified restricted family of allowed completions. Blind tests must separate an identity **discovered** from values, an identity **assumed** to manufacture those values, and one **proved** using a separate global constraint. The counterexample applies to any finite adaptive point-query learner in the stated class, independent of its grammar. It cannot prevent a learner from proposing the right conjecture. It prevents that transcript alone from certifying it.

## Replay

Run in this directory with the repo Python environment. The first command needs only the standard library. The second uses mpmath 1.3.0. Both reject record drift. These checks verify the finite arithmetic underlying the constructive example. The analytic proofs above are written arguments, without a proof assistant. No new data fitting or numbered experiment was used.

    python -B -O -W error witness.py --check
    python -B -O -W error numerical.py --check

Carrier: software_orbit
Geometry: angular Euler multipliers and harmonic Taylor coefficients
Tape-native loop: evaluate from rational local factors and replay the stored certificate
Repro: python -B witness.py --check
Hardware dependency: none
