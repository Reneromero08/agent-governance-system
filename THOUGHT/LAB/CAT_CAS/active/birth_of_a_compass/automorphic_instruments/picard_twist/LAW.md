# A Gaussian prime in the reflection of a wave

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access

Research-Gate: diagnostic mathematical argument, failure cases and numerical bounds.

## Three kinds of information

A local differential equation fixes the radial response. A global spatial symmetry specifies the position and angle of reflection. Prime weights describe which wave has that symmetry. Here the three statements can be separated exactly.

Let λ be an odd Gaussian prime up to units, N=|λ|² and φ=arg λ. Assume N≡1 mod 8. Write χ for the quadratic character of the residue field at λ, extended by zero. The unit condition makes χ(i)=1. Take the certified parent f in the [Hecke normalization](../picard_transport/TRANSPORT.md), with real coefficients cμ, c₁=1 and full Gaussian modular invariance. We use the horizontal coordinate convention exp(2πi Re(μz)). Conjugating the horizontal coordinate or multiplying it by a Gaussian unit is an allowed convention change with corresponding relabeling. Keep this convention throughout. See the [Gaussian domain and Fourier expansion of De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=19). Divide the unit sum by four and multiply the radial K by exp(πr/2).

**Exact prediction.** With the Mellin normalization below, the complex fourth harmonic of the twisted wave satisfies

    J₄(−3) / conjugate(J₄(5)) = conjugate(λ)⁸.

For λ=4+i this distinguishes the conjugate ideal even though both have norm 17. The formula is a consequence of the specified arithmetic model. The experiments here evaluate the real Mellin ratio and the fourth harmonic on finite circles, separately. They do not numerically evaluate this last complex Mellin ratio.

## Constructing the wave by translations

Set e(w)=exp(2πi Re w). The additive sum g=Σ_b χ(b)e(b/λ) uses one representative per residue. The additive character is nontrivial because one of 1/λ and i/λ has nonintegral real part. Changing b to −b shows g is real. Expanding |g|² over pairs of nonzero residues b=at and t gives inner sum N−1 at a=1 and −1 elsewhere, whence |g|²=N. Define

    fχ(z,y) = g⁻¹ Σ_b χ(b) f(z+b/λ,y).

On frequency μ this multiplies cμ by χ(μ), by changing variable b↦μb for a unit residue and summing χ for the zero residue. This is an actual quadratic twist. The corresponding Euler product has factors

    (1 − cπ χ(π) wπ + χ(π)² wπ²)⁻¹,
    wπ = exp(−ih arg π) |π|^(−s).

At the prime ideal (λ) the entire factor is one. A vanishing trace at an ordinary prime would still leave the quadratic term. The mode expansion and cusp decay at infinity are inherited. This construction uses a linear combination of translated eigenfunctions with a common subgroup of finite index. For example matrices congruent to the identity modulo λ² stay integral after conjugation by each translation. Decay at rational cusps follows from the parent because translations take rational cusps to rational cusps and change cusp coordinates by a fixed dilation, translation and rotation after reduction. We do not require a minimal-level or newform assertion.

### Reflection location

Let T_w denote translation by w and W the action of the matrix with rows (0,−1/λ) and (λ,0). For every nonzero residue b choose v such that bv≡−1 modulo λ. Then

    T_(b/λ) W = [ b   (−1−bv)/λ ] T_(v/λ).
                 [ λ       −v    ]

The middle matrix is integral with determinant one. As b runs through the nonzero residues so does v, preserving χ. Thus fχ(WP)=fχ(P). In the upper half-space model W sends

    (z,y) ↦ (−conjugate(z)/(λ²(|z|²+y²)), y/(N(|z|²+y²))).

In log height u on the axis the reflected point is −log N−u. The fixed height is **1/√N**. The location depends on the norm and is identical for conjugate primes.

### Reflection angle

Write A_h(y,R) for the average of fχ(R exp(it),y) exp(iht) over a period. The field is real by pairing opposite modes. The reflected circle has both y and R divided by N(y²+R²). Call its coefficient B_h. Substituting the reflected angle π−2φ−t gives for h divisible by four

    B_h = exp(−2ihφ) conjugate(A_h).
    A_h B_h = |A_h|² exp(−2ihφ).

This is exact at finite radius. For h=0 there is no phase. For h=4 and nonzero A₄, the sign of Im(A₄ B₄) distinguishes the two nonassociate primes of a split norm. In integers it is the sign of

    Im((a−ib)⁸) = −8ab(a²−b²)(a⁴−6a²b²+b⁴),     λ=a+ib.

More generally a real phase at any positive integer h would make λ/conjugate(λ) a root of unity. The only roots of unity in the Gaussian field are the four units, impossible for nonassociate conjugates. Doubling the harmonic still separates them if the new amplitude is nonzero. For inert rational primes the direction is already unique. An unknown independent rotation of one angular reference multiplies the statistic by an arbitrary unit complex number. The sign no longer identifies the direction in that model. We make no impossibility claim about all other features of the unregistered curves.

### Mellin consequence

Take the coefficient of the highest horizontal angular harmonic at degree h by sending R/y to zero at fixed y. The transformation preserves R/y. Dividing by the common power and the real Fourier derivative constant gives, with ρ=|μ| and one representative per unit orbit,

    F_h(u) = y^(h+1) Σ cμ χ(μ) conjugate(μ)^h K*(2πρy),
    J_h(s) = ∫ exp((s−1)u) F_h(u) du,
    J_h(1−D) = N^D exp(−2ihφ) conjugate(J_h(1+D))    for real D.

The rapid decay at both ends follows from the spatial symmetry. The [previous radial proof](../picard_completion/LAW.md) gives J_h=H_h L_h, with H_h independent of λ and H_h(s+2)/H_h(s)=((s+h)²+r²)/(4π²). The entire radial shift test therefore has identical answers for all twists. The reflected moment relation contains information erased by that quotient.

At h=0,D=20 the ratio is N²⁰. At h=4,D=4 it is N⁴ exp(−8iφ)=conjugate(λ)⁸. The right-side value at 5 is nonzero. The gamma pair is finite and nonzero and each Euler root has modulus at most √q for prime norm q. At 5 the sum of absolute log costs converges by comparison with Σ q^(−2) over Gaussian primes, since at most √q unit orbits occur at a given norm. The same argument applies at 21, where the real value is positive by the unit term and the coefficient bound. More generally D=h gives conjugate(λ)^(2h) for h=4,8,… . The eighth power determines λ up to units because two nonzero Gaussian numbers with equal eighth powers have quotient a Gaussian root of unity. These are identities for the specified family, not a characterization among arbitrary waves.

## Local sign versus direction

For split N, the two residue maps send i to opposite square roots t of −1 modulo N. Their values on x+iy have product x²+y². Consequently a probe of norm m coprime to N distinguishes the two quadratic signs exactly when the ordinary Legendre symbol (m/N) is −1. The measured parent coefficient must also exclude zero to infer the sign from the corresponding trace. For an inert prime p, the quadratic sign in the field of p² elements is the ordinary quadratic character of the norm modulo p.

A **finite fixed list** of Gaussian probe primes cannot settle every split norm, even if N is given. Take a rational prime N≡1 modulo eight times the product of their norms, larger than them all. There are infinitely many by [Dirichlet's theorem](https://ocw.mit.edu/courses/18-785-number-theory-i-fall-2021/mit18_785f21_lec18.pdf#page=7). By [quadratic reciprocity](https://math.mit.edu/classes/18.782/2013fa/LectureNotes3.pdf) and the supplementary rule at two, every listed norm is a square modulo N. All those signs coincide for the two conjugate choices. This also defeats finite-depth local-sign trees with a fixed finite union of addresses. A policy reading unbounded N before choosing a new address is outside that statement.

Conversely for any finite set of split norms one can choose a rational prime m≡1 modulo four and simultaneously nonsquare modulo each of them by the Chinese remainder theorem and Dirichlet. Either Gaussian prime of norm m then separates all conjugate pairs at the character level. This does not guarantee a nonzero measured trace. It explains why a single fixed prime can win a small benchmark.

## Numerical charges

[Spatial recorder](space.py) · [Circle recorder](ring.py) · [Gas forecast](forecast.py) · [Grade](grade.py)

The [growth bound](../picard_transport/TRANSPORT.md) is |cμ|≤√2ρ². The fourth and fifth window [radial estimates](../picard_completion/LAW.md) also apply at the sixth center with r within 10⁻¹⁰ and below 65. We use the original shifted derivative bounds. The new costs follow.

1. **Unobserved middle.** Modular reduction by nearest Gaussian translations and inversion gives parent height y≥1/√2. Indeed each inversion inside the sphere increases the height and only finitely many denominator pairs give height above its initial value. On shell j≤ρ<j+1 the total absolute coefficients are ≤3(j+1)⁴. Shift the K contour by π/2−0.05. Its scaled modulus is bounded by 28 exp(−0.30ρy)√(π/(0.60ρy)). Using √y exp(−0.15 y)≤2 gives the uniform field bound 3·28·3·2 Σ (j+1)⁴ exp(−0.1j)<10¹⁰. The twist costs at most √N times this bound by the translation sum. Charge every unused node individually.
2. **Two moments.** On the mesh j/64 from −10 to 10, directly sum the high points with y≥1. For y≤1/N, reduce each translated point by the integral matrix above and evaluate at its transformed translate v/λ at height 1/(Ny). Both moments use their own powers of the original height. There is no centering of the mesh or division of one observed moment to obtain the other. The reduction uses exactly the group identity underlying reflection. It is not independent evidence that the identity holds. The radius-22 remainder uses the [shell estimate](../picard_completion/LAW.md) at h=0. Values between those two regions are enclosed by the previous supremum.
3. **Integration.** For the positive moment on the strip |Im u|≤0.6, the integrated edge bound is B=2·10⁴⁶ √(π·20!·19!/2)/(2π cos(0.6))²¹ by the radial estimate at real argument 21. For the negative one multiply by N²⁰ by reflection. The trapezoid error is at most 2B/(exp(2π·0.6·64)−1) with that same multiplier when appropriate. Beyond either mesh end the high or reduced height Y exceeds 190 since exp(10)/113>190. The shell estimate there gives |F₀|≤10⁵⁰ Y exp(−6Y) by a geometric series starting at shell one. The two ends thus cost at most twice 10⁵⁰·190²⁰ exp(−1140)/5 for the positive moment, and at most N²⁰ times this for the negative one. All logs are rounded outward after these charges.
4. **Finite circles.** On each lower circle reduce the parent coordinates separately by Euclidean words for b/λ. The bottom row is a unit multiple of (λ,−b), so every reduced height is exactly eight. The points on that plane trace circles of radius 1/4 up to angular reversal and a constant rotation. No predicted angle or measured upper amplitude is passed to the lower evaluation. For radius of frequency ρ≥4 bound the base tail by 3·8·5⁴·10⁴⁶ exp(−192)/(1−(6/5)⁴ exp(−48)). The finite lower frequencies have a strip of angular width one with modulus bounded by the absolute amplitude sum times exp(2π·4·R sinh(1)+4), including the harmonic. Fourier coefficient decay charges twice this divided by exp(48)−1. Multiply both errors by √N. The saved curves contain truncated samples. The coefficient boxes include both charges.
5. **Gas.** Apply the [previous Euler majorants](../picard_raw/LAW.md) through norm 484 to the Fourier prediction. Omitting a factor and changing signs preserve the absolute bound. Grading reconstructs all signs independently via additive translation sums. The explicit local product includes all powers and the earlier log bound for omitted primes. The two expressions for the parent branch split are inherited from the Hecke construction.

[Lean](Phase.lean) and [FormalGen](kernel.json) cover the eighth-power imaginary polynomial, product sign and norm identities, and conjugate residue product. No analytic, spectral or finite-field theorem is claimed as kernel-verified.

Carrier: software_orbit
Geometry: radial Mellin shift and the location of reflection on the log-height line
Tape-native loop: infer the norm, challenge the conjugate alternatives, grade withheld gas values
Repro: bash replay.sh
Hardware dependency: none
