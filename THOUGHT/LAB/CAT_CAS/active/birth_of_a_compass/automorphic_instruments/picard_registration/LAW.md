# Orientation from two harmonics

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values

Research-Gate: diagnostic mathematical argument and retrospective certificate. No optimization.

## What is supplied by the arithmetic

Use the [Gaussian conventions, character construction and radial estimates](../picard_twist/LAW.md) with the seventh certified parent. For a product λ of distinct Gaussian primes with quadratic character trivial on units at each factor, write N=|λ|², χ the product of the characters and fχ the twisted wave. The translation proof extends by the Chinese remainder theorem. Write b as a sum of residues bᵢ times λ/λᵢ. The additive phases factor and the multiplicative weights acquire a constant sign from the complementary factors. That sign cancels in the Gauss normalization. The Gauss sum has absolute value √N. At every Fourier mode μ the multiplier is χ(μ), including zero if any local coordinate vanishes. The Euler factor is erased exactly at each divisor prime. The eigenvalue and radial equation stay fixed.

Writing s=|z|/y and θ=arg z, the same matrix identity holds for every invertible residue b with v=−1/b mod λ. The transformation preserves s and sends

    y ↦ Y = 1 / [N y (1+s²)]
    θ ↦ δ − θ,     δ = π − 2 arg λ  (mod π/2).

This identity is known to the source. The reader receives a family of possible height laws, equal-s pairing, circles, a shared calibrated angle and both possibilities for angular handedness. It has to infer which law and parameters. The data alone do not force a unique extension into an unrestricted class of functions.

## Which ambiguities are structural?

At fixed s and Y write Zₘ for the angular average of the real wave times exp(−imθ). Only multiples of four can survive. Let z=Z₄, w=Z₈. A shift multiplies these coefficients by u and u² for |u|=1. A reflection also conjugates them. Therefore

    J = Im(w conjugate(z)²)

is unchanged by every rotation and changes sign under every reflection. This is one signed component of the [bispectrum](https://arxiv.org/abs/1705.00641). The application here is to two Picard patches. It requires a shared amplitude sign. [Lean](Orientation.lean) verifies the polynomial identities for direct transport, conjugation and a mirror stabilizer, with [FormalGen](kernel.json) checking the locked statements. It does not verify the spectral argument or interval code.

One nonzero harmonic can always be aligned with its mirror by a rotation. For the pair (z,w) the converse obstruction is complete. If z≠0, the only possible unit multiplier taking conjugate(z) to z is u=z/conjugate(z). The equality u² conjugate(w)=w is precisely J=0. If z=0, align w alone. A zero J tells us nothing decisive about higher harmonics. A circle with a fourth cosine and an eighth sine of nonzero amplitude has nonzero J. Dropping the sine removes this witness even if it changes the wave by less than a chosen tolerance.

There is a quantitative obstruction. Let F be a profile and G any rotation of its mirror, with coefficients z',w'. The two J values differ by 2|J| in absolute value. Factoring the difference of the two products gives

    2|J| ≤ |z|² |w−w'| + 2|z| |w| |z−z'|.

Cauchy–Schwarz and the positive and negative Fourier modes in Parseval then give

    RMS(F−G) ≥ 2√2 |J| / √(|z|⁴ + 4|z|² |w|²)     if J≠0.

This lower bound is simultaneous over the whole rotation group. [margin.py](margin.py) applies it to the upper profiles only. It says how far the true reflected profile must be from any rotation under exact registration. It supplies no estimate of the height-law error.

## How the angular observation specifies the ideal

For a reflected pair write Z₄' for the lower coefficient. Then

    conjugate(Z₄' / conjugate(Z₄)) = exp(4iδ) = conjugate(λ)⁸ / N⁴.

For a fixed N the right-hand side identifies the generator up to units. Two possible generators would have quotient in the Gaussian rationals with eighth power one. The four primitive eighth roots have irrational real part. The others are units. More quantitatively, for distinct candidates the distance between phases is at least 1/N⁴ by the integral numerator. This coarse guarantee deteriorates with scale. Angular transport alone cannot separate a generator from a rational multiple. Separately unknown angle origins on the two patches can absorb the offset completely. The sign of J survives independent changes of origin.

## Numerical bounds

The [parent coefficient bound](../picard_transport/TRANSPORT.md) gives |cμ|≤√2 |μ|². The [radial kernel](../picard_completion/field.py) encloses the K function scaled by exp(πr/2) for the 10⁻¹⁰ interval around the seventh center. For radius cutoff k and upper height H, summing the unshifted exponential bound over shells gives

    3 H (k+1)⁴ 10⁴⁶ exp(−6 k H) / (1−((k+2)/(k+1))⁴ exp(−6H)).

Opening readings use k=2. This keeps only norms 1 and 2, both mirror symmetric in the upper patch. All asymmetry is charged to the omitted tail. The exact deep wave need not be symmetric. The middle heights use k=9. The sender reduces the translate at b=1 by Euclidean steps, undoes its residual translation, and uses the equivalent twisted expansion. A unit rotation after reduction leaves the wave unchanged. Checks at two opening points per case, the active reply and the first test angle instead reduce every nonzero-weight residue independently and divide the total by the Gauss sum. Those last two readings use the literal total. All checks require interval overlap. Scalar boxes have denominator 10⁵⁰ and the reader receives float midpoints only.

For the follow-up sign check, compare the fresh circles at H=3.75 and s=0.1. For the lower command y as a decimal the equivalent height is 100/(101Ny). Conditional on the inferred N, charge the difference to 3.75 without using any inferred angle. With 3.74≤H≤3.76 and b=2π|μ|, shift the scaled K integral by π/2−a. For t=3.74 b sin(a)>1, both the kernel and its argument derivative are bounded by

    exp(66a−t) √(π / (2(t−1))).

Indeed the derivative costs at most cosh(v)≤exp(v²/2), while the exponential contributes at most exp(−t(1+v²/2)). In differentiating H times the radial kernel and the plane wave, charge the additional factor 1+4b(1+s). Use the smallest certified bound per mode. The tail enters twice. On angular strip edges at imaginary displacement 1.4, each retained mode grows by at most exp(2π·9·0.376·sinh(1.4)). The sampling error for m=4,8 is bounded by twice the resulting amplitude bound times exp(8·1.4)/(exp(64·1.4)−1), by summing the Fourier aliases on both sides. The 16 points repeat by quarter-turn symmetry, with the lower grid shifted by a third of one sample. [invariant.py](invariant.py) charges all these errors before testing signs. The reported fee excludes the separate raw scalar uncertainties. The final intervals are deliberately allowed to cross zero.

Use the [prior absolute Dirichlet and Euler bounds](../picard_raw/source.py) at 7+3i since |χ|≤1. Primes beyond norm 484 are included in the remainders. Testing their erasure separately by additive sums does not measure their small individual contributions in this gas value.

Carrier: software_orbit
Geometry: registration of two cusp patches under unknown radial and angular transport
Tape-native loop: infer map, challenge its ambiguity, freeze transport, identify Euler factors, check witnesses
Repro: bash replay.sh
Hardware dependency: none
