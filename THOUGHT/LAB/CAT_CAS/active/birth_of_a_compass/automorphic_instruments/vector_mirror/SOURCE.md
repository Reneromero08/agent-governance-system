# Why the inferred equation holds on the infinite functions

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior

Research-Gate: diagnostic existence proof and independent quadrature. No optimization.

## Two lattices with a genuine ideal-class distinction

Use (c,p,h)=(4,5,1) or (6,7,2), D=8c−1, ω=(1+i√D)/2. Let

    z = (2x+ωy)/√2,   Q(x,y) = |z|² = 2x²+xy+cy².

The lattice is the ideal (2,ω) scaled by 1/√2. It has area V=√D/2. The ideal has norm 2 and is nonprincipal. Indeed the norm in the full ring is (a+b/2)²+D b²/4, which cannot be 2. In particular neither source is a class-one angular example. For context see the [ideal class construction](../blind_classes/PROOF.md) and [harmonic theta series](https://www.math.mcgill.ca/goren/GS/Thetas.pdf#page=11).

For each residue r in (ℤ/p)² take f_r(Y) to be the sum of z^(2h) exp(−2πYQ) over lattice points with (x,y) congruent to r. The zero term vanishes. Here Re Y>0. Even degree gives f_r=f_{−r}. Take one coordinate F_[r]=√w_r f_r per orbit with w_0=1 and w_r=2 otherwise. This is the orthonormal coordinate system for the even subspace. It has (p²+1)/2 dimensions. All channels use one common secret permutation per system.

## Reflection from Poisson summation

The Fourier kernel is exp(−2πi x·ξ). Differentiating the planar Gaussian transform gives the transform of z^(2h) exp(−πt|z|²) as (−1)^h t^(−1−2h) ξ^(2h) exp(−π|ξ|²/t) in complex coordinates. The dual of p times the lattice is i times the original lattice divided by pV. This follows by taking dot products with the two basis vectors. The rotation by i supplies a second (−1)^h. Translation by the chosen residue contributes the determinant pairing modulo p, with an inconsequential sign on even functions. Applying Poisson summation on that coset at t=2Y yields

    N = p²D,   k=2h+1,
    M[r,s] = √(w_r w_s) cos(2π det(r,s)/p) / p,
    F(Y) = (√N Y)^(−k) M F(1/(NY)).

Indeed the scale factor is (p² V)⁻¹ (2Y)^(−k) (pV)^(−2h)=(√N Y)^(−k)/p. The full finite Fourier matrix for the alternating pairing squares to identity by character orthogonality. On the even subspace its real form M is symmetric and orthogonal. The equality extends throughout the right half-plane by absolute local convergence. Imaginary translation by i/p gives the diagonal factor exp(−2πi Q(r)/p) because Q has integer coefficients.

Write a(n) for the vector of coefficients grouped by norm. Define the ordinary Dirichlet series L(s)=Σ a(n)n^(−s) first at Re s>h+2. Exponential decay at infinity and the proved reflection at zero imply

    G(s) = ∫₀^∞ (√N Y)^s F(Y) dY/Y = (√N/(2π))^s Γ(s) L(s),
    G(k−s) = M G(s).

Thus the completed vector is entire. The raw prediction at k−s multiplies M L(s) by (√N/(2π))^(2s−k) Γ(s)/Γ(k−s). Critical real part k/2 here uses the unitarily unshifted series. These residue components need not be normalized eigenforms or have individual Euler products. A claim about a particular black hole, a primitive conductor or a new Picard eigenvalue would go beyond this experiment.

## Three summation routes

For any component, |a(n)|≤16n^(h+1). Indeed |y|≤√(8n/D), at most two x solve the norm equation for each y, and orbit normalization costs at most √2. The bound also works for any subset of a shell. At real decay rate α=2π Re Y, a cut at m leaves error at most

    16 (m+1)^(h+1) exp(−α(m+1))/(1−ρ),
    ρ=exp(−α) ((m+2)/(m+1))^(h+1)<1.

* [lattice.py](lattice.py) groups exact integer coefficients by shell using one representative of each pair of opposite vectors. The sender checks that tail plus rounding lies inside every declared error. The pilot uses m=1360, fitting pairs 10800, and the last input bank 3200.
* [audit.py](audit.py) enumerates both signs in a bounding ellipse in coordinates A=4x+y, B=y. It evaluates each exponential separately at the hidden reflected points through 6500. At the far right test it computes the Dirichlet series through 2048. The missing norm tail there is bounded by 16/(v 2048^v), v=Re s−h−2>0.
* [direct.py](direct.py) never folds the spatial integral. The exponent separates because 8Q=A²+D B². For a given orbit representative take the four possible B modulo 4p and the corresponding A=4x+B modulo 4p. Combine the two one-dimensional Gaussian tables by expanding (A+i√D B)^(2h). The box |A|≤√(8m), |B|≤√(8m/D) includes every norm ≤m. It uses m=max(10,ceil(170/α)) and charges the same tail for omitted terms.

## Why the integral check is independent of the reflection values

The mesh uses raw log Y from −11 to 4 at step 1/24. Neither the nodes nor the integrand evaluates a reflected sample or mixes the channels. Only the tail proof uses the Poisson decay bound. [cross.py](cross.py) receives the right answers and inferred operator before the left integrals are evaluated. It has no sample access to the left bank.

To bound the integral work in centered units u=log(√N Y). This is just a translation of an infinite trapezoidal mesh. Our test arguments on either side have |Im s|≤1.25, with Re s and k−Re s at most 8.5. On |Im u|≤1 reflect the negative half only in the estimate. Write Z=exp(|Re u|)≥1. Since 2π/√N>0.13 and 0.13 cos(1)>0.06, a positive-side summand is bounded by 16 exp(2) n³ Z⁹ exp(−0.06 n Z). The reflected half costs at most five times this by the row norm. Integrating in d log Z and summing n⁻⁶ gives the bound

    A = 6 · 16 · 2 · exp(2) · 8! / 0.06⁹.

The function is analytic on this strip and decays uniformly at either end. [Trefethen and Weideman, Theorem 5.1](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf) bounds the quadrature error by 2A/(exp(48π)−1)<3.68·10⁻⁴⁷.

The retained interval covers |u|≤7 for both scales. On the real mesh the omitted envelope starts at Z=exp(7) with decay 0.13. Both ratios, in n and in successive outward mesh indices, are below 1/2 since exp(1/24)−1>0.04. Even dropping the mesh factor 1/24, the two tails cost ≤2·5·16·2·Z⁹ exp(−0.13Z)·2 <1.80·10⁻³².

For the lattice error each retained node checks a raw bound 10⁻⁴⁵. When Y≤1/4, the centered multiplier is below 10¹⁴ by checking the extreme heights and exponents. When Y>1/4, m≤109 and ρ<0.31, so the raw tail is below 5·10⁻⁶⁷ using α(m+1)≥170. Even a centered multiplier 1.2·10²⁹ leaves a smaller error than 10⁻³¹ per node. The mesh mass is below 16. These checks justify the overall 10⁻²⁸ allowance in completed units. The code converts this allowance back before normalizing the raw integral and adds the right-bank rounding error. The two routes share mathematical inputs and interval software. All analytical estimates here are human-readable arguments outside the Lean proof.

Carrier: software_orbit
Geometry: reflection of partial theta waves and arithmetic of channel products
Tape-native loop: find a scale, infer a mixing law, predict hidden transforms, audit against the lattice
Repro: bash replay.sh
Hardware dependency: none
