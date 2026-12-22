# From a finite first layer to an infinite Euler factor

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion

Research-Gate: diagnostic post-test theorem, no optimization.

**Claim.** Let F be a column of full-level, unit-invariant Gaussian cusp waves at a common real spectral parameter in one of the [seven windows](centers.json) of half-width 10⁻¹⁰. Write v(m) for its column of Fourier coefficients in the convention e(Re(mz)), with the height factor y exp(πr/2) Kᵢᵣ(2π|m|y) removed. Let p be a Gaussian prime of norm q. Suppose a fixed matrix M satisfies

    v(pm) = M v(m)    whenever p does not divide m and 0 < |m| ≤ R.

For **|p| > 22 take R = 22**, independent of the prime. For the five smaller norms in this experiment take **R = 702q**. Then for every nonzero m,

    v(pm) + [p divides m] v(m/p) = M v(m).

In particular the generating series on each prime-free ray has the exact formal identity

    (I − M t + I t²) Σ(k≥0) v(pᵏm) tᵏ = v(m).

Scalar factors follow on eigenlines. This turns the problem of infinitely many higher powers into finitely many equalities on the first layer. The large small-prime bound is deliberately crude. No minimality claim. The [experiment](REPORT.md) tests the second step on known systems. It did **not** check the full list of exact equalities above.

## Why the determinant term is fixed

Use the normalized geometric correspondence from [De Clerck, Hartnoll and Yang, Appendix B](https://arxiv.org/pdf/2507.08788#page=34). It preserves full-level cusp waves and commutes with the Laplacian. In the Gaussian unit-invariant convention, with ρ=|p|,

    Tₚ F(z,y) = ( F(pz,ρy) + Σ(a mod p) F((z+a)/p,y/ρ) ) / ρ.

In the translated sum the character sum kills frequencies outside the multiples of p. The surviving factor is q/ρ² = 1. In the dilated term the height supplies ρ and cancels the outside 1/ρ. Hence the Fourier coefficient of H=TₚF−MF at m is exactly the residual in the claim. The backward term has coefficient one because of the height transformation. No joint eigenvector or odd multiplicity assumption entered. It remains to show H vanishes from the restricted observations.

## A finite uniqueness estimate

Take one scalar component h of H, normalized to supremum one if nonzero. Full level gives fundamental representatives with height y≥1/√2 and |z|²≤1/2. Cusp decay and compactness below the cusp give a maximum. Write K* for the scaled Bessel function. [Ball calculations](finite.py) give K*(70)>0.05 throughout all seven windows. Taking a torus coefficient of h at y=70/(2π|m|) therefore gives |aₘ|≤2|m|. This uses the full Fourier series with no orbit division.

Shift the real integral for K* by i(π/2−α). Taking absolute values and using cosh(t)≥1+t²/2 bounds it by exp(65α−x sin α) √(π/(2x sin α)). At α=0.02 maximizing y times this expression gives y|K*(2π|m|y)|≤16/|m|. At α=0.8 the entire tail from integer radius J at height y is bounded by the geometric sum starting at

    2(2J+3)²(J+1)y exp(52−Jt) √(π/(2Jt)),   t=2πy sin(0.8),

with ratio ((J+2)/(J+1))³ exp(−t). Indeed shell j≤|m|<j+1 contains at most (2j+3)² points. For the height thresholds used below the bound decreases with height since Jt>1/2. The [outward bounds](finite.json) use units of 10⁻¹⁶.

* From radius 22 at height 1/√2 the tail is below 0.000153. Thus **all coefficients through 22 determine h**. More quantitatively, before normalization, 0.99 ‖h‖∞ ≤ 16 Σ(0<|m|≤22) |aₘ|/|m|. If |p|>22 every one of these observations is prime-free. This proves the first case.
* From radius 1 at height 26 the entire cusp wave has magnitude below 0.01.
* For q in {2,5,9,13,17}, from radius 702q at height 1/(27q) the tail is below 10⁻⁷.

## A short orbit replaces the omitted observations

If the first-layer equalities hold, translating h horizontally by 1/p changes only coefficients outside the known radius, since the p multiples have integral phase. At height at least 1/(27q) the change in h is at most 2 × 10⁻⁷. Let U(t) and B(t) be upper and lower unipotents with off-diagonal entry t. With S the usual inversion,

    S U(1/p) B(−p) U(1/p) = diag(p,1/p).

This acts on points from right to left. B and S are exact full-level symmetries. Start at a height y between 1/√2 and 26 and center z by an integral translation. The first fractional shift has height y. The second has height y/(q(|z|²+y²)) ≥ 1/(27q). The total change under (z,y) ↦ (p²z,qy) is therefore ≤4 × 10⁻⁷. Recenter after each step. In at most six steps from the maximum we reach height ≥26, contradicting the bound 0.01 there. This proves h=0, component by component.

The same argument gives a stability estimate. If B is the sum of |aₘ|/|m| over the tested prime-free modes of a scalar defect before normalization, each of at most twelve fractional translations costs at most 32 B plus 2 × 10⁻⁷ ‖h‖∞. Thus ‖h‖∞ ≤ 389 B. A narrow finite error budget limits the global residual. Accumulation through infinitely many applications of M is a separate problem.

## Limits and falsifiers

With the entire prime-free layer known, the two fractional shifts are exact and dilation proves uniqueness for any spectral parameter by cusp decay. See also the [earlier one-class reconstruction](../picard_ray/PICARD.md). The explicit finite caps above concern these windows and this level. This is a sufficient test for a proposed operator. It cannot identify a unique matrix on directions outside the span of the measured columns.

Dropping full level invalidates the conclusion. Given a nonzero full-level cusp form g with unit coefficient one, take f(z,y)=g(p²z,qy) at higher level. Its support lies on p² multiples. For scalar M=0 every prime-free first-layer test passes while the equation at m=p fails. The extra periodicity alone does not force vanishing. The intermediate lower unipotent need not act trivially at that level.

[FormalGen and Lean](kernel.json) check the branch square expansion, the averaged defect and two entries of the unipotent product. The spectral, group action and analytic estimates are mathematical arguments with numerical inequalities checked by Arb. They are outside that Lean certificate.

Carrier: software_orbit
Geometry: two reflection sectors and prime power transport
Tape-native loop: delete both orientations, reconstruct by inversion, fit on three, test on four
Repro: bash replay.sh
Hardware dependency: none
