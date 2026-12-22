# Acquisition from a spatial grid

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains

Research-Gate: diagnostic error accounting at the predeclared mesh and noise floors.

## Sensor

Use the untwisted cosine projection in [the earlier convention](../picard_twist/LAW.md). For each Gaussian unit orbit take μ=x+iy with x>0,y≥0, squared norm n and radius ρ. The real spatial sample at z and height Y is a sum of

    Y Cμ exp(πr/2) K_ir(2πρY) [cos(2π Re(μz))+cos(2π Im(μz))]/2.

Here C is the even part under conjugation. The [growth bound](../picard_transport/TRANSPORT.md) implies |Cμ|≤√2 n with unit term 1. There are at most √n representatives per norm. The inputs are seven numerical windows with prior occupancy arguments and supplied cosine enclosures. No independently acquired field or new spectral line enters.

At z=(a+ib)/3 let c(a)=2 if 3 divides a and −1 otherwise. Weighted averages over the nine points with c(a)+c(b) and c(a)c(b) project respectively to exactly one and exactly two nonzero frequency coordinates mod 3. This follows by writing c(a) as the sum of both nontrivial characters. Call the results axis and diagonal.

At exponent k=s+h sum each channel against Y^(k−1) on log heights j/64 for 96≤j≤256 with step 1/64. Combine axis plus (−1)^(h/4) 2^(h/2) diagonal. Its multiplier agrees with Re(μ^h) at norms 1 and 2. Elsewhere it is bounded by ρ^h, and by 256. This is a finite stencil approximating a real harmonic moment. It does not recover arbitrary angular phases. Keep the diagonal separately at the first exponent.

## Uniform bounds

Use the [integral representation](https://dlmf.nist.gov/10.32#E9) and [Mellin integral](https://dlmf.nist.gov/10.43#E19) for K. The infinite integral for one mode without C or the mask is H(k,r) n^(−k/2), with

    H(k,r)=exp(πr/2) |Γ((k+ir)/2)|² / (4 π^k).

All errors below are before division by H. [budget.py](budget.py) uses an Arb lower enclosure for H over each entire window. For the strip and mesh estimates see also [the earlier contour argument](../picard_completion/LAW.md).

* **Infinite mesh.** On both edges of |Im log Y|≤0.6 the unshifted K kernel is bounded by 10⁴⁶ exp(−bρY) √(π/(2bρY)), b=2π cos(0.6), with Y here the modulus. Integrate against Y^k d log Y, rescale by ρ, and bound Γ(k−1/2) by √((k−1)!(k−2)!) by Cauchy–Schwarz. The rescaled absolute coefficient sum is <2. Contour shift of each nonzero Fourier alias, summed geometrically, costs 4·10⁴⁶ √(π(k−1)!(k−2)!/2) b^(−k) / (exp(2π·0.6·64)−1). Absolute convergence applies on both edges.
* **Lower end.** In shells l≤ρ<l+1, l≥1, the sum of absolute coefficients is ≤3(l+1)⁴ by counting lattice points. Shift the bilateral K contour by i(π/2−1/5). With a=2π sin(1/5) the kernel is bounded by exp(66/5−aρY) √(π/(2aρY)). Sum using (l+1)⁴≤16 l⁴ and Σ l⁴ t^l≤24/(1−t)⁵. Up to u=exp(96/64) use (1−exp(−aY))⁻¹≤(u+1/a)/Y. After inserting the 256 multiplier, the remaining increasing power Y^(k−11/2) bounds the omitted mesh by its integral through u.
* **Upper end.** For Y≥v=exp(4) use the unshifted kernel ≤10⁴⁶ exp(−2πρY) / √Y. Successive shell bounds shrink by at least the factor 16 exp(−2πv) in the sense that the ratio is no larger. Integrate the decreasing majorant from v using log slope ≤k−2πv.
* **Point errors.** For absolute error η per pixel the bound is 1028 η Σ Y^(k−1)/64 from the largest mask. It also covers the individual axis and diagonal. At η=10⁻⁹⁶ the four costs together are <10⁻²⁰ relative to H. At η=10⁻¹⁶ an error in the last corner pixel alone can exceed H by a factor of 10³³ even on the weaker single-mask test. The combined corner mask has magnitude ≥1 too. This control refutes the uniform precision guarantee on this fixed mesh. Different integration designs can have different conditioning.
* **Arithmetic remainder.** Put B(m,p)=2m^(−p)(1+m/(p−1)), an integral bound for 2Σ_{n≥m} n^(−p). For s≥82 the combined nonunit terms cost ≤B(2,39), hence total error relative to H is <4·10⁻¹². The difference from the full harmonic integral costs ≤2B(4,39) plus mesh and raw error, below 10⁻¹⁹. The next diagonal contribution after norm 2 has norm ≥5. Thus the diagonal multiplied by 2^(k/2) at the first exponent and divided by H differs from C(1+i) by <10⁻⁹, using k≤98. Replacing H by the combined first moment costs less than the remaining 10⁻⁸ padding since |C(1+i)|≤2√2.

## Two separate checks

[Field generation](field.py) evaluates the series through norm 15 with center r and coefficient midpoints. It bounds K at arguments above 350 by the unshifted envelope and verifies the absolute rounding radius at every pixel. [The independent integral check](budget.json) compares both masked sums with the direct prefix Mellin integral for every center and exponent, 168 comparisons. The replay points are surrogates. No claim that any one is within 10⁻⁹⁶ of the infinite field. The uniform argument above separately covers exact infinite-field samples subject to the stated detector tolerance. The two proofs meet at the decision intervals, without requiring 96 accurate digits of r or of any coefficient.

Carrier: software_orbit
Geometry: Mellin curvature under dilation and the projection to a Gaussian residue class
Tape-native loop: compress raw samples, predict a pure window, challenge through a discarded channel
Repro: bash replay.sh
Hardware dependency: none
