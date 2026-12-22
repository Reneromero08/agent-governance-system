# Exact coincidences of two nonzero angular gases

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise

Research-Gate: diagnostic existence theorem following the two inconclusive mass bounds. No optimization. The test was specified after looking at the third chart.

**Claim.** For the normalized positive [third eigenbranch](../picard_unpaired/REPORT.md) in the occupied window centered at 64.64224840134801, for each h in {4,8} separately there are infinitely many w with 4.5<Re w<24 and arbitrarily large positive Im w such that G_h(w)=G_{−h}(w). Both values are nonzero. This is a statement about genuine infinite Euler products in their absolutely convergent region. It does not locate a zero of either individual function, an equality at a fixed real part, or a simultaneous collision at both orders.

## 1. A continuous choice of signs forces a zero of a vertical limit

Use [the logarithm Z](LAW.md). For each rational split norm q independently choose a sign ε_q and multiply its kth term by ε_q^k. This changes both conjugate prime variables together. Denote the resulting holomorphic function by H. On real σ the series is purely imaginary. The signs are fixed as σ varies.

Write z=exp(−ih arg p), x=ε_q q^(−σ/2), c=C(p)+dW(p), e=C(p)−dW(p), d>0. The paired denominator is

    D=(1−cxz+x²z²)(1−ex conj(z)+x²conj(z)²).
    Im D = −(c−e)x Im(z)(1−x²).

The opposite denominator is its complex conjugate. Since |c|,|e|≤√q+1/√q and q≥5, for σ≥4.5 each factor differs from 1 by <1/8. Indeed (6/5)q^(−3/2)+q⁻⁴ < 1/8. Thus 2/3<Re D<4/3. The exact local H contribution is −2i arg D, by continuation from x=0. All powers together retain the first sign.

Keep ε₅=1. At every other split prime choose the sign to oppose the imaginary first term at 5, with either sign at zero. At 5,13,17 the choices are (+,−,+) for order four and (+,−,−) for order eight. The [three local terms](collision.json) have imaginary sum below −0.012 for four and above 0.016 for eight at σ=4.5. All remaining primes reinforce or vanish. There is no need to compute or transmit infinitely many signs.

[Separate rational check](rational.py). In the third normalization W(4+i)=1, .011<|W(2+i)|<.012 and |W(3+2i)|>.86. Both latter entries are negative. Cancel the common factor 2d in |tan(arg D)|. At 4.5 the lower bound from 13 is

    .86 |Im z₁₃| · (1/(2·13²)) · .99 · 3/4,

while the upper bound from 5 is .012 |Im z₅| · (1/25) · 3/2. The ratio exceeds 1.94 for order four and 4.88 for eight. Both angles are in the open right half-plane, where tangent is strictly increasing. Thus 13 alone suffices. This calculation needs no numerical complex log.

At σ=24, d²=C(4+i)²−C(17)>.81. The leading magnitude exceeds 4·.9·.011 |Im z₅| 5⁻¹². Bound the entire remainder by

    8·5⁻²²/(1−5⁻¹¹) + 8/(10·12¹⁰).

Indeed each kth term costs ≤8 q^(−11k). For q≥13 sum over every integer n≥13, using the geometric factor in the sharper estimate 4(1+1/q)q^(−11k) before bounding the sum over k by 8 n⁻¹¹. Integrate from 12. The first term beats this remainder by a factor above six in both orders. Its imaginary sign is therefore restored. By the intermediate value theorem H has a real zero strictly between 4.5 and 24. It is not identically zero.

## 2. Transferring the zero to the original, untwisted pair

Take a closed disk about that zero strictly inside the strip with no zeros on the circle. The minimum modulus m there is positive. Uniform absolute convergence allows one finite set of rational primes to leave tail <m/4 on the disk, for H and for every vertical translate of Z. For these finitely many primes, continuous dependence on the phases makes the remaining difference <m/2 whenever exp(−iT log q/2) is sufficiently close to ε_q at each q. All powers use the same prime phase.

Arbitrarily large positive T meet these conditions. Every nonconstant integer Fourier mode of that finite torus flow has nonzero frequency by unique factorization, so its average on [0,L] tends to zero. Approximate a continuous nonnegative bump inside the desired open neighborhood by trigonometric polynomials. Its limiting average is positive. This is the mechanism behind the [vertical limits of Dirichlet series](https://www.math.u-bordeaux.fr/~ayger/GT-Dirichlet/DocumentsAnnexes/dirichlet-Heddelman.pdf#page=10).

Hence |Z(w+iT)−H(w)|<m on the circle. Rouché gives at least one zero of Z in each translated disk. Select disjoint translates. Exponentiating yields exact equality of the original two gases, even if the signs used in the proof never occur exactly. There is no independence assumption between conjugate Gaussian primes or between prime powers. The proof gives no practical upper bound on the first such height.

## What generalizes

A real change of sign of a fixed imaginary projection of a purely imaginary vertical limit suffices. This holds for any normal-convergent series of this form. The proof requires the corresponding phase family to be accessible to vertical translates. A finite product, sampled plot, or independently chosen phases at 5 and 25 would not prove this result. In the six successful mass tests even arbitrary phase choices cannot close the leading gap. That gives a direct negative control against applying this construction indiscriminately.

Carrier: software_orbit
Geometry: the two spectral edges of a radial Mellin transform and a phase test for the remaining wave
Tape-native loop: integrate spatial and radial signals, read the Euler product, seal observations and compare normalized phases
Repro: bash replay.sh
Hardware dependency: none
