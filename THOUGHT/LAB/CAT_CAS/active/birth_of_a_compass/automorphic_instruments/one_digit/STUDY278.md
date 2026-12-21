# Study 278. How much can hide between the branches?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify278.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
Research-Gate: diagnostic fourth-moment falsification on a spent panel, no optimization claim

**All 76 levels fit two branches. Every one also fits three.** The new mode carries real information. Replacing it with the next level’s mode broke the equal-pair prediction on all 76. The clearest answer is a bound on how much weight a third branch could put in a specified region.

![A bound on central mass for each level and two admissible explanations of level 57](CENTER278.svg)

We measured the fourth power of the Gaussian prime p = 2+i at (2+i)⁴ = −7+24i. Unit and reflection symmetry move that coefficient to (24,7), at radius 25. We used the same 76 seed windows as [Study 277](STUDY277.md) and no new spectral bands. The [plan](PLAN278.md) preceded numerical execution and is committed with the evidence. These are interval implications and synthetic countermodels on previously used levels. They do not count physical waves or certify new automorphic forms.

## Results

| Question | Result |
| --- | ---: |
| Do the first two new intervals overlap the earlier anchor intervals? | 76/76 |
| Can an equal pair fit the four powers and seven other entries jointly? | 76/76 |
| Can a distinct three-point distribution also fit all eleven, with every coordinate inside [−2,2]? | 76/76 |
| Does the fourth power exclude the specific standardized three-point rival from Study 277? | 73/76 |
| Does an equal pair survive the cyclic fourth-coordinate substitution? | 0/76 |

The standardized rival has masses 2/9, 5/9, 2/9 at −1.5, 0, 1.5. It reproduces the first three moments of a symmetric pair and requires a fourth central moment equal to 2.25 times variance squared. The fourth reading alone rules it out by interval separation on 73 levels. IDs **48, 57, 68** are unresolved by that test. Other constraints can exclude it independently. In particular it fits the [−2,2] anchor support at just 41 midpoint choices. Its rejection is no estimate of the rejection rate for arbitrary third branches. Of the 76 shams, 42 even survive the weaker test that the upper end of the quadratic residual could be nonnegative.

**Follow-up question, defined after the run.** Could at least 1% of the anchor weight lie within one quarter of a standard deviation of its mean? Under the positive-law assumptions below, 55 levels forbid this. On the remaining 21 the [exact audit](audit278.py) constructs a law with 1% precisely at the mean and 49.5% on each side. This dichotomy concerns the eleven retained intervals. A point on an existing branch is not distinguishable from another point with the same observed coordinates.

Level 57 admits even a one-third central mass. On its standardized anchor the alternatives are equal weights at ±1 and equal thirds at 0 and ±√(3/2). Both extend to the measured joint coordinates. Its anchor variance is about 0.01586. Consequently a unit change in standardized fourth moment moves the raw fourth coefficient by only about 0.000252. The measured interval is about 0.00978 wide. This is a conditioning problem even when the sign is right.

## What was measured

The [even inversion](measure278.py) uses the printed spectral seed alone for each level. There are 88,220 inversion equations. We fit neither two atoms nor the prime recurrence. The first four targets are (2,1), (4,3), (11,2), (24,7). The remaining seven are the two other means, three mixed products and two more squares for 3+2i and 4+i. The largest target radius is 25. Nuisance modes through radii 41–51 bound contamination. They are computational columns in the same seed windows. The three single-threaded shards retain all rows and error terms in [0](powers278_0.json), [1](powers278_1.json) and [2](powers278_2.json).

The assumptions for each interval are a real, unit-invariant, reflection-even cuspidal Fourier series normalized at the unit, inversion symmetry, a spectral parameter within 10⁻⁷ of the seed, and the [divisor envelope](PICARD230.md) on every coefficient. We use the envelope as an explicit bound. We do not assume an individual conjugate pair to justify it. The positive moment interpretation additionally requires a common positive law for real local weights with the normalized Hecke recurrence and coprime multiplication. Neither positivity nor existence follows from the inversion alone. The countermodels below satisfy the eleven coefficient intervals. They need not satisfy the full inversion system simultaneously or extend to genuine global forms.

Each triangular grid uses a single inversion. The low height is floor(9r)/1000, with a second grid at .674. This time an omitted coefficient is charged even at the lowest height. Using [the integral for K](https://dlmf.nist.gov/10.32.E9), the unscaled radial factor at height Y is bounded by √Y exp(−2πYℓ)/(2√ℓ) for length ℓ. Each image has 1/5 < Y < 5. Beyond cutoff M ≥ 16 the prefactor is below one. An integer shell j < ℓ ≤ j+1 has at most (2j+3)² points and divisor cap 4(j+1). Sum the first bound at j=M with the geometric ratio upper bound from the next shell. The calculation charges both images separately, including any smaller reflected cutoff.

We reused the [Taylor enclosure](cosine252.py) and [second derivative bound](refine252.py) in 192-bit Arb. Floating point proposes linear witnesses only. The ball calculation checks their leakage against all retained columns and sums the spectral derivative, second-order remainder and omitted tails. A preliminary enclosure of the low modes bounds the residual derivative in the main witnesses. The stored coefficient endpoints are rounded outward in units of 10⁻¹⁶. These are conditional error bounds, with no confidence level or independence assumption. This is a different measurement from Study 277's finite projection. The earlier failures remain recorded.

## The invariant that separates imbalance from a third branch

Write mⱼ for raw moments of the anchor A. In the [normalized recurrence, equation 84](https://arxiv.org/pdf/2507.08788#page=19), the four coefficients are m₁, m₂−1, m₃−2m₁, m₄−3m₂+1. Set μ=m₁, v=m₂−μ²>0 and Z=(A−μ)/√v. Let s=E[Z³]. The old test H and a more general test D are

$$H=E[(Z^2-1)^2],\qquad D=E[(Z^2-sZ-1)^2]=H-s^2.$$

Both survive translation, nonzero scaling and global branch exchange. D is the determinant of the 3 by 3 raw Hankel moment matrix divided by v³. It measures how well a linear function predicts the square.

* H=0 forces the two equal atoms ±1 by positivity and centering.
* D=0 forces support on the roots of z²−sz−1. Positive variance forces both roots to occur. Conversely any two distinct atoms satisfy such a quadratic after standardization, including unequal weights. The audit checks a 1:3 pair with H=4/3 and D=0.
* D>0 forces at least three support points. A negative upper endpoint contradicts the positive-law interpretation. No level resolved either strict alternative.

In raw units the third central moment is g. The least fourth central moment with those lower moments is v²+g²/v. The [verifier](verify278.py) predicts the fourth coefficient from the first three before comparing it with the observed interval. The [scores](score278.json) preserve both residuals, sham outcomes, variance, witness parameters and covariance errors for every ID. Box arithmetic deliberately loses some correlations. Exact witnesses disambiguate feasibility in the boxes from a mere zero inside a residual interval.

## What finite precision still buys

**Mass at and near the center.** The mean-zero polynomial Z²−sZ−1 equals −1 at Z=0. The one-sided second-moment inequality gives P(Z=0) ≤ D/(1+D). For a band |Z| ≤ b < 1 use the mean-zero variable 1−Z² with variance H instead. On the band it is at least 1−b². Hence

$$P(|Z|\le b)\le\frac{H}{H+(1-b^2)^2}.$$

The chart uses the upper interval endpoint of H with b=1/4. No distributional fit enters that bound. The median upper bound for mass exactly at the mean using D is 0.1533%. Neither bound controls an extra atom placed arbitrarily close to a satellite.

**Explicit alternatives.** Fix the first two coefficients at their midpoints. Start with an equal pair at μ±√v. Put mass w at μ and put (1−w)/2 at μ±√(v/(1−w)). The first three moments stay fixed. The fourth coefficient moves by exactly v²w/(1−w). For each other coordinate use its measured midpoint mean and the affine slope given by its covariance with A divided by v. All means, squares and mixed products stay fixed. The rational audit checks the resulting eleven intervals and restricts w so the satellites remain in [−2,2] on all three axes. This tests only projected laws. In particular, the audit never asserts that an extra automorphic eigenfunction exists.

**A joint error bound.** For a random vector X of the three local weights with covariance C, let B=Cov(X,Z) and e=X−E[X]−BZ. Set ρ=E‖e‖²/tr(C). The numerator is the trace of the Schur complement at the anchor. The off-diagonal residual is checked separately. Exact rank one gives ρ=0. The distance in root mean square to the closer of the two points E[X]±B, divided by √tr(C), is bounded by √ρ+√H. This follows by rounding Z to its sign, using (|Z|−1)² ≤ (Z²−1)² and applying the triangle inequality. The median upper bound is 0.0406. Some bounds exceed one and are uninformative. Only norms 5, 13 and 17 enter this joint claim. A square at norm 29 lies beyond the target radius.

The next useful question is how to bound a substantial third component when v is small. A fourth-coordinate error costs 1/v² after standardization. Decide the minimum mass and distance of interest before choosing a new observation. Repeating the same sign measurement cannot settle that question.

## Replay

Use managed disk Scratch in TMPDIR and the same Python environment as Study 277 with python-flint 0.9.0. All these commands run from this folder. The last three use the saved interval files. The exact witness audit needs only the Python standard library.

~~~sh
for shard in 0 1 2; do bash ../compass_cpu.sh measure278.py --shard "$shard" --check || exit 1; done
bash ../compass_cpu.sh verify278.py --check
bash ../compass_cpu.sh audit278.py
bash ../compass_cpu.sh plot278.py --check
~~~

Carrier: catalytic_tape
Geometry: affine-invariant fourth-moment residual and the remaining central mass
Tape-native loop: translate each fourth interval into the next one for the sham, undo both endpoint shifts and check the digest
Repro: bash ../compass_cpu.sh verify278.py --check
Hardware dependency: none
