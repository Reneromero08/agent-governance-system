# What survives a change of prime?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search

Research-Gate: diagnostic with [initial plan](PLAN.md) and a separate [post-score falsifier](CHECK.md). No optimization.

**A prime can change the scale of a wave without changing which combination of two waves it is.** That combination was visible away from the inversion center. At the center a wave containing both branches passed a scalar check every time. This gives two different explanations for a successful prediction. One comes from the geometry of the instrument. The other needs actual arithmetic closure.

![Readout and spatial action](CHART.png)

## What the phase reader recovered

Use the seven occupied Picard windows of [the transport series](../picard_transport/TRANSPORT.md), the same ones as [the previous direction experiment](../picard_direction/REPORT.md). Each supplies one intact positive branch and six single deletions, the two oriented ideals at norms 5, 13 and 17. The source uses full spatial charts. This is a different instrument from a reader that never has access to the deleted modes. No new spectral discovery or external holdout is claimed.

| Test | Unique norm | Oriented ideal | Complex determinant within 0.03 |
|---|---:|---:|---:|
| All signed times | 42/42 | 42/42 | 16/42 |
| Positive times | 41/42 | 41/42 | 16/42 |
| Signed, norm 5 | 14/14 | 14/14 | 9/14 |
| Signed, norm 13 | 14/14 | 14/14 | 7/14 |
| Signed, norm 17 | 14/14 | 14/14 | 0/14 |

[Grade](grade.json) uses a sufficient outer bound. Non-certification does not imply an impossible measurement. Positive times retained 16 and 17 for window 6, orientation 1+4i. Positive times also give fewer readings. This comparison cannot isolate the benefit of the sign alone. In each of seven intact records the free reader kept all 18 possible bases with zero coefficients allowed, correctly declining to name a prime. The cheaper [six-ray test](direct.py), supplied the local shape and scanning all six possibilities, got every label too. Use that test if the only objective is classification with a trusted model. No adaptive gain here.

[Spatial synthesis](spatial.py) used translated fourth derivatives and geometric inversion without filling missing samples from a local Euler polynomial. Of 4,753 readings, 4,724 excluded zero by a disk test. In the first interval implementation only 200 did. Horner evaluation repeatedly rotated rectangular errors. [Summing error radii once](integral.py) fixes that overestimate on exactly the same nodes. All original and replacement enclosures overlap. After the [seal](predictions.sha256), a [separate calculation](compare.py) used direct Bessel values at step 1/64, ordinary reflection, an alternate normalization involving the prime square, and the known local polynomial. All 4,753 amplitudes overlapped. Shared charts and analytic assumptions remain. This is a consistency check.

## Which part did we put in?

Write F for the full angular wave and G for its projection away from multiples of a Gaussian prime π of norm q. Use u=log height, L=log √q, w=exp(−4i arg π), z=exp(−itL). The [spatial return](METHOD.md) gives on the real t axis

    Ĝ = w² z² conjugate(Ĝ) + (1−1/q)(1−w² z²) F̂,     F̂ real.

Where F̂ is nonzero put P=Ĝ/F̂. If we supply P=1+A z+B z², then three distinct z already force B=w²/q and A=w² conjugate(A). Subtract the two sides and compare quadratic coefficients. [Lean](ReturnLaw.lean) checks the three-point algebra. Thus the measured orientation is real information about which projection was applied, but agreement with the unit determinant is partly built into the return and the polynomial family. The degree-two restriction is substantial. Without it **any real function** R(t) gives a solution P=1−1/q+w z R(t). There is no justification for treating 42 successes as 42 independent discoveries of an Euler law.

The stronger invariant is constancy of the multiplier

    λ(t) = √q (1 + w²z²/q − P(t))/(w z).

More robustly the underlying spatial operator acts by a constant on an eigenwave. This can be tested even where dividing by F̂ is unreliable.

## A separate test before using that return

The [action test](action.py) deliberately has more access. Keep the even g and odd ψ charts in separate columns. No relative amplitude d, traces, masked Mellin values or branch combination goes into the fit. A coarse lower bound d>1/4 controls the omitted odd tail. This bound was checked against the known seven anchors after the phase score. These are related charts, since g itself came from an arithmetic operator on ψ.

For each of 2+i, 3+2i and 4+i, measure the genuine Hecke sum of translations and dilation. Form 2×2 real matrices X of the real and imaginary quadratures of the two unoperated columns, and Y of the operated columns. Fit X M=Y at u=L/2. At u=0 and L check X M against Y without refitting.

* All 21 fits were invertible. All 42 additional matrix comparisons overlapped. All 21 pairs of operators at a common window admitted zero commutator within entrywise bounds.
* At u=0 all 21 even waves admitted a real scale. The odd input vanishes there. At each of L/2 and L all 21 operated even waves had a nonzero imaginary part while the bare even wave is real. A scalar eigenwave explanation fails. Moving away from the symmetry center exposes the missing dimension.
* The first interval expression for the eigenvalue split certified 19/21. Writing the identical discriminant as (a−d)²+4bc for M with rows (a,b),(c,d) avoided cancellation on the two close pairs. All 21 split. The [audit](audit.json) overlaps both independently graded eigenvalues in every case.
* A positive eigenline means the ratio of odd to even coefficient is positive in this fixed basis. Its three enclosures overlapped pairwise in 21/21 same-window comparisons. Swapping windows left overlaps in 7/126 comparisons (three ordered prime choices with lower index first, 42 directed mismatched windows). Overlap cannot certify identity. A change of basis changes a numerical slope. The common line transforms with the basis.

## Where the missing variance went

The graph led back to [loss of the prime square](../picard_induction/REPORT.md). Let E project to the even channel in this two-dimensional space. Inserting I=E+(I−E) gives the exact discrepancy

    E Tₚ Tᵣ E − E Tₚ E Tᵣ E = E Tₚ (I−E) Tᵣ E.

The right side is the trip through the hidden channel. In coordinates it is bₚ cᵣ times E. For p=r the product is unchanged by rescaling the odd chart. Reflection exchanges the two eigenbranches, so the diagonal entries coincide. Then bₚ cₚ is exactly one quarter of the squared eigenvalue gap, the lost variance. Across primes the discrepancy factors as a rank-at-most-one matrix. With k hidden directions the same factorization gives rank at most k for a one-dimensional observed channel. Observed rank is only a lower bound on accessible hidden dimension. Uncoupled directions can be invisible. This deduction uses the full two-dimensional action, not a new measurement of prime products.

A simple eigenline of one operator is preserved by every commuting operator. That is why a single well-separated prime can identify a branch for the others. Degeneracy or an unregistered basis can break inference. [FormalGen and Lean](kernel.json) check the finite polynomial identity, discriminant and common-line lemma only. Analytic assumptions and numerical enclosures are separate.

**Next decisive test.** Move beyond the known pair. On an unfamiliar system with independently measured product actions, predict the rank and signed entries of this discrepancy before seeing the products. Compare against directly fitting the observed channel. Require a nonzero minor to certify extra accessible dimensions. Do not manufacture the held-out products by multiplying the fitted matrices. Such a test would distinguish a constraint of the arithmetic from a constraint of the reconstruction.

Run `bash replay.sh` in the Lab Python environment with python-flint 0.9, Pillow, FormalGen and Lean. [Technical details](METHOD.md) include bounds and costs. File hashes and guarded readers are reproducibility controls, not cryptographic blinding.

Carrier: software_orbit
Geometry: spatial residue projection and the phase of an angular Mellin integral
Tape-native loop: fold translated points, integrate signed heights, seal directions, fit free polynomial, grade
Repro: bash replay.sh
Hardware dependency: none
