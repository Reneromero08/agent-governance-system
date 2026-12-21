# Study 277. The sign survives while the scale moves

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint277.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a common pairing against independently fitted even modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived 76 levels only, no spectral search
OFF-FRAME: resolves numeric coordinates of a parity pair at a shared spectral parameter
Research-Gate: diagnostic single retrospective pass, failed controls, stop local tuning

**On these 76 levels the extra odd-wave signs changed zero forecasts.** The full gas packet already carries the relative orientation. Only an observer deliberately handed unordered pairs needs those bits. The proposed [two-observer test](OBSERVER_CLOSURE.md) fails as a demonstration of new information. The [plan](PLAN277.md) was written before computation and committed with the evidence. There are no fresh holdouts.

## What the instruments actually saw

* The gas reader reused the [Study 252](TRANSFER252.md) primary packet at angular index 64, real parameter 4 and 1,535 sites per level. The [reader](joint277.py) reproduces all three stored forecasts exactly. Each level supplies the sums S and the signed differences d of two candidate branches at Gaussian primes 2+i, 3+2i, 4+i and 5+2i. We removed every difference sign from one copy. Swapping a local pair leaves that restricted input unchanged.
* The wave channel uses the signs of three archived odd Fourier coefficients relative to the norm-five coefficient. By [Study 273](STUDY273.md#why-this-reaches-the-primon-coefficients) these give the relative split signs in the simple odd model. This costs four coefficient accesses including the anchor and three transmitted bits per level. No physical interference meter was run. Both channels inherit earlier numerical fits. We retained the unrestricted gas signs for comparison. A global swap preserved every prediction.
* The [even reader](even277.py) gets the same refined spectral parameter, with no branch estimates. It fits a radius-23 cosine expansion with unit coefficient one using translation, inversion and reflection. It evaluates the folded field on two additional quarter grids and reads 15 modes by cosine projection. This costs 1,056 fitting equations plus 3,240 and 4,371 folded sites per level, Bessel interpolation, a linear solve and two transforms. The verification access costs real work. None of the product identities were used as fitting equations. This is a different computation on shared levels, without statistical independence or a validated infinite tail.

The [predictions and measurements](joint277.json) include the prediction digest printed before the even solve. The first write saved all rows but its check compared tuples against JSON lists on failed box checks. We made the index pairs lists, updated the script pin and replayed all rows unchanged. The [score](score277.json) retains every failure.

## What survived

For even coefficients C normalized at the unit, the proposed two-branch model gives Sᵢ = 2Cᵢ and τᵢⱼ = 2(Cᵢⱼ + δᵢⱼ). The diagonal correction restores the identity in the normalized prime-square recurrence. Predict τᵢⱼ = (Sᵢ Sⱼ + dᵢ dⱼ)/2 from gas and the three signs. Test K = 2τ − SSᵀ using only even projections, including separately measured squares. The two checks address different questions.

| Comparison on the same 76 levels | Within .03 of even trace |
| --- | ---: |
| Restricted gas plus three signs | 450/456 |
| Original gas alone | 450/456 |
| Reverse the pairing on each tested edge | 7/456 |
| Replace signs by the next level's signs, cyclically | 205/456 |
| Edges away from the anchor, joint forecast | 225/228 |
| Squares, requiring no relative sign | 301/304 |

The sign of every numerical off-diagonal K matched the odd orientation. The opposite pairing was farther away in every case. The tolerance is on traces and does not certify an individual weight to .03. The median mixed error was 0.00005687 and the worst was 0.06550. These counts include suspect comparison rows.

**The independent reference fails its own controls.** Only 48/76 matrices were within 0.0001 entrywise of K[:,0] K[0,:] / K[0,0]. On 28 levels at least one even coefficient missed an existing interval. The two failure sets differ. IDs 46 and 47 passed rank despite a box miss. IDs 48 and 55 passed the boxes despite a rank miss. Just 46 levels passed both. The largest rank residual was 0.791 on ID 66. The largest relative fit residual was 0.00873 on ID 73. The absolute centered triple moment at norms 5,13,17 reached 0.04085 on ID 49. The triple uses C₅·₁₃·₁₇ − Σ Cᵢ τⱼₖ/2 + 2C₅ C₁₃ C₁₇, summing over the three singleton choices. It should vanish for equal opposite branches. The finite fit does not settle the cause of these discrepancies. No grid tuning followed.

**Separate interval check after the run.** Using integer endpoints from the archived even inversions, the interval for 4(C₅ᵢ − C₅ Cᵢ) forced the predicted sign for all 228 anchor edges. The smallest signed margin was 0.01618 on ID 7 at norm 17. The clean anchor forecasts lay within .03 of both trace endpoints on all 228. This covers the anchor edges only, conditional on the archived enclosures. It does not certify the 228 other edges, the four diagonals or the full matrix.

## What the board changed

The [graph review](../../../../../_refactor/handoffs/GRAPH-20261216221224.md) suggested a common perturbation. The [joint support example](../../../../../_refactor/handoffs/COMPASS-20261216233546.md) shows why keeping its shared origin matters. Each sign of the same integer-rounded 9.5 ppm cosine at log(25)/4 disturbed the whole packet before every read. The script restored and checked the packet each time. We did not choose different noise for different primes.

Both signs left every relative orientation intact. The trace counts fell to 417 and 413 of 456. Even **without trusting the even fit**, 36 edges across 13 levels moved more than .06 between the two forecasts. A single true trace cannot lie within .03 of both. ID 57 at norms 17 and 29 moved by 1.25505. This falsifies a uniform error promise for this reader under this disturbance.

[Arithmetic audit](audit277.py) shows why. The largest angular change of d between the two disturbances was about 2.04 × 10⁻⁹ degrees across all levels. At ID 57 its length ratio was 1.22067. Study 252 already implies d = X(1,R₁₃,R₁₇,R₂₉), with X² = 2Q − S₅². A change in Q can rescale every product together. The normalized matrix ddᵀ / ‖d‖² cancels this scale exactly for fixed ratios. The observed direction stability is specific to this perturbation. A disturbance of a ratio line could rotate it. Preserve the common uncertain scale across handoffs. An independent measurement of X² would address the observed failure more directly than another sign.

## A stronger theoretical test

The [three-way contact result](../../../../../_refactor/handoffs/COMPASS-20261221190929.md) prompted a test of moment order. There is an exact limitation to stopping at three.

Take four outputs affine in one scalar Z. In world A, Z is equally likely to be −1 or 1. In world B it takes −3/2, 0, 3/2 with probabilities 2/9, 5/9, 2/9. Both have mean zero, variance one and zero third moment. All 85 ordered words through degree three agree in exact arithmetic. Both covariance matrices have rank one. The audit checks a fourth-order discrepancy of 5/64 on the first output. These are positive finite controls, with no claim of an automorphic realization.

**One fourth moment can suffice under explicit hypotheses.** Assume a common positive probability law for the measured commuting real coordinates, finite fourth moments, rank-one covariance and an anchor A with variance v > 0. Every centered coordinate equals its regression slope times A − E[A] almost surely, since the residual variance is zero. Evaluate

$$H = E[((A-E[A])^2-v)^2] = E[(A-E[A])^4]-v^2.$$

If H vanishes, positivity forces A − E[A] to equal ±√v and centering forces equal masses. Thus the whole measured vector has exactly two equally weighted values. Conversely such a pair gives H = 0. This result concerns the measured coordinates alone. It allows hidden multiplicity at the same values. Unequal masses require a different test.

For the norm-five anchor, the normalized recurrence gives raw moments $m_1=C_p$, $m_2=C_{p^2}+1$, $m_3=C_{p^3}+2C_p$ and $m_4=C_{p^4}+3C_{p^2}+2$, where superscripts in the subscripts denote **prime-power indices**, never powers of fitted values. The extra fourth-mode index (2+i)⁴ = −7+24i has radius 25, outside the radius-23 stored fit. A dedicated projection with error bounds and a justified positive moment functional would be needed. This pilot supplies neither. Stop here on this panel.

## Replay

Use one worker with the Lab Scratch directory in TMPDIR. Python 3.14, python-flint 0.9.0, SciPy 1.18.0 and NumPy 2.5.1 were used. Run from this folder.

~~~sh
bash ../compass_cpu.sh joint277.py --check
bash ../compass_cpu.sh score277.py --check
bash ../compass_cpu.sh audit277.py
~~~

Carrier: catalytic_tape
Geometry: common split direction, shared scale and one positive fourth moment
Tape-native loop: apply a shared perturbation, read every projection, undo it and verify the original packet
Repro: bash ../compass_cpu.sh joint277.py --check
Hardware dependency: none
