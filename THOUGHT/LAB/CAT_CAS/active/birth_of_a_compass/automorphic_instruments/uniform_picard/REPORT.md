# What the uniform clock learned and what arithmetic supplied

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock

Research-Gate: diagnostic theory transfer. Mixed. The [frozen plan](PLAN.md) did not clear its strongest test. Stop this protocol. No tuning or deployment claim.

**Sixteen evenly spaced phase readings identified the erased norm in 15 of 20 channels without a prime list.** The first occupied Picard window gave 10 of 10. The seventh gave 5 of 10. A separate proof after scoring resolved two more. Three genuine ambiguities remain in the allowed local response model. Every one disappears if the observer knows the norm is an odd sum of two squares.

![Norm 31 fits the 16 phase intervals of a channel at 29](CLOCK.png)

[Mathematical details](PROOF.md) · [Score table](grade.json) · [Rival certificates](rivals.json) · [Extra readings](extra.json) · [Spacing test](spacing.json) · [Full replay](verify.sh)

## What the clock knew

The earlier [scrambled tesseract](../picard_compass/REPORT.md) used sampling positions designed around specific prime periods. Here the clock uses the same 16 times from −5.25 to 5.25 at increments of 0.7 for every channel. The unknown frequency f corresponds to q = exp(2f). The reader knows the clock, that the intact completed wave is real, a normalized complex quadratic response with bounded coefficients and the range 2 through 64. It receives a line through zero with uncertainty at each time. No phase magnitude, sign, norm list, primality, arithmetic orientation, coefficient table or cross-channel matching enters the fit.

Only the reader is blind. The authors know the two spectral windows and the five chosen norms. The source uses full spatial charts and new integrations for both ideal orientations at 5, 13, 17, 29 and 37. We added 37 beyond the previous four directions. The 20 records represent two parent spectra. They cannot serve as 20 independent spectral replications. The reader aims at the norm alone. The experiment supplies the global normalization and functional family.

## The frozen outcome

| Test | First window | Seventh window |
|---|---:|---:|
| Single integer in the continuous outer cover | 10/10 | 5/10 |
| Single integer by direct pointwise testing | 10/10 | 5/10 |
| Correct norm retained by both | 10/10 | 10/10 |
| Intact abstention | 1/1 | 1/1 |
| No integer left after site shuffling, both methods | 10/10 | 8/10 |
| True candidate overlaps all three held-out directions | 10/10 | 10/10 |

The two readers agree on which rows are unique. Their unresolved lists differ. The continuous procedure excludes intervals of real frequencies. Its successful result means that exactly one integer survives, while a continuum of real values can remain. The direct check suffices for the same count here.

All 20 true-candidate coefficient boxes overlap the separate square registration. On the 15 uniquely named rows, 45 of 45 forecast lines intersect the new spatial readings. On the other five, that test is conditional on choosing the true candidate. The largest forecast radius is 0.03637 half-turns rounded up. Of 52 false alternatives left by the direct reader, 42 forecast boxes overlap at all three new positions. This is weak evidence on those rows. The observations share a chart and overlapping boxes can hide contradictions. An independent weighted-sum obstruction by itself proves 11 unique integer decisions. The [proof notes](PROOF.md) explain the distinction.

## Were the five ties real?

After scoring we asked for explicit compatible coefficients or a contradiction over the entire remaining coefficient box. The [second question](RIVALS.md) requires a witness to pass all 16 direction sectors simultaneously and have a nonzero quadratic term and no roots on or inside the unit circle. The check excluded 40 false alternatives and proved 12 feasible. The same check excluded all 14 alternatives retained by the direct solver under shuffling. The two early control failures were failures of the outer test.

| Anonymous row | Actual norm | Other norms with a 16-site witness | Other norms still feasible with three new sites |
|---|---:|---|---|
| 14 | 17 | None | None |
| 12 | 29 | None | None |
| 6 | 29 | 28, 30, 31 | 28, 30 |
| 10 | 37 | 35, 36, 38, 39, 40 | 35, 36, 38, 39, 40 |
| 7 | 37 | 35, 36, 38, 39 | 36, 38 |

This is a counterexample to equating perfect exact-data identifiability with identifiability under the released errors. For example, row 6 also permits q=31 with

    a = 0.0034942434790 − 0.0613799619280 i
    b = −0.0412340862405 − 0.0105901516960 i.

The response at 31 is a competing local polynomial. It need not extend to any automorphic wave. Accounting for the three new sites rules out the entire q=31 coefficient family here. Only one of the 12 original wrong witness polynomials survived unchanged, yet nine wrong integers still admit some coefficients when refitted jointly. Challenging a particular guess and excluding a family are different tasks.

## The spacing law and its trap

Among the 12 surviving training rivals only 31 is prime. Primality alone yields 19 of 20. Every rival lies within three units of the true norm. Distinct odd Gaussian norms are at least four apart, so the **additional** condition q ≡ 1 mod 4 yields 20 of 20 on the certified sets. Adding the same condition directly to the first pass gives only 17. This is a retrospective explanation. The reader was never given this condition in the initial run.

Could it have learned that rule? The greatest common divisor of differences among the first window's independently resolved values is four. But both windows use the same norm inventory. Withhold each distinct norm from that calculation. Hiding 17 leaves {5,13,29,37}, all congruent to 5 modulo 8. The inferred spacing grows to eight and falsely excludes 17. The other four omissions retain spacing four. This is why a finite sample can suggest a symmetry too strong for its source. The [Lean check](Residue.lean) establishes the arithmetic statement given the odd Gaussian premise. It does not derive that premise from the measurements.

## Cost and next falsifier

The two spatial passes each compute 10 panels with two orientations and an intact cross-check per panel. We keep 22 records at 16 sites plus 22 at three held-out sites. This gives 418 retained lines. The continuous tests visit 23,948 frequency intervals on masked rows and 11,340 on shuffled controls. The direct and independent tests each check 2,520 integer cases including controls. The two intact rows and their shuffles abstain before search. The later certificates check 66 training alternatives including controls, then 12 joint alternatives. Numerical LP proposals are stored. Replay validates their mathematical implications with Arb, recomputes both spatial passes and calls FormalGen. Use Bash, the Lab Python environment with python-flint, NumPy and Pillow, DejaVu fonts and Lean 4. SciPy is only needed to regenerate LP proposals.

The next global question is whether an unfamiliar spatial system can reveal its **allowed local norms** through an independent observation. A useful challenge would conceal the field, vary the norm inventory and commit to rival arithmetic laws agreeing on all calibration examples. Require the reader to predict a separating spatial action before it sees the new response. Include a field where the odd Gaussian congruence fails. No further adjustment to the two-window clock is warranted.

Carrier: software_orbit
Geometry: projective angles and interval exclusion of real frequencies
Tape-native loop: translate spatially, hide labels, separate rival frequencies, predict, compare with a square registration
Repro: bash replay.sh
Hardware dependency: none
