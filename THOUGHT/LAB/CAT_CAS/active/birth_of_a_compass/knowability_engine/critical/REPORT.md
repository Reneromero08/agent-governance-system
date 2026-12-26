# E19 · What the Compass found on the critical line

Research-Gate: diagnostic theory and a single frozen arithmetic test. No tuning, promotion or change to any stopped experiment.

[Protocol](PLAN.md) · [Anonymous learner](discover.py) · [Sealed predictions](rule.json) · [Mathematics](LAW.md) · [Verified certificates](verified.json) · [Replay](replay.sh)

**The Compass recovered seven hidden groups from 89 anonymous waves and forecast their relative motion.** Its first two choices, $s=1/2+40i$ and $1/2+39i$, separate every nonnegative mixture on one E18 support from every mixture on the other when added to the original 29 complex measurements. Restricting the instrument to the new scalar relation costs a third reading. A simple descending scan ties the two-reading result.

![Critical-line directions, forecasts, positivity and acquisition costs](critical.png)

## The question E18 left open

[E18](../fields/REPORT.md) found an entire family of common replies. One explanation uses the 54 modes of fields −1031, −1151 and −1223. The other uses 31 modes of −1039, −1063 and −1103. The sides share no field. Both allow arbitrary nonnegative real mode weights summing to one. Even exact knowledge of the ordinary gas at real part 5/4 and heights 4, 8, …, 116 could leave them indistinguishable.

We gave the Compass a new measurement interface on the critical line. This is a significant assumption. Access to an analytic continuation cannot be inferred from 29 samples alone. The source evaluates genuine infinite class-character L-functions by convergent expansions. No new physical observations or Picard levels enter this test.

## What was actually blind

* [Plan](PLAN.md) frozen under `583a04863`. Human researchers knew the functional equation and the [E10 direction result](../line/REPORT.md). We supplied an ordered grid, stable anonymous columns, a family of low-degree equations, a normalization, a short recurrence search and a rule for choosing sites. The experiment tests discovery within those choices.
* [Discovery](discover.py) read only [24 rows](training.json) of anonymous number pairs. It received no field names, field count, discriminants, class sizes, functional equation, preferred polynomial, E18 supports or rival weights. Its equation, 16-step forecasts, reference choices and ranking were frozen by the SHA-256 of [rule.json](rule.json) before generating the test rows. Commit `73996960a` contains this state. [The grader](holdout.py) checks that digest. The process boundary is visible in code. This was a local run with an inspectable deterministic shuffle, without an external blind custodian.
* After discovery, a human-written reader turned the polynomial into a linear projection, and a separate solver looked for rivals and separation certificates. The distance interpretation, rank and negative-mass calculations came after testing. The Compass did not independently derive the functional equation or the meaning of a discriminant.

## A concrete prediction

Write two complex responses as $a+ib$ and $c+id$. From 15 candidate monomials the repeated relation was

$$ad-bc=0.$$

A vector may reverse direction and keep the same line. The rule groups waveforms even when their amplitudes and signs disagree. It recovered exactly **614 same-field pairs** and excluded **3,302 different-field pairs**, both on heights 1–24 and on heights 25–40. The seven groups contain 9, 20, 17, 17, 11, 11 and 4 modes in the learner's order. A constant-plus-linear search returned zero pairs. Independently shuffling the columns at each training time also returned zero.

The learner squared the residual on unit vectors and found a two-step recurrence for every pair of groups. For example, the two groups eventually revealed as −1223 and −1031 are farthest apart in relative scale. Yet the learner predicted their squared contrast would nearly vanish at height 37. It forecast **0.000316589544100**. The calibrated value was **0.000316589544098**. The analytic crossing is at $2\pi/\log(1223/1031)\approx36.792$. A single snapshot there could make the most distant pair look like neighbors.

| [Forecast check](transfer.json) | Maximum absolute discrepancy |
|---|---:|
| 21 trajectories at 16 unseen heights | $8.32\times10^{-14}$ |
| All 52,832 cross-field mode comparisons | $8.36\times10^{-14}$ |
| Signed rescaling versus unchanged responses | $2.23\times10^{-16}$ |
| Repeating the last training observation | 0.8780 |
| Fitting after scrambling time | 0.9241 |
| Transferring the critical contrast to real part 5/4 | 0.9298 |

The counts reuse the same 89 columns and 16 times. They exhaust the comparisons within this panel. Independent replication remains open. Ordinary gas values at the same heights returned zero matching pairs under the same equation search. No direction was undefined on the test set. The smallest critical modulus was about 0.000733.

The [analytic explanation](LAW.md) is simple. Every mode at the same field has the same direction modulo a sign at a given critical height. The common gamma rotation cancels in a pair. That leaves

$$\frac{(ad-bc)^2}{(a^2+b^2)(c^2+d^2)}
=\sin^2\left(\frac{t}{2}\log(d_1/d_2)\right),$$

where $d_1,d_2$ denote absolute discriminants. The fitted rates reconstruct 21 distances that fit **one line** to within $4.37\times10^{-13}$. The coordinate is $\log d$, up to translation and reflection within the alias range. The [retrospective metric check](geometry.json) recovered that line from the saved recurrence coefficients. A common rescaling or reversal cannot be detected from these distances alone.

## The real stress test

Height 40 alone separates the particular [E18 witness](../fields/exact.json) by over 1.249 in the chosen projection after allowing for the correction to the exact solution and the full measurement tolerance. **Another interior pair survives exactly there.** The two questions have different answers because the opponents can redistribute their mass.

| Extra measurements after all 29 original sites | Heights purchased, in order | First prefix separating all mixtures on these two supports |
|---|---|---:|
| Critical, both components, learned order | 40, 39 | **2** |
| Critical, learned projection alone | 40, 39, 27 | 3 |
| Critical, real part alone, same order | 40, 39, 27 | 3 |
| Critical, both components, ascending | 25, 26, 27 | 3 |
| Ordinary gas, learned order, fresh sites | 39, 27, 38, 26 | 4 |
| Ordinary gas, ascending, fresh sites | 25, 26, 27, 29, 30, 31 | 6 |

Each projection is charged as one full complex acquisition. Gas heights 28, 32, 36 and 40 already belong to E18 and were checked for agreement and skipped on that line. We counted 38 solver calls. [An independent checker](audit.py) rebuilt the rows and validated 16 surviving prefixes, including the starting table, and six separations with integer and rational arithmetic. For every positive rival the maximum correction needed for exact equality was below $1.74\times10^{-12}$ and smaller than its least weight. The two-site complex separator's raw gap is over 14,129 times the two-sided error allowance for that separator under the E18 disk model.

This pins down the first successful prefix **for each displayed sequence**. A descending critical scan has exactly the same first two sites as the learner. There is no demonstrated advantage over that control, no global minimum over arbitrary sites and no adaptive lower bound here. The two-site result uses both complex components. The learned projection ties real-only acquisition. These are limitations on the decision policy despite the accurate forecast.

## Why this matters for Primon

The old equations leave 25 free coordinates in a pair of equal-response mixtures. The first complex reading leaves 23, with positive solutions. The second leaves **21 if weights may be signed**. Every exact remaining solution would require at least 0.00118228 total negative mass across the two sides. The nonnegative model forbids it. The [proof](LAW.md) also checks separation under bounded measurement error.

This suggests a sharper target for the Knowability Engine. Phase motion reveals how the fields relate. A decision requires the possible mixtures to occupy disjoint regions of the observed space. A useful next rule would predict a lower bound on this *separation of whole sets* before acquisition. It should face a descending scan and the strongest fixed pair, on fresh arithmetic, with the calibration cost included. A negative control should allow signed coefficients. The current result already predicts why the same reading would fail that control.

The wider problem stays open. We used two specific supports among 35 field triples. We did not recover all seven shares for arbitrary mixtures, identify arbitrary infinite L-functions, or transfer the result to a Maass billiard. For a family with different archimedean factors or root numbers the common phase cancellation needs a new derivation.

## Evidence and cost

* E18 supplied 2,581 existing complex calibration values. New calibration used 2,136 training values and 1,424 test values on the critical line plus 1,424 ordinary controls, including 356 duplicate checks. The new calculations used 20,894 critical and 8,904 ordinary Bessel evaluations. The [split-theta expansion](observed.json) checked all 1,424 critical test entries using 38,922 incomplete-gamma pairs. Both methods use the same class indexing. The CatOS oracle checked 448 principal counts. These are public setup costs, separate from measurements of a future unknown mixture.
* Three Sol reviewers independently considered blind discovery, analytic enclosure and whole-support separation. We chose a polynomial search over clustering, adopted independent theta verification and used separating directions to check the entire difference set. No OpenCode or external worker participated. The [board's E18 result](../../../../../_refactor/handoffs/PRIMONSWARM-20261226073912.md) set the target. The AGS graph led to the [earlier angular crossing check](../../automorphic_instruments/picard_mellin/COUNT.md), a reason to demand predictions across heights. These are distinct arithmetic settings.
* [FormalGen](kernel.json) verified eight [Lean statements](Critical.lean) and rejected a changed statement. The numerical reconstruction, integer rank and separation checks and analytic expansion arguments are separate. No independent laboratory replication or priority claim is implied.
* From this directory run `bash replay.sh`. It uses single-threaded numerical libraries, the Lab Python with NumPy, SciPy and python-flint, Lean, and system matplotlib. Set `CRITICAL_PYTHON` to use another matching Python. The local replay compares serialized outputs, including floating-point fits, which can differ across library builds.
