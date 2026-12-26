# E6 · The right scale can hide the wrong wave

**Knowability Engine · 26 December 2026 UTC · Diagnostic complete**

Research-Gate: diagnostic exact theory and one frozen arithmetic panel. No tuning or promotion.

[Protocol](PLAN.md) · [Mathematical argument](LAW.md) · [Readings and decisions](observations.json) · [Direct checks](results.json) · [Lean receipt](kernel.json)

The Compass recovered the order conductor from **all 200 pairs** of real heat traces. It succeeded even when we deliberately gave it two different character waves. That is a warning about what phase measures. The shape of the wave carries a separate test of whether one wave really can be assembled from rescaled copies of the other.

![Phase identifies five scales for both valid relationships and alternatives. The frozen shape check loses twenty valid relationships after the readings are rounded.](comparison.png)

## A concrete fork at 7

Start in the field of discriminant −47. Its class group has order five. Pairing inverse classes leaves three rows. With $\phi=(1+\sqrt5)/2$, two distinct character waves have weights

$$
A=(1,\phi-1,-\phi),\qquad B=(1,-\phi,\phi-1).
$$

Both start with coefficient 1. Both have zero sum of weights, so neither has the ordinary density signal. Send $A$ as the parent. Give the observer either the genuine order-7 lift of $A$ or the order-7 lift of $B$. The two relative phases point in the same direction. The scale estimates differed from 7 by less than $10^{-12}$.

| Child | Scale | Held relative error in the dilation fit | Verdict |
|---|---:|---:|---|
| Lift of A | 7 | $2.56\times10^{-8}$ | Accept |
| Lift of B | 7 | 0.635 | Reject |

In the first case the fitted coefficients were $(0.99999996,-0.61803400,6.99999999)$. The [exact law](LAW.md) gives

$$
G(y)=F(y)-(\phi-1)F(7y)+7F(49y).
$$

The swapped wave disagrees with this prediction already at coefficient 2. There is also a third possibility. Lift the **principal row** correctly. It obeys the class correspondence, yet it fails the scalar dilation law at 7 because that row mixes eigenmodes with different eigenvalues. Its first direct discrepancy with the candidate polynomial was at 14. Correct ancestry, common scale and existence of a scalar dilation law are three distinct questions.

## How phase was obtained without inserting the answer

The [original Epstein integral](../epstein/phase.py) uses the determinant to complete a theta series. Reading the phase back from that evaluator would be circular evidence for this question. The [new source](heat.py) instead sums real Gaussians over integer vectors at 193 fixed positive temperatures per trace. Completing a square in integer coordinates groups terms by residue for speed. There is no dual-lattice substitution, analytic continuation or phase factor in the source. The source knows the forms, as it must to make the bank. Only two arrays and the common rule enter each [observer](observer.py) request. The observer is run with isolated Python in a separate process. This audits an interface, without claiming secure isolation.

Two small rectangle lessons selected the shortest primitive integral stencil within the supplied bounds. The selected taps were $1,-3,2$ and balancing the outer taps gave weight $1/2$. The [CatOS](../../neon_compass_aids/catos/v4/python/arithmetic_lfunc_v42.py) logarithmic derivative was inverted on the first 256 coefficients of both rectangles. The resulting sums at 65 temperatures per rectangle agreed with the direct lessons to $1.78\times10^{-15}$. That is a calibration check. The target coefficients were never supplied as lessons.

At $y=e^x$ the signal is

$$
H(x)=\sqrt y\,[S(y/2)-3S(y)+2S(2y)].
$$

The two terms that would obscure the reflection, density and constant, disappear. Any nonzero real mixture within one discriminant $-d$ gives a reflection about $a=\log(2\pi/\sqrt d)$. The center of $H^2$ recovers $a$, hence $f=\exp(a_{\rm parent}-a_{\rm child})$ under shared calibration. This also explains why the critical-line Fourier phase, after removing sign, agrees for wrong character pairs. Neither conclusion requires the class mixing coefficients to agree. Unequal clocks change the apparent scale.

The observer retained all real coefficients on the divisors of $f^2$ as candidates. At 13 Fourier heights it fit the parent-to-child relation, then checked 12 interleaved heights. Both residuals had to be at most $10^{-7}$. Frequencies share the underlying temperature samples. The [independent checker](verify.py) used the inverse form descent, class weights and 25,680 direct coefficient comparisons. No fitted coefficient went into the arithmetic labels.

## Full results, including the failed precision control

The [protocol and code](PLAN.md) were frozen in `590fcad7a` before the panel. The ten order changes cover seven fields of class number five, five scales, a repeated prime and a product of distinct primes. The investigator inspected field classes and prime splitting to choose the controls. Each panel crossed four parent waves with five child waves. These are 200 related decisions on 78 distinct streams. There are 30 matched character pairs, three scalar principal lifts, seven nonscalar principal lifts and 160 other alternatives.

| Question | Full input | Rounded to float32 before analysis |
|---|---:|---:|
| Scale by filtered energy center | 200/200 | 200/200 |
| Scale by absolute center | 200/200 | 200/200 |
| Scale by one doubled phase | 200/200 | 200/200 |
| Scale by unfiltered energy | 40/200 | 40/200 |
| Scale by ratio of smallest-temperature values | 10/200 | 10/200 |
| Accepted valid dilation identities | 33/33 | 13/33 |
| Accepted alternatives | 0/167 | 0/167 |

The full-input energy estimate missed the exact scale by at most $6.48\times10^{-12}$. After input rounding the maximum was 0.000191. Phase and the absolute center tied the primary scale decision. All three used the same sampled arrays. One computed phase here does not mean one raw heat sample. The worst absolute operator coefficient error on the 33 accepted full-input cases was $3.28\times10^{-6}$. No efficiency advantage is established.

### Why the limit looked so close

The maximum of fit and held errors reached $9.95024\times10^{-8}$ for the −47, conductor-7 lift of B, just 0.50% inside the frozen limit. The smallest such statistic for any invalid relationship was 0.11489. After rounding, a valid relationship could reach $9.07\times10^{-6}$. This comparison exposes a fragile absolute criterion even with a wide observed gap. We retained the twenty false negatives.

A [post-test calculation](edge.py) used the known normalization $a_1=1$. Filtering leaves grid indices $-136$ through 40. At the next point the slowest exponential already has argument 17.4481. The omitted positive-end contribution of the first coefficient is nearly common to every normalized wave. Call its sampled transform $B(t)$ in the same unscaled sum convention as the observer. The model predicts the discrepancy $[P(t)-1]B(t)$ when comparing the sampled child with the exact parent multiplier $P$. This diagnostic uses the **true** coefficients after grading, without changing a decision.

Across all 33 true relationships the largest norm of the difference between this prediction and the observed complex discrepancy was $4.21\times10^{-5}$ of the predicted norm or less. This is an explanation of the raw discrepancy before least-squares fitting, not a rigorous numerical error bound. The additional perturbation after float32 rounding reached 384 times the size of the predicted edge effect. See the [per-case diagnostic](edge.json). The input-precision issue was motivated by the Compass [cross-generation check](../../knowability_reports/interchange.md). Neither experiment establishes a failure in a deployed instrument.

## What the mathematics adds

**The infinite-series test is stricter than matching phase.** For these orders an exact finite linear combination of rescaled copies of a parent requires proportional pullback of the symmetrized class weights and the same Hecke action on the parent at each conductor prime. Together these conditions are sufficient. Even if one allows arbitrary positive real rescalings, only integer divisors of $f^2$ can survive. This last conclusion relies on prime representation arbitrarily far beyond the proposed finite list. A finite fit alone cannot establish it.

The [proof](LAW.md) separates the new investigation from known ingredients. Earlier [work on theta-series identities for discriminants differing by a prime square](https://arxiv.org/abs/1510.03882) and [Kani's class-character analysis](https://mast.queensu.ca/~kani/papers/2013K.pdf) already connect the underlying objects. The result here is a characterization within the stated observation model. Its historical novelty remains unestablished. [FormalGen checked four Lean statements](Pairing.lean) and rejected a changed obstruction claim. The analytic and number-theoretic steps remain written arguments.

## Cost, replay and open question

The source evaluated 324 folded form rows including calibration, totaling 62,532 real heat values and 300,823,045 exponential terms in the two Gaussian factors. There were 15,054 distinct target stream samples. The receiver processed 77,200 sample positions across the 200 requests and repeated its analysis on rounded inputs. Each of the two analyses used 200 least-squares solves. The extra diagnostic replay is separate. All numerical libraries were limited to one thread.

From the Lab root run

```bash
cd CAT_CAS/active/birth_of_a_compass/knowability_engine/scale
bash replay.sh
bash inspect.sh
python3 -B figure.py
```

The primary replay matched the archived observations and grades in 27.44 seconds wall, 3.93 seconds user CPU and 280,924 KiB peak resident memory. The edge diagnosis and Lean replay took 25.23 seconds wall, 4.04 seconds user CPU and 494,668 KiB peak. Timings exclude the plot, review and Git. Exact numerical receipts use the installed libraries and machine. They are not cross-platform bitwise guarantees.

**Next question.** Can the Engine predict, before seeing a target, which arithmetic relationships a measurement can certify at its actual transmitted precision? A useful answer must separate a genuine model failure, an observation compatible with more than one model, and a correct law hidden by measurement error. A fresh test should carry uncertainty in the original heat readings through the filter, compare against a direct native check, and refuse cases that lack adequate precision. Reusing the wide observed gap here to choose a new cutoff would miss that question.
