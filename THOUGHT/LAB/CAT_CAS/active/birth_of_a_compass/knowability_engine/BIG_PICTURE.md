# The geometry of knowability

**Resumption note after E27** · [Which prefix fixes a prime?](shells/REPORT.md) · [Amplitude and moments](amplitude/REPORT.md) · [Strategic review](REVIEW25.md) · [E25](phases/REPORT.md) · [E24](multiply/REPORT.md) · [Read the program ledger too](PROGRAM.md) · [E23 results](faces/REPORT.md) · [Engine index](README.md) · [E22 results](future/REPORT.md) · [Proofs and limits](future/LAW.md)

Research-Gate: diagnostic synthesis and conditional theory. No new run, tuning or promotion.

**The question to keep in view is which distinctions an observer can afford to forget before knowing what it will be asked.** Raúl's sketchbook idea of stacked dimensions and recurring phase motivated a search for one geometric account of the waves, their observations and the information lost in between. Keep looking for the invariant first. Use a computation to find where it fails.

## The shape depends on what the axes represent

* **States.** A normalized positive mixture of $n$ known modes is a point $w$ of the simplex $\Delta^{n-1}$. The smallest face containing it has dimension $k-1$ if exactly $k$ weights are positive. This describes the space of weights. A measurement can collapse different points of that space.
* **Questions.** With each coefficient bounded in magnitude by one, the possible linear questions $c$ fill the cube $[-1,1]^n$. The answer is $c^\top w$. On six field totals the 64 corners contain two constant questions. Pairing each remaining sign vector with its negative gives the 31 complementary cuts of E21. A common additive offset changes no comparison between normalized states. The effective question geometry for comparisons is the cube projected along the all-ones direction.
* **Knowability.** A record leaves a set of compatible states. A later question is exactly answerable if it agrees throughout that set wherever its promise applies. Its worst possible answer gap over a pair of states is measured by

$$\sup_{\|c\|_\infty\le1}|c^\top(w-v)|=\|w-v\|_1.$$

The revealing corner chooses the signs of $w-v$. This is where the cube and simplex meet. The same record can preserve every field question and erase a distinction that matters to the very next prime.

**Entropy as boundary** is the working hypothesis. Operationally, a binary question has one bit of worst-case residual Hartley entropy if even one record admits both answers, and zero if every legal record settles it. For numerical questions use the compatible answer range at the required precision. Dimension, uncertainty diameter and bits measure different things. The repeated cube is explained here by the allowed questions. A universal physical polytope, thermodynamic interpretation and identification with the Ruliad remain philosophical hypotheses.

## What survived the experiments

| When the observer learns the question | Evidence |
|---|---|
| [E20 · Before measuring](entropy/REPORT.md) | Question-specific scalar projections preserved the earliest decisive full-complex prefix on all 20 cuts. |
| [E21 · After recording, with field groups known](common_record/LAW.md) | Four affine coordinates suffice for every balanced split. Five are necessary and sufficient for every split. The five-total record admits a collision for each of 2,870 same-field mode pairs. |
| [E22 · After recording, with the grouping withheld](future/REPORT.md) | The 256 prime sign groupings together force all 104 or 146 continuous mixture coordinates on the two calibrated panels at tolerance $1/8192$. At least one prime distinguishes each of the 2,870 pairs. The reader still needs the later arithmetic dictionary. |

![How successive prime groupings expose independent directions](future/future.png)

## E23 · Can arithmetic reveal the occupied face?

**Original pre-experiment deduction.** The [pure-mode multiplication law](menu/LAW.md) suggests a way to read mixture geometry directly. For distinct primes $p,q$, assume $a_{pq,i}=a_{p,i}a_{q,i}$ for each pure mode $i$. Write $\bar a_m=\sum_i w_i a_{m,i}$. Then

$$\bar a_{pq}-\bar a_p\bar a_q
=\sum_i w_i(a_{p,i}-\bar a_p)(a_{q,i}-\bar a_q).$$

For two modes with weights $t,1-t$, this equals $t(1-t)(a_{p,1}-a_{p,2})(a_{q,1}-a_{q,2})$. One insensitive prime can hide a real mixture.

Use **two disjoint prime sets** with response matrices $P,Q$ restricted to the $k$ active modes. Write the positive active weights as $w$. The rectangular matrix of these residuals is

$$C=P\bigl(\operatorname{diag}(w)-ww^\top\bigr)Q^\top.$$

The middle matrix has the all-ones vector as its kernel because its quadratic form is weighted variance. Its image is the zero-sum space. If both $P$ and $Q$ are injective on that space, the rank of $C$ is exactly **$k-1$**, the dimension of the occupied face. Otherwise the rank only gives a lower bound on that dimension. E22's full-bank certificate does not establish injectivity for two disjoint banks.

**What could break this?** A repeated prime needs a separate prime-square law. Arbitrarily small weights can push genuine directions below the noise floor. A two-mode mixture gives zero residual if either bank sees both modes identically. An instrument fault can manufacture a residual. [Study 305](../automorphic_instruments/picard_phase305/STUDY305.md) is a related covariance example in a different model.

**Original test design.** Withhold active identities and weights. Obtain the mixed composite readings independently of the inferred mixture. Constructing them from the fitted weights would build the prediction into the test. Compare against direct inversion, pure modes and deliberately mismatched composite readings. Require a certified gap above uncertainty before naming a rank. If only a lower bound survives, report it. Keep the other E22 question open too — can anonymous calibration predict a fresh prime response before its arithmetic identity is disclosed?

## E23 changed the question

[The rank test](faces/REPORT.md) certified 11 of 22 standard counts. Panel B's right bank missed a direction through 34 character modes. A 146-mode and a 147-mode mixture have equal rank but different readings. Always distinguish an invariant of a summary from information retained in the full observation. The calibrated left bank was enough for all 22 counts with the minimum-weight promise.

**The new invariant is the family of answers still possible on the same observation.** For a question $q$ and measurement fiber $\mathcal F(Y)$, track $q(\mathcal F(Y))$. State its diameter for continuous answers or the logarithm of its cardinality for discrete ones. If measurement precision matters, specify resolution. A change of coordinates acting on both the states and the question preserves these answer sets.

![Where 139 independent optional modes fit into one record](faces/cube.png)

In [the panel B example](faces/REPORT.md#a-cube-inside-the-uncertainty-set) every normalized linear answer varies by less than $3.65\times10^{-7}$, while exact membership has 139 Hartley bits left and counting has 7.1293. The question cube of E22 and this cube have different axes. Here the axes are independent small additions to an eight-mode mixture. The polytope can be very narrow and still touch many faces. A known minimum weight moves the allowed states away from the boundary and resolves membership. Seek this distinction in every new representation.

**E23 handoff.** Test measurement invention without naming the modes or supplying class labels. Require a target the additional reading really could settle. Tiny unrestricted weights can hide from every fixed finite collection of bounded readings with positive slack. Use a margin or a continuous target. Check against an independently computed withheld coefficient and a simpler alternative. Keep the route to anonymous critical-line observations explicit.

## E24 · The remaining questions have their own geometry

Given observations $H$, let $K=\ker H$. Two linear questions that differ by a row combination of $H$ need the same extra information. At an interior point the space of unresolved linear questions is the dual of $K$. For a one-dimensional kernel with direction $d$, the ratio $fd/cd$ tells how the error of one new channel $c$ reaches target $f$. The ratio survives a joint change of coordinates. The [proof](multiply/LAW.md) treats exact and finite-resolution claims separately.

On [two critical-line families](multiply/REPORT.md), the Compass used mixed calibration to learn how a prime acts, then selected the strongest of 96 products in each family without having measured any candidate. One extra scalar settled 32 future product questions on each of two simplices. Some of these were impossible to settle on the baseline, so one is also necessary. A single prime and another wave height tied. Even the first pair of active factors was sufficient. Stop ranking on these data.

The result uses paid measurements of every individual factor and auxiliary products. **The unresolved question is how to hear a genuinely new prime in the waves.** At height 105 the complementary quadrature was redundant for one family and sufficient for the other. A common functional-equation phase can hide distinctions inside a subspace. Look for the dimension of this subspace in anonymous blends, test singleton identification against repeated-phase ambiguity and make predictions before seeing any prime channel. Separate what came from the model from what was learned.

## E25 · The same phase can hide different answers

Read the [E23–E25 strategic review](REVIEW25.md), [E25 evidence](phases/REPORT.md) and [geometry](phases/LAW.md) before choosing another measurement. Two records can have identical exact phase totals while a prime distinguishes the modes inside a single total. For block masses $m_g$ and question $c$, the range width is the sum of $m_g$ times each block's spread of $c$. A segment times a triangle leaves three dimensions. Its sign questions survive in a fraction $1/8$, but the actual prime questions have their own distribution.

**Always separate the raw wave, the summary and the certificate.** Which worlds can share the raw measurements under the stated prior? Which extra worlds become possible after compression? How much larger is the interval the proof returned? An algorithm abstaining is evidence about the algorithm. Demonstrating loss requires two alternatives or an exact range. E25's two kinds of abstention had different causes.

The next candidate is the Fourier transform of the signed amplitude after completion, with its entire infinite tail accounted for. Test whether a prime coefficient can be extracted inside a repeated phase and transported along an independently verified ideal-class relation. Require fresh arithmetic. The [review](REVIEW25.md) gives the deduction and falsifiers.

## E26 · The information in a phase group

[The wave reader](amplitude/REPORT.md) recovered a first moment on 32 new blends using 47 or 48 complex heights. Five extrapolation weights canceled four unwanted coefficients. For a prime in the same inverse ideal class, one answer interval sufficed. On discriminant $-6151$ an exact first answer for the middle blend still permits **65,027** answer intervals for a different prime class. [The picture](amplitude/amplitude.png) shows a 28-dimensional simplex viewed through its first two moments.

Prime 2,000,539 is a first moment in one field and a second moment in the other. Its arithmetic setting determines the question. A second moment distinguishes the spread of modes even when the mean is fixed. Signed amplitudes retain information lost by replacing a wave with a phase total.

**New deduction for E27.** Ask for the distance from the target question to the span of the measured ones, with a penalty for magnifying input errors. [The dual proof](amplitude/LAW.md#6-prediction-for-a-different-experiment) gives the exact worst-case radius on a simplex and a rival pair at its boundary. Use it to demand both a decoder and the obstruction to doing better. Charge any supplied dictionary separately. For a class generator the attainable questions are cosine moments, so the state projects to a convex hull of points on a polynomial curve. This is a concrete higher-dimensional polytope to test. A second-moment measurement can exploit the fourth coefficient of the wave because $a_4=1+2c_2$ at a split 2.

## E27 · A question can be deep in one projection and shallow in another

[The shell experiment](shells/REPORT.md) puts two measurements in the **same** simplex. A prime requires 24 consecutive cosine moments, yet the third coefficient already answers it. A sum needs norm six. The two terms of that sum can remain indistinguishable individually through norm 350 or 521. Two interior mixtures show this exactly. At radius $2^{-16}$ those records have zero residual bits for the sum and at least 13 for the difference. The same two waves already separate at height zero at high precision.

[The invariant](shells/LAW.md) is the target's variation along the directions still allowed by the observations. Each sequence of measurements picks a different sequence of subspaces. An invertible change of coordinates applied to state, observations and question leaves the attainable answers unchanged. Replacing a record by a summary can enlarge their range. A long identical prefix is a precise statement about that projection.

![Two dimensions of measurement cost and two raw wave gaps](shells/shells.png)

**E28 hypothesis.** In the exchange between the two leading-six forms, the first unequal coefficient is at $(d+1)/24$ while the first angular harmonic has Bessel argument $\pi\sqrt d/6$. The former counts lattice shells. The latter controls the signal in an entirely different measurement. Before seeing fresh waves, predict the first disjoint error boxes including complex phase. Then ask whether a different variation across the simplex can undo the separation. Finding a height that breaks a chosen tie and certifying the question across the whole fiber are separate achievements.
