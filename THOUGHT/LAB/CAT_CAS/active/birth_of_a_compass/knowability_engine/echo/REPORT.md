# Three gas readings can certify a single branch

**Knowability Engine E7 · 26 December 2026 UTC**

Research-Gate: diagnostic arithmetic and mathematical evidence. No optimization or promotion. [Frozen plan](PLAN.md) · [Forecast](forecast.json) · [Argument and counterexamples](LAW.md) · [Packets](results.json) · [Lean receipt](kernel.json)

At discriminant **−251**, a single character and a mixture of that character with two others both report $(1,1,1)$ at two fractional bits. Even the fourth reading is 1 for both. A more intelligent decoder cannot resolve this collision. With the arithmetic precision budget computed before reading the waves, the same instrument distinguished all **40 single waves and 141 mixtures** in six fields. This is a test of infinite class-character series at $s=2$ under a precise family of interventions.

![The moment plane for discriminant minus 251 and resolution counts at five precision budgets](moments.png)

## The useful distinction

At a fixed temperature, going from an order conductor $p$ to $p^2,p^3,\ldots$ never buys an independent second moment. Every one of those readings is forced by the first two values. Find a **different** prime $q$ acting on the same folded ideal class and include their product $pq$. The new reading supplies the missing square. At real $s>1$ the infinite series themselves reweight the hidden components by positive numbers. A measured variance of zero now has a precise interpretation.

The three readings are the parent $F$, its primitive restriction $G_p$, and the joint restriction $G_{pq}$. At a match the fourth value $G_q$ is determined. Write $x=F$, $y=G_p$, $z=G_{pq}$, $A_j=1+j^{-3}$ and $v=A_q x-(p/q)^2(A_p x-y)$. Then at $s=2$

$$
\mu=p^2(A_p-y/x),\qquad
\operatorname{Var}(\lambda)=(pq)^2(xz-yv)/x^2 .
$$

The individual responses are $\lambda_j=2\cos(2\pi j/h)$. At −251 the three-mode mixture has mean about −0.216 and variance 1.546. The overlaid point on the curve at the same mean is a geometric reference, and need not be an available character. The actual pure mode in the coarse tie is $j=3$ with mean −1.802. Its exact variance is zero.

| −251 example, $p=3$, $q=23$ | 2 fractional bits | 30 fractional bits, numerators over $2^{30}$ |
|---|---|---|
| Pure mode 3 | (1, 1, 1) | (947257885, 1171997036, 1176085547) |
| Equal mean of modes 1, 2, 3 | (1, 1, 1) | (1079285154, 1145119923, 1146031292) |

## What the observer did

The investigator supplied the class-action representation, determinant and noise model. The receiver enumerated candidate primes, reconstructed their positions from integer representation counts, rejected any pairing with a flat or reversed comparison, chose the first surviving prime, and set the bits. The receiver then saw one packet at a time with $h,p,q,b$. The fourth reading, true character support, other packets, spatial forms and class labels were excluded from its three-word decision. The [receiver](instrument.py), inputs and forecast were committed in `1cc8f43c8` before generating gas readings. The designer checked incidence for feasibility in advance. These are structured arithmetic challenges without statistical independence across mixtures.

| $D$ | $h$ | $p$ | $q$ | Eligible / checked | Sufficient bits | Cases resolved | Smallest observed mixed distance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −151 | 7 | 5 | 31 | 5 / 33 | 32 | 12 / 12 | 1.88 × 10⁻⁶ |
| −167 | 11 | 3 | 61 | 2 / 35 | 36 | 23 / 23 | 2.97 × 10⁻⁷ |
| −191 | 13 | 3 | 97 | 2 / 35 | 39 | 30 / 30 | 6.68 × 10⁻⁸ |
| −251 | 7 | 3 | 23 | 6 / 35 | 30 | 12 / 12 | 1.05 × 10⁻⁵ |
| −311 | 19 | 3 | 109 | 2 / 35 | 43 | 57 / 57 | 9.24 × 10⁻⁹ |
| −383 | 17 | 3 | 149 | 1 / 35 | 43 | 47 / 47 | 7.67 × 10⁻⁹ |

Only **18 of 208** companions passed. Choosing the next prime, or the next nonprincipal split prime, passed in **0 of 6** fields for either rule. Direct incidence agreed with the predicted passing sets. Each field has a verified pair whose order reverses under a wrong nonprincipal choice. A separate inert control produced a singular determinant for all 181, including all 141 mixtures. For arbitrary positive mixtures, a wrong split companion can also give an exact false zero at one temperature by cancellation. The proof constructs this counterexample by continuity.

Here distance means $|xz-yv|/(x+y+v+z)$ in the four-coordinate space. At positive inputs it is the smallest maximum-coordinate perturbation reaching any singular matrix. Singularity alone need not be arithmetically realizable. The **19 coarse packets** shared by both labels are actual arithmetic ambiguities, counted within field at two fractional bits. At higher precisions the recorded bank has no cross-label duplicate triples. Many decisions still remain open because the observer protects the whole promised family rather than looking for duplicates in this finite panel.

## Simpler instruments and costs

All entries below count **correct decisive calls** out of 181. All other calls were open. No wrong decision occurred.

| Fractional bits | Two values, exclude incompatible tones | Three values, inferred fourth | Four measured values |
|---|---:|---:|---:|
| 2 | 0 | 0 | 0 |
| 8 | 118 | 0 | 0 |
| 16 | 141 | 17 | 19 |
| 24 | 141 | 134 | 133 |
| Field bound, 30–43 | 141 | 181 | 181 |

The two-value screen won on early detection. It only tests whether a pure response remains possible in the ratio interval. It cannot certify purity by that rule. The table does not prove every two-reading method fails. Reading a fourth value separately can move a rounded estimate in either direction. The apparent one-case advantage at 24 bits conveys no general superiority.

With **direct coefficient access**, $a_{p^2}+1-a_p^2$ settled all cases in the independent check. Under that access contract it is simpler. Here the inputs are spatially evaluated gas values from different orders. With arithmetic data available a sensible strategy is to choose the cheaper access first. The experiment did not benchmark a learned controller.

* Preparation involved 1,694 form counts across the six programs, including prime powers up to 19,683. There were 13,018 index-line trials and 11,649 reduced rows across the parent, selected conductors and inert controls. Rows were reused across all characters and mixtures.
* At the predicted precision the three-value protocol would deliver 543 scalar readings with 21,642 fractional bits, compared with 724 readings and 28,856 fractional bits for four. Integer parts, headers, search and generation are additional costs. The stored audit includes all four words at all five budgets. The 25% payload difference is a logical count.
* Original generation and scoring took 38.04 s elapsed, 16.44 s user CPU, 288,812 KiB peak RSS in this run. Replay including the theorem checker and figure took 29.79 s elapsed. Times depend on shared host load.

## Independent reconstruction

The [spatial source](spatial.py) enumerates primitive index lines, reduces the child forms and checks coverage against the reduced-form catalog. Each individual form $Q=(a,b,c)$ with $H=\sqrt{4ac-b^2}/(2a)$ is evaluated independently of the predicted multiplier. For one representative per pair of opposite nonzero vectors,

$$
Z_Q(2)=a^{-2}\left[\zeta(4)+\frac{\pi}{2H^3}\left(
\zeta(3)+2\sum_{m=1}^\infty\sigma_{-3}(m)
(1+2\pi mH)e^{-2\pi mH}\cos(\pi mb/a)\right)\right].
$$

Complete the square and sum over the first coordinate. The Fourier transform of $(t^2+u^2)^{-2}$ is $\pi(1+2\pi u|\xi|)e^{-2\pi u|\xi|}/(2u^3)$, obtained by differentiating the Cauchy kernel. Group the second coordinate and frequency by their product. For a reduced form $2\pi H>5$ and $\sigma_{-3}(m)<2$, so the doubled tail past 16 is bounded by $5(1+5\cdot17)100^{-17}$. The geometric ratio is below 0.02. The Euler transform of the alternating eta sum gives $\zeta(3)$, with omitted eta terms bounded by $2^{-148}$ since the successive differences of $1/k^3$ lie in $[0,1]$ by its positive integral representation. Evaluation used `mpmath.iv` at 45 digits. Both interval endpoints had to round to the same dyadic numerator. This evidence depends on library interval arithmetic. It is separate from the kernel proof.

The [grader](verify.py) checks every individual character and restriction against the independent prime formula, the predicted fourth reading, the weighted variance and direct form counts at $p,p^2$. CatOS V4's arithmetic oracle reconstructed 256 odd coefficients per rectangular form by inversion of its logarithmic derivative. All five split-at-two parents agreed. At −251, 21 coefficients disagreed starting at 63, the planned negative control from [the odd-shell work](../epstein/REPORT.md). CatOS checks source structure. It does not supply the measured character values.

Run `bash replay.sh` from this folder. It verifies the forecast, full saved packets and decisions, FormalGen statement lock and Lean axiom report, then checks the regenerated image byte for byte. The [seven Lean statements](Echo.lean) cover algebra and conditional decision logic. They leave the analytic and arithmetic hypotheses explicit.

## The next question

For one inverse class, the complete family of conductor readings using up to $K$ distinct primes is equivalent to the first $K+1$ tilted moments. The [sharp support theorem](LAW.md) gives $K=\min(2r,N-1)$ for $r$ versus more branches on $N$ possible responses with arbitrary positive original mass. A post-run argument in the same note shows that normalization can save at most one distinct prime and gives a convex hull test for when it does. That test assumes a calibrated grid of exact parent values and allows arbitrarily small occupied weights. The experimental precision guarantee assumes normalization, a minimum weight and faithful pullbacks. It does not settle arbitrary complex measurements, general Maass forms, the critical line or any black-hole observation.

The next high-value test is whether the Engine can **derive which products add information** from the allowed operations, then reject its own moment model when distinct branches share a prime response. Reusing this six-field panel to trim the conservative bit count would leave that question untouched.

The graph connects this problem to [Study 303](../../automorphic_instruments/picard_four303/STUDY303.md) and [Study 304](../../automorphic_instruments/picard_split304/STUDY304.md). The fourth moment there compared two numerical laws, and repeated-prime **coefficients** added discrimination. Here the moments arise from changing **orders**. Repeating a conductor prime preserves an affine response, while taking a new prime with the same action produces a product. The common question is which functions of the hidden response the instrument actually spans. The proofs here make no extra assumptions about those Picard candidates.
