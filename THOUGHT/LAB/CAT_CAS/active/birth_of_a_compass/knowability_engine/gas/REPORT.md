# Which fields are in the wave?

**Knowability Engine E15 · 26 December 2026 UTC**

Research-Gate: diagnostic arithmetic theorem and a single frozen construction. No model training, tuning or promotion.

[Protocol](PLAN.md) · [Mathematical argument](LAW.md) · [Field bounds](design.json) · [Direct readings](short.json) · [Independent check](verify.json) · [Kernel receipt](kernel.json) · [Replay](replay.sh)

**A direct gas measurement can reveal the weight of a field even when every field contributes the same visible principal signal.** At real part $5/4$, the new certificate puts all 78 field shares within **22.926 parts per million of total weight**. That suffices to separate zero from one part in 4,096. The one-ppm objective remains open. The construction charges 64,885,921 complex sites per packet, far beyond a practical observer.

An obstruction explains why the measurement interface matters. Even infinitely many readings with $|t|\le10$ can leave two mixtures with **disjoint sets of fields** indistinguishable under the prescribed error. A single reading in that same interval easily distinguishes a specified pair of alternatives.

![A single answer for two templates, a uniform ambiguity for disjoint mixtures and the effect of accounting for shared noise](gas.png)

## One example the observer can solve immediately

Take fields of discriminants $-65543$ and $-65647$. For each, subtract the class series of $[2,1,(d+1)/8]$ from its principal series. The resulting signal is a positive normalized mixture of genuine infinite class-character $L$-functions by [character orthogonality](LAW.md#3-exact-rivals-from-the-infinite-family).

Their ordinary coefficients coincide through 8,192. At 8,193 they are $-1$ and $0$. At real part 5/4 and height zero the two series already differ by about $9.7191\times10^{-7}$, over 2,087 times the combined noise allowance. The full series at one point carries information beyond a short coefficient prefix. This is the simplest baseline when the observer is promised those two templates.

## A rival the same observer cannot eliminate

Let $V_d$ denote the packet above. Compare
$$
\frac4{21}V_{65423}+\frac9{14}V_{65479}+\frac16V_{65543}
\qquad\text{and}\qquad
\frac59 V_{65447}+\frac49 V_{65519}.
$$
Every field changes. Yet the two signals stay closer than $2.919\times10^{-11}$ throughout $[-10,10]$ on that line. Even the smallest allowed error radius is $2^{-32}\approx2.328\times10^{-10}$. Their pointwise midpoint is a valid answer under either hypothesis, even if each new height is chosen after seeing the previous replies.

**The mechanism is cancellation of moments.** On this interval each packet depends on its field almost entirely through one smooth function of $d$. The two mixtures agree on powers $1,d,d^2,d^3$. Only a fourth-order remainder and an exponentially weak lattice term can separate them. The [proof](LAW.md#4-a-uniform-obstruction-to-all-short-right-side-queries) works for any five of the eight eligible primes in this interval. It extends E14's thermal cancellation argument to irregularly spaced arithmetic parameters. This is a bounded-noise obstruction. Exact analytic values or independent repeatable noise give different problems.

## The invariant that restores access

The experiment asks for each field's total share across all its modes. The principal lattice in every candidate field only produces squares up to norm 12,288. So that part of the signal cannot say where it came from. But the sum of any nontrivial character over the complete class group is zero. The identity contributes one. The other classes must contribute minus one in total.

After subtracting the common signal, the desired field share is therefore a **sum of signed coefficients** of the remaining classes. The Compass can target that sum directly. Individual classes need not be resolved if every surviving ambiguity preserves the sum. Dropping the character constraint permits a pure principal series from any field to explain the same prefix.

This gives a transferable test, suggested by the graph's [decision probe](../../../../../_refactor/DECISION_PROBE.md). Find two models giving the same evidence and ask whether the decision differs. For unrestricted linear coordinates, exact recovery requires that every invisible change also leave the target unchanged. For positive mixtures, a proposed obstruction must additionally be realizable. The two positive mixtures above meet that requirement. For a positive certificate, construct measurements approximating just the target functionals and bound their amplification of the entire error vector.

## What changed the guarantee

The 12,288 extracted coefficients come from the same Gaussian window. Their errors therefore share an energy bound. A calculation that lets each coefficient spend that entire allowance separately is safe but needlessly conservative. The filters, answers and sampling costs below are identical.

| Error accounting | Best field | Median field | Worst field | Below 122.07 ppm | Below 1 ppm |
|---|---:|---:|---:|---:|---:|
| Separate allowances | 806.57 ppm | 1,326.53 ppm | 1,851.69 ppm | 0/78 | 0/78 |
| Joint energy | 10.21 ppm | 16.67 ppm | 22.93 ppm | 78/78 | 0/78 |

This improves a certificate. It gives no lower bound on the best achievable error. For a field with a smaller unresolved share, report its interval. Exact support of arbitrary mixtures is impossible at fixed positive tolerance since weights can approach zero.

## What was run

[The protocol](PLAN.md) was committed as `e35d0f1fb` before the census. The candidate interval was public from [E14](../mass/REPORT.md). The signals, measurement interface and two rival constructions are new. This is a matched comparison on the same fields, with no independent population claim. The extra five-field obstruction was derived during the analysis and is a mathematical result separate from the six frozen cases.

1. [Design](design.py) enumerated 4,663 folded nonprincipal class directions with 701,602 vector incidences and 685,448 nonempty matrix cells. A single regularized solve proposed 78 filters. Integer arithmetic certified their rounded residuals and amplification. The pre-release [design record](design.json) has SHA-256 `ae8e26db07122cfb88a9e922c5fcf8770d937207f9f113eae0d3479ecb3b9c4b`.
2. [Window bounds](window.py) include finite height, aliases, the entire Dirichlet tail, raw error and rounding. The [generator](source.py) evaluated the **noiseless** rounded window by enclosing each word after exchanging sums. All 73,728 channels were fixed unambiguously, 2,239 nonzero. The [anonymous tapes](records.jsonl) and [manifest](tape.json) contain no field labels. The [reader](reader.py) reconstructs the pinned filters and receives no [answer key](key.json). This is code-level separation in a shared repository.
3. [A second implementation](verify.py) rebuilt the field list and reduced forms, counted vectors with both signs, checked all residuals and squared noise ceilings, verified rounding by rational fourth powers and reproduced all 468 [output words](answers.json) with decimal arithmetic. It shares the proposed filter matrix. It does not require trusting the floating-point solve.
4. [Direct checks](short.py) compared split theta integrals with Poisson expansions for both endpoints at heights 0, 1.5, 5 and 10. All eight agreed within the tail allowance. CatOS's actual [Epstein builder](../../neon_compass_aids/catos/v4/python/arithmetic_lfunc_v42.py) supplied 256 principal checks through norm 64 in four fields, using $4n=(2x+y)^2+dy^2$. CatOS checked this part of the construction only.
5. [Lean](Gas.lean) and [FormalGen](certify.py) checked nine statements and rejected a mutation of the midpoint hypothesis. The full analytic proof remains a written argument supported by interval and integer computations.

| Frozen packet | True share at $d=65647$ | Largest absolute error over 78 shares, in ppm |
|---|---:|---:|
| Lower endpoint | 0 | 0.000224 |
| Upper endpoint | 1 | 0.000164 |
| Equal endpoint blend | 1/2 | 0.000256 |
| Small substitution | 1/4096 | 0.000176 |
| Two classes in the lower field | 0 | 0.000230 |
| Four eligible fields above 65,536 | 1/4 | 0.000290 |

For the small substitution the readout was $68719464717/2^{48}=0.0002441405823$ against $0.000244140625$. These are noiseless examples with rounding. The separate worst-case bound covers arbitrary permitted perturbations, including aligned ones.

## What it costs and where to go next

The grid extends to height 1,622,148 in increments of 1/40. Conjugation reduces the design to 64,885,921 distinct sites per packet, or 389,315,526 for the panel. A direct transform would apply roughly $1.59\times10^{12}$ frequency terms per packet using both signs. **Those raw grids were never collected.** The analytic replay on one numerical thread took 40.60 seconds and peaked at 646,600 KiB. Its cost measures verification of compressed evidence. A physical noisy acquisition and fast transform remain untested.

E14 charged 40 raw reflected sites at real part $-27.5$ and cleared 1 ppm, with demanding access and dynamic range. Here the entire observation takes place in the absolutely convergent half-plane. We changed the real part, the signal panel and the estimator, so the cost ratio cannot be interpreted as a universal price of reflection. Neither study establishes results for general Maass waves or near-singularity physics.

The next useful question is whether one can certify the 78 sums **directly in the space of raw complex readings**. The long grid spends most of its precision isolating every intermediate coefficient. A smaller instrument must still confront disjoint mixtures, the unmeasured infinite tail, and full worst-case error. Look for a constructive upper bound paired with a height or sample obstruction on fresh fields. Another noiseless score on these six signals would not settle that question.

Run `bash replay.sh` here with the Lab Python environment, SciPy, NumPy, python-flint 0.9, system Matplotlib, Lean and FormalGen. The script checks committed evidence without rewriting it. Filter and image digests can depend on the numerical environment.
