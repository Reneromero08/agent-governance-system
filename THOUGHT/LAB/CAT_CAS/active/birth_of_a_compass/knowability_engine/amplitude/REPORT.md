# E26 · Hearing a prime inside a shared phase

Research-Gate: diagnostic one-release test. Thresholds, fields and forecasts frozen before scoring. No empirical tuning or promotion.

[Derivation and proof limits](LAW.md) · [Plan](PLAN.md) · [Instrument choices](design.json) · [Sealed calls](calls.json) · [Independent scores](scores.json) · [Replay](replay.sh) · [Program ledger](../PROGRAM.md)

**The Compass recovered 32 of 32 normalized coefficients inside a common phase, with a certified error below $2^{-16}$ in both new fields.** It had no pure wave dictionary or prime readings. The same-class prime transfers all passed. A control that copied the answers to another class failed every time. The observation rule knew the field and the analytic form of the completion.

![Moment polygon at discriminant minus 6151 with an equal-mean pair, and error budgets before acquisition](amplitude.png)

## One prime, two different questions

The two independently selected lists overlap at **2,000,539**. For discriminant $-4111$ its form is the same as the one for 2. For $-6151$ its form corresponds to the **square** of that class. These two exact representations appear in the [public route record](routes.json).

$$
\begin{aligned}
2{,}000{,}539&=2(195)^2+195(61)+514(61)^2,\\
2{,}000{,}539&=4(654)^2+3(654)(25)+385(25)^2.
\end{aligned}
$$

Let $x$ denote the normalized coefficient at 2 of an individual mode. On a mixture the first relation asks for $\mathbb E[x]$. The second asks for $2\mathbb E[x^2]-1$. The difference between that second answer and applying the pure-mode rule to the mean is exactly **twice the variance**. The same target prime can therefore probe two different directions in the space of mixtures. The overlap was incidental to the frozen selection. It is a worked example, with no statistical rarity claim.

Two valid blends in the second field have the same exact mean. A fifth of each blend is uniform over all 29 modes. One puts the rest on a middle mode, the other splits it between the extreme modes to match that middle coefficient.

| Quantity at discriminant $-6151$ | Middle blend | Endpoint blend |
|---|---:|---:|
| Actual normalized answer at 2 | −0.024744693 | −0.024744693 |
| Sealed center from wave samples | −0.024744592 | −0.024744761 |
| Actual answer at 2,000,539 | −0.802314432 | +0.785413494 |

Their second answers differ by **1.587728** on a scale from −1 to 1. The equality of their first answers follows algebraically. The rounded estimates need not be identical. The experiment proves a limit on the retained first answer. It does not claim the two raw waves are indistinguishable.

## What the Compass chose

[E25](../phases/REPORT.md) showed that the phase of a completed function can reveal a subspace while hiding its components. Here the entire mixture shares one phase. After completion the **signed amplitude** is a Fourier transform. A single observation grid can estimate its inverse at several log heights, with explicit bounds for the unseen heights and the images from sampling. The first unknown coefficient is the intercept of a power series in the resulting scale variable.

The [instrument compiler](design26.py) considered 191 allowed choices of node count and scale at each of 73 prefixes. It used only the discriminant, functional equation, normalization, coefficient envelope and error contract. Both fields selected the same five nodes $2^i e^{-4.5}$ for $0\le i<5$. Their extrapolation weights are

$$\frac{1}{315}(1024,-960,280,-30,1).$$

These weights keep the desired intercept and cancel four subsequent powers. The [reader](reader26.py) combines all five into a single real linear functional of the original quadratures plus a known offset. It pays once per complex sample. Humans supplied the inversion and interpolation family. The Compass selected the scale, order and stopping height without observing a wave. It has yet to invent that family unaided.

| Decision or outcome | $-4111$ | $-6151$ |
|---|---:|---:|
| Class order, inverse-paired modes | 39, 19 | 59, 29 |
| Mixture simplex dimension | 18 | 28 |
| Complex samples per forecast | 47 | 48 |
| Highest $t$ at $s=1/2+it$ | 23 | 23.5 |
| Outward radius, at most | $1.102\times10^{-5}$ | $9.866\times10^{-6}$ |
| Largest observed absolute error, at most | $9.20\times10^{-8}$ | $1.021\times10^{-7}$ |
| Forecasts certified | 16/16 | 16/16 |
| Same-class prime checks enclosed | 64/64 | 64/64 |
| Wrong-class copies outside tolerance | 64/64 | 64/64 |
| Erased-amplitude or shifted-column errors | 16/16 each | 16/16 each |

The first coefficient means $a_2/2$, since $a_1=1$ is supplied. Each of the four distant same-class primes asks the **same linear question** per field. The 128 checks are transfer checks of 32 underlying estimates. No arbitrary distant prime was inferred solely from its integer value.

## Which uncertainty matters?

At radius $\epsilon=2^{-16}$ a scalar interval of width $w$ takes $\max(1,\lceil w/(2\epsilon)\rceil)$ intervals to cover. The logarithm base two is the worst-case covering entropy used here. It is about possible answers over continuous mixtures. The 16 selected blends per field test the mathematics and do not define the whole feasible set.

| Retained information and later question | $-4111$ | $-6151$ |
|---|---:|---:|
| Only the shared phase, ask for the first coefficient | 65,006 intervals | 65,304 intervals |
| Certified wave estimate, ask for that coefficient | 1 | 1 |
| Exact first coefficient of the middle blend, ask for the square class | 64,381 | 65,027 |

In the second field the first answer went from 15.995 bits of covering uncertainty to zero at the declared resolution. Even if that answer were exact, the other class would retain **15.989 bits** at this mean. The sharp endpoints in [scores](scores.json) follow from the [moment polygon](LAW.md). Holding one exact, interior mean fixes one affine coordinate in a 28-dimensional simplex. Many genuine alternatives remain.

## What the controls challenge

**Simpler estimates.** At the same 47 or 48 sites, the best one-scale certificate was 104.32 or 98.64 times the allowed error. Its centers nevertheless landed within tolerance on **32/32** cases. The advantage established here is a uniform guarantee under the stated proof, with smaller observed worst errors. The one-scale proof could still be loose. The two-scale comparator at those prefixes met tolerance on 6/16 centers per field and certified none. With all 73 sites it certified 32/32. The full-budget one-scale control certified none, with 11/16 and 16/16 centers within tolerance.

**Choice of five.** Four, five and six nodes first qualified at the same 47 or 48 sites. Five won the declared secondary radius criterion. Two nodes qualified at 54 or 55 sites with the 1% rounding reserve. At 24-bit precision none of the allowed choices qualified at any prefix. At 68 bits the earliest overall prefixes were unchanged. This is a boundary for this proposed proof and menu. No universal sample or bit minimum follows.

**Error decomposition.** At the selected instrument the dominant upper bound came from omitted Fourier heights, about $1.0064\times10^{-5}$ and $8.915\times10^{-6}$ respectively. The power-series tail cost $9.254\times10^{-7}$ or less. Input error after combining all five scales cost less than $2.514\times10^{-8}$. The other periods cost less than $2\times10^{-24}$ in the outward ledger. Interval arithmetic includes final rounding separately. These terms bound errors and need not equal the errors realized.

**Full templates.** A stronger comparator got all pure responses and the same measurement prefix. A pivoted interval solve for every weight followed by the target response certified 16/16 and 0/16. Its extra model costs were 1,786 and 2,784 real template entries. The second solve's answer radii reached $1.224\times10^{-4}$. A pure dictionary cannot logically reduce available information. Its particular weight reconstruction was conservative. A direct dual solve might improve it. The result establishes no information advantage over a reader given more inputs.

**Adverse cases.** Both fields contained a blend with exactly zero first answer, two opposing blends, the equal-mean pair and 11 randomly weighted blends. In the zero cases the centers had magnitudes below $9.15\times10^{-8}$. A no-amplitude rule faces incompatible answers at the same public input. Erasing amplitudes in the program is a destructive control on data quality, with no presumption that an all-zero record is a legal wave. The opposite blends supply actual witnesses.

## Audit trail and costs

* `d99426823` froze the search intervals, prime selection, formulas, blend recipes, precision and falsifiers. The [route search](routes26.py) tested 399 and 385 form memberships in the two fields, after testing 1,901 and 2,406 odd candidates for primality. Each field was the first eligible prime in its prescribed interval.
* `46ca03c93` sealed the preflight and reader before acquisition. The source [evaluated infinite waves](source26.py) using the [E19 Bessel expansion](../critical/source.py) with its remainder, and [split theta](../critical/holdout.py) at zero and two nonzero check sites. There were 19,126 Bessel calls, 3,431 split-theta terms, 96 cross-checked partial differences and 128 CatOS principal shells. The two evaluators share conventions and ball arithmetic.
* `1d8d8c6ca` sealed forecasts before evaluating [independent integer shells](verify26.py). The grader also looked for primitive principal-form witnesses of norms $2p$ and $4p$ away from the routing forms. None of those prime responses entered the reader. The source produced anonymous blends and a separate pure template table for the comparator. The public plan and seeds make this a reproducible code separation, with no claim of adversarial secrecy.
* Primary inference used 1,520 complex readings, each at $2^{-36}$ absolute error per component. The frozen full-budget comparison used 2,336 complex readings including those prefixes. The acquisition grid was simulated for all 73 heights in both fields. No hardware speedup or actual early termination of the shared acquisition run is claimed.
* Run `bash replay.sh` in this directory. The replay regenerates the public selection, design, waves, calls, independent scores, [six FormalGen proofs](kernel.json) and chart. The [proof boundary](LAW.md) distinguishes the exact algebra checked in Lean from the analytic argument.

**Decision.** Close these two releases. E26 established recovery of a particular coefficient across fresh fields under a shared completion law. A harder test is to let a question choose its own required moments, and have the Compass produce a pair of legal rivals whenever its current summary cannot answer it. Require evidence that the new measurement separates those rivals on fresh arithmetic.
