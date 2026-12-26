# Where the weight of a wave lives

**Knowability Engine E14 · 26 December 2026 UTC**

Research-Gate: diagnostic mathematical construction and one sealed arithmetic challenge. No optimization or deployment.

[Plan](PLAN.md) · [Derivation](LAW.md) · [Schedule](schedule.json) · [Raw left tape](left.json) · [Answers](answers.json) · [Scoring](grade.json) · [Independent check](independent.json) · [Replay](replay.sh)

**40 complex sites gave all 78 field shares with a precomputed error limit of 0.0297 parts per million per share.** The largest observed error on six packets was 0.00156 ppm. The same six signals were measured on the ordinary convergent side, where five produced an identical record. This is a separation between two measurement interfaces. A major assumption is direct access to the analytically continued function far to the left of the critical line.

![The first recorded reading is the same for a pure field and an exterior blend. The second measurement sends their corrected responses into opposite quadrants. The table shows the two recovered weights and a tiny substitution.](phase.png)

## What the Compass saw

Each unknown signal was a positive normalized mixture of ideal class character L-functions, with field discriminant magnitudes between 65,409 and 65,663. The public band contains 78 fundamental discriminants. The reader received no active field, number of active fields, decomposition, prime coefficient or class label. Its task was to return **every** field's share with absolute error below one part per million of the total mass. A tiny nonzero share below that tolerance need not be recognizable.

At the first site, one field ($-65551$), a blend of $-65419$ and $-65651$, and a replacement of just one part in 4,096 of the middle field by the blend gave exactly the same recorded value. The true blend weights matched the first leading moment. This is equality under the declared quantizer. The infinite functions are not claimed to coincide exactly there.

At the next selected height, index 32, the corrected single-field reading was $0.74284-0.67903i$. The blend gave $-0.65208+0.68274i$. The leading signal rotated according to field scale. The reader retained the real and imaginary parts and recovered the following shares, shown as fractions.

| Hidden packet | −65,419 | −65,551 | −65,651 | Largest error over all 78, ppm |
|---|---:|---:|---:|---:|
| Lower field | 1 | 0 | 0 | ≤0.000048 |
| Middle field | 0 | 1 | 0 | ≤0.000042 |
| Upper field | 0 | 0 | 1 | ≤0.000034 |
| Outer blend | 0.442777514 | 0 | 0.557222486 | ≤0.000028 |
| Tiny substitution | 0.000108100 | 0.999755859 | 0.000136041 | ≤0.000063 |
| Different modes, same middle field | 0 | 1 | 0 | ≤0.001553 |

The last case deliberately changes a low coefficient. It produced the largest error, while still recovering one field. The table rounds the unmodified output. Some absent coordinates received small negative estimates. We retained these errors in the audit.

## How it chose measurements before seeing answers

[E13](../extreme/REPORT.md) asked which prime readings must agree across a whole field. The next invariant is even simpler. **The first Dirichlet coefficient is 1 in every normalized mode.** Reflection turns that coefficient into a line at the logarithm of the field scale. A known public gamma correction at complex site $1-s$ produces
$$
Y(t)=\sum_d W_d(d/65536)^{28+it}+\text{bounded higher terms},
\qquad s=28.5+it.
$$
The class-specific higher coefficients remain unknown. The proof pays for the entire tail.

The controller builds the possible leading responses and asks which quadrature sees the largest combination still invisible to the rows already chosen. It takes both quadratures for the price of one complex reading. It proposes a linear inverse, rounds its entries to a 48-fractional-bit grid, then checks its response to every possible field with Arb ball arithmetic. It stops only when the worst error, including noise and output rounding, clears the threshold. At 39 sites its leading matrix had numerical rank 77. At 40 the certified inverse covered all 78 directions. This rank is specific to the implemented linear decoder. No minimum is asserted for estimators using normalization, positivity or other measurements.

| Policy | Complex sites | Largest absolute row sum of inverse | Uniform bound per share, ppm |
|---|---:|---:|---:|
| Selected before the wave | 40 | ≤4.765 | 0.029669 |
| Evenly spaced indices | 40 | ≤141.178 | 0.879167 |
| Every available site | 128 | ≤1.349 | 0.008400 |

Even spacing also meets the one-ppm requirement. Selection improves the **bound** by about 29.6 times at the same count. These are conservative guarantees, not measured speedups or a contest over actual errors. A separate Fourier perturbation proof using all 128 sites even allows every integer position in the band, with a bound of 0.012478 ppm in exact inversion arithmetic.

## The price of the separation

* **Where the samples come from.** The selected heights are $t_j=2\pi\cdot65536j/255$ with 40 indices between 0 and 126. The largest height is below 203,466. Raw readings are at $-27.5-it_j$. The precision contract is $2^{-32}\max(1,|F|)$ in complex modulus. Their binary scale exponents ran from 488 to **1,287**. Several values exceed the finite range of ordinary binary64. The fixture stores two signed integer components and a shared exponent per site. The inverse uses 6,240 dyadic entries, 91,532 bytes as JSON. Its public construction evaluates the geometry at 128 sites across 78 candidates.
* **The simple direct alternative.** At the right-side points $28.5+it_j$, the three single packets and their two cross-field blends gave the identical reply 1 throughout. In fact, **every height** allows the reply 1 for all five. No direct prime extractor or adaptive policy limited to that noisy vertical line can recover their shares uniformly. This is a worst-case statement at a deliberately large real part. Changing the right line, observing the gas near its convergence boundary or giving exact coefficients changes the problem.
* **The fundamental limitation.** The generator has the individual series and applies the functional equation to each before mixing. The decoder gets the combined raw value. It cannot apply a single known reflection to the right-side mixture to synthesize that tape. The experiment does not analytically continue a noisy physical gas or measure an actual black hole. All challenges use genuine arithmetic series, with numerical input values generated by the lab.
* **Work charged.** A full local replay, including generation, audits, FormalGen and the chart, took about 44 seconds with one numerical thread and a maximum resident set of about 487 MiB. This is a resource observation. The physical acquisition cost of a left-side oracle remains unknown.

## The stronger result and the stress test

The [frequency argument](LAW.md#5-joining-the-prime-and-reflection-measurements) identifies why a wider range can break a naive mean. The fifth term of field $-155$ masquerades as the leading term of $-31$. It can even cancel genuine weight at $-31$. E13 and E14 fit together here. Shift the measurement by prime 227. The competing index becomes 1,135 and **all** the $-155$ classes go silent. The target still gives 2 before amplitude scaling.

The argument generalizes to a product of primes selected only against the strict multiples of the target under a finite bound. It gives a single limiting frequency for the target mass and a finite-window error estimate. At the tested real part, even this first example attenuates the target below $2^{-222}$. The algebraic repair lies far beyond the current sensor guarantee. This is a post-freeze deduction, without a new wider-band trial or a priority claim.

In the [independent transfer](LAW.md#6-same-log-scale-phase-different-information-loss), normalized blackbody energy profiles have the same logarithmic phase in temperature. Their public factor damps the measurement. We constructed disjoint temperature mixtures whose Mellin responses differ by at most $105/65536^4$ at **every frequency**. The stronger density argument bounds even arbitrary unit-bounded linear observations. This is an analytic control, not telescope data.

## Reproducibility and scope of autonomy

1. Commit `250ba89f3` froze the band, sensor, controls and stopping budget before acquisition. [Design](design.py) wrote the [schedule](schedule.json) and [inverse](inverse.json) before generating any wave. Their SHA-256 prefixes were `adc85282c330a2e7` and `b5fa000602769bd2`. The plan is the Git freeze. The schedule lock was by file and execution order, not a separate pre-signal commit.
2. [Source](source.py) used the first, upper median and last of fourteen eligible prime discriminants. Differences of partial zeta series are normalized positive sums of nonreal modes by [class orthogonality](../extreme/LAW.md#1-normalize-the-instrument). The source used 64 terms, bounded the rest and checked each stored complex reading against its input budget. The [reader](reader.py) consumes only the left tape and public decoder. [Scoring](grade.py) opens the [key](key.json) and the [right control](right.json) afterwards. These are logical access boundaries in the same checkout.
3. CatOS verified 192 principal coefficients using the rectangular form at four times the index. [Independent code](independent.py) regenerated the catalogue, enumerated lattice vectors, used 96 terms and the gamma reflection identity with mpmath, confirmed all 480 raw readings within tolerance, and recovered all 468 output words exactly. It shares the reflection law. It does not supply an independent physical acquisition path.
4. [FormalGen](kernel.json) checked nine [Lean statements](Shift.lean) and rejected a changed equation. See the [proof boundary](LAW.md#7-proof-boundary). Sol reviewers examined the Fourier perturbation argument, the multiple obstruction and the thermal bound. The first objection about a foreign field inside the target Hilbert class field disappears because only strict multiples need exclusion. The OpenCode delegate path could not obtain managed scratch for this automatic turn.
5. The graph pointed to the [quarter-period phase test](../../../../../_refactor/handoffs/PRIMONSWARM-20261222083241.md). The [Compass board](../../../../../_refactor/handoffs/COMPASS-20261226055329.md) emphasizes what can be recovered by reinterpreting a paid log. Here the negative control shows when even unlimited reinterpretation of one log cannot replace a different observation. We supplied the reflection identity, arithmetic family, error model and selection algorithm. The controller selected sites and retained a reusable decoder. It did not train new weights or discover the functional equation independently.

Run `bash replay.sh` here. The [script](replay.sh) uses the Lab Python environment, python-flint, CatOS, mpmath, system matplotlib and the pinned Lean toolchain.

**Next question.** Can a right-side gas observer near $\Re s=1$ recover a field share under an explicit finite observation budget without the privileged reflected input? Charge the conditioning of any attempted continuation and compare against direct arithmetic measurements.
