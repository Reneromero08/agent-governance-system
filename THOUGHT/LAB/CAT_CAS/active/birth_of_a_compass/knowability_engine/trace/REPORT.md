# One complex reading can expose the changed Euler factor

**Knowability Engine · E3 · 26 December 2026 UTC**

Research-Gate: diagnostic analytic bounds and a frozen falsification panel. No policy or performance claim.

[E2](../companion/REPORT.md) gave the observer two already isolated harmonics. Here it gets a single noisy complex number containing all the harmonics. The field, character, class basis and individual coefficients are hidden. The question is whether the original wave has undergone the specified lattice restriction at 2.

**Two real coordinates suffice. Every fixed real-linear projection down to one coordinate loses the uniform guarantee at our sample point.** This is a model-specific result about information lost by the observation. The reader does not reconstruct the field, the character, the full wave or the origin of an arbitrary observed zero.

![The two gas coordinates and the allowed uncertainty](phase.png)

The original gas modes follow a parabola. The restriction sends the leading pair to a single point. The dots scatter slightly because the reading includes the rest of the series. Shading encloses even adversarial errors and the entire infinite remainder. The small positive gap in the middle matters more than accuracy on the dots.

## The measurement contract

Use a maximal imaginary quadratic order of fundamental discriminant $D<-4$ with 2 split. Let $F$ be the normalized ideal class character series, with a unitary class character. Conjugate ideals pair up, so the coefficients are real. At 2 put $u=2^{-s}$, $\lambda=2\cos\theta$ and

$$
A=1-\lambda u+u^2,\qquad B=1-\lambda u+2u^2,\qquad
F=F^{(2)}/A,\qquad G=BF.
$$

Here $F^{(2)}$ retains the odd terms. $G$ is the sum of primitive index-two restrictions from E2. A single raw principal theta series generally fails this eigenmode premise. An altered local factor can add zeros on the critical line. Identifying the alteration helps interpret such zeros without deciding the global zero problem.

Take one observation at

$$
s_* = 13 + i\,\frac{\pi}{\log(3/2)}.
$$

The two experiments are separate. With $H$ equal to $F$ or $G$, write the observed function as $c+\sum_{n\ge2}b_n n^{-s}$ and let $d$ denote its scale below.

| Observable | $c$ | $d$ | Guaranteed absolute error radius | Uniform guarantee impossible at |
|---|---:|---:|---:|---:|
| $H(s_*)$ | 1 | 1 | $2^{-27}$ | $2^{-26}$ |
| $-H'(s_*)/(H(s_*)\log2)$ | 0 | 2 | $2^{-26}$ | $2^{-25}$ |

The guarantee covers a complex disk. It counts total error including acquisition, frequency accuracy, normalization and numerical evaluation as error in the delivered value at the specified point. The derivative contract presumes direct access to the normalized gas observable. Computing it by differencing values of $H$ would be a different acquisition budget. The exponents are sharp among radii that are powers of two at this point. The continuous optimum between the columns is open. These are absolute tolerances, not counts of physical memory bits.

## Why this particular phase works

The local pairs are $(b_2,b_4)=(\lambda,\lambda^2-d)$ for $F$ and $(0,d)$ for $G$. We know neither $\lambda$ nor the coefficient at 3. To make a fourth-mode reading insensitive to both 2 and 3, require their two phase vectors to have zero signed area. The first positive solution of $\sin(t(\log3-\log2))=0$ gives the ordinate above. The third term is now antiparallel to the second. The fourth term is still visible from the side.

For an observed value $V$, rotate $Z=e^{it\log2}(V-c)$ and set

$$
X=2^{13}\Re Z,\qquad Y=4^{13}\frac{\Im Z}{-\sin(t\log2)}.
$$

The denominator exceeds $3/4$. Indeed $5/3<\log2/\log(3/2)<12/7$ by integer powers. The reduced angle $\beta=2\pi-t\log2$ is between $2\pi/7$ and $\pi/3$. At the lower end use $\sin(0.89)\ge0.89-0.89^3/6>3/4$. At the upper end $\sin\beta<\sqrt3/2$.

**Choose the original when $|X|>1/8$ or $Y<0$. Otherwise choose the restriction.** This uses a nonlinear combination of the two coordinates.

### Uniform control of every omitted term

An original coefficient has magnitude at most the divisor count by counting ideals locally. For the restricted wave the coefficient is unchanged for odd $n$, zero for $n$ exactly divisible by 2, and the original coefficient at $n/4$ for multiples of 4. In particular the direct fifth coefficient has magnitude at most 2.

Gas coefficients vanish away from prime powers. For an odd prime $q$, the coefficient at $q^k$ has magnitude at most $2\log_2 q$ by expanding the logarithmic derivative of its degree-at-most-two Euler factor. The original bound at $2^k$ is 2. The two reciprocal roots of $B$ have modulus $\sqrt2$, so the restriction gives at most $2+2(\sqrt2)^k\le2^k$ for $k\ge3$. Account separately for 3, where $2\log_2 3$ exceeds 3. In both experiments $|b_3|\le4$ and $|b_n|\le n$ for $n\ge4$.

Let $M(N)=N^{-12}+N^{-11}/11$, the first term plus a decreasing integral. With $m_5=2$ for the wave and 5 for gas and $\epsilon=d\,2^{-27}$,

$$
|X-b_2|\le 2^{13}(4\cdot3^{-13}+M(4)+\epsilon)<1/32,
$$
$$
|Y-b_4|\le \tfrac43\,4^{13}(m_5\,5^{-13}+M(6)+\epsilon)<0.9d.
$$

The second bound begins at 5 because 2 and 3 cancel exactly. [Rational arithmetic](forecast.json) gives the respective fourth-mode error limits 0.877 and 1.764 rounded up. A restriction has small $X$ and strictly positive $Y$. If the original has small $X$, then $|\lambda|\le5/32$ and $Y\le(5/32)^2-0.1d<0$. This proves the decision for the infinite series, including all untested discriminants satisfying the hypotheses.

## What no decoder can repair

### Real arithmetic supplies arbitrarily close rivals

The split prime ideal over 2 has order $h_2$ tending to infinity with $|D|$. If its $j$th power is principal, a generator has norm $2^j$. An integer generator would have equal valuations at the two primes over 2. A noninteger generator has imaginary part of magnitude at least $\sqrt{|D|}/2$, forcing $2^j\ge |D|/4$. Every character of the cyclic subgroup extends to the full finite abelian class group by [character extension](https://kconrad.math.uconn.edu/blurbs/grouptheory/charthyshort.pdf#page=6). Thus traces $\lambda$ are dense in the limit, including if we require nonreal characters. There are arbitrarily large fields here, for instance $D=-p$ with $p$ prime congruent to 7 modulo 8.

For the **same character** the differences, in the order restriction minus original, are

$$
\Delta_{\rm wave}=Fu(2u-\lambda),\qquad
\Delta_{\rm gas}=\frac{u(4u-\lambda)}{B}.
$$

At any one fixed real $\sigma>1$ approach $\lambda=2d\,2^{-\sigma}$. The multipliers remain uniformly bounded by absolute convergence and $|B|\ge(1-\sqrt2\,2^{-\sigma})^2$. The differences approach zero. No fixed positive absolute tolerance works.

At $s_*$ approach $\lambda=2d\Re u$. Put $r=2^{-13}$. Here $|F|\le 1+M(2)<1.001$ and $|B|\ge1-2r-2r^2>0.999$. Half the distance in each experiment has limit superior at most $dr^2\sin\beta$ times respectively $1.001$ or $1/0.999$. Both are strictly below $dr^2$. A nearby attainable trace therefore places both exact readings within the larger radius of their midpoint. Any decoder receiving that midpoint can be wrong. This is an existence proof over arithmetic inputs. The panel need not contain a near-extreme pair.

### Why one fixed linear readout loses information even at complex phase

Choose fields $D=-p$ with 2 split and every odd prime up to a growing cutoff inert. For each finite list impose $p\equiv7\bmod8$ and choose a nonzero residue for $p$ at each odd prime such that $-p$ is a nonsquare there. The Chinese remainder theorem and [Dirichlet's theorem in progressions](https://www.math.ucla.edu/~sharifi/notes/algnum-ch07.html) provide arbitrarily large such primes. The odd wave factors converge uniformly in the character to the same nonzero product $\prod_{q\ {\rm odd\ prime}}(1-q^{-2s})^{-1}$ for every fixed $\Re s>1$. Odd gas contributions similarly approach a common additive term. This follows by agreement through the cutoff and absolutely summable coefficient bounds. Hence we can vary the limiting local traces independently while keeping the same limiting odd contribution.

For the direct wave, the local difference is

$$
\frac{2u^2-\lambda u}{1-\lambda u+u^2}
=-\sum_{k\ge1}2\cos(k\theta)u^k .
$$

Its average in $\theta$ is zero. Multiplying by the limiting odd factor and applying any fixed real-linear functional still gives a continuous function of zero mean. It vanishes somewhere. Density produces projected differences arbitrarily close to zero. This argument works at **any fixed point** in the half-plane of absolute convergence.

For gas at $s_*$, the local functions are $L_F=(\lambda u-2u^2)/A$ and $L_G=(2-\lambda u)u^2/(AB)$. Remove the common limiting odd term and apply the affine transformation $W(L)=(1-u^2)L/u-2u$. Then $W(L_F(\pm2))=\pm2$ and

$$
W(L_G(\lambda))=u^2
\frac{3\lambda-(8+2\lambda^2)u+7\lambda u^2-4u^3}{AB}.
$$

For $|\lambda|\le1$ the fraction differs from $3\lambda$ by at most $20r/(1-3r)<21r$. Indeed $|AB-1|\le3r$ and the numerator error is at most $11r$. Since $\sin(2\beta)>3/4$, the imaginary parts at $\lambda=\pm1$ have opposite signs. Every point on this short arc has modulus below 2. Some restricted response therefore lies **on the segment** between the two original endpoints. Any real-linear projection maps it between their projections. By continuity the projected original curve attains that value too. Here the characters may differ. Passing to attainable traces again rules out every fixed linear readout with a positive uniform margin. [Exact identities and bounds](barrier.py) check the algebra. The result says nothing against an instrument that processes both coordinates internally and emits one decision bit.

## What ran and what did not

[Protocol](PLAN.md) · [Design](design.py) · [Readout](readout.py) · [Class sources](source.py) · [Audit](audit.py) · [All results](results.json) · [Lean](Phase.lean) · [Kernel receipt](kernel.json)

The rule and forecast were committed as `eda004b53` before evaluating the panel. Of 21 discriminants, the folded orbit reached all classes for 20. At −431 it reached four of eleven and withheld the source. The remaining 102 nontrivial modes up to conjugation gave 204 original or restricted inputs. At −39, character index 1 has $\lambda=0$. Its two normalized gas estimates were $(0.007995,-1.999957)$ and $(0.008293,2.000043)$. The first coordinate alone led the threshold rule astray.

| Check | Direct wave | Gas |
|---|---:|---:|
| Clean one-point calls | 204/204 | 204/204 |
| First coordinate alone with the same threshold | 203/204 | 203/204 |
| Already resolved coefficients at 2 and 4 | 204/204 | 204/204 |
| Four projected noise extrema on each input | 816/816 | 816/816 |
| Real-axis or doubled-budget calls refused | 408/408 | 408/408 |

Abstentions are programmed guardrails. Impossibility follows from the analytic rival construction. The one miss only measures a specific first-coordinate rule. The classifier was stateless in a separate process. It received the contract, point, budget and value. The source computed both contracts per mode for comparison. Controls also reevaluated the real-axis source per contract, for 612 total calls to the 64-term source and 2,856 readout records. There were no target queries to select the phase. The calculation used the CatOS arithmetic adapter to divide the series on the gas side, with direct differentiation of the finite sum as a cross-check. The maximum quotient discrepancy was below $2\times10^{-19}$ and the local-law discrepancy below $3.3\times10^{-14}$. The supply used separately counted primitive restrictions. The two directions of the error extremes were applied separately. The numerical sums, floating-point phase and rounded stress cases are diagnostics. Only the inequalities cover the continuum. Practical acquisition from a noisy physical instrument has yet to be demonstrated.

Run `bash replay.sh` in this folder. One replay took 7.42 seconds wall, 2.82 user CPU, 1.10 system CPU and 498212 KiB peak RSS. This excludes the plot, research, reviews and Git. `python3 -B figure.py` rebuilds the illustration. FormalGen ran Lean on the signed-area cancellation, both decision inequalities and the common-midpoint implication. It rejected a changed error constant. The analytic, density and ideal-class arguments are human-readable proofs outside the kernel. A Sol reviewer checked the phase argument, noise obstruction and gas segment calculation. There is no priority claim.

The [earlier gas experiment](../../automorphic_instruments/gas_return/GAS.md) had a broader identification task and a different measurement contract. No speed comparison follows. The [calibration warning](../../../../../_refactor/handoffs/COMPASS-20261226024828.md) applies here too. The phase constructor had the E2 model, declared envelopes and an investigator-supplied operation. This establishes a sensor law. Autonomous invention of that law, independent external replication and priority remain open.
