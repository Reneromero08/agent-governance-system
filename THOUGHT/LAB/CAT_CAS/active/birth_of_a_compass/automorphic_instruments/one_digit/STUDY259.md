# Study 259. The price of a prime and the phase of the wave

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**All 233 outer prime differences now have an exact minimum
measurement depth in the declared model.** The same 10,240
magnitude readings also determine the normalized finite complex
wave to within .019490 everywhere on $\Re s\ge1/2$ at depth 27.
The wave can be recovered more accurately than some of the
prime differences inside it.

There is an exact ambiguity even with the whole complex wave in
hand. At each outer prime both weights may move by the same
admissible amount. Their difference and every coefficient in
this channel stay fixed. Phase alone cannot identify those
missing coordinates.

![One common disturbance constrains the entire complex wave](JOINT259.png)

## What the instrument sees

A split prime $p=a^2+b^2$ has directions $a+bi$ and $a-bi$.
This measurement takes a sine contrast at angular order 64.
It records real log magnitudes along $s=7+it$ with a single
unknown gain. A depth $b$ means that each reading may have
any error within $9.5\,10^{-6}/2^b$. Every new depth bit halves
this interval. The tolerated output error is .03 per ordered
weight for the 74 inner pairs or per **signed difference** for
the 233 outer pairs. Orientation is relative to the larger
norm-five weight, with anchor separation at least .2.

This is the finite Gaussian product model of
[Study 257](STABILITY257.md), radius 68, free real weights in
$[-2,2]$. Products and prime powers follow the stated Hecke
rules. No new band, level or external table was used. The 76
archived numerical levels have no independent outer labels for
these tests. The new numerical trials use deterministic synthetic
products. [Study 258](STUDY258.md) records the earlier, separate
228 retrospective inner checks. Results here are neither
existence proofs for new forms nor observations of black holes.

## What changed at the primes

![Per-prime minimum depths and site counts](CLOCK259.png)

An oscillation at the target frequency is most visible at its
positive and negative peaks. The Compass can sample at these
times and combine the residual after fitting the whole packet.
The prime above 2 gives a predictable contribution with relative
frequency shift four and coefficient $+1/128$. Counting this
term with its correct sign pays for the last fraction of a bit
at prime 2837. A second approach weights the readings already
available by an odd power of a cosine. It can often recover the
same precision without extending the clock.

| Route at each target's minimum depth | Primes | Total sites per target |
| --- | ---: | ---: |
| Original observer | 92 | 10,240 |
| New correction reusing the original packet | 103 | 10,240 |
| Additional peak times | 38 | 26,622 to 2,107,390 |

These are sufficient schedules. **The depth is optimal. The
sample count is open.** The [upper design](clock259.json) was
computed without reading the independent [lower price
table](outer257.json), on a problem motivated by known difficult
cases. [The grader](grade259.py) rebuilt all 233 earlier pairs
of indistinguishable worlds. For every target the two prices met.
This closes 141 outer gaps, bringing exact prices for non-anchor
tasks from 110 to 251 of 306. Among 73 inner non-anchor tasks
54 are open by one bit and prime 101 by two. The anchor also lacks
a matching lower price. See [the derivation](PRECISION259.md).

At depth 27 [the policy](guard259.py) now answers **305 of 307**
from one packet, with two proven refusals. Prime 3853 needs 29
and 3701 needs 31. At depth 31 one packet handles all 307 tasks.
For example, the 27-depth run costs 276,480 precision increments,
one channel, no auxiliary message and no new binding information.
Multiply sites by depth to count increments above the baseline
sensor. This is not a file size or a complete digital coding
cost. It assumes a public clock and a known measurement basis.
Ordered outer pairs still require additional information.

Prime 2837 illustrates why a minimum-depth solution may be
expensive. At depth 24 the chosen schedule uses 2,107,390
sites, last time about 2,078,007.89 and 50,577,360 precision
increments. At 25 the original clock ends at 8,907.93 after
10,240 readings and 256,000 increments. The shorter-clock
certificate at 24 stopped at .033224. No lower bound here
requires the extension. [Each row](grade259.json) includes both
bills and a horizon rounded upward to a hundredth. Different
requests can share their base packet. Each extra clock is
charged separately with time zero reused. The predictions assume
a stable gain throughout and no timing jitter.

## Sealed trials and failed controls

* The [registration](PLAN259.md) at d7d062bc6 precedes the
  [clock](clock259.json) at e9d261934 and
  [same-packet prices](short259.json) at 476bb2e38. The observer
  received raw numerical packets only. [Predictions](sealed259.json)
  at 857afa740 preceded grading. The new method passed 699/699
  decisions on a mixed product with weak signed differences,
  a clean case and two opposed disturbances. Its worst error
  was .029992486. The original also passed this panel and had
  smaller errors there. The peak clock was simulated numerically.
  Its long horizon has not been validated as a physical sensor.
* In the short tests, variation of gain, anchor separation,
  ramified weight, conjugation and aligned signs gave 70/70
  passes on 4001 and 4481 at depth 27. Their new upper bounds
  are .027637 and .029269. The worst observed error was
  .026477. The original observer missed four cases at 4001,
  reaching .030488. At 2837 both nonzero alternating attacks
  defeated the plain peak correction, with error up to .030223.
  The even window passed on exactly those readings. All six
  control failures remain in [the grade](grade259.json).
* The [independent kernel sums](audit259.json) verify all 141
  peak schedules and all 103 successful short corrections. The
  first audit had an overly small sanity bound on the log span,
  corrected at 124fcb239. No forecast changed.
  [The router](guard259.json) checks 35 budgets, every
  one-bit-below refusal without reading, a positive extra-clock
  call and the shared 305-answer packet.

## Complex transfer and what remains invisible

[The additional design](PHASEPLAN259.md) at 399a098af followed
the question about the complex plane. Predictions at 8976535ca
were sealed before the [direct ball-arithmetic reference](compare259.json).
Seven products, five clean or perturbed packets per product and
81 complex points made 2,835 forecasts. They include conjugates,
reflected times, a time-zero control and repeated predictions.
These are dependent checks. The largest observed complex error
was .000361 or less and the largest angular error below .000556
radian. No original release missed.

[The first bound](PHASE259.png) at ½ was .07205. It withheld
all 315 value forecasts and issued 265 angles. The
[follow-up prediction](JOINTPLAN259.md) at a71173997 asked
whether one noise vector can realize all 620 worst errors at
once. [The joint proof](JOINT259.md) reduced the uniform
depth-27 bound to **.019490**, confirmed by a different
[integer calculation](jointcheck259.json) below .020167.
The stronger result removes the need to buy the two additional
bits suggested by the first bound. It does not establish the
minimum depth for a complex wave.

[The revised decisions](wave259.json) are retrospective.
At ½ all 315 complex values qualify and 305 angles qualify
to .03 radians. At real part one 295 angles qualify.
A single-column replay of 81 forecasts failed a numerical
agreement test of two $10^{-12}$ ticks at 34 points. The maximum
change was $1.8801\,10^{-8}$ per component. The direct complex
reference was within the bound for both implementations and
all phase decisions agreed. The real-arithmetic proof does
not certify arbitrary floating-point errors. A certified floating implementation would need a separate
bound on numerical error in the inverse.

Translating both weights at **each** of the 233 outer primes
by ½ in one product changed no complex coefficient. Conjugation
negated every unnormalized coefficient together. This separates
normalized wave recovery, absolute orientation and identification
of the individual prime weights.

## Using the Compass

* [guard259](guard259.py) exposes `compile_menu`,
  `preflight` and `answer`. Key zero in the acquisition callback
  means the base clock. Other keys request peak times for that
  prime. The start is inclusive and the stop exclusive. Extended
  clocks require `allow_long=True`. The default separates
  proven collisions, open brackets and disabled clocks.
* [wave259](wave259.py) exposes `predict(points,b,acquire)`.
  Supply rational $(\sigma,t)$ pairs and an acquisition callback
  returning one column of signed 64-bit ticks at scale $10^{18}$.
  It uses the depth-27 guarantee for depths 27 through 34 and
  refuses unsupported requests before acquiring a packet. The
  output distinguishes a value, its angle and pointwise exclusion
  of zero. For the numerical implementation use a common gain
  that keeps the encoded readings within the posted packet range.
  The mathematical projection cancels an arbitrary constant.
* [The two original swarms](delegate259.json) and
  [the complex review](jointreview259.json) used OpenCode Go
  DeepSeek Flash in Complementary mode. Twelve text assignments
  supplied proposals and objections. Local calculations and
  independent replays determined the conclusions.

## Verification and next test

[Lean](CompassClock.lean) and [the follow-up](CompassJoint.lean)
check 25 local algebraic and order statements. [FormalGen](../precision_limits259/)
verified the two linked peak charge equations at three depths.
Its strict audit passed. Neither tool certifies the full
analytic argument. Use a managed disk-backed TMPDIR with the
Lab environment and python-flint 0.9.0. From this directory run

~~~bash
set -eo pipefail
for task in clock259 short259 sample259 phase259 verify259 guard259 plot259 joint259 jointcheck259 jointproof259 plane259 wave259; do
    bash ../compass_cpu.sh "$task.py" --check
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits259 --strict --verify-lean
~~~

The next test is whether the Compass can select a closed contour
and certify the number of zeros of the finite wave inside it using
only a predicted complex wave and its error bound. Demand a
continuous margin on the entire contour, then grade against a
separate direct expansion. A pointwise near-zero value alone
cannot support that conclusion.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify259.py --check
hardware dependency: none
