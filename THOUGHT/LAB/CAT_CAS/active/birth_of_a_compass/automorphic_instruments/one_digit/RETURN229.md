# A fourth reading can cancel a hidden factor without spending more of the noise budget

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetric229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes

**With the three factors known to be present, four magnitudes are
necessary and sufficient for deterministic recovery of all three
weights within .03 at 10 ppm and fixed real part six.**
If the third factor is optional, those same four sites can be exactly
ambiguous. A fifth site resolves that ambiguity for the specified
optional factor. The [identification experiment](IDENTIFY229.md)
handles a menu of other possible primes. The [eight-reading
experiment](ANGULAR229.md) treats a complete product.

![A zero of the first return and the direction of three possible weaker factors](RETURN229.png)

### The common measurement model

Use the [angular factors](https://arxiv.org/pdf/2507.08788#page=22)
of De Clerck, Hartnoll and Yang in the restricted class of
[SPLIT228](SPLIT228.md). Set $n=12,\ \sigma=6$,
$D(x,z)=1-xz+z^2$, and $z_p(t)=e^{-12i\arg p}|p|^{-6-it}$.
One unknown gain $G>0$ multiplies the magnitude of
$\prod_p D(a_p,z_p(t))^{-1}$ at every site. Each included
$a_p\in[-2,2]$ is real and free. Require positive reports $Z$
with $|Y-Z|\le 10^{-5}Z$ for true magnitude $Y$. The log error
$\epsilon$ has $|\epsilon|\le B=1/99999$. Errors may be correlated.

The first two primes carry $a$ on $2+i$ and $b$ on $2-i$.
Their common period $T=2\pi/\log\sqrt5$ cancels **every** harmonic
in a log difference across a full turn. For $1+i$, with weight $d$,
the phase cosine is $p(t)=-\cos(t\log\sqrt2)$.
The first return advances its phase by about 155 degrees.
The resulting change of cosine is 1.906629 out of 2. The exact
log response depends on $d$ and includes higher harmonics.

The [registration](ANGULAR_PLAN229.md) used the full return together
with $0,T/3,2T/3$. Neon independently suggested the return and the
symmetric replacement $2T/3\mapsto -T/3$. The following proof and
checks are supplemental to the registered comparison.

### The symmetric four-site rule

Measure $0,T/3,-T/3,T$. Only the third factor needs to be fitted
first. Write its log contribution as

$$ h(d,p)=-\tfrac12\log(F(d,p)/4096),\qquad
 F(d,p)=3969+64d^2+256p^2-1040dp.$$

Here $p$ denotes a cosine. Put $N(d,p)=520p-64d$, so
$\partial_d h=N/F$. For $-1\le p\le q\le1$, direct expansion gives

$$N(d,q)F(d,p)-N(d,p)F(d,q)=(q-p)K,$$
$$K=520(3969-64d^2-256pq)+16384d(p+q).$$

Throughout the box $0<F\le6561$ and $K\ge1732104$. Since
$25\cdot1732104>6561^2$, the derivative of $h(d,q)-h(d,p)$
is at least $(q-p)/25$. The [Lean proof](ReturnLaw.lean)
checks the ordered polynomial inequality after clearing denominators.

At $0,\pm T/3,T$ the three cosines obey
$p_0=-1<p_m\approx-.62004<p_T\approx.90663$.
Let $f=h_T-h_0$ and $g=h_m-h_0$ as functions of $d$.
Both $g$ and $f-g$ are increasing. Project the measured
$\log Z(T)-\log Z(0)$ onto $f([-2,2])$, then invert $f$.
A monotone bisection suffices. In exact arithmetic

$$|\widehat d-d|\le \frac{50B}{p_T-p_0}<.000263.$$

**Why this costs the pair no additional log-error allowance.**
Let $z=f(\widehat d)-f(d)$ and $c=g(\widehat d)-g(d)$.
Projection puts $z$ between zero and $\epsilon_T-\epsilon_0$.
The nested contrasts put $c$ between zero and $z$, in either order.
After removing the fitted factor, absorb the common offset at the
two side sites into the gain. The effective errors on the three
pair readings are

$$ (\epsilon_0+c,\ \epsilon_{+},\ \epsilon_{-}). $$

The first lies **between** $\epsilon_0$ and $\epsilon_T$.
All three therefore still have absolute value at most $B$.
The underlying rule is general. If a nuisance has equal effects on
two side sites, and its inner and outer contrasts have this monotone
ordering, its fitted correction can be absorbed into a common gain
and an interpolation of two bounded errors. Treating the fitted
nuisance error as independent would miss that cancellation.

Apply the three-site log Fourier formula in [SPLIT228](SPLIT228.md).
The two target primes see exactly the original phases. Their
existing error ceiling **.026519** survives. The [direct replay](symmetric229.json)
uses 4,913 triples of quarter-step weights, each clean and at all
16 relative-error corners. All 83,521 passed. The largest pair
error was .013685 rounded up. A [separate joint estimator](symmetric229.py)
on the same signed sites gives a tighter numerical bound of .001943
for the three weights under the same model.

The antisymmetric difference kills the gain, $1+i$ and every
inert rational prime because their twists are real and the weights
are real. For the pair it gives a difference of two nonlinear
responses. At leading order that difference is proportional to
$a-b$. Exact recovery still has to account for the higher harmonics.
Other split primes can also contribute to the odd part.

### Why even three adaptive readings cannot suffice

This lower bound concerns **all three free weights**, with the
three factors present and the same unknown gain. Fix $\sigma=6$.
The observer may choose any height and allowed angular index
deterministically from the earlier answers. It suffices to defeat
the observer on exact reports.

For a fixed schedule there is a short argument. Choose the gain
separately in each possible world to make the first magnitude one.
Restrict the weights to the unit sphere in $\mathbb R^3$. The two
remaining log magnitudes give a continuous map into $\mathbb R^2$.
By [Borsuk–Ulam](https://math.hmc.edu/funfacts/borsuk-ulam-theorem/)
some antipodal pair agrees. The two triples differ by at least
$2/\sqrt3$ in one coordinate.

**Adaptive choices need more care.** They might be discontinuous.
Force the same first answer one. Now the second site is fixed.
For one prime write $r=|p|^{-6}\le1/8$, $x$ for its weight and
$u,v$ for its first and second phase cosines. Define

$$ F_r(x,u)=(1-r^2)^2+r^2x^2+4r^2u^2-2r(1+r^2)xu. $$

This is the squared modulus of the denominator. The second log
magnitude, after normalizing the first, is a sum of three separate
functions $f(x)=-\tfrac12\log(F_r(x,v)/F_r(x,u))$.
[Expanding the derivative](AdaptiveLaw.lean) gives

$$ f'(x)=\frac{r(v-u)K}{F_r(x,u)F_r(x,v)}, $$
$$ K=(1+r^2)\big[(1-r^2)^2-r^2(x^2+4uv)\big]+4r^3x(u+v). $$

The local roots have unit modulus, so $(1-r)^4\le F_r\le(1+r)^4$.
The square bracket is positive. Use $|x^2+4uv|\le8$ and
$|4x(u+v)|\le16$ to get $4/5<K<6/5$. With $w=r|v-u|$ this gives

$$ w/4\le |f'(x)|\le4w. $$

Each contrast is constant or strictly monotone on the whole interval.
Choose a coordinate of largest $w=W$. Fix the second answer at its
value for the all-zero triple. Vary the other two weights over the
square $[-.05,.05]^2$. Their combined change has absolute value at
most $.4W$. If $W>0$, moving the chosen coordinate from zero to the
endpoints $\pm2$ supplies at least $.5W$ in either direction. Thus
a unique continuous choice of that coordinate restores the second
answer everywhere on the square. If $W=0$, keep it zero throughout.

The first two reports are identical on this entire square, so the
third site is fixed regardless of the decision rule. Its log magnitude
is continuous on the boundary. Subtract its value at the opposite
point. The difference reverses sign along a half circuit and must
vanish somewhere. Those two worlds share all three reports while
one free coordinate differs by .10. A common estimate has worst
error at least .05.

Hence **four is the exact minimum** for the three-weight problem
at this fixed real part, even allowing adaptive heights and twists.
This does not prove a four-site lower bound for just the pair with a
nuisance, or a five-site minimum when a factor is optional.
[The supplemental verification](adaptive229.json) checks the polynomial
identity, the scalar margins and the incompatible error intervals.
Continuity and the intermediate value argument are on paper.

### A whole family of useful and dangerous returns

For a return at $jT$ the contrast in cosines is
$m_j=1-\cos(2\pi j\log2/\log5)$. Precision depends on this
quantity. At the seventh turn the small residual phase is
$2\pi\log(128/125)/\log5$. Here $m_7\approx.004283$.
The near equality $2^7\approx5^3$ weakens the measurement.

An [explicit collision](fault229.json) for the original positive
triple followed by $7T$ differs by .11502 in $a$ but has a maximum
relative discrepancy below 4.625 ppm. At $T$ the same two worlds
are over 2,361 ppm apart. Once prime 3 is added, further examples
defeat both the half-turn and full-turn designs on that original
triple. All these comparisons admit identical reports at 10 ppm.
Each counterexample applies to its specified sites.

### What a zero really says

A log return exceeding $2B$ in absolute value rules out the
isolated pair with a common gain at the advertised precision.
A nonzero phase advance need not cause a nonzero return.
Indeed
$F(d,q)-F(d,p)=16(q-p)[16(p+q)-65d]$.
At $d_*=16(p_0+p_T)/65\approx-.0229836716782$, the first log
return vanishes exactly.

Even the two side readings cannot always diagnose this. Compare

* A with $a=b=0$, $d=d_*$, gain one.
* B with **no** third factor, $a=b=w$ and a free gain.

For each world the two side readings agree and the endpoint
readings agree. For B the side-to-origin ratio varies continuously
with $w$. [Ball arithmetic](symmetric229.py) brackets A's ratio
strictly between B's values at $-1$ and $-.99$. Thus a matching
$w$ exists. Adjusting B's gain matches all four sites exactly.
The displayed decimal example $w=-.9974334995513814$,
$G=.9993249875880116$ agrees within $3.15\cdot10^{-16}$ relative.
The weight error can be large despite an impeccable fit.

**A fifth site at $2T$ solves the optional case.** If $1+i$ is
present, the maximum absolute true log return at $T,2T$ is at
least .0090758 by [the two-return bound](IDENTIFY229.md). If
absent, both are zero. Use .006 as the threshold even with the
$2B$ reporting allowance. When present use the four-site rule.
When absent use the original pair formula. A present factor of
weight zero still has its quadratic term. Absence removes that
term as well.

### Reproduction and formal scope

Use [the replay commands](ANGULAR229.md). The [FormalGen record](verify229.json)
includes the slope inequality, the interpolation argument,
the cancellation identities and integer thresholds. The calculus,
intermediate value argument, log series and interval computations
are outside Lean. These are results for bounded Euler factors.
They do not establish the existence of any gravitational eigenstate.

carrier: catalytic_tape
geometry: nested log contrasts, label exchange, optional support and error interpolation
tape-native loop: return to the same phase, invert the third factor, remove it, check the two labels and challenge the model
repro: bash ../compass_cpu.sh symmetric229.py --check
hardware dependency: none
