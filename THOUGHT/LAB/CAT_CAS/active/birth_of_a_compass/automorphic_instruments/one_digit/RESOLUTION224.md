# How accurately can gas readings identify one prime weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**A threshold for a single free coefficient.** Give the observer
every other factor, permit any number of queries anywhere in
$\Re s\ge 5/2$, and demand a worst-case error of at most .03
on the remaining coefficient. At 10 parts per million the last
prime for which this is always possible is **31**. The first
prime for which it can fail is **37**. This coincides with the
split used by the [Compass](TRANSFER224.md). The split predated
this calculation. It does not follow that the original protocol
chose its eleven inputs optimally.

This result describes a larger family than the automorphic
states in the experiment. A freely changed local factor need
not extend to any Maass form. Triggering a failure here gives
an explicit test of how much the observer depends on extra
constraints. In particular, the modular equations used in the
wave reconstruction supply information outside this experiment.

## The observation model

Let $p$ be prime, $u=p^{-5/2}$, $v=p^{-s}$ and $w=u/(1+u^2)$.
Write $D_x(v)=1-xv+v^2$. All factors other than $p$ contribute
a common, known, nonzero multiplier $C(s)$. The family is

$$ F_x(s)=C(s)\frac{D_x(u)}{D_x(v)},\quad -2\le x\le2. $$

This is precisely the dependence on one coefficient in a
normalized product $L(s)/L(5/2)$. It works with a common
finite product or any common nonzero background. For each
query the observer is told a nonzero value $Z(s)$ satisfying
$|F_x(s)-Z(s)|<T|Z(s)|$ for some fixed unknown $x$ and
$0<T<1$. The denominator follows the [gas test](verify_shift212.py).
These are deterministic error sets. The allowed errors can
cooperate across measurements. There is no distributional
assumption or independent resampling. The 10 ppm setting is
a tolerance of the test. Quadrature error is a separate quantity.

## Exact minimax threshold

For $0<e<2$ define

$$ \tau_p(e)=\frac{2ew}{1+e^2w^2}. $$

A guarantee of error at most $e$ is possible **if and only if**
$T\le \tau_p(e)$. A single optimally placed reading suffices in
that case. Above the threshold there is a single function of
the query point that can answer even an adaptive observer on
behalf of either of two weights more than $2e$ apart.

Equivalently the best worst-case error, as a supremum, is

$$ \min\left(2,\frac{T}{(1+\sqrt{1-T^2})w}\right). $$

The midpoint of the extremes of the feasible set attains the
upper bound. For the lower bound take gaps approaching the
stated limit from below. This handles strict inequalities and
the case where an extremum is not attained.

### A sufficient reading

Take $s=5/2+i\pi/\log p$ so that $v=-u$. Divide out $C(s)$.
The responses $R_x=(1-xw)/(1+xw)$ are positive. If $a<b$
both fit the same reading, their magnitudes lie strictly
between $(1-T)|Z/C|$ and $(1+T)|Z/C|$. Consequently

$$ T>\frac{R_a-R_b}{R_a+R_b}
=\frac{(b-a)w}{1-abw^2}
\ge\frac{2hw}{1+h^2 w^2},\qquad h=(b-a)/2. $$

Here $ab\ge-h^2$. The last expression increases with $h$
because $hw<1$. Thus for $T\le\tau_p(e)$ the feasible
diameter is at most $2e$. An additional site can never enlarge
that feasible set. The choice of frequency depends on the
target prime.

### One of the seven existing readings suffices through 31

No change of instrument is needed at the lab's 10 ppm setting.
At $s=5/2+i$ the two responses can be complex. For any
$a,b$ at least .06 apart the determinant identity gives

$ \frac{|F_a-F_b|}{|F_a|+|F_b|}
\ge .03\,\frac{|u-v|(1-u^2)}{(1+u)^4}. $

If both fit one reading, the left side is strictly below
$T/(1-T)$ by the triangle inequality. The [interval calculation](resolution224.py)
bounds the squared right side from below at each of the first
eleven primes. The smallest bound before squaring exceeds
11.08 ppm, at 31. Thus this fixed site already suffices on
the positive side of the 10 ppm break. For 37 and above,
even all seven together cannot guarantee .03 by the following
construction. The guarantee always concerns **one** unknown
with the other coefficients known.

### An indistinguishable pair at every site

If $T>\tau_p(e)$, choose $e<h\le2$ with $\tau_p(h)<T$.
Use the same answer $Z=(F_h+F_{-h})/2$ at every site. Each
relative error is exactly

$$ \left|\frac{F_h-F_{-h}}{F_h+F_{-h}}\right|
=\left|\frac{h(u-v)(1-uv)}
{(1+u^2)(1+v^2)-h^2uv}\right|. $$

The denominator is nonzero throughout $|v|\le u$. After division
by $1+u^2$ the polynomial in $v$ has reciprocal roots of unit
modulus since $h^2w<2$. The individual factors are also pole
free there. By the maximum modulus principle it suffices to
check $v=u\exp(i\theta)$. Put $y=u^2\le1/32$ and
$t=1+\cos\theta\in[0,2]$. Relative to the squared numerator at
$v=-u$, the squared numerator has ratio

$$ (1-t/2)\left(1-\frac{2yt}{(1+y)^2}\right)\le 1-t/2. $$

After dividing the denominator by $1+y$, its squared modulus
is $B-(8+2h^2)yt+4yt^2$, where
$B=(1+y+h^2y/(1+y))^2$. This is at least $B(1-t/2)$
because $(8+2h^2)y\le16/32\le B/2$. The denominator at $t=2$
is still positive. The maximum relative error is therefore
attained at $v=-u$ and equals $\tau_p(h)$. Both weights pass
at every allowed site. No estimate can be within $e$ of both.

### The numerical break

With $e=.03$ and $T=10^{-5}$ the exact squared scores can
be compared as rational numbers since $w^2=p^5/(1+p^5)^2$.

| Free prime | Largest tolerance for .03, ppm | Best worst-case error at 10 ppm |
|---:|---:|---:|
| 31 | 11.214 | .02675 |
| 37 | 7.205 | .04164 |
| 41 | 5.574 | .05382 |
| 139 | .2634 | 1.13896 |
| 157 | .1943 | 1.54426 |
| 179 | .1400 | 2 |

Since $w$ decreases with $p$, checking the two adjacent primes
suffices to locate the break. For every $p\ge37$, the concrete
pair $-.04,+.04$ already passes against its common midpoint
at every site. From 179 onward even $-2,+2$ can do so.
This is a worst case over admissible readings. A particular
set of seven readings can yield a small feasible interval,
or even an empty one when the model is misspecified.

## How this bears on truncation

The [two-cutoff test](TAIL224.md) asks a different question.
Suppose both local roots have modulus one at each omitted prime,
as assumed in the [Hartnoll–Yang model](https://arxiv.org/html/2502.02661v1).
For the multiplicative tail $A$ of the normalized ratio beyond
cutoff $P$, the absolutely convergent logarithm series gives

$$ |\log A|\le\frac{4}{1-P^{-5/2}}
 \left(\sum_{P<q\le10000,\ q\ {\rm prime}}q^{-5/2}
       +\frac{2}{3(10000)^{3/2}}\right)=B_P. $$

There are two roots each at the site and at the normalizer.
The integral above 10000 covers all integers beyond the
explicit sum. For $B_P<1$ the relative change from dropping
the tail is at most $k=B_P/(1-B_P)$, using the same bound for
the reciprocal. A strict fit at $T$ implies a strict fit at
$T+(1+T)k$ after this change. This implication requires an
accurate prefix and a valid starting fit to say anything about
the actual coefficient. It grants no allowance for other errors.

For any two target weights $a,b$ in the design interval,

$$ \left|\frac{F_a}{F_b}-1\right|=
\frac{|a-b||u-v||1-uv|}{|D_a(v)D_b(u)|}
\le \frac{8u(1+u^2)}{(1-u)^4}. $$

If this last bound is at most $k$, any single passing value
implies that **every** value fits the widened rule. This
calculation concerns the conservative allowance. The
actual tail can be much smaller. The [exact audit](resolution224.json) checks
this for the specified short and long cutoffs. A model that
keeps the same hidden coefficients across sites may retain
more information than one disk per reading.

### An alternative that does not need Ramanujan

For the omitted factors alone, equation (33) of
[Hartnoll and Yang](https://arxiv.org/html/2502.02661v1)
gives a weaker bound. A nonzero level-one Hecke–Maass cusp
form is bounded by automorphy, continuity on the compact part
of a fundamental domain and decay at the cusp. Apply the
supremum norm to its prime Hecke eigenvalue equation. There
are $q+1$ terms, each scaled by $q^{-1/2}$. After canceling
the norm, $|a_q|\le \sqrt q+1/\sqrt q$.

For real $a_q$, the two local roots either have modulus one
or are real and reciprocal. In the latter case their larger
modulus $r$ satisfies $r+1/r=|a_q|$, hence $r\le\sqrt q$.
Throughout the gas half-plane each root times $q^{-s}$ now
has magnitude at most $q^{-2}$. Replace $5/2$ by $2$ in the
logarithmic bound above and use $1/10000$ for the remainder.
The resulting allowance is larger at every tested cutoff,
so the inability of this particular disk rule to resolve a
weight survives this relaxation. This argument controls the
omitted factors of such a cusp form. The free target in the
resolution experiment still ranges over the specified $[-2,2]$.
It does not prove that all Maass coefficients lie in that box.

## A short reproducible check

[check_resolution.py](check_resolution.py) checks the 31/37 split
without importing the Lab or a numerical package. Run
`python3 -B check_resolution.py` with Python 3.8 or later.
It uses rational series bounds for the fixed reading and a
direct estimate of the shared midpoint error over the entire
disk. This second proof of the numerical split does not need
the maximum modulus principle. It gives a conservative bound
where the argument above gives the sharp threshold.

## Verification scope

[GasResolution.lean](GasResolution.lean) proves rational
identities, the angular inequality after reduction, contrast
and gap lemmas and the widening implication. [The driver](resolution224.py)
uses FormalGen to replay them and verify natural-number
comparisons for squared thresholds, radius brackets and disk
bounds. The complex-variable argument, its reduction to real
inequalities, and the interpretation of the error model above
are mathematical arguments on paper. The numerical Maass
inputs have no certification from these lemmas.

A [subsequent development](GasDisk.lean) proves the entire
negative direction for the concrete pair at $p\ge37$ in a
field with the specified absolute-value laws. This includes
the common transcript and failure of an arbitrary estimator.
See the [gate](PREFLIGHT224.md) for the hypotheses and
the new real-part sweep. [A different design](SHARED_LOG.md)
uses readings outside this half-plane.

carrier: catalytic_tape
geometry: minimax radius for one freely varying Euler coefficient under uniform relative error
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh resolution224.py --check
hardware dependency: none
