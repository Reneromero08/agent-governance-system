# The height needed to distinguish a conjugate pair

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh height231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

**At $|t|\le .025885$, no deterministic observer can guarantee
recovery at the stated tolerance, even with arbitrarily many angular
channels. At $t=.025912$, four measurements suffice in principle.**
The gap between these heights is .000027. The upper result is an
existence argument. We have no practical estimate for the largest
angular index it requires. The [four-channel designs we actually
tested](POSITION231.md) use height 1 and indices of magnitude at most
168 or 340.

![The lower height obstruction and the ideal four-channel contrasts](HEIGHT231.png)

### Precisely which problem?

In the [full free product model](CLOCKS230.md), take real
$a_p\in[-2,2]$ independently at every Gaussian prime modulo units,
one unknown gain $G>0$ common to all readings, and

$$ Y(n,t)=G\prod_p|1-a_pz_p+z_p^2|^{-1},
\qquad z_p=e^{-in\arg p}|p|^{-6-it},\quad n\in4\mathbb Z. $$

Assume **exact positions** for this argument. Positive reports
satisfy $|Y-Z|\le10^{-5}Z$. Each report may have its own adversarial
error. A log report differs from the true log magnitude by at most
$1/99999$. The desired weights, each within .03, are
$d=a_{1+i},a=a_{2+i},b=a_{2-i}$. Ordering matters.
Define $T_*$ to be the infimum of maximum absolute heights of
finite deterministic procedures that guarantee this recovery.
The argument gives $.025885\le T_*\le .025912$, with failure
at the lower endpoint. For the upper design the
[adaptive lower bound on the number of readings](RETURN229.md#why-even-three-adaptive-readings-cannot-suffice)
still applies, by fixing every other weight and multiplying by its
known response at each query.

Write $r=|p|^{-6}$ and $u=\cos(n\arg p+t\log|p|)$. The contribution
to a log report before noise is

$$ h_r(x,u)=-\tfrac12\log F_r(x,u),\qquad
F_r(x,u)=(1-r^2)^2+r^2x^2+4r^2u^2-2r(1+r^2)xu. $$

For a split pair the two cosines are $\cos(\delta+\phi)$ and
$\cos(\delta-\phi)$, with $\delta=t\log\sqrt5$ for the target pair
and $\phi=n\arg(2+i)$. At $t=0$ these cosines coincide.

### Lower bound, even for adaptive choices

Set $c=.0300001$. Compare two worlds with $(a,b)=(c,-c)$ and
$(-c,c)$. Keep all other weights and the gain identical. For $r=1/125$,

$$ g(u)=h_r(c,u)-h_r(-c,u)
=\operatorname{atanh}\!\left(\frac{2r(1+r^2)c u}
{(1-r^2)^2+r^2c^2+4r^2u^2}\right). $$

Let $q=2r(1+r^2)c/(1-r^2)^2$. The argument in parentheses has
absolute value and absolute derivative at most $q$. To see the
derivative bound, differentiate $Au/(D+4r^2u^2)$ and use
$|D-4r^2u^2|\le D+4r^2u^2$. Thus $|g'|\le q/(1-q^2)$.

The log difference of the two products is the difference of $g$
at the two cosines. Its absolute value is at most

$$ 2|\sin\delta|\frac q{1-q^2}. $$

Take the geometric mean of the two true readings as the shared report.
At every requested angular index and $|t|\le.025885$, its maximum
relative error in either world is less than **9.999755 ppm**.
After every identical reply, an adaptive observer chooses the same
next query in both worlds. The ordered target gap .0600002 precludes
any common .03 answer. This obstruction applies even with known gain.

### Upper bound from four target phases

Fix $t=.025912$, $s=\sin(t\log5)$, $u=\cos(t\log 2/2)$.
For the moment assume the following cosines and common contribution
from all other retained factors. The two even rows have $n=0\bmod8$
and the two odd rows have $n=4\bmod8$. Even and odd here describe
the parity of $n/4$.

| Row | Desired $\phi$ modulo $2\pi$ | $1+i$ | $2+i$ | $2-i$ |
|---|---|---:|---:|---:|
| A | $3\pi/2+\delta$ | $u$ | $s$ | 0 |
| B | $\pi/2+\delta$ | $u$ | $-s$ | 0 |
| C | $\pi/2-\delta$ | $-u$ | 0 | $s$ |
| D | $3\pi/2-\delta$ | $-u$ | 0 | $-s$ |

Use the same letters for the four log reports. Let
$K_{r,v}(x)=(h_r(x,v)-h_r(x,-v))/2$.
The first half difference $(A-B)/2$ measures $K_{1/125,s}(a)$.
The other half difference $(C-D)/2$ measures $K_{1/125,s}(b)$.
The other member of the pair contributes the same value in both
terms of each difference, including its quadratic correction.

For $B_0=(1-r^2)^2+4r^2v^2$ the derivative is

$$ K'_{r,v}(x)=
\frac{r(1+r^2)v(B_0-r^2x^2)}{F_r(x,v)F_r(x,-v)}
\ \ge\ m(r,v)=\frac{r(1+r^2)v(B_0-4r^2)}{(B_0+4r^2)^2}. $$

Use the two cases above where $v>0$ and $B_0>4r^2$.
The denominator product is a difference of squares with first term
$(B_0+r^2x^2)^2$. Clip each observed contrast to the image of
$[-2,2]$ and invert the monotone function. A contrast error at most
$E$ gives coefficient error at most $E/m$.

For $d$, use $(A+B-C-D)/4$. The desired contribution is
$K_{1/8,u}(d)$. Each split weight contributes, up to sign, half
the difference between the mean at $\pm s$ and the value at zero.
Since $F_r\ge(1-r)^4$ and $|x|\le2$, their combined absolute
contribution is at most

$$ J=s\frac{2r(1+r^2)+4r^2}{(1-r)^4},\qquad r=1/125. $$

Each contrast's sum of absolute multipliers is one. Including the
approximation below, take $E=1/99999+5\cdot10^{-11}$. The
[192-bit interval calculation](height231.json) gives

* $E/m(1/125,s)<.029999750$ for each split weight.
* $(E+J)/m(1/8,u)<.006907$ for the ramified weight.

### Why four integer channels exist

Retain the square of maximum coordinate 512 and choose one prime
from each nonreal split conjugate pair. For those finitely many
primes $\pi_j$, the real numbers $1,8\arg(\pi_j)/(2\pi)$ are
rationally independent. Indeed a relation with integer coefficients
$k_j$ would imply
$\prod_j(\pi_j/\bar\pi_j)^{4k_j}=1$. Comparing prime exponents
using [unique factorization in the Gaussian integers, section 6](https://kconrad.math.uconn.edu/blurbs/ugradnumthy/Zinotes.pdf#page=13)
forces every $k_j=0$. The selected primes and their conjugates are
pairwise nonassociate.

Apply [Kronecker's simultaneous approximation theorem, Theorem 9.4](https://pub.math.leidenuniv.nl/~tijdemanr/cant.pdf#page=57)
to each desired row. In the progression $n=8k+e$, with $e=0$ or $4$,
subtract the fixed phase $e\arg(\pi_j)$ from each desired angle
before applying the theorem. This permits simultaneous phase error
below $10^{-10}$ radians on every retained split pair. Target the
table's angle at $2+i$ and zero at every other split representative.
Conjugates automatically receive opposite angles. Inert primes are
real, so they have constant response across these channels. The
ramified prime has exactly the indicated parity.

To bound the cost uniformly over all weights, the absolute derivative
of one log factor with respect to phase is at most $2r/(1-r)$ by
its two unit-modulus roots. The shell with maximum coordinate $m$
has at most $2m$ representatives modulo units. Split primes start
at $m=2$. The sum of these Lipschitz bounds is at most
$4(1/32+1/64)/(1-2^{-6})$ by a first term and an integral.
Discard the entire outer log tail, costing at most
$1/[512^4(1-513^{-6})]$ per report. Together the two errors are
below $3.36\cdot10^{-11}$, within the allowance above. All choices
of indices are independent of the hidden weights.

### Scope

This is a supplemental analytical result after selection of the finite
designs. No angular search to precision $10^{-10}$ was performed.
The construction proves existence with unlimited angular bandwidth,
and could be prohibitively expensive. It does not put a bound on
an actual observer's required angular resolution. If arbitrary
unrelated gains apply to all four channels, each gain can absorb
the change of the corresponding magnitude and the argument fails.

[Lean](PositionLaw.lean) checks polynomial identities and conditional
inequalities. The [verification receipt](verify231.json) checks
extracted margins. The calculus, tail estimates, unique factorization,
density argument and interval library remain external to the kernel.
See [the replay instructions](POSITION231.md#replay).

carrier: catalytic_tape
geometry: an angular indistinguishability interval and four phase contrasts under a common gain
tape-native loop: compare matched reports, design isolating phases, control their approximation, invert the contrasts
repro: bash ../compass_cpu.sh height231.py --check
hardware dependency: none
