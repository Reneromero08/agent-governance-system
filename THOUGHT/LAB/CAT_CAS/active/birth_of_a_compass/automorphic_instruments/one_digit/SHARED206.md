# When is canceling a hidden response exactly minimax?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B dominance206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [new band](BAND206.md) gave two exactly equal estimates of
the weight at 67 on every packet. One canceled the effect of
71. The other took the midpoint of an interval with 51 possible
sources of error. Here is a test for when this equality follows
from the geometry. It uses only the two readings and the assumed
responses. This explanation was developed after the forecasts.

## Which endpoints survive the observation?

Write $x=u+a\cdot z$, $y=u+b\cdot z$ with unrestricted common
signal $u$ and the same vector $z\in[-1,1]^n$. Let $d=x-y$ and
$g=a-b$. The observation fixes $g\cdot z=d$. For any scalar $t$,

$$
(x-td)-u = c\cdot z,\qquad c=a-tg,\qquad R=\sum_i|c_i|.
$$

Thus the estimator $x-td$ has error at most $R$. Define

$$
H=\sum_{c_i\ne0}\operatorname{sign}(c_i)g_i,\qquad
K=\sum_{c_i=0}|g_i|.
$$

**Both endpoints of this error interval are attainable exactly
when $|d|+|H|\le K$.** At $+R$, every nonzero residual forces
$z_i=\operatorname{sign}(c_i)$. This contributes $H$ to the
observed difference. The remaining coordinates can supply any
value in $[-K,K]$. Thus $+R$ is possible just when $|d-H|\le K$.
At $-R$ the test is $|d+H|\le K$. Taking both gives the criterion,
including ties and zero columns.

When it holds, two possible worlds give identical readings and
put $u$ at opposite ends of $[x-td-R,x-td+R]$. Moving the
estimate by $s$ gives worst-case error $R+|s|$. This is a sharp
statement about **these two observations in this model**.
It allows the observer to choose $t$ after reading $d$.
The criterion concerns both endpoints of the proposed radius.
A smaller symmetric interval can sometimes have the same center
when the criterion fails.

[Dominance.lean](Dominance.lean) proves the equivalences for
arbitrary finite lists of rational pairs $(c_i,g_i)$, the
support bound, recovery identity and minimax obstruction.
[Shared.lean](Shared.lean) proves support bounds directly for the
two original response vectors. The short argument above works
over the reals too. The [exact replay](t206_dominance.json)
checks 658 candidate multipliers against explicit vertex
enumeration in 200 synthetic boxes. Both endpoints were sharp
115 times and at least one was slack 543 times.

### A case where the shortcut fails

Take $a=(1,2)$, $b=(0,1)$ and $d=1$. Cancel the first coordinate
with $t=1$. Then $z_1+z_2=1$ forces $0\le z_2\le1$. The remaining
error ranges from 0 to 1. The minimax estimate is $x-1.5$ with
radius .5. The simple cancellation $x-1$ has worst-case error 1.
Indeed $|d|+|H|=2>K=1$. The [general solver](pairbox206.py)
intersects the support intervals, checks both endpoints with
exact witnesses, and rejects inconsistent observations.

## What the observer can cancel and what it can learn

Take $u$ to be the weight at 67. For the column $j$ of 71,
the model uses $v=2z_j$ and the two gains are $a_j/2$ and
$b_j/2$. If $g_j\ne0$, the contrast estimates $v$ as $2d/g_j$
and corrects $x$ to $x-(a_j/g_j)d$. This chooses $t=a_j/g_j$.
It zeros that residual, freeing the coordinate to absorb the
remaining difference.

On all 33 primary packets the criterion held. The largest
$(|d|+|H|)/K$ was .960. Even the stronger sufficient test
$|d|+\sum_{i\ne j}|g_i|\le|g_j|$ held on every packet. The
midpoint and cancellation therefore agreed **as exact rationals
of the saved responses**. With the unit floor, the criterion
failed on all 33 and the centers differed on all 33. The error
ranges are assumptions about a linear approximation. For
example, the $[-2,2]$ range for hidden weights is an explicit
model choice.

Eliminate $u$ instead and let $S=\sum_{i\ne j}|g_i|$. The exact
range of $v$ is

$$
[-2,2]\ \cap\
\left[\frac{2d}{g_j}-\frac{2S}{|g_j|},
      \frac{2d}{g_j}+\frac{2S}{|g_j|}\right].
$$

To realize a permissible $v$, set $z_j=v/2$ and distribute
$d-g_jv/2$ over the other columns in proportion to their signs.
Set $u=x-a\cdot z$. The replay verifies both endpoints including
the case $S=0$.

| Quantity under the primary model | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Radius at 67 | .000161 | .000426 | .001183 |
| Radius at 71 | .118149 | .167071 | .306749 |
| Part of the 71 radius from 73 | .096729 | .098750 | .100492 |
| Part from the eleven rounded weights | .005225 | .034681 | .165254 |
| Part from the numerical floor | .014419 | .032010 | .071826 |

The 71 interval was never clipped under the primary model.
Prime 73 was the largest of the four grouped contributions on 27
of 33 packets. Subsequent primes in the model contributed at most
.00000237 in total. The median of a sum need not equal the sum
of its medians. Even at the zero floor the smallest radius at
71 was .10373. Consequently **no reader of just this pair** can
promise .10 at 71 against all modeled worlds for any one of the
33 observed differences. Empirically the contrast passed on
31 states. Extra reflection sites can change that information
limit, which motivated the [next measurement](PREDICT73.md).

## Why the direct fit also agrees so closely

This is a separate, retrospective linear algebra calculation.
In the 34- and 35-row fits A and B, write $X$ for the first nine
columns, $v$ for the additional column at 71 and $W$ for the
inverse of the modeled covariance, including $vv^\top$. At a
fixed candidate $t$ for 71, minimize the squared weighted residual
of $z-X\beta-vt$ over $\beta$. Here $z$ denotes the data vector
in the regression. The fitted vector is affine in $t$.

Let $t_i$ minimize that profiled loss and $I_i$ be its quadratic
coefficient for fit $i$. Equivalently, $I_i$ is the squared
weighted length of the part of $v$ left after projecting onto
$X$. Removing $vv^\top$ from the covariance while fitting $v$
freely gives the same optimum. The rank-one inverse correction
annihilates a residual already orthogonal to $v$ in the original
weighted inner product. The replay checks both solves explicitly.

The two covariance matrices are nested. Subtracting the best
linear prediction of the last row from the preceding rows
whitens that one additional residual conditionally. At fixed $t$
the new loss before minimization is the old loss plus one square
$(\alpha-q^\top\beta-\gamma t)^2/\sigma^2$. Complete the square
in $\beta$ about its old optimum $\hat\beta_A(t)$. If
$G=X_A^\top W_A X_A$, the increment of the minimized loss is

$$
\frac{(\alpha-q^\top\hat\beta_A(t)-\gamma t)^2}
     {\sigma^2+q^\top G^{-1}q}.
$$

When the gain at 67 changes, the contrast $t_\Delta$ is the
unique value making that square vanish. At that point **all nine**
fitted values agree between the two fits. Comparing linear
coefficients of the profiled quadratics gives

$$
t_B=w t_A+(1-w)t_\Delta,\qquad w=I_A/I_B.
$$

For the gain $s_B$ at 67, the direct estimate minus the corrected
estimate is $s_B w(t_\Delta-t_A)$. The [70-digit replay](innovation206.py)
rebuilds each frozen binary64 matrix, verifies that the original
fits reproduce, and checks the profile and nine-coordinate
identities on [all 33 packets](t206_innovation.json). The
largest numerical identity residual was below $1.85\times10^{-58}$.
The median $w$ was $2.10\times10^{-8}$ and the largest was
$1.02\times10^{-7}$. The two frozen estimates of 67 differed
by at most $3.62\times10^{-8}$. Almost all profile information
about 71 came from the added row. This explains their dependence.

The matrix argument is on paper. Lean checks the final scalar
identity conditional on the mixture equation. The single-row
condition matters. Start with two unit-variance readings of
$\beta_1,\beta_2$ equal to 0. Add two independent readings of
$\beta_1+t,\beta_2+t$ equal to 1 and 2. Requiring the first
estimate to stay fixed gives $t=1$, the second gives $t=2$.
There is no longer one contrast that restores both estimates.

carrier: catalytic_tape
geometry: sharp conditional intervals on a shared box and dependence between nested fits
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B dominance206.py --check
hardware dependency: none
