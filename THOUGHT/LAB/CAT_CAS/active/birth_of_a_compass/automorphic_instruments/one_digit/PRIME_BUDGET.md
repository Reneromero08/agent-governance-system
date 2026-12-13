# What is a prime worth to an observer of the gas?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reply192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

On the real axis we can solve a version of the measurement
problem exactly. Here is a concrete threshold. Take the first
twelve prime weights through 37. Give one sensor access to
one further coefficient. How many possible replies does it
need to guarantee a factor of 1.005 for $L(5/2)$?

**Twelve replies about the coefficient at 41 suffice. Eleven
fail even with the earlier weights exact.** This statement has
a specific premise. Allow any combination of coefficients in
the classical Hecke intervals. Imposing modularity can only
reduce this uncertainty. The lower bound remains open for the
much smaller family of genuine Maass forms.

## What the observer knows

In the normalization of [Hartnoll and Yang, equations 10, 11,
15 and 33](https://arxiv.org/html/2502.02661v2), the prime
coefficient $c_p$ specifies a real Euler factor

$$F_p(c_p)=\frac{1}{1-c_p p^{-\sigma}+p^{-2\sigma}}.$$

Use only the [classical bound](README.md)
$-M_p\le c_p\le M_p$ with $M_p=(p+1)/\sqrt p$.
Assume these intervals are independent in the deterministic
sense that all combinations are allowed. In particular, the
endpoints are possible, or limits for half-open measurements.
This relaxation keeps the prime-power recurrence and drops
cross-prime constraints from the modular eigenfunction problem.
No distribution or equidistribution assumption enters.

Write $a=\sigma-1/2$ and assume $a>1$. This is a sufficient
condition for absolute convergence uniformly in this larger
class. Each factor is positive and increasing in $c_p$.
Its smallest and largest possible values are

$$l_p=\frac{1}{(1+p^{-a})(1+p^{-a-1})},\qquad
u_p=\frac{1}{(1-p^{-a})(1-p^{-a-1})}.$$

Both infinite products converge to positive finite numbers.
Write $R_p=u_p/l_p$. For a partial reading, use the ratio of
the two endpoint values on its remaining interval instead.

## Exact price of a query

With interval endpoints multiplied over primes the possible
answers lie between $L_-$ and $L_+$. Both extremes are sharp
under the independence premise. Measure error for a positive
answer $x$ and estimate $z$ by $\max(x/z,z/x)$. The smallest
guaranteed factor is

$$E=\sqrt{L_+/L_-}=\sqrt{\prod_p R_p}.$$

The geometric mean of the endpoints attains it. A guarantee
$e$ implies $L_+\le ze\le L_- e^2$ by the two endpoints,
giving the matching obstruction. These ratios are independent
of the actual values observed on coordinates read exactly.

A full reading of $p$ divides $E^2$ by $R_p$. Among unobserved
primes $R_p$ strictly decreases with $p$, since both
$(1+x)/(1-x)$ factors increase in $x$ on $(0,1)$.
Thus the first $k$ primes minimize the worst factor among all
strategies with $k$ exact single-coordinate readings. This
includes adaptive strategies. On each path, sort the distinct
queried indices. Index $j$ in the sorted list cannot be earlier
than $j$ in the full list. Repeated readings help even less.
For a deterministic policy, changing unseen values while keeping
all answers fixed preserves the whole query path.

Using the [zeta product, DLMF 25.2.11](https://dlmf.nist.gov/25.2#E11)
and $(1+x)/(1-x)=(1-x^2)/(1-x)^2$, the squared factor after
the first $k$ exact readings is

$$E_k^2=
\frac{\zeta(a)^2\zeta(a+1)^2}{\zeta(2a)\zeta(2a+2)}
\left(\prod_{j=1}^k R_{p_j}\right)^{-1}.$$

The [rational bounds](prime_budget.json) give the following
minimum numbers of exact prime readings. Columns are allowed
multiplicative factors. All counts include a check that one
fewer reading fails.

| Real argument | 1.01 | 1.005 | 1.001 | 1.0001 |
|---|---:|---:|---:|---:|
| 5/2 | 9 | 13 | 38 | 202 |
| 7/2 | 3 | 4 | 6 | 11 |
| 9/2 | 2 | 2 | 3 | 5 |

At $5/2$ the first twelve give $E_{12}-1$ between
.005558993976 and .005559000090. Through 41 the interval is
[.004946399603, .004946405713]. These thresholds are different
from the budgets for identifying a state by three zeros.

## One reply with any alphabet

Fix a coordinate with ratio $R$. The buyer chooses the coordinate
before the sensor replies. The sensor only knows its own value.
With $m$ possible messages, partition the local **log factor**
interval into $m$ equal parts. This leaves ratio $R^{1/m}$.
Any partition, even into disconnected sets, has a cell whose
log diameter is at least $(\log R)/m$. The convex hulls of the
cells cover the interval. Equivalently, two of $m+1$ equally
spaced log values must share a message. A common answer on
these two inputs also faces the entire uncertainty in all
other coordinates. This is the [one-message problem](THEORY.md)
in log coordinates.

Thus the optimal squared factor is $E^2 R^{1/m-1}$. It is
best to query the largest ratio. Restricting the sensor to
equal subintervals of the coefficient gives a simple,
slightly less efficient construction. The denominator of
$F_p$ is affine and decreasing. The rightmost subinterval
has the largest remaining ratio $1+(R-1)/m$. The gain in
squared factor is

$$G_m(R)=\frac{mR}{m-1+R}.$$

For $m>1$ this also increases with $R$. In particular a
single new decimal among the twelve six-place inputs has a
preferred coordinate for this task. Put
$B_p=p^{5/2}+p^{-5/2}$. A cell $[b,b+w]$ has ratio
$1+w/(B_p-b-w)$. Among uncut cells of the same width through
37, **2 always wins**. At 2 the denominator is at most
$B_2+M_2<8$. For $p\ge3$ it is at least
$(p^2-1)\sqrt p-1/\sqrt p>13$. The [packet audit](budget192.py)
verifies all 360 initial cells are uncut on the expanded panel.
This advantage concerns a real-axis product. The nonlinear
prediction of a different weight need not rank the same
measurements first.

## How much of 41 do we need?

At $5/2$, set $W=E_{12}^2$ and $R=R_{41}$. Even an optimal
eleven-message code fails. The [integer comparison](reply192.py)
checks $W^{11}>(1.005)^{22}R^{10}$ with a lower bound for $W$.
This even grants exact initial measurements.

For a six-place cell of width at most $10^{-6}$ clipped to
the allowed range, $B_p-M_p\ge 7/2$ on all prime axes.
At 2 the difference is $21/(4\sqrt2)$, and larger primes
have the stronger bound above. Each observed ratio is at
most $C=1+1/3{,}500{,}000<R$. The largest remaining ratio
is still at 41. Split $[-M_{41},M_{41}]$ into twelve equal
intervals and send the index. Multiply all interval endpoints
in factor space, including the unsampled tail, and return
the geometric mean. The worst squared factor is at most

$$W C^{12}\frac{11+R}{12R} < (1.005)^2.$$

The [certified upper bound](reply_budget.json) for the factor
is 1.004999192361. This uses a message alphabet of size 12.
It does not require twelve extra primes. The choice of 1.005
is illustrative and was made during this analysis.

## What is checked

[Lean](PrimeBudget.lean) proves the ordered product comparison
for any increasing path of indices and nonincreasing nonnegative
rational widths. It also proves the endpoint obstruction,
attainment when a rational factor realizes the squared ratio,
and the ten-cell gain comparison. [FormalGen](prime_budget.json)
checked the source and dependencies. The positive real extension,
Euler products, log partition argument and physical assumptions
are separate mathematical arguments.

[The calculation](budget192.py) bounds each zeta value by summing
10,000 terms rounded down in units of $10^{-30}$, charging
one unit per term on the upper side. The remaining tail is
bracketed by integrals from 10,001 and 10,000. Rational interval
arithmetic and integer square roots enclose the factors. The
reported excess over 1 is stored in units of $10^{-12}$.
No floating-point evaluation of an infinite product is needed.

This analysis covers the real-axis partition function with
$\sigma>3/2$ under the given envelope. At the critical line
there is no such independent product calculation of the zeros.
A finite panel can be much easier than this worst case. It
also supplies structure omitted here. The [modular experiment](JOINT.md)
tests how to use that structure.

carrier: catalytic_tape
geometry: multiplicative intervals for a real Euler product
tape-native loop: borrow, restore, compare single-coordinate replies, verify both endpoints
repro: python3 -B reply192.py --check
hardware dependency: none
