# What are two signs worth to an observer of the gas?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B theory194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Suppose the observer knows the first twelve prime weights to
six decimal places and wants the full complex log product to
a factor of 1.005 everywhere on $\Re s\ge5/2$. **The signs at
41 and 43 suffice. One binary reply about any one prime fails.**
At the slightly tighter factor 1.004975 the same two signs work,
while even 21 possible messages about any one prime fail.

These are worst-case statements under the independent Hecke
bounds in [the real problem](PRIME_BUDGET.md). Here we derive
the complex extension. The two-sign rule does not require a
probability law. Its lower bound needs the full independent
coefficient class. Its upper bound applies also to subclasses.

## The object and the loss

[Hartnoll and Yang, sections 3, 4 and 6](https://arxiv.org/html/2502.02661v2)
connect the same state's Hecke weights to a conformal primon
gas and, via an automorphic $L$-function, to a wavefunction near
a spacelike singularity. Take the Euler factors in their
normalization and retain the prime-power recurrence. Allow all
real choices $|c_p|\le M_p=\sqrt p+1/\sqrt p$ independently.
This discards cross-prime constraints of modularity.

Fix $\sigma>3/2$. At each prime put
$q=p^{-s}$, $r=p^{-\sigma}$, $M=M_p$ and

$$
\ell(c,q)=-\log(1-cq+q^2),\qquad
z_p=\frac{Mr}{1+r^2},\qquad R_p=\frac{1+z_p}{1-z_p}.
$$

Use the analytic branch zero at $q=0$. The two roots of
$\lambda^2-c\lambda+1=0$ have product one and modulus at most
$\sqrt p$, by the real quadratic formula when $|c|\ge2$ and
conjugacy otherwise. Expanding the two logarithms gives a
uniform bound $O(p^{1/2-\sigma})$. Thus $f(s)=\sum_p\ell(c_p,p^{-s})$
converges absolutely and uniformly on the closed half-plane.
The loss for a returned function $g$ is
$\rho=\sup_{\Re s\ge\sigma}|f(s)-g(s)|$ and we quote $E=\exp\rho$.
This controls complex relative error $|\exp(g-f)-1|\le E-1$
by the power series. This is stronger than controlling magnitude
alone. The proof below also works for the whole boundary line.

## A disk for each possible reply

Write $x=c/M$ and $w=Mq/(1+q^2)$. We have
$|w|\le(p^{-1}+p^{-2})/(1-p^{-3})\le6/7$.
The tangent with respect to $x$ is $w/(1-xw)$. The dot product
of tangents at real $x,y\in[-1,1]$ has sign determined, for
$w\ne0$, by

$$1-(x+y)\Re w+xy|w|^2.$$

This bilinear expression attains its minimum at a corner.
The corner values are $|1\pm w|^2$ and $1-|w|^2$, all positive.
Integrating the dot product separately over $[A,x]$ and $[x,B]$
shows that the successive oriented chords $U,V$ have
$\Re(U\overline V)\ge0$. Therefore $|U-V|\le|U+V|$. The
entire arc for any allowed interval $[A,B]\subseteq[-1,1]$
lies in the disk whose diameter joins the endpoint logs. Take
their arithmetic mean as the analytic center.

For the full interval, the coefficient of $q^n$ in
$\ell(M,q)-\ell(-M,q)$ is zero for even $n$ and
$2(p^{n/2}+p^{-n/2})/n$ for odd $n$. Its largest modulus occurs
at $q=r$ and equals $\log R_p$. Summing the disk radii gives
an upper bound. Taking the opposite extreme values on all
unseen primes simultaneously at $s=\sigma$ gives a matching
lower bound, since one estimate must cover both answers.
Consequently after exact readings the optimal squared factor is

$$ W=\prod_{p\ \mathrm{unread}}R_p. $$

The real-axis optimal order and [exact reading counts](prime_budget.json)
carry over. Read the smallest remaining prime each time. Fixing
a transcript leaves all unasked coordinates free, and $R_p$
strictly decreases with $p$. Adaptation cannot improve this order.

## Exact price of binary replies

A new sensor may answer a binary question about one previously
unseen coefficient. Choose the sensor and its code from earlier
replies. Each reply must serve the whole half-plane, so the
sensor cannot change its answer with $s$. Use at most one
question on each new prime. We measure worst-case deterministic
error. Questions mixing several coefficients lie outside this rule.

**Upper bound.** Ask for the sign. Assign zero to either side.
On the positive half the endpoint log difference
$\ell(M,q)-\ell(0,q)$ has coefficients

$$\frac{p^{n/2}+p^{-n/2}-2\cos(n\pi/2)}{n}\ge0.$$

Its maximum modulus occurs at $q=r$, giving $-\log(1-z_p)$.
The negative half gives the same diameter by $q\mapsto-q$.
The disk estimate halves this diameter in log error. Each
queried prime thus divides $W$ by $1+z_p$.

**Lower bound.** At each query, two of $-M,0,M$ give the same
answer. Follow such an answer and retain both choices. In
either adjacent pair choose $q=r$ or $q=-r$ so their log
difference has magnitude $-\log(1-z_p)$. For the extreme pair
the diameter is larger. Order each pair so its difference is
real and positive at its chosen phase. Every still unread
prime contributes its two extremes at $q=r$. Independence
leaves two complete inputs with the same transcript.

Unique factorization makes the frequencies $\log p$ linearly
independent over the rationals. By [Kronecker's density theorem,
as stated in Schoolmann §4.3](https://onlinelibrary.wiley.com/doi/full/10.1002/mana.201800542),
a single $t$ can approximate the prescribed phases
$p^{-it}=\pm1$ simultaneously on any finite set of primes.
The omitted tail is uniformly small as that set grows. The
supremum of the separation at $\sigma+it$ is therefore at
least the sum of the listed diameters. A common estimate pays
at least half. The supremum need not occur at finite $t$.

For an exact prefix followed by $k$ bits, the minimum is

$$ E^2 = W \Big/ \prod_{j=1}^{k}(1+z_{p_j}), $$

where the $p_j$ are the smallest unread primes in order.
Indeed $z_p=(R_p-1)/(R_p+1)$ decreases, so every path in an
adaptive policy pays at least this much. An exact full reading
costs the same on the real axis and the half-plane. A binary
one has a phase penalty. With just 2 unresolved at $\sigma=5/2$,
the local optimal real factor is $(15/7)^{1/4}$, about 1.210.
The complex factor is $\sqrt{11/7}$, about 1.254.

## What changes with six decimal places?

For an uncertain reading of radius $h_p$ use the midpoint of
its clipped coefficient interval. Factoring the denominator
as above bounds the derivative in $c$ by

$$ D_p=\frac{r}{(1-\sqrt p\,r)(1-r/\sqrt p)}. $$

Charge $\delta=\sum h_p D_p$ for these coordinates and multiply
the remaining factor by at most $1/(1-\delta)$, since
$\exp\delta\le1/(1-\delta)$ for $0\le\delta<1$. For the first
twelve, $h_p\le 5\cdot10^{-7}$. With twelve equal intervals at
41 the extra charge is $M_{41}D_{41}/12=z_{41}/(12(1-z_{41}))$.

The [rational audit](t194_theory.json) uses bounds on the
[real product](prime_budget.json) and integer square roots.
The stored ticks measure $E-1$ in units of $10^{-12}$.
The lower bounds grant an exact initial prefix. The upper
bounds include its rounding.

| Extra truthful readings at $\sigma=5/2$ | Lower bound | Upper bound |
|---|---:|---:|
| None | 1.005558993976 | 1.005559189924 |
| One best bit, at 41 | 1.005252743453 | 1.005252939342 |
| Signs at 41 and 43 | 1.004974700197 | 1.004974896031 |
| One of twelve equal intervals at 41 | 1.004946399603 | 1.004997663137 |
| 41, 43 and 47 to within .01 each | 1.003926157824 | 1.003928778410 |

For just one sensor with $m$ messages, the real axis alone
requires $E^2\ge W/R_{41}^{1-1/m}$, even granting an exact
prefix. This follows by [partitioning the log interval](PRIME_BUDGET.md).
The [integer checks](theory194.py) verify
$W^{11}>1.005^{22}R_{41}^{10}$ and
$W^{21}>1.004975^{42}R_{41}^{20}$ with a lower enclosure for
$W$. The latter comparison was chosen after calculating the
two-sign bound. Thus the two signs beat every one-coordinate
code with at most 21 messages under this loss. At 1.005,
twelve messages on one prime suffice and eleven fail. The
[earlier bound](reply_budget.json) concerns the real axis.

[Lean](LogDisk.lean) and [FormalGen](t194_theory.json) verify the
rational tangent and chord inequalities, the Boolean collision
and algebraic lower-bound steps. The convergence, integration,
density and minimax arguments are mathematical proofs on this
page. The [panel](BAND194.md) tests whether a reader can predict
the replies. A predicted answer does not carry the guarantee of
a measurement. Neither the independent intervals nor the
convergence proof justifies these budgets on the critical line.

carrier: catalytic_tape
geometry: complex logarithmic uncertainty from independent Hecke intervals
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B theory194.py --check
hardware dependency: none
