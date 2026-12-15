# Study 257. Sharp precision bounds for one odd wave packet

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

[Return to Study 257](STUDY257.md) / [Exact finite support](ATLAS256.md)

![Bounds for every split prime other than the anchor](FRONTIER257.png)

## What is sharp

Fix a radius-68 disk of Gaussian integers. Assign independent real
local weights in $[-2,2]$ to Gaussian primes modulo units, with trivial
unit character, multiplication on coprime factors and recurrence
$U_k(w/2)$ at exponent $k$. Orient by the pair $a,b$ above 5, with
$X=a-b\ge1/5$. Write $S=a+b$. If conjugation is free there is no
absolute label to recover. This orientation selects a representative.

Measure the log magnitude of the odd wave at angular order 64,
real part 7, $t_j=0.90j$ for $0\le j<49152$. Allow an unrestricted
constant additive log gain. At depth $b_0$ the error in **each raw log**
is bounded by $\epsilon=9.5\cdot10^{-6}2^{-b_0}$. It can be different
and adversarial at every site. No stochastic hypothesis is used.

| Task on one common packet | Necessary depth | Sufficient depth | Limiting prime |
|---|---:|---:|---:|
| Both ordered weights for each of the 73 primes with $5<p\le4624/5$ | 27 | 27 | 733 |
| Signed difference on the other 233 primes | 31 | 31 | 3701 |
| All 307 pairs, including 5, with an exact side message | at least 1,414 side bits | 1,414 side bits at depth 33 | outer means |

The tolerance in the first and third rows is .03 per weight. In
the second it is .03 on the difference. The first row can include
the anchor at the same price. The two depth lower bounds hold for
any selection of times on this channel, even adaptive and repeated.
The upper bounds use the displayed grid. Site optimality, the best
channel and the minimum depth compatible with the minimum side
message remain open. Depth means additional halvings of a specified
error cap. It does not include encoding absolute gain or dynamic range.

This is a conditional theorem about a free finite Hecke model. Its
adversarial pairs need not be realizable as Picard eigenforms. No
assumption that a constant bound on local weights is proved for
all automorphic forms is needed. The [archive test](STUDY257.md)
uses different, much shorter observations and has its own grading.

## From one log magnitude to the signed coefficients

Use one representative $z=u+iv$ with $u>v>0$ per conjugate pair
and sum $\sin(64\arg z)(A_z-A_{\bar z})$ at norm $n$ to get $C_n$.
Any common factor is absorbed in gain. Write $(c,s)$ and $(d,t)$
for the cosine and sine of 64 times the arguments of $2+i$ and
the chosen Gaussian prime above $p$. All are rational here. Exact
complex powering gives $C_5=sX$. After dividing by the leading term
and absorbing its magnitude in the unknown gain, the measurement is

$$
 y_j=g+\log|1+(E\beta)_j|+\eta_j,\quad
 E_{jn}=\exp(-ij\omega_n),\quad \omega_n=.45\log(n/5),\quad
 \beta_n=(C_n/C_5)(5/n)^{7/2}.
$$

The 1,267 nonleading norms run from 10 through the disk cutoff.
Use the supplied log readings only. Negative times are copies by
evenness, including their errors. They cost no extra sites.

### Enclose each coordinate before iterating

The polynomial identity $U_k(\cos x)=\sin((k+1)x)/\sin x$
or the unit-phase geometric sum gives $|U_k(w/2)|\le k+1$,
including the endpoints by continuity. Bound each nonleading
coefficient by summing the absolute sine times twice the product of
these divisor counts, dividing by $|s|/5$ and applying the damping.
Norms without a split factor contribute zero. Two improvements matter.

* For $n=5m$ with $m$ composed of the ramified prime and inert prime
  squares, the single split factor has the same normalized difference.
  The unit and the power of $1+i$ preserve the order-64 phase.
  Its bound is just the product of the remaining divisor counts,
  using half the norm exponent at inert primes.
* At 25 the undamped ratio is $2cS$, hence bounded by $8|c|$.

The coarser [mass check](frame257.py) already gives 0.436435 or
less. The [coordinate bounds](residual257.py) give
$\sum B_n\le0.383671<\rho=7/16$. The leading 1 is excluded from
this sum. Projection onto $[-B_n,B_n]$ **in every coordinate**
keeps each line segment to the true vector inside the box.

### A stable inverse with unknown gain

Use the norm with weights $(M-|j|)/M^2$ on $|j|<M=49152$ and let
$P$ remove the weighted mean. The signed columns indexed by
$0,\pm\omega_n$ have unit diagonal and inner products

$$K(x)=\left({\sin(Mx/2)\over M\sin(x/2)}\right)^2,\quad K(0)=1.$$

For wrapped distance at least $1/32$, bound this by
$(32\pi/M)^2$. This covers DC, opposite signs and positive
frequency ratios of underlying norms at least $13/12$ since
$\log(13/12)\ge1/13$. Arb evaluates the remaining 58,638 close
pairs. The maximum absolute off-diagonal row sum is below
0.139471 at norm 4514, hence below $\delta=1/7$. The
[original grid](frame257.json) used .91. The [final grid](residual257.json)
repeats this calculation at .90, including all 2,535 signed columns.

By the Gram bound, $\|E\|\le\sqrt{1+\delta}<1.07$.
For $A=P\Re E$, minimize over the constant column and use the
two equal half coefficients for each cosine to get
$\|Ah\|\ge\sqrt{(1-\delta)/2}\|h\|_2>.654\|h\|_2$ for nonzero $h$.
For $|u|\le\rho$ and $\alpha=(1-\rho^2)^{-1}$,

$$
 \left|{1\over1+u}-\alpha\right|\le\alpha\rho.
$$

Squaring and clearing denominators leaves the nonnegative product
$(1-\rho^2)(\rho^2-|u|^2)$. Integrate the real part of the log
derivative on a segment. For $G(x)=P\log|1+Ex|$, the error
$G(x+h)-G(x)-\alpha Ah$ has norm at most
$\alpha\rho\,1.07\|h\|_2$. Starting from zero, iterate

$$x^+=\Pi_{\rm box}\left[x+A^\dagger(Py-G(x))/\alpha\right].$$

Projection is nonexpansive. With $e=\|x-\beta\|_2$, the next
error is at most $q e+\epsilon/(\alpha\cdot .654)$,
$q=3745/5232<.72$. The limiting noise multiplier is at most
$25875/5948<4.5$. Choose the least iteration count $k$ with
$2\rho(.72)^k\le\epsilon/50$. This gives 104, 113 and 117
steps for depths 27, 31 and 33 in real arithmetic. Use
$L=4.52$ henceforth. Centering does not amplify this weighted
norm. No independence is assigned to the duplicated samples.

### Recover the weights and correct the weak lines

Write $Y_n=C_n/C_5$. Products of the anchor with itself, its
conjugate and the target give

$$
 S=Y_{25}/(2c),\qquad
 X^2={2Y_{125}-2(3-8c^2)-(6c^2-1)S^2\over 2c^2-1}.
$$
$$
 H=Y_p,\quad D=sXH/t,\quad T=(Y_{5p}-cSH)/d,\quad
 (u_p,v_p)=((T+D)/2,(T-D)/2).
$$

Use the positive root. Clip $S$ to $[-4,4]$ and $X^2$ to
$[.04,16]$. When $5p$ is missing only $D$ is returned. The same
three anchor and product identities follow from the Hecke recurrence
in [the exact example](bridge256.py) and [the local algebra](CompassSlice.lean).
All divisors are checked at the prescribed angles.

For explicit error propagation let $e_n=L\epsilon(n/5)^{7/2}$.
Then use

$$
 e_S={e_{25}\over2|c|},\quad
 e_X={2e_{125}+8|6c^2-1|e_S\over .4|2c^2-1|},
$$
$$
 e_D=4|s/t|e_p+20e_X,\qquad
 e_T={e_{5p}+|c|(4e_p+20|t/s|e_S)\over|d|}.
$$

Here $|H|\le20|t/s|$. For each product subtract and add a
mixed term, using the clipped estimated factor and the exact other
factor. This includes nonlinear errors. Use $(e_D+e_T)/2$ for
each ordered weight and $(e_S+e_X)/2$ for the anchor.

The first bound left a 27 to 29 gap on the common inner depth.
For $q=5p$ at $p=733,853$, and for $q=p$ at 62 selected outer
primes, take one residual measurement **on the same readings**.
All updates use the unmodified box iterate $x$.

$$
 \tilde x_q=x_q+\langle 2\cos(j\omega_q),Py-G(x)\rangle.
$$

Here is how [the finite check](residual257.py) bounds the nonlinear
leakage. The direct noise gain $J_q$ is the weighted absolute sum of
$2(\cos(j\omega_q)-K(\omega_q))$. Along the segment to truth,
expand $(1+Ex)^{-1}$ as a geometric series. Its coefficients in
absolute value are dominated by the positive multiplicative
convolution series $W=1+B+B*B+\cdots$ on ratios $n/5$.
The code computes exact rational masses through all 3,288 ratios
$r\le4624/5$, using the rounded-up box. The unused mass
$1/(1-\sum B)-\sum_r W_r$ is below .011381.

For each retained $r$ put $u=.45\log r$. Bound the Euclidean norm
of the vector over $l$ whose entries are

$$
 K(\omega_l+u-\omega_q)+K(\omega_l+u+\omega_q)
       -{\bf1}_{r=1,l=q}.
$$

The subtraction removes the exact linear diagonal. Evaluate both
near arcs, one around zero and one around $2\pi$, including
multiplicative aliases. Outside .01 radians the bound per kernel
is $(\pi/(.01M))^2$. The two near arcs are disjoint. Floating search
proposes their edges, then Arb checks ordering, disjointness, excluded
neighbors and possible wraps. Multiply each norm by $W_r$ and sum.
Add the unused mass times $1.07\sqrt{2+2K(2\omega_q)}$ by
Cauchy-Schwarz, plus the DC correction
$2K(\omega_q)\,1.07/(1-\rho)$. If the result is $R_q$, replace
**only** $e_q$ by
$(J_q+LR_q)\epsilon(q/5)^{7/2}$ when cheaper.

At 733 and 853, $R_q$ is at most .033571 and .159693.
The resulting per-weight bounds at depth 27 are .027522 and
.014777. At 3701 the depth-31 difference bound is .022436.
The [complete inner](limits257.json), [corrected inner](residual257.json)
and [outer](outer257.json) tables bracket every individual depth
within three bits. Nine meet exactly, 54 have one bit left,
189 have two, and 54 have three. The maxima meet even though
most individual intervals remain open.

## Why one fewer bit cannot work

In the inner example set $(a,b)=(.5,-.5)$, set both weights at 733
to $+.030001$ in one world and $-.030001$ in the other, all else
zero. Each target separation is .060002. For the outer example set
$(a,b)=(2,-2)$ and take $(+.0150005,-.0150005)$ at 3701, then
reverse it. The signed differences are .060002 apart. Every other
local weight is zero, with prime powers still fixed by recurrence.

Let $m$ be the larger nonleading absolute mass in the two worlds
and let $\Delta$ be the sum of absolute damped coefficient differences.
At **every** time the log magnitudes differ by at most
$\Delta/(1-m)$, by integrating the derivative. The same gain can
be used. The transcript halfway between the two raw logs is legal
whenever $\Delta/[2(1-m)]\le\epsilon$. The two upper bounds on
this required radius are $1.118\cdot10^{-13}$ at 733 and
$8.639\cdot10^{-15}$ at 3701. They fit depths 26 and 30 respectively.
No single answer can cover the two separated values. The bound
applies to deterministic recovery and to a uniform sure guarantee
with internal randomness.

[The opposing-world audit](audit257.py) evaluates all 3,510 signed
terms via integer polynomials and square-root enclosures without the
sparse support shortcut. It checks all 219 inner and 233 outer pairs.
Depth zero has no cheaper nonnegative competitor. The formulas use
only the stated multiplicative class, with no statistical prior.

## The missing means have an exact communication price

A prime above $4624/5$ occurs at most once, at norms $p,2p,4p$.
Additional factors are conjugation fixed. Equal moves of both weights
therefore preserve the entire odd wave. At zero difference, choose
each pair equal on a grid of 67 means from -2 to 2 inclusive.
The spacing $4/66$ exceeds .06. All $67^{233}$ combinations give
the same data, forcing at least 1,414 bits in a fixed-length side
message. With no such information the full recovery task is impossible.

Suppose a separate encoder knows those means. Quantize each entire
interval $[-2,2]$ into $k_p=\lceil2/(.03-e_D/2)\rceil$ equal cells
and pack the indices in mixed radix. The receiver adds and subtracts
half the estimated difference from the cell midpoint. Both errors
are at most $2/k_p+e_D/2$. At depth 33 the radices are 215 copies
of 67, 16 of 68, one 69 and one 74. The product fits in 1,414 bits.
The sender does not need the noise or the estimated differences.

| Depth | Extra precision bits per packet | Sufficient mean bits |
|---:|---:|---:|
| 31 | 1,523,712 | 1,418 |
| 32 | 1,572,864 | 1,416 |
| 33 | 1,622,016 | 1,414 |

The encoder supplies additional information unavailable in the odd
wave alone. The first two message sizes are upper bounds. In
particular, buying 98,304 extra precision bits to save four message
bits makes sense only under a separate message constraint.
All angles, sites, prime labels and order are shared. A new binding
or uncalibrated channel is outside these costs.

## Audit boundary

The existence and error proof uses exact arithmetic with outward
bounds in python-flint. The finite [first](instrument257.py) and
[joint](joint257.py) demonstrations use floating point and earlier
stopping. They are numerical checks on constructed worlds. The latter
uses 36 iterations on four cases, two noise budgets with fixed gains and
the exact rational side code. Neither floating implementation
certifies its own roundoff on all inputs. The Lean lemmas verify
local algebra, inequalities and bit arithmetic. FormalGen checks
two linked equations at eight exact prices. The Gram, contraction,
majorant and normalization arguments above are a mathematical proof
with executable enclosures, outside the scope of those Lean lemmas.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh audit257.py --check
hardware dependency: none
