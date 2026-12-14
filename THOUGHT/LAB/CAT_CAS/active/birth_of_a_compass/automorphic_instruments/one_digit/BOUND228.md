# How much noise can the 1,978-reading observer tolerate?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The .03 guarantee holds at 13.37 ppm. A finite product breaks it
at 13.45 ppm.** This brackets the tolerance of the specific five-update
estimator below in a class of Euler products. A different estimator
may do better. The failure example need not be a Maass form.

### Measurement and inversion

Use the real reciprocal-root class of [the shared filter](SHARED_LOG.md).
Require every prime through 211 to occur. Higher factors may be
absent. For included primes $q$, write $\alpha_q\beta_q=1$,
$a_q=\alpha_q+\beta_q$ real, $\rho_q=q^{7/64}$ and
$|\alpha_q|,|\beta_q|\le\rho_q$. Then $|a_q|\le h_q=\rho_q+1/\rho_q$.
Take $A=66$, $m=10$, $\sigma=7/5$, $t_j=2\pi j/A$, $0\le j\le1977$.
One unknown product supplies every report. Require
$Z_j>0$ and $||L(\sigma+it_j)/L(5/2)|-Z_j|\le T Z_j$.
Set $y_j=\log Z_j$. Its additive error is at most $T/(1-T)$
with no independence assumption. The true log has a constant and
cosines at $\log(q^k)$ of amplitude
$S_k(a_q)/(kq^{k\sigma})$, with $S_0=2,S_1(a)=a$,
$S_{k+1}=aS_k-S_{k-1}$.

Use $Q=(1,2,3,5,\ldots,211)$ with 1 indexing the intercept, and
$D_p=2p^\sigma$ except $D_1=1$. Fold the centered distribution of the
sum of six uniforms on $0,\ldots,Am-1$ to nonnegative indices to get
$w_j$. The response of $R_{pj}=D_p w_j\cos(t_j\log p)$ to
$n^{-\sigma}\cos(t_j\log n)$ is

$$F_{pn}=\frac{D_p}{2n^\sigma}
 [H(\log(p/n))+H(\log(pn))],\qquad
 H(u)=\left(\frac{\sin(\pi m u)}{Am\sin(\pi u/A)}\right)^6.$$

Use continuity at multiples of $A$. Set $B=(F_{:,Q})^{-1}$,
$J=BR$, $V=BF$. The [ball calculation](bound228.py) verifies
the finite inverse. Interference from every other fitted fundamental
and the intercept cancels exactly. Initialize $x=\mathrm{clip}(Jy)$
and repeat five times

$$x'_p=\mathrm{clip}_p\left((Jy)_p-
 \sum_{q^k\le1024,\ k\ge2} V_{p,q^k}S_k(x_q)/k\right).$$

Clip to $[-h_p,h_p]$. The intercept never enters the correction.
The nine primes above 163 are fitted even though only the first
38 weights are scored.

### Propagating error

Clipping cannot increase the error with respect to a legal target.
For any two admissible real values $x,y$,
$|S_k(x)-S_k(y)|\le k^2\rho_q^{k-1}|x-y|$.
Indeed the reciprocal-root difference factors into two geometric
sums of length $k$ after extracting $x-y$. Each Laurent monomial
has total absolute degree at most $k-1$ as in [PeelLaw](PeelLaw.lean).
A clipped value has reciprocal roots obeying the same bounds.

For prime rows start at $e_p=2h_p$. Five times replace $e$ by
$b+Ee$ using

$$E_{pq}=\sum_{k\ge2,\ q^k\le1024}|V_{p,q^k}|k\rho_q^{k-1},$$

$$b_p=\frac{T}{1-T}\sum_j |J_{pj}|+
 \sum_{211<q\le1024,\ q\ \mathrm{prime}}2\rho_q |V_{pq}|
 +\left(|B|\,D/2\right)_p U.$$

The absolute value of a matrix is entrywise. Combining each row
before taking absolute values accounts for the way a single
measurement error enters several projections. All higher powers
through 1024 have bases below 33. The last term covers the rest.

### A tail bound adapted to the logarithm

Write $s=\sigma-7/64=413/320>9/7$. Each prime power $n=q^k$
costs at most $2n^{-s}/k$ before the two responses. The initial
[calculation](bound228.json) charged every integer above $2^{87}$
as if it contributed with $k=1$. After reading
[Alkan, Proposition 3.1](https://arxiv.org/pdf/2612.01091#page=12),
we reconsidered which states belong in this count. His positive
finite-gas partition sum has different support. The following
weighted binomial estimate is our application of elementary
counting to the log series. It needs no hypothesis on zeros.

For $N=2^j$, the exponent of a prime $q$ in $\binom{2N}N$
is the sum over $k\ge1$ of
$\lfloor2N/q^k\rfloor-2\lfloor N/q^k\rfloor$, by counting
multiples in the factorials. Each term is nonnegative. Every
$q^k\in(N,2N]$ contributes exactly one. Thus

$$\log N\sum_{N<q^k\le2N}\frac1k
 \le\sum_{N<q^k\le2N}\log q
 \le\log\binom{2N}N\le 2N\log 2.$$

For both responses combined, taking $|H|\le1$, the contribution
above $2^J$ is bounded by the geometric sum
$8\cdot 2^{-J(s-1)}/(J(1-2^{-(s-1)}))$ for $J\ge1$.
Here $J=87$ is an exponent, unrelated to the projection matrix.

For $1024<n\le2^{85}$ the distance of both log frequencies to
$66\mathbb Z$ is at least $1.4$. From there to $2^{87}$ it
is at least $1/3$. At these endpoints $A\sin(\pi d/A)>3d$,
and the denominator grows up to $d=A/2$. This bounds the two
ranges by using $H\le42^{-6}$ and $10^{-6}$ respectively.
The integral $4\int_X^\infty x^{-9/7}dx=14X^{-2/7}$ is below 2
at $X=1024$ and below $14/2^{24}$ at $X=2^{85}$. Hence use

$$ U=\frac{2}{42^6}+\frac{14}{2^{24}10^6}+
 \frac{8\cdot 2^{-87(s-1)}}{87(1-2^{-(s-1)})}.$$

### Post hoc comparison with the same instrument

| Tail calculation | Report tolerance | Distant contribution at 149 | Peak error bound at 149 |
|---|---:|---:|---:|
| All integers, $s=9/7$ | 10 ppm | .003843980953 | .026194611218 |
| Prime powers, $s=9/7$ | 10 ppm | .000143461144 | .022493264455 |
| Prime powers, $s=413/320$ | 10 ppm | .000105875239 | .022455670150 |
| Same | 13.37 ppm | .000105875239 | .029985665488 |

The [refinement](tail228.py) keeps the original rounded-up
near terms, rescales the noise charges outwards, and repeats all five
updates. At 10 ppm, .022320177482 of the new peak is the direct
measurement allowance. Tightening the analytic estimate changes
no fitted value. Compare the [38 final bounds](tail228.json)
with the [five reconstructed waves](JOINT228.md).

### An explicit failure

Include exactly the primes through 211 with local pairs $(i,-i)$.
Every true weight is zero. If $Y_j$ is the true ratio, report

$$Z_j=Y_j/(1+0.0000134499\,\mathrm{sign}(J_{149,j})).$$

Each relative error is 13.4499 ppm. Evaluating the log magnitudes
from the factors and the five updates with real balls gives an
absolute error at 149 in $[.030020114775,.030020114776]$. A
[separate complex multiplication](test_228.py) runs the floating
estimator and reproduces this failure. This is an estimator-specific
stress test. It does not exhibit two indistinguishable states.

The uniform statements apply to exact arithmetic. An additional
$10^{-10}$ of implementation error fits inside the reported rounded
ceilings .022456 and .029986. [Audit](audit228.json) checks the
saved predictions against a ball solve, without certifying arbitrary
floating inputs. [JointLaw](JointLaw.lean) checks row propagation,
clipping, two decision lemmas and the unit binomial contribution.
[FormalGen](verify228.json) also checks the reciprocal-power laws
and exact integer comparisons. The full analytic derivation and
the numerical library are outside Lean.

carrier: catalytic_tape
geometry: coupled error propagation with an omitted prime-power series and a common noise source
tape-native loop: bound the modes, propagate five updates, challenge the weakest row with an explicit product
repro: bash ../compass_cpu.sh tail228.py --check
hardware dependency: none
