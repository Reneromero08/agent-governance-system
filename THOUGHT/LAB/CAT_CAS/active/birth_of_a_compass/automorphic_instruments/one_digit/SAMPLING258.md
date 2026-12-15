# Study 258. Which wave readings are redundant?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

[Results and reproduction](STUDY258.md) · [Study 257 model and inverse](STABILITY257.md)

## Fixed contract

Use the finite Gaussian product model of Study 257. The Gaussian
primes modulo units have free real weights in $[-2,2]$, powers obey
$U_k(w/2)$ and coprime products multiply. Radius is 68, angular
order 64, real part seven. Fix the conjugation representative with
$a-b=X\ge 1/5$ for the two weights at norm 5. Take $S=a+b$.
The desired error is at most .03 in each ordered coordinate for the
74 inner pairs including 5, and .03 in each signed difference for
the 233 outer pairs. To request the outer ordered coordinates one
must also specify an additional source of information.

Let $e_r(t)=\exp(-it\log r/2)$ and $C_n$ be the sum over
$x^2+y^2=n,\ x>y>0$ of $\sin(64\arg(x+iy))(A_{x+iy}-A_{x-iy})$,
where $A$ is the product weight. The instrument measures

$$
g+\log |F(t)|+\eta(t),\qquad
F(t)=1+\sum_{n>5}\beta_n e_{n/5}(t),\qquad
\beta_n=\frac{C_n}{C_5}(5/n)^{7/2}.
$$

The common gain $g$ absorbs the leading magnitude. Each raw error
has absolute value at most $\epsilon_b=9.5\,10^{-6}/2^b$. The
clock uses $t=.87j$ for $0\le j<10240$. All answers reuse the same
log readings. A difference of two readings need not have error
$\epsilon_b$, so the analysis acts on raw errors.

## The closer line need not be a separate unknown

Multiplication by $1+i$ changes angle by $\pi/4$ and flips no
order-64 sine sign. A Gaussian integer of odd norm is coprime to
this factor. Removing associates and reflecting to $x>y>0$ preserves
the signed product, since reflection reverses both sine and the
coefficient difference. Thus for odd $m$,

$$
\beta_{2^k m}=2^{-7k/2}U_k(w_{1+i}/2)\beta_m.
$$

The [Gaussian check](audit258.py) verifies this correspondence and
phase on all 1,755 representatives. Write $x_m=\beta_m$ for the 612
odd nonleading norms and $y_k=\beta_{5\cdot 2^k}$ for $k=1,\ldots,8$.
Since $U_4(U_5-U_3)=U_9$ at the same argument,

$$
y_9=y_4(y_5-y_3/128).
$$

There are no other products with $2^9$ on the disk. Hence every
one of the 1,267 nonleading coefficients is reconstructed from
620 fitted coordinates. The 620 are allowed to vary in a box for
the proof. No assertion of physical independence is required.
The decoder still models every frequency. Dropping even terms
from the forward response would change the experiment.

For example, the inverse at 733 needs $C_{3665}$. The neighbor
at 3664 has amplitude $x_{229}y_4$ since $3664=229\cdot16$.
At 3701 the neighboring 3700 has amplitude $x_{925}y_2$.

## Bounding the logarithm on the whole box

Write $F=(1+A)(1+B)-T$ with $A$ the odd series, $B$ the powers
of two including $y_9$, and $T$ the products above $4624/5$ in
the ratio coordinate. Use [the previous coefficient bounds](residual257.py)
for the free coordinates. They follow from $|U_j(w/2)|\le j+1$,
$|C_5|\ge|\sin(64\arg(2+i))|/5$ and the exact cancellations at
25 and multiples of 5 by conjugation-fixed factors. For $y_9$
use the product of the box bounds on the right with a plus.
Bars on a series below mean the series of coefficient caps.
Let $p,q,t$ be their respective masses for $A,B,T$. The mass
$p+q+pq-t<.378$ bounds $|F-1|$ and $p,q<1$.

For a free coordinate of norm $m$, let
$G_m=e_{m/5}^{-1}\partial_m F$. Its constant is 1 and its other
terms are its compatible partners. The only exceptions arise
from differentiating $y_9$. At $k=5$ the derivative adds $y_4$
at ratio 16, which cancels in $F-G_m$. At $k=4$ it adds
$y_5-y_3/128$ at 32, leaving $y_3/128$. At $k=3$ it adds
$-y_4/128$ at 64. Thus a common majorant $C$ for $F-G_m$ is
the cap series of $F-1$ plus the caps on $y_3/128$ at 32 and
$y_4/128$ at 64. For odd $m$, all pure powers $2^k$ with
$m2^k\le4624$ cancel. This persists after division by $F$ because
a product involving any odd ratio $n/5>1$ cannot be a pure power
of two. Its odd numerator after collecting those factors exceeds
the power of 5 in its denominator.

The log derivative is the leading cosine minus
$\Re(e_{m/5}(F-G_m)/F)$. Its nonlinear part after the phase is
bounded coefficientwise by the nonnegative series

$$
H=\frac{C}{(1-\bar A)(1-\bar B)-\bar T}.
$$

Expand first geometrically in $T/((1+A)(1+B))$, then in $A,B$.
The scalar denominator $(1-p)(1-q)-t$ is positive. The total
majorant mass $\mu$ is below .554. Through ratio 900 the $T$
terms cannot contribute. Both remaining inverse series need at
most nine powers since all generating ratios are at least two.
[The rational computation](thin258.py) subtracts the retained
positive mass of 3,184 shifts from the same full positive series.
The tail $\tau$ is below .001804. These are parameter derivatives,
so no log-frequency differentiation multiplier is missing.

## A separate window for each output from one shared packet

Put $\omega_m=(.87/2)\log(m/5)$. Each output has two positive
integer lengths $L,J$ with $L+J=2M$, $M=10240$. The lengths
[stored with the forecast](thin258.json) put a kernel zero near
the four-norm pitch of neighboring odd lines. For a frequency near
$q$, this pitch in phase is about $2(.87)/q$. Hence a multiple
of $\pi q/.87$ for $L$ is useful. The rational design approximation
to pi has no role in the later phase calculation.

The convolution of the two centered uniform windows has weights
$w_j=\min(M-|j|,L,J)/(LJ)$ for $|j|<M$. Its transform is

$$
K(u)=\frac{\sin(Lu/2)\sin(Ju/2)}{LJ\sin^2(u/2)},\qquad K(0)=1.
$$

Fold negative indices onto their positive copies, since the ideal
log magnitude is even. The effective row at $a=\omega_q$ is
$P_{qj}=2 w_j(\cos(ja)-K(a))$, doubling positive weights after
folding. A constant disappears. The raw noise cost is
$N_q=\sum |P_{qj}|$. Starting from zero, add
$P(\mathrm{readings}-\log |F(\theta)|)$ to $\theta$ and clip
each coordinate to its interval after each step.

On a cosine of frequency $u$ the row acts by
$K(u-a)+K(u+a)-2K(a)K(u)$. For the linear part the matching
$K(0)$ cancels the identity in the update. For the remaining
terms, sum the two absolute kernels at
$u=\omega_m+(.87/2)\log r$ weighted by $H_r$, with a unit mass
at $r=1$ for the linear part. The canceled pure powers may be
skipped. Centering is charged separately.

## Why the omitted arcs are safe

Let $\delta$ be a lower bound on circular spacing of the 620
phases. The tick calculation gives $.0003823335$. At any offset,
the $k$-th closest point starting at $k=0$ has distance at least
$k\delta/2$ by packing. Use $|K|\le 1$ at the nearest and
$\csc^2(x/2)\le 1+4/x^2$ elsewhere, from $\tan s\ge s$.
Since $\sum_{k=1}^{619}k^{-2}<5/3$ and $\delta<.0005$ the sum
of absolute kernels is at most

$$
D=1+\frac{27}{LJ\delta^2}.
$$

For distances at least $b=.05$, compare the decreasing cosecant
square to its integral on each side. Its integral from $b$ to
$\pi$ is $2\cot(b/2)\le 4/b$. The far contribution is at most

$$
V=\frac{2}{LJ}\left(1+4/b^2+4/(b\delta)\right).
$$

Keep the two near sums in a nonnegative matrix $B$. Charge
$\lambda_q=2[D(\tau+|K(a)|(1+\mu))+V(1+\mu)]$ against the largest
coordinate error. The factor two accounts for both reflected
arcs and the coefficient of the centering term. All these bounds
hold on the line segment between truth and iterate, and clipping
cannot increase the distance to the true coordinate. Therefore

$$
e_q^+\le N_q\epsilon_b+(Be)_q+\lambda_q\|e\|_\infty .
$$

The fast calculation floors phase and period in units of $10^{-10}$.
Adding two phases and a shift and wrapping once costs under eight
ticks. For the numerator, reducing a length times that distance
modulo the floored period is covered by 20 times the length in
ticks. Sine caps use the upper end of each increasing bin or one
at the peak. For distances within .051 the two sinc denominators
are covered by $4001/4000$ via $\sin x\ge x-x^3/6$. All kernel
caps use upward integer division and bounded 64-bit sums. For raw
noise the cosine cap uses distance to $\pi\mathbb Z$ reduced by
three ticks per index. A separate [Arb replay](audit258.py)
recomputes the folded rows and 14,131,159 retained arc contributions
using interval sines, cosines and explicit endpoint checks. It
shares the majorant and the proposed vector. It uses no integer
kernel lookup or previously accumulated influence matrix.

## Stopping and transferring the bound

For the positive vector $v$ stored in millionths, both calculations
verify, with $R_q=(Bv)_q+\lambda_q\max v$,

$$
R_q\le\rho v_q,\quad
100000 N_q\le99999(v_q-R_q),\quad
\rho=661695/1936217<.35.
$$

The starting errors are at most $v_q$. Induction gives
$e_q^{(k)}\le v_q(.99999\epsilon_b+\rho^k)$.
At depths 27, 31 and 33, respectively 39, 42 and 43 iterations
give $\rho^k\le .00001\epsilon_b$. Reusing readings costs no
extra site. This is a real-arithmetic result. The numerical
implementation is checked against separate challenges.

Unscale by $E_m=v_m(m/5)^{7/2}$ per unit raw log error. For
$(c,s)$ and $(d,t)$ the cosine and sine at the anchor and test
prime, the [Study 257 inverse](STABILITY257.md) gives the multipliers

$$
E_S=E_{25}/(2|c|),\qquad
E_X=\frac{5(2E_{125}+8|6c^2-1|E_S)}{2|2c^2-1|},
$$
$$
E_D=4|s/t| E_p+20 E_X,\qquad
E_T=\frac{E_{5p}+|c|(4E_p+20|t/s|E_S)}{|d|}.
$$

Use $(E_T+E_D)/2$ for an inner coordinate, $(E_S+E_X)/2$
at the anchor and $E_D$ for an outer difference. A separate
mean encoder uses $\lceil 2/(.03-\epsilon_b E_D/2)\rceil$
equal cells per outer prime. Pack their indices in mixed radix.
The code size in bits is
$\operatorname{bitlength}((\prod k_p)-1)$. All messages are
charged and all 233 prime identities are shared by convention.

## A site obstruction that survives adaptive queries

For a fixed design the output dimension $d$ is 148 for the
inner task, 233 for differences or 381 jointly. Use a cube in
these coordinates of radius .030001, centered at zero except
for the anchor $(1/2,-1/2)$. Set outer weights to $\pm D/2$,
or $\pm u$ for an ordered target $u$ with zero mean. All
weights remain admissible. The boundary is an antipodal sphere
of dimension $d-1$. The $m$ raw log magnitudes after subtracting
the first are a continuous map to $\mathbb R^{m-1}$. When
$m\le d$, Borsuk–Ulam gives equal outputs at antipodes. One
choice of gain in each world makes the raw observations identical
even with no noise. A requested coordinate differs by .060002.
Equivalently, apply the [antipodal cover theorem used in Study 234](MESSAGE234.md)
to the differences between opposite outputs padded with a final
zero. The $d$ closed sets on which each entry is maximal cover
the sphere. A set containing opposite points forces its entry to
be both maximal and minimal, hence all entries vanish.

Adaptive query times need not vary continuously. Instead, fix
the anchor at $(2,-2)$, vary only primes $p>68$ and set all other
weights to zero. Products of two varied factors are off the disk,
so $F$ is exactly affine. For inner primes use ordered weights
$(m+u,m-u)$, with $m,u$ free. For outer differences use
$(D/2,-D/2)$. For ordered outer weights with a mean-only encoder
use $(u,-u)$ so the encoder always sees zero. Each real parameter
lies in $[-.030001,.030001]$. Opposite boundary points differ
by at least .060002 in a requested coordinate.

[Direct Gaussian enumeration](lower258.py) groups terms at each
norm before summing absolute values. Bound the base magnitude
below by its leading term minus the remaining absolute mass.
Divide each column's absolute sum, multiplied by .030001, by this
lower bound. Round up to a common denominator $10^{30}$.
Taking the smallest $k$ costs with sum $z<1$ and
$z^2\le4\epsilon_b(1-z)^2$ ensures both signs have relative
perturbation at most $z$ at every possible time.

Run any deterministic adaptive observer on base replies. If it
asks $m\le k$ questions, the differences of the real parts of
$\Delta F/F_0$ from the first reading impose at most $m-1$
linear constraints. Choose a nonzero kernel vector and scale to
the boundary. At the sampled times $\Delta F/F_0=r+i h_j$
with the same real part $r$. In each of the opposite worlds take
gain $-\log(1\pm r)-\epsilon_b$ relative to the base. The residual
from each base reply equals

$$
-\epsilon_b+\tfrac12\log(1+h_j^2/(1\pm r)^2)
\in[-\epsilon_b,\epsilon_b].
$$

An allowed error returns the exact base reply at every step.
Induction reproduces the same query path, including its stop.
A zero-query strategy already fails. This proves $k+1$ necessary
readings, even with an arbitrary time horizon, for every strategy
requiring uniform success on every execution. It does not cover
positive failure probability, a new channel, or side information
that reveals the varying coordinates. A complex nullspace on all
affine dimensions gives a weaker bound with no noise allowance.

The topological theorem, trigonometry and analytic estimates are
mathematical arguments. [Lean](CompassSample.lean) checks 15 local
algebra, inequality and integer lemmas. [FormalGen](../precision_limits258/)
checks the square and half-square equations and their transfer
for the four listed tasks. Neither program is presented as a
formalization of the full sampling theorem.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh audit258.py --check
hardware dependency: none
