# Study 259 follow-up. The error of a whole complex wave

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jointcheck259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**Result.** With the unchanged 10,240-site observer at depth 27,

$$
\sup_{\Re s\ge1/2}|F(s)-\hat F(s)|\le 0.019490 .
$$

The functions are the **normalized finite** order-64 sums in
[the model](PRECISION259.md). This statement is uniform over the
entire real time axis, all admissible free weights, common log gain
and bounded measurement errors. It concerns the mathematical box
decoder after 44 iterations. No angular phase or absolute gain
was measured. A floating program also needs its own numerical
error budget. No infinite-tail statement follows.

[The original forecasts](phase259.json) used the separate
worst error for each of 620 coefficients. That method guaranteed
.07205 at real part ½ and would spend two more depth bits to get
under .03. The [follow-up](JOINTPLAN259.md) was registered after
grading them. This is a stronger theorem on the same data. Its
recomputed decisions are retrospective.

![Joint certificate and local phase decisions](JOINT259.png)

## One forcing vector

Use [the componentwise comparison](SAMPLING258.md). Let $e_i$
be the vector of absolute coefficient errors after $i$ updates.
The projection $P$ is fixed. The unknown gain vanishes. Clipping
towards a box containing the truth cannot increase any error.
Writing $Q=|P\eta|$ with $\|\eta\|_\infty\le\epsilon$ therefore
gives

$$
e_{i+1}\le Q+B(e_i),\qquad Q\le\epsilon N .
$$

Here $B$ is the nonnegative matrix bound plus the nonnegative
row reserves times the largest input. It is monotone and
positively homogeneous. The archived $N$ is an upper charge in
units of one raw error, including its upward rounding. With
$\delta=10^{-5}$, the [base certificate](thin258.json) gives

$$
B(v)\le\rho v,\qquad N\le(1-\delta)(v-B(v)),\qquad
\rho^{44}\le\delta\epsilon,\qquad e_0\le v .
$$

The last inequality holds from zero initialization and the box.
Induction bounds every earlier iterate by
$e_i\le[(1-\delta)\epsilon+\rho^i]v$.
Keep $Q$ intact only in the last update. Thus

$$
e_{44}\le Q+(1-\delta)\epsilon B(v)+\rho^{44}v
       \le Q+\epsilon(v-N).
$$

All 43 prior uses of the disturbance are charged. One reviewer
proposed a scalar counterexample with $\rho=1/2$ and $Q=N$
at $\epsilon=10^{-8}$. That forcing exceeds the maximum by a
factor of $10^8$. [The exact replay](jointproof259.json) keeps
the failed inequality under the enlarged forcing and retests it
with $Q=\epsilon N$. [Lean](CompassJoint.lean) checks the
algebraic induction step and last-step reserve under the correct
hypotheses.

## Bring the wave error back to the measurement

Use the product telescope of [the marginal proof](PRECISION259.md).
At $\sigma=1/2$ the multiplier on each coefficient error at norm
$n$ is $(n/5)^{13/4}$. Add these costs to the appropriate free
coefficients, weighting each product derivative by the cap on
its partner. For example at $2^k m$ add this multiplier times
$\bar y_k$ to the price of $x_m$ and times $\bar x_m$ to that of
$y_k$. Include the three terms at 2560. This gives 620 positive
weights $a_q$ with
$|F(s)-\hat F(s)|\le\sum_q a_q(e_{44})_q$ throughout the half-plane,
since every ratio exceeds one. The only remaining joint quantity
is $\sum a_q Q_q$.

Unfold the trapezoids to $|j|<n$ with $n=10240$,
$A_q+B_q=2n$, $w_q(j)=\min(n-|j|,A_q,B_q)/(A_qB_q)$,
extended by zero. The noise at $-j$ is the same as at $j$ and
zero time occurs once. Let $\omega_q=.435\log(q/5)$ and
$K_q=\sum_jw_q(j)\cos(j\omega_q)$. Centering contributes at most
$2\epsilon\sum_q a_q |K_q|$. For the other part choose each
sign to realize its absolute value. Cauchy-Schwarz on the
$2n-1$ entries gives the upper charge

$$
2\epsilon\sqrt{(2n-1)\sum_{q,l}a_qa_l|H_{ql}|},\qquad
H_{ql}=\sum_j w_q(j)w_l(j)\cos(j\omega_q)\cos(j\omega_l).
$$

Take absolute values only after expanding the squared norm.
There is no independence assumption. The matrix of absolute
entries need not be positive semidefinite.

## Two ways to price all 192,510 distinct entries

Apply the product-to-sum identity to both angles
$\omega_q\pm\omega_l$. For $h=w_q w_l$ the cosine sum at angle
$\theta$ has absolute value at most $\sum h$ and, off resonance,
$\|\Delta^2 h\|_1/(4\sin^2(\theta/2))$ by summing differences
twice. Set $s_q=1/(A_qB_q)$ and $c_q=1/\max(A_q,B_q)$.
The direct bound is $\min(c_q,c_l)$. The line of slope $s_q$
has first variation $2c_q$ and second variation $4s_q$.

1. [Arb calculation](joint259.py). Discrete multiplication
   gives $\|\Delta^2 h\|_1/4\le s_q c_l+c_q s_l+
   \min(s_q c_l,c_q s_l)$. The cross terms follow by bounding
   one first difference in supremum norm and summing the other.
   Evaluate both angles, using the direct bound at zero. Sum the
   positive quadratic form with both copies of off-diagonal
   terms. At ½ the three charges are .012850965 from the earlier
   updates, .006638845 from the projection and less than
   $4.35\,10^{-10}$ from centering.
2. [Independent integer calculation](jointcheck259.py). Rebuild
   the output prices by factoring every norm and rounding its
   amplification up by integer fourth roots. Put
   $d=\min(A_q,B_q,A_l,B_l)$. On nonnegative indices the product
   has a plateau, a linear side, then a quadratic side. The
   successive drops are unimodal with maximum
   $(2d-1)s_qs_l$. The decreasing quadratic tail starts with
   the drop $d^2-(d-1)^2$. The preceding linear drops are at
   most $d$ in the same units. Hence the exact second variation
   is four times this maximum. Replace sine by its chord.
   The sum angle stays at least .30 away from multiples of
   $2\pi$, and the difference for $q>l$ is at least
   $.435(q-l)/q$. Use $\pi<22/7$ and integer ceilings. This
   gives .020167, again below .03.

The independent calculation shares the base convergence
certificate and coefficient caps. It needs no fitted values,
trigonometric evaluations of Gram entries or references. Neither
number is a lower bound.

## What the guarantee buys

The .03 complex-value refusal at ½ was unnecessary in this model.
For phase the revised rule is still selective. For a point forecast
$z$ with error radius $E$, issue a phase to .03 radians if
$|z|\sin(.03)>E$. At ½ the radius of the excluded disk drops
from 2.402 to about .650. With a conservative sine lower bound,
305 of 315 stored predictions qualify, up from 265. At real
part one the count rises from 265 to 295. The unchanged
[direct complex grading](compare259.json) retains all original
decisions. Repeated disturbances, conjugates and reflected times
are controls on a small set of products.

Any zero of the true normalized finite wave must lie where
$|\hat F|\le .019490$. Conversely, a small prediction alone
does not establish a zero. If an entire closed contour and its
interior are in the stated half-plane and the predicted magnitude
is larger than the error everywhere on that contour, the straight
line homotopy between prediction and truth avoids zero there.
Their winding numbers and enclosed zero counts with multiplicity
then agree for a simple positive contour. This requires a
continuous margin along the contour. Testing a few points is
insufficient. No zero count was measured in this study.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh jointcheck259.py --check
hardware dependency: none
