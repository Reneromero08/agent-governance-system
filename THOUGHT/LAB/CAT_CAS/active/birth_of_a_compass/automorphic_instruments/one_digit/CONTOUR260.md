# Complex contour certificates and a two-wave obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour

[Study and costs](STUDY260.md) · [Initial protocol](PLAN260.md) ·
[Earlier sampler](SAMPLING258.md) · [Shared noise](JOINT259.md)

## The object and the question

Consider the order-64 sine sector of the finite radius-68
Gaussian model. Put $\lambda_m=\log(m/5)/2$ and normalize the
leading coefficient to one. The entire function is

$$
F(s)=1+\sum_{m>5}\beta_m e^{-(s-7)\lambda_m},
\qquad \beta_m=(C_m/C_5)(5/m)^{7/2}.
$$

The sum runs over 1,267 supported norms. The original box has
620 free coordinates, 612 odd norms and eight multiples of 5 by
powers of two. The other 647 coefficients follow from multiplication
by powers of two, including the special identity at 2560. See
[the box construction](thin258.py) and [the lift](posterior260.py).
Every nonconstant ratio is at least two. The nonconstant absolute
mass on the sensor line is below .378 throughout that box.

The observations are

$$
y_j=g+\log|F(7+.87ij)|+\eta_j,\quad
0\le j<10240,\quad |\eta_j|\le\epsilon=9.5\,10^{-6}2^{-27}.
$$

Here $g$ is one unknown real constant. The integer file represents
the observed values in units of $10^{-18}$. Rounding must fit in
the noise allowance. All phase information used for prediction
comes from the model and the fitted coefficients. Neither a phase
sensor nor a second real-part channel is available.

We ask for the count, with multiplicity, inside
$[.5,6]+i[.435,12.615]$ and inside one disk chosen from the
estimate. A positive margin excludes zeros on the boundary.

## A posteriori error from an arbitrary fitted vector

Write $L(x)$ for the vector of model log magnitudes and $P$
for the fixed centered projection from [Study 258](SAMPLING258.md).
It annihilates the constant vector. For any proposed $\hat x$
in the box let $r=y-L(\hat x)$ and $e=|x-\hat x|$ coordinatewise.
The derivative estimate for $I-PL$ on the segment from $x$ to
$\hat x$ gives

$$
e\le |P\eta|+|Pr|+B(e),\qquad
B(e)=Me+\ell\|e\|_\infty .
$$

This identity follows by inserting $P(L(x)-L(\hat x))$ into
$x-\hat x$. It uses the derivative before clipping. There is no
assumption that a floating iterate equals an exact fixed point.
The saved [comparison certificate](thin258.json) provides a
positive $v$, $\rho<1$, and row charges $N_i$ such that

$$
B(v)\le\rho v,\qquad |P\eta|\le\epsilon N,\qquad
N\le v-B(v).
$$

Set $t=\max_i |Pr|_i/v_i$ or any upper bound on it. Applying
the preceding inequality at a coordinate maximizing $e_i/v_i$
gives $e\le\gamma v$ with $\gamma=\epsilon+t/(1-\rho)$.
Indeed, with $b_i=B(v)_i/v_i$, the maximum $h$ obeys
$h\le\epsilon(1-b_i)+t+hb_i$ and $b_i\le\rho$.

Let $a$ be the nonnegative output costs at real part 1/2 from
[the product telescope](joint259.py). They bound
$\sum_m|\beta_m-\hat\beta_m|(m/5)^{13/4}$ by $a^Te$.
Substituting once and using $B(v)\le v-N$ gives
$e\le |P\eta|+\epsilon(v-N)+tv/(1-\rho)$.
The first release therefore uses the smaller of

$$
.019490 + .072046\frac{t}{(1-\rho)\epsilon},
\qquad
.019490(1+\tau/\epsilon).
$$

Here $\tau$ bounds half the range of $r$. The second expression
charges $P(\eta-r)$ as a single centered disturbance of radius
$\epsilon+\tau$ and applies the same comparison with no extra
residual. The two upward constants are checked against
[joint259.json](joint259.json). The settled radii, including the
price of numerical residuals, range from .019516179597 to
.019537003494.

### How the residual is bounded

The proposed coordinates are dyadic with denominator $2^{80}$.
Integer multiplication lifts them exactly with denominator
$128\cdot2^{160}$. For $U=2^{60}$, Arb certifies component
rounding to the nearest $1/U$ of block and within-block phases.
Multiplying the two phases and flooring each component costs less
than $4/U$ per component including both initial roundings.
The resulting wave error is at most $.38\sqrt2\,4/U$.
The magnitude exceeds .62 before rounding. Integrating $1/z$
on the short chord bounds the log-magnitude error by $5/U$.
An extra tick covers exporting the log residual.

[The integer evaluator](posterior260.py) computes the centered
covariance on the folded grid. With $s$ half the computed residual
range in real units, its error is bounded by $(24+16s)/U$.
The first term pays $4\cdot6/U$ for the log error because each
centered row has absolute sum at most four. The second pays
$2(4+4)s/U$ for the approximate cosine and its subtracted mean.
The arbitrary gain cancels before this last bound is used.

## The tighter certificate

The [first repair](TIGHTPLAN260.md) keeps the fitted vector fixed.
The original comparison still bounds $e\le\gamma v$. For further
substitution use $M',\ell'$ from [tight260.py](tight260.py).
They replace only the far contribution of the unit shift and the
twenty heaviest retained shifts by individual cell bounds.
The earlier near matrix is checked by digest. It covers distances
through .05 radians with a guard. On the remaining arcs, for
distance $d$ to $2\pi\mathbb Z$ and window lengths $L,J$,

$$
|K(d)|\le (LJ)^{-1}\csc^2(d/2)
\le (LJ)^{-1}(1+4/d^2).
$$

This follows from $\cot u\le1/u$ for $0<u\le\pi/2$.
Each frequency and shift is floored at scale $10^{10}$.
The sum has at most three such errors plus the period rounding
over fewer than two turns. Sixteen ticks cover this and overlap
the near search. The lower distance is floored to $10^{-4}$.
On the retained far cells it is at least .0499. All positive
terms round up. The omitted shifts, mean corrections and tails
retain the original row reserves with the selected mass removed
only from the far term. Exact power cancellations are unnecessary
on that term.

Set $a_0=a,\ a_{k+1}=(M')^Ta_k$ with upward rounding.
For $w=\sum_{k=0}^{15}a_k$ the propagated price is

$$
\epsilon J(w)+t w^Tv+
\gamma\left(\|v\|_\infty w^T\ell'+a_{16}^Tv\right).
$$

This follows by applying the nonnegative inequality sixteen
times and bounding the terminal error by the original $\gamma v$.
The shared charge $J$ is the Cauchy bound of [Study 259](JOINT259.md)
with its separate mean correction. There is one raw noise vector
for all coordinates.

### Computing the cosine products

For two unfolded trapezoids of half-width parameters $a\le b\le n$
write $h_j=\min(a,n-|j|)\min(b,n-|j|)$ for $|j|\le n$ and zero
elsewhere. Let $D=a(2n-a)b(2n-b)$. For nonzero angles modulo $2\pi$,

$$
\frac{\sum_j h_j\cos(j\theta)}D=
\frac{a\cos((n-b)\theta)+(a-1)\cos((n-a)\theta)
-2\sum_{k=1}^{a-1}\cos((n-k)\theta)-\cos(n\theta)}
{2D\sin^2(\theta/2)}.
$$

Indeed the second differences on the positive side have masses
$-a$ at $n-b$, $1-a$ at $n-a$, $2$ for $n-a<j<n$ and $1$
at $n$. Add the reflected masses, including any at zero.
The cosine transform of the second difference multiplies by
$-4\sin^2(\theta/2)$. The inner sum is a geometric sum.

At zero the numerator before normalization by $D$ is
$ab(2n-2b+1)+a(b-a)(a+b-1)+a(a-1)(2a-1)/3$.
The frozen shortcut in tight260 only covers $a=b$ at zero.
An extra test with $n=2,a=1,b=2$ got $1/4$ instead of $1/3$.
[The general wrapper and regression](test260.py) retain that
failure. Use its transform for unequal windows at zero. The
frozen caller only uses zero when the two indices coincide.
Every sum frequency is strictly positive and below $2\pi$,
and distinct difference frequencies never vanish. The audit
checks that dispatch, 570 small interval comparisons and a
separate floating comparison to 192,510 direct inner products
at absolute tolerance $10^{-14}$. Only the interval calculation
enters the bound.

The uniform radii shrink to .006435841983 through .006452715156.
For [the last retry](LOCALPLAN260.md), let $u$ be the minimum
real part along a subsegment. Every difference term has the
additional factor $(m/5)^{-(u-.5)/2}\le2^{-(u-.5)/2}$.
Multiply the uniform radius by that last upper bound. The
leading constants cancel exactly. This change pays for the
local geometry with no new data.

## Continuous contours

[The reader](contour260.py) expands the estimated finite wave about
$3.25+6.525i$ through degree 140. Throughout the rectangle the
distance to that point is below 7 and $\lambda_m<3.42$. The
exponential Taylor remainder, summed with nonconstant mass
below one, is at most
$\exp((7-3.25+7)3.42)\,24^{141}/141!<10^{-30}$.

On a straight subsegment of length $h$, shift the polynomial to
the containing panel midpoint and bound $|P''|$ by the sum of
absolute coefficients of its second derivative weighted by the
panel radius to their respective powers. Call this bound $M$.
The difference from the chord at distance $x$ is bounded by
$Mx(h-x)/2\le Mh^2/8$ by integrating the interpolation kernel.
The complex-valued bound uses the triangle inequality on that
integral. Both endpoints are rounded on a $10^{-12}$ square grid.
One tick covers their Euclidean rounding and a further tick covers
truncation. Integer dot products and determinants bound the
minimum distance to each chord from below.

When this distance exceeds the three charges for wave uncertainty,
interpolation and numerical error, the straight homotopy between
the actual wave path and the polygon avoids zero everywhere.
Half-open crossings of the positive real ray compute its winding.
The argument principle gives the interior zero count including
multiplicity because the wave is entire. An inconclusive bound
requires subdivision or abstention. It supplies no evidence
that a boundary zero exists.

For disks, Newton iteration only proposes centers $c$. The reader
shifts its polynomial there to get coefficients $p_j$. It issues
one zero only if

$$
|p_1|r > |p_0|+\sum_{j\ge2}|p_j|r^j+
          \text{wave radius}+\text{truncation charge}.
$$

Rouché's theorem compares the actual wave on the circle with
$p_1(s-c)$. Containment in the rectangle is checked independently.
Shifting the circle right by one radius puts the previous center
on its boundary. Every such challenge fails the sufficient test
because the allowed wave uncertainty covers zero at that center.

[The independent grader](grade260.py) starts from the binary64
reference coefficient vector as exact dyadic numbers. It regenerates
the support geometrically, expands about $3+7i$ through degree 184
and pays $\exp(12\cdot3.42)28^{185}/185!<10^{-30}$ on a radius-eight
disk. It encloses each straight piece or circular arc in a disk using
a derivative bound times half the arc length about its midpoint.
If that disk including the tail avoids zero, the endpoint quotient
has a unique principal argument equal to the continuous change.
Both endpoint values include the series error. Divide the sum of
enclosed changes by $2\pi$ and require a unique integer. The
reverse quotients must give its negative. The two methods share
Arb arithmetic and the defined frequency support. The grader
does not call the fitted inverse or the ray-crossing counter.

## Widening the class after grading

[The archive audit](truth260.json) rules out exact membership for
all 76. A gain adjustment cannot restore the nominal noise cap.
For the retrospective [widened class](robust260.py) keep all 620
free coefficients in the same box, allow total absolute deviation
of the 647 remaining coefficients from their products at most
$\delta=4\cdot10^{-15}$ at real part 7, and allow raw log error
$1.01\epsilon$. The gain stays arbitrary.

On the sensor line the entire segment between the product wave
and the modified wave has magnitude at least .61. The effective
log error for the product comparison is at most
$1.01\epsilon+\delta/.61$. Also add
$\delta(4624/5)^{13/4}$ directly to the output radius. The same
local real-part reduction applies because every defect is on a
nonconstant term. The resulting radii run from .007111723239
to .007128596412. All counts and original disk centers survive.
The minimum remaining rectangle slack is .000004682515.
The chosen class came from inspecting the archive. This result
is conditional on its bounds and retrospective on these levels.

## Why a universal finite budget fails on the same rectangle

This is a claim about the free Gaussian model. It makes no
assertion that the two products are automorphic eigenstates or
that the 76 archived tables contain such a pair.

[The construction](boundary260.py) uses all zero prime weights
except for the pair above 5 fixed at $(1/10,-1/10)$ and the
pairs above $p=2357,\ q=4549$. Both exceed half the maximum
norm 4624. Giving these pairs weights $(x,-x),(y,-y)$ changes
only two terms in the normalized entire sum,

$$
F=A+xB_p+yB_q,\qquad
B_p(s)=\frac{2\sin(64\arg\pi_p)}{C_5}\exp(-s\lambda_p).
$$

Here $\pi_p$ is the selected Gaussian prime of norm $p$.
The base $A$ includes nonzero prime powers even when the
underlying weight vanishes. Exact product expansion verifies
both signs of both directions. The anchor has separation .2.

Take $s_0=1/2+i$ on the left edge. At this point the real
determinant of $B_p,B_q$ is between -1.299 and -1.298. Solve
for real $x,y$ making $F_0(s_0)=0$. Put $D=F_0'(s_0)$ and
solve again for $U=uB_p+vB_q$ with $U(s_0)=D$. These are exact
solutions of two real systems. The decimals below are for
recognition only.

| quantity | enclosed value, rounded |
|---|---:|
| $x,y$ | .377430332, -.480004738 |
| $u,v$ | -.608787895, -.810419176 |
| $\lvert D\rvert$ | 2.784532805 |
| upper bound on $\lvert F_0''\rvert$ | 64.944 |
| upper bound on $\lvert U'\rvert$ | 9.799 |

Use the two products $F_\pm=F_0\pm dU$ for any
$0<d\le 9.5\cdot10^{-6}$. All prime weights remain in $[-2,2]$.
Write $w=s-s_0$ and $r=.01$. On $|w|\le2r$ the displayed
derivative bounds $M_2,M_1$ follow by summing absolute terms
at real part .48. Consequently

$$
|F_\pm(s)-D(w\pm d)|\le(rM_2+dM_1)|w|
<.650|w|<|D||w|/2
$$

for $w\ne0$. At zero the remainder vanishes and the linear
comparators have values $\pm dD\ne0$. On $|w|=2r$ both
comparators dominate the error. Rouché gives exactly one zero
per product in this disk.

On the right tangent circle $|w-r|=r$ one has
$|w\pm d|^2=(1\pm d/r)|w|^2+d^2$. Reflection gives the same
bounds on the left tangent circle. Because $d<r/2$, each
linear comparator dominates on both circles, including the
point of tangency. The minus product has one zero strictly
inside the right disk and the plus product has one strictly
inside the left disk. Neither has another zero in $|w|\le2r$.
In particular the original boundary has no zero on that segment.

To count the rest, replace the part of the left edge within
$2r$ of $s_0$ by the clockwise right semicircle. On this
indented contour the interval sum of arguments for $F_0$ is
five turns. Each piece lies in a disk centered at its midpoint
value with radius bounded by its half-length times the global
first derivative bound. Even after charging
$9.5\cdot10^{-6}\sup_{\Re s\ge.5}|U(s)|$, every one of the
561 accepted pieces has positive clearance. The minimum
remaining reserve exceeds .0017. Both perturbed waves thus
retain the five common zeros counted with multiplicity.
Restoring the omitted region gives **five versus six** inside
the original rectangle and **zero versus one** inside the
fixed disk of center $.51+i$ and radius .01.

On the entire sensor line, $|U|\le3.077\cdot10^{-9}$ and the
segment of waves has modulus above .62. Thus

$$
|\log |F_\pm(7+it)|-\log |F_0(7+it)||\le
d\,(3.077\cdot10^{-9})/.62 .
$$

For each finite maximum depth $b\ge0$, choose
$d=9.5\cdot10^{-6}2^{-b}$. The log magnitudes of $F_0$ are
admissible replies in both worlds at **every** real time,
including adaptive times. The same unknown gain can be used.
The pair depends on the precision ceiling. This proves the
absence of a uniform finite depth for an always-correct,
always-answering observer of this channel. It does not prevent
termination on individual inputs separated from the boundary.

For the integer sensor add half a tick, $.5\cdot10^{-18}$, to
the bound. The inequality still holds at every depth through
44. The all-depth statement uses the real bounded-error channel.
[The concrete test](test260.py) solves the parameters again by
complex division. At depth 27 it generates one integer vector
with gain one and checks both exact waves at every one of the
10,240 sites. The worst log error is at most $5.00110\cdot10^{-19}$.
[The digest and counts](test260.json) identify this vector.
On this promised pair any zero-error count requires at least
two distinguishable replies beyond that common transcript.
One bit selecting the side of the boundary suffices for the pair.
Nothing here prices the acquisition of that bit in general.

## Extent of verification

[Lean](CompassContour.lean) checks 17 algebraic, inequality
and arithmetic statements. They include the tangent identity,
the determinant cancellation, the chord identity, the residual
reserve and incompatible integer replies. [FormalGen](../precision_limits260/)
verifies two linked equations for $h^2$ and $h^2/8$, with
three exact transfers for actual panel lengths. The complex
analysis in this note uses the argument principle, Taylor
estimates and Rouché's theorem in ordinary mathematical prose.
[Arb and exact arithmetic](verify260.py) verify the associated
bounds on replay. No kernel certification of the entire analytic
argument or of an infinite continuation is claimed.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay260.py --check
hardware dependency: none
