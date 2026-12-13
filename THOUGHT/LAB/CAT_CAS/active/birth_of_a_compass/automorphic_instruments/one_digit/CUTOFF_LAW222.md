# How much error can the observer afford?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cutoff222.py verify --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A cutoff has two jobs. It must allow enough error to include
the true explanation. It must also exclude alternatives that
would give a materially different answer. Those requirements
can be inconsistent, even at a correctly supplied location.

For example, let the readings be $x$ and $x+y$. Bound the
absolute error of each by $e$ with the same $x$ on both rows.
Then $-2e\le y\le 2e$ for small $e$. A single estimate of
$y$ to within .03 requires $e\le .015$. If the true pair
needs a residual of .015, our **strict** test rejects it at
.015. Any larger cutoff loses the guarantee. The observer can
make its interval narrow simply by excluding the true pair.

## The local experiment

For a supplied location the [reflection test](gauge220.py)
uses five numerical rows and two unknown Hecke weights,
$x=\lambda(37)$ and $y=\lambda(41)$. Eleven rounded inputs
are fixed. We use the stored row entries as exact rationals
in this finite problem. Define

$$
 F_e=\{(x,y)\in[-2,2]^2:
             |a_i+b_i x+c_i y|<e\ \text{for every row }i\}.
$$

Let $D$ be the smallest achievable maximum residual at
the center, and $d$ the smaller optimum at the two trials
displaced by $\pm .0001$. The cutoff accepts the center and
rejects both rivals precisely when $D<e\le d$. Let $e_0$
be the larger maximum residual of the two catalogue pairs
at the center. Assuming the pairs are in the design box,
$D\le e_0$. Including both requires $e_0<e$.

Whenever a strict fit exists, replacing $<$ by $\le$ gives
the closure. Join any point of that closed set to a strict
fit. All points on the segment except possibly the original
endpoint are strict fits. This lets us compute the full
range without mixing up the decisions at a strict boundary.

## Eliminate a nuisance weight

Fix $y$. Each nonzero $b_i$ defines a closed interval for
$x$. Finitely many intervals have a common point exactly
when each pair intersects. Include the design box among them.
The resulting conditions on $y$ are

$$
 |a_i+c_i y|\le e+2|b_i|,\qquad
 |b_j a_i-b_i a_j+(b_j c_i-b_i c_j)y|
      \le (|b_i|+|b_j|)e.
$$

The first condition handles $b_i=0$ directly. With one
zero coefficient the pair condition is redundant. A
zero coefficient of $y$ gives a feasibility condition
that remains true above any feasible radius.

Each remaining constraint has endpoints $L_i-m_i e$
and $U_i+m_i e$ with $m_i>0$. Add the constant box
$[-2,2]$ with slope zero. On a nonempty projection its
width is

$$
 W(e)=\min_{i,j}\{U_j-L_i+(m_i+m_j)e\}.
$$

A common point estimate to within $\delta$ exists exactly
when $W(e)\le 2\delta$. Take the midpoint for sufficiency.
Necessity follows by comparing the two extremes, or sequences
approaching them. This is a worst-case statement about the
possible $y$ values within this model.

## The last usable cutoff

For $2\delta<4$, the constant box alone is too broad. If
there is at least one nonconstant constraint, put

$$
 t=\max_{m_i+m_j>0}
       \frac{2\delta-U_j+L_i}{m_i+m_j}.
$$

The maximum is essential. One sufficiently narrow pair
suffices, so we can keep increasing the cutoff until the
last such pair ceases to work. Hence $W(e)\le 2\delta$ if
and only if $e\le t$ on a nonempty slice. With no nonconstant
constraint there is no acceptable width. A negative $t$ also
rules out any positive cutoff.

Define $e_{\max}=\min(d,t)$. The full family of cutoffs
admitting both references, rejecting both rivals and meeting
the width requirement is

$$
                 (e_0,e_{\max}].
$$

This interval is empty if the ends coincide. The reader can
compute the **right** end using just the three local trials.
Returning the midpoint at $e_{\max}$ when $D<e_{\max}$
therefore captures every instance where any cutoff could
satisfy all three requirements. The reader has no guarantee
that $e_0<e_{\max}$. A separately justified upper bound on
model error would supply that missing premise. The
[registered test](WINDOW222.md) counts when it fails.

For several instances with intervals $(s_i,h_i]$, a common
cutoff exists exactly when $\max s_i<\min h_i$. To maximize
the number covered by one constant it suffices to try the
right endpoints. Move any successful cutoff up to the smallest
upper endpoint among intervals it covers. None of those
intervals is lost.

## Checks and boundaries

The [cutoff calculation](cutoff222.py) checks the affine
formula against direct polygon vertices at $e_0$ and obtains
a witness at the right endpoint when the interval exists.
The [local checks](local222.py) also compare projected
endpoints and polygon vertices at the original cutoff for
every strictly accepted center.

[Lean](CutoffWindow.lean) checks the width criterion from
attained bounds, the last affine cutoff from a contact
and inequalities on the other lines, and the strict window
criterion. [FreeAxis](FreeAxis.lean) covers the midpoint
price and the full-axis interpolation case.
[BoundedFit](BoundedFit.lean) supplies the optimality rule
for a feasible point and a matching linear lower bound.
FormalGen also checks supplied rational comparisons.
Python computes the reflection rows, projects them, checks
the extrema and produces the comparisons. These proofs
do not enclose the truncation error of the Maass model or
establish that the catalogue values are exact.

carrier: catalytic_tape
geometry: a width upper limit competes with the residual lower limit for including the true pair
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh cutoff222.py verify --check
hardware dependency: none
