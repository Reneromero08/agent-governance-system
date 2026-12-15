# How precision changes when two complex zeros coalesce

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh center261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study and runs](STUDY261.md) · [Construction](double261.py) ·
[Pair prices](resolution261.json) · [Midpoint prices](center261.json)

## Two tasks on exactly the same class

Let $z_0=.75+10i$, $w=s-z_0$. Take the exact radius-68,
order-64 [finite Gaussian model](SAMPLING258.md). Its normalized
wave is an entire function

$$
F(s)=1+\sum_{m>5}\beta_m e^{-(s-7)\lambda_m},\qquad
\lambda_m=\tfrac12\log(m/5).
$$

Prime weights in $[-2,2]$ obey the specified prime-power
recurrences and coprime multiplication. The ordered weights above
5 differ by at least .2. No eigenform assumption is made.

**Promise.** In $|w|\le .02$ the only zeros are $a,b$ in local
coordinates, counted with multiplicity. Both have modulus at most
.01. Require $|F(z_0+w)|\ge2|w-a||w-b|$ on the entire disk.
Neither the number of distinct zeros nor their locations are given.

Each reading at any real $t$ returns
$g+\log|F(7+it)|+\eta$, with one unknown constant $g$ and
$|\eta|\le\epsilon_j=9.5\cdot10^{-6}2^{-j}$. The model gives
access to the observed reals for finite arithmetic with arbitrary
working accuracy. Depth $j$ prices a physical error budget.
The output is either an unordered pair of complex locations with
bottleneck error at most $h$, or their midpoint with absolute error
at most $h$. Bottleneck error means the minimum over the two
bijections of the larger matched distance. Coincident roots have
two copies. The observer must answer correctly for every wave
in the class and every permitted error.

Write $b_2(h)$ and $b_c(h)$ for minimum worst-case maximum depths.
Let $L(k,x)=\min\{j\ge0:k\epsilon_j<x\}$. Then

$$
\begin{aligned}
L(2.10\cdot10^8,h^2) &\le b_2(h)\le L(4.282875\cdot10^{10},h^2)
&& (0<h\le .003),\\
L(3.40\cdot10^8,h) &\le b_c(h)\le L(2.36\cdot10^{12},h)
&& (0<h\le .00002).
\end{aligned}
$$

The two bracket widths are at most eight and thirteen bits,
respectively, since the ratios are below $2^8$ and $2^{13}$.
The laws are $2\log_2(1/h)+O(1)$ for resolving the pair and
$\log_2(1/h)+O(1)$ for its midpoint. The additive constants leave
the exact integer thresholds open. The upper constructions use
one channel with 10,240 sites and no side message. The lower
obstructions apply even with every sensor time. The proofs below
are analytic extensions after the archive grade.

![Different depth laws on one promised class](CENTER261.png)

## One exact double root and two possible directions of separation

[Interval implementation](double261.py) · [Enclosures](double261.json) ·
[Independent winding counts](worlds261.json)

Fix the norm-five pair at $(.1,-.1)$ and start all other prime
weights at zero. Call the resulting wave $A$. Retain its full
prime-power terms. For each of the 139 split primes $p$ above
$4624/2$ and at most 4624, assign $x_p,-x_p$ to its two directions.
Every multiple or power involving another nonunit is outside the
disk. Each pair therefore adds precisely

$$
x_p B_p(s),\qquad B_p(s)=
\frac{2\sin(64\arg\pi_p)}{C_5}e^{-\lambda_p s}.
$$

Stack the real and imaginary parts of $B_p(z_0),B'_p(z_0)$ as
column $p$ of a real four-row matrix $M$. Use the negative of the
corresponding four entries of $A$ for $y$. Set
$x=M^T(MM^T)^{-1}y$. The enclosed Gram determinant exceeds 17
and each $|x_p|<1$. Thus the exact formula gives $Mx=y$.
This identity forces both $F_0(z_0)=0$ and $F'_0(z_0)=0$.
The computed intervals containing zero are a consistency check.

Write $F_0(z_0+w)=a_2w^2+a_3w^3+\cdots$ and
$V(w)=B_{4549}(z_0+w)$. The verified bounds are
$|a_2|>3.2$ and $.244<|V(0)/a_2|<.245$. This proves
multiplicity exactly two. Set

$$
F_\pm=F_0\pm dV,\quad 0<d\le D=2\cdot10^9\epsilon_{27},
\qquad u^2=-dV(0)/a_2,\quad r=|u|<.006 .
$$

The shifts stay in the prime box. On $|w|\le .01$ the nonlinear
remainder of $F_0$ is below $.020115|a_2||w|^2$ for $w\ne0$.
The change in $V$ is at most $.034654|V(0)|$. Compare $F_+$
with $a_2(w-u)(w+u)$ on the two circles of radius $.04r$
about $\pm u$. Divide by $|a_2|r^2$. The error is at most
$.020115(1.04)^2+.034654<.057$, while the comparator has
magnitude at least $.04(2-.04)=.0784$. Rouché gives a single
simple zero in each. The same proof uses $\pm iu$ for $F_-$.
The true displacements need only lie in those disks. An exact
quarter-turn holds for the comparators.

On $|w|=.05$ the quadratic term dominates the sum of the
remainder and the largest perturbation with clearance above
.007092. The code takes the signed Taylor sums through degree
nine and bounds every higher exponential by its absolute tail.
Exactly two zeros lie inside for every sign and size of shift,
including zero. Divide by $(w-a)(w-b)$ at the actual roots and
remove the singularities. The modulus of that zero-free factor
on the boundary is at least
$.007092/(.05+1.04\cdot.006)^2>2$. Minimum modulus proves the
promise everywhere in the smaller disk. This accounts for the
whole annulus.

## One transcript defeats every time schedule

On the line $\Re s=7$, the nonconstant absolute mass stays below
.01, including throughout each segment from $F_0$ to $F_\pm$.
The perturbing exponential has modulus below $4.468\cdot10^{-10}$.
Integration of the logarithmic derivative along each segment gives

$$
\big|\log|F_\pm|-\log|F_0|\big|
\le d\,4.468\cdot10^{-10}/.99\le\epsilon_j
\quad\text{if } d\le2\cdot10^9\epsilon_j.
$$

Thus the center wave's answers with a common gain are valid in
both shifted worlds at every time, including adaptively chosen
ones. At depth 27 the code also verified a shared rounded column
directly on all 10,240 sites. The increasing-depth statement
uses the continuous bounded-error model.

Every cross-sign root distance exceeds
$(\sqrt2-.08)r>1.33r$. For the pair task take $d=h^2/.105$.
The target range ensures $d\le D$. The square of the separation
exceeds $1.33^2(.244)d>4h^2$. The same output cannot serve both
worlds. If $h^2\le2.10\cdot10^8\epsilon_j$, the common transcript
is available, proving the pair lower bound.

**Exact multiplicity has a stronger obstruction.** Consider any
procedure terminating on exact center-wave replies after finitely
many finite-depth readings. There is then a smallest positive
error allowance among them. Choose $d>0$ small enough for that
whole transcript. The procedure takes the identical path on a
wave with two simple zeros. Hence no such always-correct procedure
can identify exact coincidence on the whole class. This allows
abstention and does not apply to exact noiseless readings.

## A constructive upper estimate of the wave

Apply the [clipped iteration bound](MARGIN260.md) with
$\rho^k\le10^{-5}\epsilon_j$ followed by sixteen exact updates.
In the exact product model the free-coordinate errors are bounded
by $\epsilon_j v$ over the final updates. The same joint estimate
bounds the **sum of weighted absolute coefficient errors** on
$\Re s=.5$ by $9.1\cdot10^{10}\epsilon_j$. There is no archive
defect or finite solver residual in this argument.

For each norm the [product telescope](prices261.py) also bounds
its individual error. Rescale all errors by
$8\cdot10^{-14}/\epsilon_j$ to reuse the upward-rounded caps.
At $\Re s\ge .73$ the real-part bin is at least 58. The maximal
discounted total under these constraints comes from filling the
smallest norms first. An exchange of any amount from a later
occupied coordinate to an earlier one with slack cannot decrease
the sum. The [replay](resolution261.py) divides the result by the
same scale. The uniform price is $46,016,657,750\epsilon_j$.

Use the remaining allowance to form a polynomial $P$ with
rational complex coefficients and
$\sup_{|w|\le.02}|P-F|<K\epsilon_j$, $K=47,000,000,000$.
This is constructive. Center the readings to cancel gain, refine
finite interval computations of the clipped updates and truncate
the resulting finite sum of exponentials with its absolute
Taylor remainder. Every update is continuous on the known
compact box with sensor modulus bounded below. Each approximation
can therefore be driven below any prescribed positive reserve.
No inverse choice uses true zeros or a measured phase.

## How to match the two roots without knowing their separation

Put $r=h/1.35$ for this proof only and $t=r/.01\le2/9$.
The upper price gives $K\epsilon_j<2r^2$. On $|w|=.02$,
$|F|\ge2(.01)^2$. Rouché gives two zeros $p,q$ of $P$ inside.
Each is within $r$ of at least one true root by the product bound
on $F$. That one-way statement alone would allow both to pick
the same root.

Let $L$ be the optimal matching distance, used only in the proof.
On the boundary the product of distances to $p,q$ is at most
$(1+L/.01)^2$ times the product of distances to $a,b$. Also
$|P|\ge(1-t^2)|F|$. The analytic factor $P/((w-p)(w-q))$
is zero-free throughout the disk. Minimum modulus bounds its
magnitude below by $2(1-t^2)/(1+L/.01)^2$. At $a$ and $b$
we have $|P|<2r^2$. Consequently each true root lies within

$$
R(L)=r(1+L/.01)/\sqrt{1-t^2}
$$

of at least one root of $P$. At this radius the bipartite graph
on two copies per side has no isolated vertex. Such a graph
always has a perfect matching, even if some coordinates coincide.
Thus $L\le R(L)$. Since $\sqrt{1-t^2}\ge35/36$ and $t\le2/9$,
we have $3L/4\le r$, hence $L\le4r/3<h$.

Find the two polynomial roots to within the known remaining
slack. For example enumerate disjoint rational disks strictly
inside the outer circle and certify by argument counts until
their radii are below the slack and their counts total two.
A repeated root gets two copies of one center. Dovetail the
boundary tests so a candidate tangent to a zero cannot stall
the procedure. This terminates since valid disks exist and
their boundaries have positive clearance.

## The midpoint costs one power of accuracy

[Centroid calculation](center261.py) · [Independent reviews](review261.json)

On a circle of radius $R$ enclosing exactly two roots of both
functions, assume $|P/F-1|\le q<1$. The principal logarithm of
$P/F$ is single-valued in a neighborhood of the circle. Apply
the argument principle with weight $w$, then integrate by parts.
For $c_F=(a+b)/2$ and $c_P$ defined analogously,

$$
c_P-c_F=-\frac{1}{4\pi i}\oint\log(P/F)\,dw,\qquad
|c_P-c_F|\le\frac{R}{2}\frac q{1-q}.
$$

Only the proof uses the unknown true function in this ratio.
At $R=.02$ take $q=5000K\epsilon_j$. The simultaneous conditions
$h\le.00002$ and $2.36\cdot10^{12}\epsilon_j<h$ imply $q<1$
and $.01q/(1-q)<h$, since
$5000K(.01+.00002)<2.36\cdot10^{12}$. Use the polynomial roots'
average and the same finite root enclosure with the remaining
slack. No separation promise is needed.

For necessity use the same $F_\pm$ as before. On $|w|=.05$
write $H=V/F_0$. The circle bound gives $|H|<132$ and $132D<1$.
The double zero at the origin is the only pole of $H$ in that
circle. Interval arithmetic gives

$$
|\operatorname{Res}_0 H|
=\left|\frac{V(0)}{a_2}\left(-\lambda_{4549}-\frac{a_3}{a_2}\right)\right|
>.348.
$$

Subtract the two log formulas relative to $F_0$. The even
powers cancel. The first term of $c_+-c_-$ is
$-d\operatorname{Res}_0 H$. After division by $d$, the remaining
terms have total norm at most

$$
.05\frac{132^3D^2}{1-(132D)^2}<.008.
$$

Hence $|c_+-c_-|>.34d$. Put $d=h/.17\le D$ in the midpoint
range. When $h\le3.4\cdot10^8\epsilon_j$ the common answers
are still valid and the midpoints differ by more than $2h$.
The use of $.05$ here relies on the explicit lower-bound family.
The observer for the whole promised class uses only $.02$.

## Scope of verification

The continuous upper estimates use the prior [inverse
bound](MARGIN260.md), the current interval budget and explicit
finite procedures. They do not claim a run at arbitrary depth
on a fixed integer tape. A measured or inferred isolation
promise is a separate task. The no-go argument concerns a
finite class of frequencies with continuously variable weights.
It does not establish an identical ambiguity among the archived
numerical levels or actual automorphic forms.

[Eleven Lean lemmas](CompassResolve.lean) cover the two-by-two
matching, rotation, overlap and reserves. [Six more](CompassCenter.lean)
cover residue algebra, separation and the centroid price.
[FormalGen](../precision_limits261/) checks the exact equations
from pair tolerance through squared tolerance to the perturbation
at norm 4549. The complex analysis is the argument on this page.
The enclosure code verifies its numerical inequalities. No claim
of a fully mechanized proof is made.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh center261.py --check
hardware dependency: none
