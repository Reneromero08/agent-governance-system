# The minimum depth for contour counts is bracketed within five bits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh margin260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour

[Study 260](STUDY260.md) · [Contour proof and base pair](CONTOUR260.md) ·
[Executable prices](margin260.json)

## What is being priced

Take the exact finite product model, real bounded-error log
measurements at real part 7 with unknown shared gain, and the
same rectangle as the study. One unit of depth halves the error
from $\epsilon_b=9.5\cdot10^{-6}2^{-b}$ to $\epsilon_{b+1}$.
Measure a wave's **clearance** by

$$
c(F)=\min_{s\in\partial R}|F(s)|.
$$

This measures magnitude in the normalized wave. Geometric distance
from a root to the contour is a different quantity. Consider the class promised to have $c(F)\ge m$,
for any $0<m\le10^{-5}$. Let $b^*(m)$ be the minimum worst-case
maximum depth of an always-correct count. Allow any finite number
of readings at arbitrary, even adaptive, times on this line.
Allow arbitrary computation. Give the observer the lower bound
$m$, with no additional information about the particular wave.
Errors may be adversarial and repeated readings need not improve
accuracy. The lower bound applies even if all times are offered.
The upper bound uses the same 10,240 sites.

For $L(A,m)=\min\{b\ge0:A\epsilon_b<m\}$ the result is

$$
L(3.696\cdot10^9,m)\le b^*(m)\le L(9.2\cdot10^{10},m).
$$

Since $9.2\cdot10^{10}<32(3.696\cdot10^9)$ the bracket spans
**at most five depth bits**. Equivalently the worst-case depth
grows as $\log_2(1/m)+O(1)$ for small clearance. This result
does not optimize the number of samples or the product of depth
and samples.

| Guaranteed boundary magnitude $m$ | Necessary depth | Sufficient depth | Sufficient with measured clearance check |
|---|---:|---:|---:|
| $10^{-5}$ | 32 | 37 | 38 |
| $10^{-6}$ | 36 | 40 | 41 |
| $10^{-7}$ | 39 | 43 | 44 |
| $10^{-8}$ | 42 | 47 | 48 |
| $10^{-10}$ | 49 | 53 | 54 |
| $10^{-12}$ | 55 | 60 | 61 |

These are uniform prices for a continuous family. They do not
describe a replay of the integer archive above depth 27.
The last column is an upper bound for a procedure that need
not be told $m$ and can refuse early. Its extra bit is sufficient.
There is no proof it must pay the extra bit.

![Worst-case depth by clearance](PRICE260.png)

## Lower bound from one prime direction

Start at $F_0$ of [the two-wave construction](CONTOUR260.md),
with a simple zero at $s_0=.5+i$ and $D=F_0'(s_0)$. Retain
both base weights, but perturb only the signed pair at 4549.
This gives $F_\pm=F_0\pm dV$ where $V=-B_{4549}$. For a requested
clearance $m$ set $d=m/1.68\le1/168000$.
[Interval arithmetic](margin260.py) verifies

$$
|D|>2.78,\quad V(s_0)/D=\alpha+i\beta,\quad
\alpha>.65,\quad |\beta|<.11,\quad |\alpha+i\beta|<1.
$$

The original indented rectangle keeps its count of five.
On its boundary the earlier motion allowance exceeds
$d\,|V(s_0)|$ and the remaining margin exceeds .0017.
This uses the maximum of a single exponential on $\Re s\ge.5$.
On the disk $|w|=|s-s_0|\le.02$ the Taylor error satisfies

$$
|F_\pm(s)-D(w\pm d(\alpha+i\beta))|\le.65|w|.
$$

The code checks the old second derivative bound and the new
first derivative bound on $V$ on that whole disk. On the arc
$|w|=.02$ the linear comparator dominates since $d<.00001$.
On the diameter $w=it$, write $h=|t\pm d\beta|$. The comparator
magnitude minus the error is at least

$$
2.78\sqrt{(.65d)^2+h^2}-.65(h+.11d)
\ \ge\ (2.70\cdot.65-.65\cdot.11)d\ >\ 1.68d .
$$

The middle inequality is Cauchy-Schwarz with
$.65^2+2.70^2<2.78^2$. Thus both waves meet the promise on
the original vertical segment as well as everywhere else.
Rouché on the right half-disk gives zero versus one additional
zero, since the comparator roots have opposite real parts.
The resulting counts are five and six. The prime weights stay
strictly inside their allowed interval.

At every sensor time the magnitude on the segment between
the waves is greater than .99. The perturbing exponential has
sensor magnitude less than $4.468\cdot10^{-10}$. Therefore the
center log magnitude is within $\epsilon_b$ of both whenever
$d\le 2.2\cdot10^9\epsilon_b$. Equivalently, if
$m\le3.696\cdot10^9\epsilon_b$, the same transcript can force an
incorrect answer from any rule that must give a count. The
argument applies to adaptive schedules since the same reply
works for every possible next time.

## Upper bound from the same comparison matrix

Take the exact box update of [Study 258](SAMPLING258.md) from
zero. With $v,\rho,N$ as in [the residual argument](CONTOUR260.md),
$N\le.99999(v-B(v))$ and $e_0\le v$. By induction

$$
e_i\le(.99999\epsilon_b+\rho^i)v .
$$

Run to $k$ with $\rho^k\le10^{-5}\epsilon_b$, then take sixteen
more steps. During those steps all errors are at most
$\epsilon_b v$. Unroll the tighter matrix inequality through
these last sixteen updates. The clipping map cannot enlarge
coordinate errors. Each update charges the same raw error and
its derivative remainder. There is no numerical residual in
the ideal iteration. The transpose price from [tight260](tight260.json)
therefore gives

$$
\sup_{\Re s\ge.5}|F-\hat F|
\le\epsilon_b\left(
   \frac{.005151566262}{\epsilon_{27}}
    +\text{dynamics price}\right)
<9.1\cdot10^{10}\epsilon_b.
$$

The price divided by $\epsilon_b$ is independent of the depth.
The positive output coefficients include all mixed products.
No label from the archived panel enters the calculation.

Reserve another $10^9\epsilon_b$ to approximate the ideal contour
path by a rational polygon. This is a finite operation in the
real bounded-error observation model. Subtract the first reading
before any calculation. All iterates lie in a compact box with
modulus bounded away from zero on the sensor line. Projection,
logarithm, exponentials and coordinate clipping are continuous
computable operations on this range. Enclose the finite iteration
with increasing arithmetic precision until endpoint evaluations
cost less than half the reserve. A finite uniform second derivative
bound follows directly by summing the box caps times
$(n/5)^{13/4}\lambda_n^2$. Refine a straight mesh until the
interpolation error uses less than the other half. This proves
existence of the finite procedure with exact observed reals
available to the arithmetic. No fixed working precision or
runtime limit follows.

Let $R_b=9.2\cdot10^{10}\epsilon_b$. If $R_b<m$, the actual wave
can be deformed into that polygon without hitting zero, by the
promised clearance of the **actual** wave. Count the polygon's
turns. The observer need not independently verify the promise.
If no promise is supplied, measure the polygon's distance from
zero and answer only if it exceeds $R_b$. Whenever the actual
clearance exceeds $2R_b$ this stricter test must succeed.
Successive depths can thus terminate on each wave with positive
clearance even though no universal finite ceiling works.
If measurements are purchased again at each depth, those earlier
costs must be added. The table prices maximum depth only.

## Scope of the calculation

[margin260.py](margin260.py) computes the bracket, iteration
counts and projected depth charges. It checks the numerical
inequalities for the single prime perturbation. It does not
collect new data or run the archive at the quoted depths.
[Nine Lean checks](CompassMargin.lean) cover the quadratic
identity, linear reserves, overlap and depth arithmetic.
The complex-analytic comparison uses the preceding proof.
The result is an analytic extension developed after the grade.
The continuous real sensor with bounded errors is essential.
An integer tape with a fixed quantization floor, exact noiseless
inputs, other real parts, extra angular channels, and access to
a side message are separate experiments.

Three [independent reviews](reviewmargin260.json) challenged a
preliminary two-direction bound. They called out quantization,
the distinction between known and measured clearance, and the
integer depth convention. The stronger single-prime calculation
above was checked locally. In particular, add five to the **first
depth escaping the lower obstruction** at the chosen $m$. Adding
five to an arbitrary failing depth has no such guarantee.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh margin260.py --check
hardware dependency: none
