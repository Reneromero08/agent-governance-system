# The value of one coordinate

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Which of twelve measured prime weights should be refined if the
observer gets a single digit? There are three independent issues.
What can the digit communicate? How does the fitted solution change
in response? Does that change make the solution more accurate?

## The price of an answer

Let the target, after removing known offsets, be $x+z$. One
sensor knows $x\in[-a,a]$, and nothing about the independent
unresolved contribution $z\in[-b,b]$. All pairs are possible.
The sensor may send one of $m\ge1$ symbols using **any**
deterministic function of $x$. The receiver outputs one real
estimate per symbol. Its smallest possible worst absolute error is

$$b+a/m.$$

**Attainment.** Divide the $x$ interval into $m$ equal parts
and send the index. The midpoint gives error at most $a/m$
in $x$, plus at most $b$ from $z$.

**Obstruction.** Offer the sensor the $m+1$ equally spaced
points from $-a$ to $a$. Two receive the same symbol. Take the
smaller with $z=-b$ and the larger with $z=b$. The two targets
are separated by at least $2(b+a/m)$. The same estimate on
both incurs at least half this separation on one. The degenerate
case $a=0$ already has radius $b$. For half-open cells take
interior closed subintervals approaching the whole cell to get
the same supremum. This proof also permits irregular encodings
with disconnected cells.

[OneDigit.lean](OneDigit.lean) proves both bounds for rational
closed intervals, with $a=mh$ and positive integer $m$. The lower
bound allows arbitrary functions into a finite alphabet. The
upper bound constructs an encoder and decoder by proving that
equal cells cover the interval. Lean also checks the ten-symbol
coordinate comparison and a cancellation criterion. [FormalGen
and the exact comparisons](proof.json) check the proof dependencies
and validate all 696 coordinate comparisons on the archived spans
from 188–190. The real and half-open extensions above are paper
arguments. None of these results assumes the Maass solver is linear.

## Which digit?

For an affine target $c+\sum_j g_j u_j$ with independent interval
uncertainties $|u_j|\le h_j$, put $a_j=h_j|g_j|$. Apply the
previous result to coordinate $j$ with $b=\sum_{i\ne j} a_i$.
The sharp radius is

$$R_j=\sum_i a_i-(1-1/m)a_j.$$

Thus any largest $a_j$ is minimax for a single-coordinate query.
Choosing after seeing the coarse inputs is allowed. Letting the
sender choose a coordinate using undisclosed digits would create
an extra information channel. Here the buyer decides first.

Under **independent uniform** errors and equal subdivisions, the
conditional variance is
$(\sum_i a_i^2-(1-1/m^2)a_j^2)/3$. The same ranking minimizes
that quantity. The independent box and independent uniforms
are two different assumptions. Arithmetic correlations, numerical
bias and changes of solution can defeat their use as forecasts.
No distributional claim about Hecke coefficients follows.

## Account for what else the fit changes

Write $G(x,r)$ for the predicted weight at 47 from the measured
packet $x$ and the inferred spectral parameter $r$. At a smooth
solution with $r=r(x)$ the total derivative is

$$g_j=G_{x_j}+G_r\,r_{x_j}.$$

If $r$ is a differentiable local minimizer of a smooth objective
$D$ with $D_{rr}>0$, differentiating $D_r=0$ gives
$r_{x_j}=-D_{rx_j}/D_{rr}$. This formula is local to a single
minimum. We numerically perturb in both directions and refit
instead of estimating the two derivatives of the objective.

A simple counterexample is $G=3x_1+2x_2+r$ with $r=-3x_1$.
Holding $r$ fixed suggests spending the digit on $x_1$.
Refitting cancels its contribution completely and the useful
coordinate is $x_2$. The two readers get the same budget of
input information. Computing all response spans costs 24 extra
local fits for twelve coordinates. This is a real cost.

In the experiments, the spans $s_j$ are signed differences
across the full width $2h=10^{-6}$. The linear estimate uses
$a_j=|s_j|/2$. With digit $d\in\{0,\ldots,9\}$ the new center
is $c+(2d-9)h/10$. Thus the predicted change in the target is
$s_j(2d-9)/20$. [The composition experiment](ADDITION.md)
asks how well several such movements add.

## Predicting movement and getting closer

For an initial signed error $e$ and a change $v$, the drop in
squared error is exactly $-v(2e+v)$. Even perfect knowledge
of $v$ does not determine this sign when $e$ is unknown. A
method may win on fewer cases and still improve mean squared
error by avoiding a few large mistakes. This is why the study
reports errors in the response, errors against held-out labels,
paired counts and maxima separately.

There is another failure mode. All of these local calculations
might concern a minimum that the global objective would reject.
A local search of radius .01 cannot reach a candidate 179 units
away. The [restart experiment](RESTART.md) uses the remaining
wide-window reflection defect to decide whether to reopen the
search using the same packet. Its threshold is empirical.
A small residual alone cannot certify a unique solution.

carrier: catalytic_tape
geometry: sensitivity after estimating the spectral parameter
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B verify188.py --check
hardware dependency: none
