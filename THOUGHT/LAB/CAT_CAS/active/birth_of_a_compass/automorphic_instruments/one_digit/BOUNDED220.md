# What can a good fit tell me about the hidden weights?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh free220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The same five readings separated 203 reference locations
from 406 near neighbors and allowed an entire prime coordinate
to vary freely in 39 cases.** This is a [local test](GAUGE220.md)
on earlier catalogues, separate from the [blind search](BAND220.md).
The [figure and measurements](#transferring-the-test-to-six-earlier-bands)
show the distinction.

The key restriction is that one value of a prime weight must
work at every reading. In a small control take two residuals
$1+x$ and $1-x$. Either can be set to zero by itself. Their sum
is always 2, so at least one has absolute value at least 1. The
best common choice is $x=0$. This is the principle behind the
[bounded fits](box220.py).

### What the finite model actually says

In the [512-term reconstruction](../prime_observer.py), every
prime from 37 on enters at most once in any integer. Even the
smallest possible product $37^2$ exceeds 512. The eleven observed
weights fix a column $a$ of readings. Varying additional primes
gives columns $B_j$ and a residual $a+Bx$. A change at one prime
affects every multiple of it in the truncation. The [rank
diagnostic](rank220.py) checked all those entries. This model omits
unfitted primes. Its affine dependence does not extend to an
untruncated Euler product.

The nine sites from $-.08$ to $.08$ in steps of $.02$ give just
**five distinct equations** after adding each reading to its
reflection. To keep the amplitude convention fixed we use the
real half-weighted endpoint sum on $\Re s=2.5$, eight samples per
unit, and the gamma normalization at 2.5. See the [actual
matrix construction](rank220.py). These residuals have different
units from the errors on the seven gas ratios.

I tried eight locations for each of 34 packets. These were 128,
160, 192, the [supplementary fitted location](t220_profile.json)
or original fit where retained, and displacements of both signs
by .01 and .0001 from that fit. I had seen the first-three
matches. The centers already used related measurements. This
development study cannot establish discovery of an unknown location.

* In all 272 trials, five unrestricted coefficients fit five
  equations exactly on the recorded binary64 entries. All failed
  exact equality on the additional .10 reflection. The smallest
  maximum weight magnitude exceeded 206,000.
* Giving a sixth coefficient and a sixth equation repeated the
  result. All 272 fit and all failed exact equality at .12.
  There was no practical detection threshold for this check.
* These are fragile interpolations. The sufficient invertibility
  bound for entry errors of $10^{-12}\|a\|_\infty$ succeeded
  on zero five-column and just one six-column matrix. Yet the
  [inverse-row lower bound](t220_rank.json) still ruled out an
  exact fit with every coefficient in $[-2,2]$ on all 544, even
  allowing those entry perturbations. The box is a design choice.
  No such error estimate for the underlying integrals is assumed.

For that last calculation put $x_*=-B^{-1}a$. For any bounded $x$,
$$
\|a+Bx\|_\infty\ \ge\
\max_i\frac{(|x_{*,i}|-2)_+}{\|(B^{-1})_{i,:}\|_1}.
$$
Indeed $x-x_*=B^{-1}(a+Bx)$. An entry error bounded by $e$
can change the residual of any fixed admissible choice by at most
$(1+2k)e$ with $k$ free coefficients. The lower bound is useful
even for a poorly conditioned inverse.

### The extra information in a shared coefficient

Fix the original five rows, even when six weights are free.
We want the smallest possible worst error
$$
D=\min_{|x_j|\le 2}\|a+Bx\|_\infty.
$$
Any nonzero vector $w$ gives a computable lower bound
$$
D \ \ge\ \frac{w^\top a-2\sum_j |w^\top B_j|}{\|w\|_1}.
$$
Project the residual onto $w$ and bound the most each allowed
coefficient can cancel. A fit attaining this bound certifies
the minimum. [Lean](BoundedFit.lean) checked this implication
over rationals in any finite dimension. An earlier
[two-reading construction](Tail.lean) used the same support
bound in dimension two.

Geometrically the adjustable part is a linear image of a cube,
a zonotope. Adding the allowed residual cube expands this set
until it first touches $-a$. A supporting hyperplane explains
which combination of the five readings forces the error.
The [solver](box220.py) looks for normals perpendicular to four
generator directions among the columns and the coordinate axes.
The [independent check](normal220.py) recomputes both sides using
the original recorded rows and rational arithmetic. An error in
the search would have to survive equality of a feasible upper
bound and a valid lower bound. Lean proves the implication.
Python checks the individual witnesses.

### When a common threshold fails

Here the first $k$ unknown coefficients are taken in prime order,
beginning with 37, 41 and 43. The relative score divides $D$ by
$\|a\|_\infty$ at **that trial**. A strict win requires the center
to beat every one of the seven alternatives in its own packet.

| Free weights | Absolute wins | Relative wins | Worst center $D$ | Best other $D$ |
|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 9.2112e-4 | 1.8230e-5 |
| 2 | 34 | 34 | 1.8507e-6 | 1.0480e-5 |
| 3 | 34 | 34 | 1.6851e-6 | 1.0475e-5 |
| 4 | 34 | 34 | 1.6851e-6 | 1.0475e-5 |
| 5 | 34 | 34 | 1.6851e-6 | 1.0475e-5 |
| 6 | 34 | 34 | 1.6851e-6 | 1.0475e-5 |

For all 1,632 [fits](t220_normal.json), both witnesses agreed.
Treating the five readings separately and taking the largest
one-row bound gave zero strict wins for every budget. With two
shared weights the nearest rival by relative error was at least
14.82 times worse in every packet. Nevertheless, the worst
center relative score was 0.00013731 on packet 28 while the best
rival was 0.00006277 on packet 31. A threshold on that relative
score cannot separate them. In these units an absolute threshold
of 0.000005 works. I chose it **after** seeing the results.

If each entry at one trial moves by at most
$\epsilon\|a\|_\infty$, a relative score $u$ is bounded above
by $(u+(1+2k)\epsilon)/(1-\epsilon)$ for $\epsilon<1$.
The analogous lower bound uses a minus above and a plus below.
So for two scores $u<v$, the order survives when
$\epsilon<(v-u)/(2(1+2k)+u+v)$. The smallest such guard for
$k=2$ was above $6.22\cdot10^{-6}$. This covers perturbations
of the stored entries. It leaves omitted terms and alternate wave models outside the claim.

### Transferring the test to six earlier bands

![Location and coefficient resolution on 203 states](BAND220.png)

The [historical registration](GAUGE220.md) fixed all six earlier
panels, the absolute cutoff, three displacements and five choices
of prime columns before making these new measurements. I had
already seen previous work on these states. The test compares
nearby supplied candidates. An evaluator provides a catalogue
location and neighbors. The reader receives only the eleven
rounded weights, the model settings and one trial location. Each
trial is scored alone. All 203 second location estimates were
closest to the supplied centers.

Here a win requires lower **absolute** error than both neighbors.
The final columns distinguish correct coefficients at the center
from correct local ranking. Accuracy means within .03 of both
catalogue estimates, with no credit just for passing the residual
test. All numbers below have denominator 203.

| Free primes | ±0.0001 | ±0.00001 | ±0.000001 | Accurate at 37 | At 41 | At 43 |
|---|---:|---:|---:|---:|---:|---:|
| 37 | 169 | 101 | 33 | 203 | — | — |
| 41 | 1 | 0 | 0 | — | 0 | — |
| 37, 41 | **203** | **201** | 137 | 203 | 113 | — |
| 37, 43 | 169 | 102 | 33 | 203 | — | 0 |
| 37, 41, 43 | 203 | 201 | 138 | 203 | 104 | 0 |

[All 7,105 fits](t220_gauge.json) were repeated in reverse.
There were no ties for the joint fits. Dividing by the signal
at each location changed just the first count for 41 alone
from 1 to 2. On the main pair, maximizing separate one-row
lower bounds produced one win and 202 ties at .0001.

On that pair the **fixed cutoff accepted all 203 centers and
rejected all 406 neighbors at .0001**. The largest center
error was $2.994\times10^{-6}$ and the smallest rival error
was $5.735\times10^{-6}$. The normalized scores overlapped.
With ten times smaller displacements, the same absolute cutoff
admitted 174 neighbors even though ranking still worked on 201
packets. At .000001 it admitted 405 of the 406 neighbors.
All stated historical expectations held. The states share
methods, model and numerical settings. This does not give a
sampling distribution for future cases.

### How much of prime 41 was knowable?

Fix the supplied center and the same absolute error limit
$e=0.000005$. Write each of five rows as
$a_i+b_i x+c_i y$ with $x$ at 37 and $y$ at 41.
For the **closed** error bound, eliminate $x$. Each row gives
an interval for $x$ that must touch the design range and all
other intervals. This gives
$$
|a_i+c_i y|\le e+2|b_i|,
\qquad
|b_j(a_i+c_i y)-b_i(a_j+c_j y)|\le e(|b_i|+|b_j|).
$$
The first test covers zero $b_i$ too. Intersect all of these
with $[-2,2]$. Pairwise intersection suffices for a finite
family of closed intervals. The [calculation](range220.py)
checked both ends against independent enumeration of the
polygon vertices. Swapping columns gives the projection onto
37. Each center has a strict witness, so interpolating toward
that witness approximates any closed endpoint with a strict
pass.

A useful measure of visibility is
$$
G=\max_{i<j}\frac{|b_jc_i-b_ic_j|}{|b_i|+|b_j|},
$$
omitting zero denominators. The numerator is what remains
of 41 when the two rows cancel 37. Any two passing choices
satisfy $G|\Delta y|\le2e$. This bound was tight for 120
of the 203 projected widths at 41. Other constraints can
tighten it, including the design box.

| Band | States | Median $G$ for 41 | Median width | Fitted 41 accurate | Width ≤ .06 | Both reference pairs pass |
|---|---:|---:|---:|---:|---:|---:|
| 208–210 | 33 | 7.48e-7 | 4.000 | 1 | 0 | 33 |
| 210–212 | 32 | 2.31e-6 | 3.270 | 3 | 0 | 32 |
| 212–214 | 35 | 6.68e-6 | 1.464 | 16 | 0 | 35 |
| 214–216 | 34 | 1.92e-5 | .515 | 25 | 0 | 34 |
| 216–218 | 34 | 5.41e-5 | .185 | 33 | 0 | 34 |
| 218–220 | 35 | 1.51e-4 | .066 | 35 | 13 | 31 |

On **39 packets the entire allowed axis at 41 survives**.
At $y=-2$ and $y=2$ there are legal choices of $x$ with every
residual strictly below the cutoff. Interpolate the two pairs.
All five residuals remain in their open intervals for every
intermediate $y$. [Lean](FreeAxis.lean) proves this implication.
The [witness record](t220_free.json) includes two strictly
passing pairs separated by more than .06 at 41 on **190 of
203** packets. No one estimate can be within .03 of both.

Only 13 packets had a sufficiently narrow projection to
guarantee .03 by taking its midpoint, conditional on the true
coordinate lying in the projection. The chosen optimum itself
gave that worst-case guarantee on 11. The [observed midpoint
accuracy](t220_range.json) was 114/203, compared to 113/203 for
the optimizer. At 37 all 203 projected widths were below .000862.

Both catalogue values of each coordinate were in their separate
projections on every state. The **pairs** of catalogue values
passed together on only 199. Packets 15, 19, 25 and 27 of
218–220 failed. The two-column truncation and the rounded inputs
can favor a different pair. Projecting away a variable can hide
that discrepancy. A guaranteed error inside the truncated model
does not bound model error.

### When does the reader need 41 without knowing it?

Fixing 41 at zero is exactly [the 37-only control](t220_ablation.json).
The 39 completely free cases already worked with that control.
They show that location and weight resolution differ. They cannot
show a need to vary 41.

On **115 other states** the location at the center failed the
fixed threshold with 37 alone and passed after freeing 41.
Of those, 103 still had two strictly passing weights farther
than .06 apart. The returned weight missed .03 on 19 of them.
Of the 34 states where freeing 41 corrected the ranking itself,
27 still had that ambiguity. One also had a wrong fitted weight.

That example is packet 30 from 214–216, catalogue index 23.
At $r=215.401017531681$ the 37-only fit gave an error of
$3.7000\times10^{-5}$ and preferred the higher neighbor.
With both weights free the center won at $2.1677\times10^{-6}$.
The fitted 41 was 1.50155. Both independent catalogue estimates
were about 1.54962. The error .04807 exceeds .03, even though
the reference pair itself passed. The projection at 41 extended
from 1.37788 to 1.80847.

### What transfers

Use a shared bounded fit to ask whether a location is plausible.
Use the entire feasible projection when claiming knowledge of
a weight. Test whether the model itself admits the independent
values before treating the projection as an accuracy guarantee.
On this sample increasing the spectral parameter made 41 easier
to resolve while four actual weight pairs left the model's
accepted region. The [fresh test](TRANSFER222.md) keeps those
questions separate.

carrier: catalytic_tape
geometry: affine images of weight boxes and the width left in each coordinate
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh free220.py --check
hardware dependency: none
