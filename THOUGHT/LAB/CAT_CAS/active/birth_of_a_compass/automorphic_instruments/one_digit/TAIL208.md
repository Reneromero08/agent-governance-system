# When a disagreement reveals a missing prime weight

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify_feedback208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## A narrower interval can be less believable

In the [208–210 transfer](BAND208.md) the reader estimated 89
from two nested fits of a 96-mode expansion. With 45 reflection
pairs the median nominal radius was $8.95\times10^{-7}$.
With 46 it was $6.99\times10^{-8}$. The radius shrank for
all 33 packets. Mean squared error **increased 4.46-fold**.
Every estimate passed .001 with either fit. Yet the first
interval missed 32 times and the narrower one missed 33 times.

The reader flagged all 33 before seeing numerical truth. If
$x=u+az$ and $y=u+bz$ for a common box $|z_i|\le1$, then
$|x-y|\le\sum_i|a_i-b_i|$. The observed differences exceeded
even $\sum_i|a_i|+\sum_i|b_i|$. That rejects the assumed
error model. It does not identify the missing cause by itself.

## Recovering a second signal

The [sealed repair](missing208.py) subtracts the contributions
of 98, 99, 100 and 102 using the Hecke relations. If $X,Y$
are the resulting readings, estimate the common weight $u$
at 89 and the omitted weight $v$ at 97 under

$$ X=u+sv+Az,\qquad Y=u+tv+Bz. $$

The rows share rounding errors, numerical errors at common
sites, four composite error bounds and two unknown modes at
101 and 103. The new assumptions include magnitudes at most
two for those modes, the chosen numerical floor and neglect
of higher terms. The 63 coordinates form a conservative box
for these components. Linearization and truncation can still
invalidate it. Equal gains leave the two signals inseparable.
For distinct gains,

$$ \hat u=\frac{sY-tX}{s-t},\qquad \hat v=\frac{X-Y}{s-t}. $$

For any fixed direction $(p,q)$, the exact upper support of
the projected error $p(\hat u-u)+q(\hat v-v)$ is

$$ \frac{\|(q-pt)A+(ps-q)B\|_1}{|s-t|}. $$

Choose each noise sign to attain the bound, accounting for
the sign of the denominator. The opposite signs attain the
other end. The two hidden weights are unrestricted in this
argument. [Tail.lean](Tail.lean) proves the support and
attainment laws, equal-gain ambiguity and a three-reading
identity. [FormalGen](../tail208/certify.py) replays both
algebraic steps and [checks](../tail208/bridge.py) the 66
coordinate witnesses on the stored rational inputs. A perfectly
fitted pair of equations cannot establish the cause. The
withheld coefficients and the extra reading supply checks.

### Do the two estimates work in the same world?

The error set is a sum of segments in two dimensions, a
zonotope. The [post-panel audit](joint208.py) computes the
smallest common noise scale at which the reference pair can
be explained. For each nonzero column $c_i$ and error vector
$e$ the necessary scale is at least

$$ \frac{|\det(c_i,e)|}{\sum_j|\det(c_i,c_j)|}. $$

The code takes the largest bound and constructs an attaining
vector. The nonparallel columns saturate in the indicated
direction and the parallel columns supply the remaining
displacement. Exact substitution checks both coordinates.
All four corners of each reference rectangle fit, so every
point in it fits by convexity. The largest scale needed was
.794491. The median area was 35.14% of the area of the two
separate marginal intervals taken as a rectangle. In an
artificial control, reversing only the 97 error preserves
every absolute error yet breaks joint feasibility on seven
states. See the [witnesses](t208_joint.json).

## Four readings and one more

The [follow-up](FOUR208.md) `e022771f` kept the same eleven
rounded inputs. Each fit uses the first 35 reflection pairs
and a growing set of extra pairs. Solve for 89, 97, 101 and
103 from four estimates of 89 with different sensitivities
after subtracting eleven composite contributions through 113.
The [early and late forecasts](t208_four.json) `205aaa9b`
preceded the [extra measurement](t208_fifth.json) `161d37c7`
and [new references](t208_next.json). The panel was already
graded through 97. The later fits use three more reflection
pairs at their largest size. Both placement and cost change.

| Weight | Max error with 45–48 pairs | Max error with 48–51 pairs | Late within .03 | After 52nd pair, max error |
|---|---:|---:|---:|---:|
| 89 | $1.53\times10^{-6}$ | $4.77\times10^{-9}$ | 33/33 | $1.11\times10^{-9}$ |
| 97 | .03766 | .0000365 | 33/33 | .000002798 |
| 101 | 12.49 | .009070 | 33/33 | .000478 |
| 103 | 110.34 | .08162 | 16/33 | .005336 |

The last column is retrospective. The initial .10 prediction
for 103 held on all states. **The .03 prediction needed at
least 17 and got 16.** With no composite subtraction, the
largest errors were 40.74 and 136.58 at 101 and 103. The
[three references](grid_four208.py) include two distinct
47-term projections and a simultaneous solve. They agreed
within $5.03\times10^{-9}$ for 101, 103 and 107. The new
intervals were resolved and covered the references. The
[full scores](t208_checked.json) include every admission.

Let $M$ map the four weights to the corrected observations
and $E$ be their common noise matrix. The estimated weights
have error rows $B=M^{-1}E$. A fifth reading with weight row
$m$ and noise row $e$ has residual $d=(e-mB)z$. Its exact
modeled radius is $\|e-mB\|_1$. It covered 33/33 and was a
median 0.705% of the separately added bounds. Omitting the
103 term gave roughly two million times the mean squared
prediction error. The fifth response uses one new pair in
the same nested design. It is a consistency check.

## Why a rough estimate of 107 can sharpen 103

The 52nd pair gave the right sign for 107 on 31/33 but came
within .10 on only 9/33. Divide the fifth residual by the
effective gain for 107 to get this estimate. Now subtract its
effect on the earlier four weights. This was proposed after
seeing the original 103 scores and fixed in [the diagnostic](FEEDBACK208.md)
`a7720708`. It moved 103 from 16 to **33** passes at .03.
Reversing the correction gave seven. The original loss fell
by 99.49% on the second reference. All corrected intervals
were resolved and covered the full numerical range.

For one target, write its old error as $az$ and the observed
residual as $d=gz$. A correction $w d$ has worst absolute
error $\sum_i |a_i-wg_i|$. Terms with zero gain are constant.
The others are weighted distances to $a_i/g_i$ with weights
$|g_i|$. The slope switches sign at a weighted median.
A single coordinate carrying more than half the total
absolute gain fixes that median uniquely regardless of $a$.
The 107 share was 73.93% to 79.39% across the 33 states.
Canceling 107 and taking the weighted median are therefore
the same operation for all four weights.

The guarantee extends to any rule given just the original
scalar estimate and this one residual with the response rows
fixed. For each target the [certificate](t208_feedback.json)
supplies a noise vector with zero residual and original error
equal to the corrected radius. Negating the vector and changing
the unrestricted true weight gives the same observations
and the opposite error. No rule can uniformly beat half
that separation. Slack at the 107 coordinate also forces
uniqueness among linear corrections. [Correction.lean](Correction.lean)
proves these implications. [Exact replay](t208_optimal.json)
verified all 132 sets of premises. This guarantee is specific
to the box model and information supplied to the rule. Other
observations or physical restrictions could change the answer.

carrier: catalytic_tape
geometry: shared feasible errors and the value of one extra scalar reading
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B certify_feedback208.py --check
hardware dependency: none
