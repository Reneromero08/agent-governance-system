# Can one gas reading account for the full required error?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rules218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a post-forecast diagnostic, separate from the
[original registration](TRANSFER218.md). The pre-comparison
[forecast](t218_strategy.json) is committed. At this point
the comparison wave is being generated. I have seen the
numbers of emissions, the forecasts of product acceptance,
the two proposals on packet 6 and which cutoffs the policies
selected. I have not inspected the reference weights, exact
locations, wave zeros, assignments or direct gas ratios. The
reproduction command above checks the prior policy.

The site disks predict 11 passing products ending at 163.
Five packets have 163 as the only certified cutoff, including
one with two other open products. Keep the original bisection
and subset tests, whatever happens here. Use all actual passes
at 163 in the primary arm. Also retest packet 32 from 216–218
as a development control, scored separately.

## Conditional argument

Hold all earlier weights and all seven complex targets on
each mesh fixed. At one site write the product as $A(x)/B(x)$,
where $x$ is the weight at 163. Each of $A$ and $B$ is affine
in real $x$. The normalized ratio has the same numerator
across sites. Write $C(x)=T B(x)$ for target $T$. With the
common tolerance $10^{-5}$ define

$$
F(x)=10^{10}|A(x)-C(x)|^2-|C(x)|^2 .
$$

Strict negativity implies $C\ne0$ and is precisely the
required pass. The leading coefficient is
$10^{10}|A'-C'|^2-|C'|^2$. If it is nonnegative, the allowed
weights form an interval, possibly empty or unbounded.
When all fourteen tests have this property, one common
passing point makes their intersection nonempty.

From a common passing point $x_*$ move toward the nearest
point of the reference interval. If that point fails, a
**single** failed site there rules out the region beyond it
in the same direction. Otherwise interpolation of that site
between the pass and another farther pass would make the
failed point pass. The same argument works at any interior
failed point on this segment. Thus one signed comparison
can give a lower bound on the error required by the entire
menu at 163. A simultaneous pass gives the upper bound.

## Check

Use outward interval arithmetic for the fourteen curvature
signs and evaluations. Predict strictly positive lower
bounds for all leading coefficients. If the fitted weight
is already in the comparison hull and passes, report zero.
Otherwise test the nearest end of that hull. If it fails,
bisect the interval from that end to the original passing
weight for up to 44 subdivisions. Stop on an unresolved
sign and preserve the bracket. Retain each failed site,
mesh and witness. Check each new bracket against the
original [interval cover](GAP216.md). I predict overlap in
every case, widths below $10^{-10}$, and at least one
strictly positive error floor on the new band.

Verify the convexity and exclusion argument with Lean.
Check that a single site at the final rejected weight and
one full passing witness suffice to reproduce both sides
of every positive bracket. Report all tied sites. Do not
use a numerically computed near-zero sign as a certificate.
These are bounds for the numerical comparisons and fixed
earlier fitted weights. A different set of weights, targets
or endpoints can have a different result.

carrier: catalytic_tape
geometry: intersection of strict quadratic tests for one variable prime weight
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh rules218.py --check
hardware dependency: none
