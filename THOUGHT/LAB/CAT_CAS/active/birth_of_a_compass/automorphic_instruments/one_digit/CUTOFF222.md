# Can changing the cutoff alone make the hidden weight identifiable?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh range220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Additional prediction during panel construction

The [original transfer](TRANSFER222.md) keeps its cutoff and
all its scores. This additional local diagnostic is conditional
on the two supplied catalogue pairs. The projections have
started, and no local measurements, reference pairs or comparison
waves on 222–224 have been inspected. The command above checks
the archived projection method.

Let $e_0$ be the larger of the two actual maximum residuals
at the supplied center, using the paired weights at 37 and 41
from each catalogue grid separately. Let $d$ be the smaller
optimal residual on the two rivals at distance .0001 using
those same two free coordinates. Keep the box, the rows, the
unit normalization and the exact stored numerical inputs
of the [local test](gauge220.py). Reference pairs outside the
box are infeasible. A strict residual test admits the two
references and rejects both rivals precisely if
$e_0 < e \le d$ when both references are in the box.

For each center compute the projection width $W(e)$ at 41.
We also need $W(e) \le .06$ for a common estimate within
.03 of every admissible value. After eliminating the weight
at 37, the width on a nonempty slice is the minimum of
finitely many affine functions of the cutoff. The constant
box width is 4. Every other bound on the width has strictly
positive slope. Thus if the width at $e_0$ equals .06, a
strict cutoff admitting the references is already too large.
Test the exact endpoint $e_*$ of the width condition and the
joint interval $(e_0,\min(d,e_*)]$. Check the decision again by
independent vertex enumeration at $e_0$. For each possible
case provide a working cutoff and estimate. For each failure
give the obstruction. A maximum over packets of the left ends
and minimum of the right ends test the possibility of a shared
cutoff. Repeat on the development rows as an audit.

On the 203 [archived cases](BOUNDED220.md), a preliminary
calculation with the projection at $e_0$ finds 203/203 where
$e_0 < d$, but only 91 where the width there is strictly below
.06. I predict on 222–224 that

* every pair of references is in the box and $e_0 < d$ on
  every packet,
* at least one third and at most two thirds of all admissions
  have a nonempty joint cutoff interval,
* more cases admit their own joint cutoff than meet all
  three demands with the frozen cutoff, and
* no single cutoff works on the entire panel.

This is a test of existence with supplied locations and
reference values. An observer choosing a cutoff blindly
does not have those values. No feedback into the forecast,
admission, ranking or credit is allowed. Compare both the
local grid and the original strict cutoff even if the
additional prediction fails.

carrier: catalytic_tape
geometry: separate the residual needed to include reference weights from the residual that permits ambiguity
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh range220.py --check
hardware dependency: none
