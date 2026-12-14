# One shared coefficient closes the coverage gap on 224–226

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh third224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This [experiment](COUPLING224.md) asks if each of the five
local equations should have its own error term for 43 or if
all five must agree on a single coefficient. All 34 locations
are supplied. This is a local identification problem distinct
from finding the location from eleven measurements.
The cutoff is $1/200000$. Each method below accepted every
center and rejected both rivals .0001 away at every center.

| How 43 enters | Median width at 41 | Largest width | Width at most .06 |
|---|---:|---:|---:|
| Fix it at zero | .002900 | .005067 | 34 |
| One shared value | .045778 | .0490003 | 34 |
| A separate value for each row | .046425 | .0490003 | 34 |

A [strict witness](t224_coupling.json) exists for each center
that is allowed by separate errors yet impossible with a
single common value. The distinction remains even at the two
centers whose projected interval at 41 is identical in the two
models. In 32 cases separate errors strictly widen that interval.
The prediction that the wider ranges would cost at least one
.06 decision **failed**. The smaller intervals for zero can
only be judged against both reference tuples.

### How many pair checks are needed?

Keep the five constraints that each row can be completed
individually. [Eliminating the common coefficient](couple224.py)
gives at most ten further constraints on row pairs. Of 1,024
subsets, the unique smallest common choice preserving the closed
range at 41 at all 34 centers is mask 904. The four zero-based
row pairs are $(0,4)$, $(2,3)$, $(2,4)$ and $(3,4)$. At two
centers no pairs are needed, 22 need one, nine need two and
one needs three. This is a retrospective compression of the
extrema. The reduced test can change the feasible polygon,
the rivals and the strict boundaries. It does not establish
a reduction in readings.

The bound of four per center has a geometric explanation.
After eliminating 43, each constraint is a strip in the plane
of 37 and 41. Eliminating 37 makes each bound on 41 depend on
at most two strips. Preserve one tight lower and one tight upper
bound. These use at most four strips beyond the fixed ones.
There is no reason in this argument that the same four should
work at all 34 centers.

### The references change the interpretation

The [paired test](t224_observer.json) asks for both numerical
reference pairs, rejection of both nearby locations and a width
of at most .06 at 41. With 43 fixed to zero, the original
constant succeeded on six. A constant trained on the preceding
archive emitted 22 estimates and passed only one. The adaptive
choice emitted 34 and passed 19. Those 19 equal the
[per-packet optimum](t224_cutoff.json) for the two-weight
model. No choice of the common residual cutoff for the five rows
can satisfy all three criteria at any of the 15 other packets.

The adaptive midpoint at 41 was within .03 on all 34.
Its projected interval contained both reference values at 41 on
22, and the full pair was admitted on 19. These different
counts are consistent. A nearby midpoint can give a correct
answer from an interval that misses the comparison value.

The [triple forecast](t224_trials.json) adds a single unknown at
43. The [comparison](t224_third.json) accepted **both actual
triples on all 34**, rejected all rivals, kept the width at 41
within .06 and put every midpoint at 41 within .03 of both
references. This recovers all 15 cases beyond the two-variable
cutoff model. The original constant is unchanged. Giving each
equation its own completion can keep all 34 reference pairs as
well, but a separate completion provides no witness of one
shared physical weight.

### Necessary in the model, unresolved by the observer

Both strict endpoints at 43 were feasible in 30 cases. The
line segment between the two witnesses realizes every
intermediate value, allowing 37 and 41 to change. Packets
7, 13, 18 and 26 had only one strict endpoint. With the
reference pairs fixed, both reconstructions exclude zero at
43 in 28 cases. In **24 of 34** cases both statements hold
on the same packet. The full range at 43 is possible, yet
neither reference pair admits zero. The projection forgets
which two weights must accompany each choice.

The model's estimate at 43 passed .03 only three times.
Its interval midpoint passed on none of the 34. The median width
was four. All four [triple predictions](TRANSFER224.md) passed
on these supplied locations. This says nothing about using
the local fit to find a location from scratch or the global
catalogue gate.

[SharedProjection.lean](SharedProjection.lean) checks sign
normalization, the zero-slope condition, the single and paired
inequalities and the existence of a common completion given
extremizing rows. [SharedFreedom.lean](SharedFreedom.lean)
checks the segment argument. The [audit](third224.py) includes
344 scalar comparisons through FormalGen. Python verifies
the actual inputs and uses rational vertex enumeration,
elimination and optimality witnesses on each fixed endpoint.
The exact arithmetic applies to the stored rows. It does not
certify the numerical Maass estimates. See [replay](REPLAY224.md).

carrier: catalytic_tape
geometry: project one shared coefficient and compare conditional and marginal uncertainty
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh third224.py --check
hardware dependency: none
