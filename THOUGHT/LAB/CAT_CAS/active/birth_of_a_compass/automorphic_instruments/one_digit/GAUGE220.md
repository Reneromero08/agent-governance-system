# Can two bounded prime weights select a nearby location on earlier bands?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gauge220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

### Registration for a historical transfer

I saw the outcome of [the bounded fits](t220_normal.json) on 220–222
using previously fitted locations. The absolute error separated those
locations from probes displaced by at least 0.0001 when 37 and 41
could vary. The relative error separated them within each packet but
overlapped between packets. I have also seen earlier results for the six
catalogues below. This is an archival check. Fresh data will be needed.

Use all admissions in the six existing bands from 208 through 220
without exclusions, even if an earlier prediction failed. Give the
scoring function only eleven rounded weights and one proposed
spectral parameter at a time. For each packet evaluate the first
catalogue location and offsets of both signs by 0.0001, 0.00001
and 0.000001. The evaluator supplies those alternatives. They are
deliberately local. The rule cannot use their order, midpoint or
distances to one another. Verify that the second catalogue estimate
is closer to the center than to the nearest alternative. Retain
any violations.

Use the original 512-term Dirichlet truncation, the five distinct
reflections at spacing .02, bandwidth equal to the band's upper
end plus 30 and eight samples per unit. Keep the original sample
sum with endpoint half weights. The absolute threshold applies only
to this amplitude convention. Fit the smallest maximum absolute
residual with coefficients in $[-2,2]$. Compare 37 alone, 41 alone,
37 with 41, 37 with 43, and all three. Use the same control columns
and retain primal and dual witnesses for every score. At each spacing
record strict wins over both neighbors, ties, failures, and the
separate result for error divided by the maximum absolute signal at
each location. Also check the maximum of the independent one-row
bounds. At the center compare every fitted coefficient to both
catalogue estimates at tolerance .03. This last comparison is separate
from the location score. If an optimum is nonunique, use the fixed
solver's returned witness.

I expect 37 with 41 to win on all 203 packets at 0.0001 by both
absolute and relative error. I predict strictly fewer absolute wins
for each one-column control and 37 with 43. I expect the absolute
rule **accept below 0.000005** to accept every center and reject
all 406 neighbors at 0.0001. A tie at the boundary is a rejection.
I predict at least one loss or tie for the pair at 0.000001 and
at least one inaccurate fitted 41 at the center. Keep all failures
and the full table even if the threshold fails. Do not revise the
live [primary score](TRANSFER220.md) or its disclosures.

carrier: catalytic_tape
geometry: within-packet ordering and a shared absolute threshold for an affine image of the allowed weights
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh gauge220.py --check
hardware dependency: none
