# Which part of the refit matters to the dense wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh primary222.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The main result is fixed. I have seen one fourth-root miss,
three dense gas misses, one rounding fault, and small corrected
guide errors on the 36 admissions. The original reader feeds
the dense wave its eleven **rounded** inputs and the location
from the earlier fit. Its guide instead uses the updated location
and coefficients. A direct comparison between these outputs also
changes the sampling and the folding correction.

### Diagnostic after the failures

Use the same [dense reconstruction](forecast198.py) throughout.
Cross two choices of location with three coefficient vectors,
all from the frozen forecasts. Compare the earlier location
and the updated guide location. At each, use the transmitted
eleven, the refitted eleven and the refitted fifteen through
47. The extra four are estimates. No catalogue weights or
locations enter. Use the unclipped fits, keep every fault
and restore no primary credit.

Reproduce the original wave bit for bit in the first arm.
For each of the six lists, generate the triples, repeat the
same reciprocal match at .03, then isolate and check the
fourth with the original count audit. Check at .001 against
both meshes and at strictly less than 10 ppm on the seven
gas sites. Report worst errors, per-packet failures, successful
identities, node counts and joint successes before and after
the existing cell, fit, reference and through-157 requirements.

I suspect the updated location and refitted first eleven
together fix the dense and fourth misses, with little further
gain from explicitly including 37 through 47 in this wave.
An improvement on this panel is exploratory. A future blind
test must freeze its chosen version and control. No changes
to the gas product decisions or the local trial study.

carrier: catalytic_tape
geometry: hold the reconstruction grid fixed while separating location and coefficient changes
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh primary222.py grade --check
hardware dependency: none
