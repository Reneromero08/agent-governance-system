# Testing one set of log magnitudes for all 38 primes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -I -S shared_log.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

### What is fixed before computing the simulated readings

This is a design and implementation test after the 224–226 reference
values were opened. The [standalone arithmetic](shared_log.py) selects
a sixth-order convolution of discrete uniform weights, length 10,560
per factor. Use the 31,678 nonnegative heights $2\pi j/132$,
$j=0,\ldots,31677$. Keep the normalizer at $5/2$. Place the
new numerator at real part $7/5$. Use a single set of readings for
every target on a given state and corruption. The reconstruction
receives the log magnitudes and the design alone.

Take all 34 admissions including those with quality flags. Use the
first eleven transmitted weights and the first numerical comparison
for each remaining prime through 163 as coefficients of a finite
product. Supply additional hidden factors at every prime from 167
through 211, alternating $+2,-2$ by index and packet. Every factor
must have coefficient in $[-2,2]$. Record all floating-point errors
against these chosen inputs. This product is a simulator. It does
not have to extend to a Maass form. There are no measured gas
values at this new set of heights in the previous experiment.

Keep the clean readings and four corruptions. Multiply the true
magnitude by $1/(1+\delta)$, where $\delta$ equals either sign
of 9.999 ppm times the sign of the cosine for prime 139 or 163.
Each corruption is shared by all 38 outputs. Also test a clean
short grid with width 1 in place of 80, retaining the same
spacing and order. Verify one independent evaluation of a
finite product at selected sites, exact normalization of the
convolution weights and the direct frequency response for
a near collision. Keep all misses.

I predict zero errors above .03 under all five full-grid settings
and at least one such error in the short control. These predictions
use the calculated bound. The first can catch implementation
errors. Neither can empirically validate the infinitely many omitted
factors in a genuine Maass state. The design does not feed into,
replace or regrade any earlier test.

carrier: catalytic_tape
geometry: a frequency grid shared across every requested coefficient
tape-native loop: construct a fixed input, forget the coefficients and project only the log magnitudes
repro: bash ../compass_cpu.sh -I -S shared_log.py
hardware dependency: none
