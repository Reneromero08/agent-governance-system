# Can two truncations expose a misleading fit?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail224.py transfer --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Neon proposed checking 139 against 157 and bounding the unseen
Euler factors. This is a supplement to the [registered transfer](TRANSFER224.md).
The 218–224 counts are known. I know the number of matches on
224–226, the coverage failure and the number of midpoint emissions.
Direct integration has started. I have not consulted any of the new
reference ratios or weight grades. The blind decisions stay sealed.
The following diagnostic uses seven comparison ratios on two meshes.
It does not change a purchase, grant the reader free queries or
constitute another independent discovery of the locations.

## Compare the same unknown

Use all nonabstaining midpoint packets in the retrospective set and
report 224–226 separately. Keep all original 10 ppm and .03 tests.
For a prime p, vary its weight continuously in [-2,2]. Compare the
set of passing weights at cutoff p with the set at 157. Hold the
other fitted coefficients fixed, including any newly included
ones. The principal comparison is p = 139. Also report all
tested primes from 109 through 151. Never compare two different
last coefficients as if they estimated one number.

For an initially feasible fit, count loss of feasibility at 157,
disjoint feasible sets, and joint witnesses separately. Call either
of the first two outcomes an alarm. Stratify by whether the short
set permits a value within .03 of every reference at p. Assess
the longer model alone separately. Intersecting with a short
model which has excluded all accurate answers cannot restore one.
I predict at least one misleading short fit will evade the alarm
in the pooled transfer comparison. An empty misleading class
leaves that prediction untested.

## Two controls

At every original endpoint through 163 repeat the short test with
all preceding fitted coefficients replaced by their numerical
comparison values, first and last reconstructions separately.
Retain the two wave meshes and the original accuracy criterion.
This uses hidden information only for diagnosis. It can test
whether fitted prefix errors were necessary for a failure on
these inputs. Agreement does not prove an infinite-tail cause.

Also bound the missing factors assuming Ramanujan as in
[Hartnoll and Yang](https://arxiv.org/html/2502.02661v1).
Use a separate conservative error disk for each normalized
ratio. Sum a positive majorant through 10000 and integrate
over all integers beyond it. Compare that allowance with a
uniform bound on the change caused by moving the target weight
across the *entire* box. I expect this disk rule to preserve
every possible weight whenever one 10 ppm fit exists, even
at the longer cutoff. Test this algebraically and check both
ends of the interval. The envelope controls only omitted
factors. A guarantee for the actual coefficient would also
require control of the prefix and reference errors.

carrier: catalytic_tape
geometry: compare feasible sets for one fixed weight across nested prime cutoffs
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh tail224.py transfer --check
hardware dependency: none
