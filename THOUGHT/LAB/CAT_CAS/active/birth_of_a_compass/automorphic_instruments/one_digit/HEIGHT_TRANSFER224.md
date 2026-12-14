# Can the Compass flag a misleading gas fit before the comparison?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh height_menu.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This supplements [TRANSFER224](TRANSFER224.md) without
changing it. I have seen the old [three-band comparison](TWO_HEIGHTS.md),
the coverage failure on 224–226, all forecast counts, the
five proposed midpoint interventions and the summary of the
local trial forecasts. All four blind wave lists are already
committed. The independent comparison waves, direct integrations
and reference weights for this band have not been generated.
No results here change a prior forecast or its grade.

### Which readings expose a conflict with accuracy?

Use the identical midpoint population, fixed earlier estimates,
ten last primes, two meshes, seven sites, strict 10 ppm limit,
inclusive .03 accuracy and $[-2,2]$ range of the historical test.
Report all admissions and abstentions. Use every midpoint
emission for this descriptive classification. Also report
eligible packets with valid guide radii separately. Do not
filter one population using the other's outcomes.

Predict that at least one product has a fit but no accurate fit,
that $50,100$ exposes strictly more of these cases than $5,100$
when given the independent accuracy interval, and that the
five nonzero imaginary arguments expose them all. These are
three separate predictions. They concern subsets of **known**
feasible products. A tie fails a strict comparison. No cases
leaves the last two tests untested. Enumerate all 128 site
menus and all 21 pairs. No substitution of a better pair.

### Can a warning be issued before disclosure?

Take the same stored midpoint [guide](REACH218.md) and the
original estimated last weight $x$. Require a certified passing
point at the smaller guide tolerances. Let $[l,h]$ be the
outward interval at the larger tolerances. Issue a warning
exactly when $h<x-.06$ or $l>x+.06$. Keep equality silent.
Commit the warnings before generating comparison waves.
Read no supplied trial locations, comparisons or labels.

The two premises are that the true gas targets lie in the
original guide disks, and that $x$ lies within .03 of all
reference values at its prime. Under those assumptions
[transfer and displacement](Reachable.lean) imply both that a
passing value exists and that no passing value can be within
.03 of every reference. Failure to warn has no interpretation.
The guide and $x$ share a fit. They are not independent.

Use primes through 157 for the primary warning study. Retain
163 separately as a control, given its known poor estimates.
Predict at least one correctly warned product through 157 on
an eligible midpoint packet with both premises verified.
Grade every warning by the independent interval results even
if its premises fail. Report false warnings, missed cases,
premise failures and all ten products of each emission.
Report the original submitted interventions separately.
A bad calibration can invalidate an implication's use even
when the predicted outcome happens to be right.

### Order and replay

After the registered disclosure and evaluation, run
`two_heights.py transfer`, `check_heights.py transfer`
and `height_menu.py transfer`, then grade the warnings.
Use the [same launcher](REPLAY222.md) throughout. These tests
do not constitute a new independent discovery of the wave
catalogue. The reproduction command below checks the historical
coverage calculation used to choose the fixed pairs.

carrier: catalytic_tape
geometry: test when one unknown weight can make all readings pass only by leaving the accuracy interval
tape-native loop: borrow and restore the sealed forecasts, issue conditional warnings and compare after disclosure
repro: bash ../compass_cpu.sh height_menu.py history --check
hardware dependency: none
