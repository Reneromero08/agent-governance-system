# Can twelve local predictions be added?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B add188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a secondary test of the estimator. [190–192](RESTART.md)
already has its choices and single-coordinate replies. All refit
spans were locked in `afdbf99c`. The experiment below was devised
after inspecting [188–190](results.json) and before extracting
the twelve-digit replies on 190–192. The 190–192 catalogue exists,
so this study merits less weight than a fresh-band prediction.

For a coordinate $j$ and the requested digit $d_j$ the displacement
from the coarse center, in units of one coarse cell, is
$(2d_j-9)/20$. Multiply that displacement by the saved change in
the estimate of 47 across the width of the input cell. Sum the
twelve products to predict the change when every input is refined
at once. Keep the residual-triggered restart in effect for the
**actual** new fit. Compare with a zero-change prediction and
with the same perturbations computed at fixed spectral parameter.

Predict root mean squared error below .00005 at 47 for this
**change**, and less than each comparator. Include all rows.
Report restart decisions for baseline and revised inputs.
The first panel suggested this cutoff with exploratory error
.00000537. It retains its original fitting procedure and grades.
This diagnostic spends all twelve digits. The predicted change
targets the response of an estimator. A wrong fit can have a
well-predicted response.

carrier: catalytic_tape
geometry: sensitivity after estimating the spectral parameter
tape-native loop: borrow, restore, test the combined response to twelve digits
repro: python3 -B add188.py --check
hardware dependency: none
