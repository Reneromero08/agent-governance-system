# Study 255. Can the observer choose its sampling interval at an unfamiliar split prime?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh selector255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

## Freeze before rendering

Target the pair at 7+2i and its conjugate, norm 53. The first
weight is aligned with the larger member of the norm-five pair.
Use the same 76 numerical levels, split 43 and 33, radius 68,
angular order 64, real part 4 and the .03 inclusive threshold per
weight. There is no new spectral band. The unknown common gain
is removed after the error. Prior targets 13 through 41 informed
this design. No reference at 53 has been read.

**Primary prediction.** The selected grid with the margin policy
will recover both weights at .03 on all 76 levels for every
permitted pilot and subsequent error. A single reachable breaking
input refutes this. An unresolved enclosure or refusal cannot pass.
Report the minimum depth, or a bracket, at each level for the
fixed reader. A sufficient depth needs a full cube enclosure.
A necessary depth needs a failing input at a cheaper tier.

## What has already been seen

Synthetic exploration showed that step .5 can suppress a fitted
frequency at the expense of amplification above the fitted range.
A peak-aligned step of 2π/log 53 puts the target on alternating
extrema, but can alias other frequencies into required anchors.
The [survey](spacing255.json) compares seven spacings and four Kaiser
parameters by summing four noise widths plus twice the modeled
absolute leakage and 64 times the largest synthetic outside response
per row. Frequencies beyond the 154 fitted ratios are tested on
a mesh through 8,192 plus the exact first reflected frequencies.
The [correction](design255.json) excludes the 53 fixed point
from the outside test. It changes the best edge taper from 8 to 16.
Both surveys select π/log 53 and taper 12. The revised grid
must fit a .002 proxy limit per undamped line or decline the study.
The proxy is a design heuristic. It does not bound the actual tail.

## Trials

Keep 1,535 log readings per packet on every arm, changing only the
time spacing and the projection. Count the larger spans explicitly.
Recompute the old half-step packet to the tick. Compare the selected
instrument with the original half-step [Study 254 guard](guard254.py)
and the corrected peak-aligned edge, even though both fail the
proxy. These are separate observers. No control readings enter
the primary estimate. The full edge and selected grids overlap
on 768 sites, but no shared cost reduction is assumed.

One anonymous centered pilot comes with a 9.5 ppm additive cap on
each raw log reading. The forecast process sees the grid type,
no labels, seed, clean tape, answer, orientation or stress class.
Tier zero means reuse that exact pilot. Depth b in 1 through 11
buys one fresh packet with error cap divided by 2^b, costing 1,535b
extra bits. Include abstentions and charge their pilot. Report four
bits per level if transmitting each depth or refusal at fixed width.
Use separate SHAKE256 random and four signed moment/sum stress trials.
All arms share random signs by index. Preserve the gain shift and
byte restoration check. Seal the prices in Git before drawing the
fresh packets, and seal the predicted weights before the companion.

Price with the coupled slope and nonlinear remainder at the pilot.
Use a .026 margin threshold, reserving .004 for model error,
rounded up from the worst repaired error at 41. This is an
empirical forecast. Retain .030 raw, .018 transported and the
zero-price switch as controls. Independently test every paid
decision, the clean bias, both cube bounds, realized error, the
reversed and cyclically shifted predictions, and all-pilot envelopes.
At zero reprice the actual breaking packet. At positive depths
charge the same pilot and exhibit the failing fresh error.
Count samples, precision, and excess over the fixed-filter floor.

## Independent grading and separate theorem

After both seals, run even-sector cosine inversion at 192-bit
precision with (2,1), (4,3), (7,2), aligned (12,11) and crossed
(16,3). Require the sum identity, overlap of both products, and
overlap with previous anchor intervals. Keep original boxes if
refining. The conclusion is conditional on this numerical model.

Separately test whether the target-only error lower bound can
actually be attained by a positive combination of peak observations
in the finite cosine model. Distinguish granted anchors from measured
ones. Do not use a reduced model to certify numerical waves.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh selector255.py --check
hardware dependency: none
