# What can the Compass know if zero moves?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums

This experiment checks the earlier calibration decision and carries
a family of remaining answers. Freeze before running. The
[previous deadline](../calibration_drift/README.md) relied on a stable
reset. Here reset and task have unknown displacements R and D from the
original preparation. A local tray is an unknown permutation of all
residue commands. Its wiring is stable across both inputs and all
queries within the trial. It can change arbitrarily from training.
Only live detectors are included. The first term a is invertible on
each. The unshifted second term b and a stay fixed.

## Three targets

Score the original absolute rows for R and D, and the relative row for
D minus R. The earlier controller can still use reference, repair
and task queries. Run its Joint rule unchanged except for the source
of reset. Record its correct rows against both targets and the number
of anchors it replaces on unchanged command trays.

Test the following stronger observer. It can also repeat commands
on reset copies as in [pulse discovery](../blind_refinement/PULSES.md).
The observer should return the exact family of joint absolute rows,
factored by learned component, and a single relative row. No correct
answer or hidden arithmetic parameter enters the observer. The central
controller gets the learned Boolean model, the original reference bit
orientation and opaque local services. It can use the direction of the
learned implications to choose the longest cycle in each component.
A local service knows its tray size and the number of ordered levels,
and may use integer arithmetic on these counts. It receives only paid
binary outcomes from the two preparations. Replay all requests. Charge
one pulse per command, including the repeated prefix of each new word.
Prior setup and additional training are separate costs.

Find a full cycle by recurrence as before. Locate the reference hit
and task hit in coordinates of the same generator by trying positive
word lengths up to the tray size. Preserve a measurement of the old
unshifted hit in a generator before the change. In the new chart its
location may be any unit multiple of the old one. Keep **paired**
alternatives from the same choice of multiplier. Independent choices
for the two inputs might include impossible pairs.

## What would establish exactness?

Check necessity from the measured cycles. For sufficiency look for a
single unit on the common period, scaling all command effects and both
displacements about the old hit. That transformation must preserve
**all** detector responses, including on mixed widths that were never
queried. Show how arbitrary per-component choices combine. Verify
each component independently by enumerating all its units using the
hidden arithmetic after scoring. Construct alternative worlds for
selected claims. Also seek a sharp distinction between singles, pairs
and triples of pulses on small trays by permutation enumeration.

## Paired trials

Reconstruct the twelve primitive sums with fresh anonymous devices.
For source i starting at zero use seed 1581000 + 1000*i, preserving
the earlier command, polarity and calibration procedure. Run 32 cases
per device. Draw 16 pairs of uniform shifts over one common period
with replacement at seed offset 10, then 16 independent pairs of rich
exponent profiles as in the earlier sweep using offset 11. For every
pair compare these conditions.

* Stable reference at zero with fully reshuffled trays.
* Moving reference R with the original command trays.
* Moving reference R with fully reshuffled trays.

Use the same fresh permutations for the two reshuffled arms, sampled
sequentially at offset 12. The new observer receives no condition
label and allows the unrestricted family even in the controls.
Additionally compare a zero task and reference with their reflected
world about the hidden unshifted hit on each source.

Require exact relative rows and exact factored joint families on every
case under the allowed model. Record definite absolute bits, errors,
ambiguous rows, sizes of joint and marginal families, and costs. A
large family is a result. Do not grade it by choosing a convenient
representative. This makes no claim about external sensors or physics.

carrier: catalytic_tape
geometry: anonymous command cycles with a moving reference
tape-native loop: borrow, disturb, extract, restore, calibrate, probe, replay
repro: python3 -B experiment.py --check
hardware dependency: none
