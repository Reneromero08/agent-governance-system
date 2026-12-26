# Can redundant readings preserve the old zero?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B swaps.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums

This calibration tests a recovery decision. At `ab08baa5` arbitrary
changes made the old origin unidentified. Keep R and D both unknown.
Add one prior. Each permutation is at distance at most s transpositions
from its own original command tray. All trays can change and an
individual command can take part in multiple swaps. Distances are
per tray. No extra trusted preparation is available after the change.

## Before measurement

On a complete tray of size m, use paid actions to learn the label map
in units of an arbitrary full-cycle command, before and after the
change. Probe a local sum by appending commands until a hit. A map
compatible with all the single, double and triple observations can
only change coordinates by multiplication by a unit. Compare every
such chart to the old chart using minimum transposition distance.
Keep every alignment inside the bound. Require a unique prediction
of the relevant logical levels for each of the two inputs. Never
break a tie by consulting the evaluator.

Test two measurement inventories. Essential retains only the original
learned irreducible readings. Full also allows all mixed ones. A
detector can vouch for a shorter cycle when its own positive answer
forces the shorter cycle's answer on the archived complete sweep.
The observer can keep that measured table. Do not pass the numerical
widths or the hidden shifts to the central controller.

For each learned chain's strongest level and each eligible witness,
find the minimum distance between coordinate systems that could
move the old zero off that level. A unit of the tray permutes its
labels. The two candidate alignments differ by this permutation,
so twice the allowed swap count must be strictly below that distance
to guarantee agreement. Choose the witness giving the greatest
tolerance, breaking ties by anonymous position. Share a witness
across chains when selected more than once. Track whether mixed
readings improve the worst guarantee. For a level which all units
fix, there is no distance restriction.

Independently seek an upper bound. Enumerate units on individual
maximal prime powers, lift one at a time to the common period and
calculate the maximum transposition distance over the allowed trays.
For a unit that moves the task off zero, split a shortest route from
the original wiring to its scaled copy in half on every tray. Use
the midpoint as one new wiring and undo the scale on it as the other.
They must give different absolute answers yet the same replies to
every finite pulse word. Report any gap between the guarantee and
this construction. Prove sharpness only where the two meet.

## Trials

Rewire the twelve sources with seeds 1681000 + 1000*i. Use uniform
random reset and task shifts on a common period with offset 10 and
random swaps with offset 11. For each inventory use four matched
pairs under zero swaps, one swap, and the guaranteed budget. Use
independent random distinct-label transpositions on each live tray,
with replacement between swaps. Also make matched worlds at one swap
beyond each computed guarantee if possible. Use the case with zero
task and a distinct reset at displacement one as the first world.
Test the controller with that larger stated budget as well. The
primary criterion is exact full rows on all guaranteed trials, a
verified obstruction just outside the budget and a comparison of
the two inventories. Report calibration, map acquisition and
deployment pulse counts. Acquisition cost matters even where an
identification result is exact.

carrier: catalytic_tape
geometry: anonymous command cycles with a moving reference
tape-native loop: borrow, disturb, extract, restore, calibrate, probe, replay
repro: python3 -B swaps.py --check
hardware dependency: none
