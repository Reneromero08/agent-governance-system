# Can the Compass test addition without a known zero?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset

This calibration carries a family of three logical rows. It is an
off-frame diagnostic for the [moving reference](../moving_reference/README.md)
at `eb422218`. Freeze this test before measurement. Use the same Full
inventory, old training, independent unknown permutations at most eight
swaps per tray, and anonymous paid binary probes. R and D are both
unknown. The extra input is now the result of a device operation

    X * Y = X + Y + c   (mod L)

with one unknown but fixed offset c. The common period L stays private.
Faithful means c is zero on every live width. The claim is conditional
on this law, stationary wiring, and repeatable preparation. No bound on
the magnitude of c and no access to a reliable zero at deployment.

## Observer and independent check

On each selected tray, find a current label hitting D and append one
more label to hit R * D. Prepend that second label to tests on R. This
should implement the replies of a preparation displaced by -c, with
one extra charged command per word. Reuse the earlier eight-swap tests,
retaining the coupling across R, D and the virtual input. A repeat of
an identical physical query within the trial can reuse its reply.
Replay both local and central purchases without the evaluator.

Return the exact set of logical triples and whether every member,
no member or only some members certify addition. Compare with
independent feasible unit maps at the maximal powers, intersect
projections from other widths and realize each surviving triple on
the entire panel. Verify a transformation that preserves all pulse
words and all expression trees using the same faulty addition. Check
all fully parenthesized terms through five leaves on matched worlds.
Count distinct answers about the operation separately from distinct
answers about the task.

## Conditions

Reconstruct all 144 disputed worlds of the previous run from the old
seeds. For each use c in {0, 32, H, H+32, 1}, where H = L/2. Compare
matched worlds with the transformed offset as well as testing each
offset separately. The earlier offset of 32 changes other widths. H
changes only width 64. Predict definite detection of 32, and an exact
ambiguity between 0 and H at the complementary wiring midpoint.
Check for the same limitation even with nested addition.

For each of twelve fresh devices at seeds 1881000 + 1000*i, draw four
uniform pairs from the common period with seed offset 10, four independent
eight-swap changes at offset 11 and four unrestricted offsets at offset
12. For each pair and change, test 0, 32, H and its unrestricted offset.
All 912 trials must have the correct complete family, with neither a
false certificate nor a false accusation. Preserve any failures.
Report ordinary probes, composed-input probes and setup separately.

## Follow-up

If a structural ambiguity survives, test a single bit from an independent
observer with its own unknown inputs, training and command changes.
Select it from earlier equations by the measured stability of its old
hit. Test the shared-offset assumption against deliberately discrepant
offsets. Freeze the peer rules separately before running them.

carrier: catalytic_tape
geometry: joint command cycles and a shifted addition law
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B experiment.py --check
hardware dependency: none
