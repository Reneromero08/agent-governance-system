# Four forecast purchases and a possible failure of the second probe

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates

[The protocol](BUY_PLAN241.md) was committed at 4d335de27.
[The cosine forecast](forecast241.json) is now available. There
are still no new gas readings. We keep the prediction of no failures
after buying probe 6 on the scorecard, even though we now have
reason to doubt it.

### Before the new angular calculation

We predict zero purchases on the 1,540 new triples. On the 59,136
mixed triples the diameter test leaves 32 possible purchases, the
six-cycle bound leaves 20, and the ideal midpoint test predicts
exactly four at **4000, 5574, 24269 and 25533**, using zero-based
indices. With x sorted and probe 7 still paired to the original y,
a simpler test uses the larger of the two neighboring x gaps. At
ideal point reports both gaps must be at most h+R. This predicts
the same four. It need not cover any other allowed errors or pilot
associations. These are public development data for any later changes
to the rules.

### A competing forecast from the new rectangles

Rows 2, 38 and 82 (triple 4000) have a maximum possible x spread
of .007656931878 across all three intervals. This is less than
Bob's .01415 x allowance. We predict that the measured x boxes
will each contain every one of the three reference intervals,
on 4000 and its conjugate 5574. The spread alone does not force
this for every error, so check the reports. If it happens all
six x orderings can keep the very same states, Alice assignments,
y readings and pilot associations. No extra list that stays with
these states and supplies no correspondence to the x reports can
then resolve the parity collision. Recheck all six assignments
with both probes. Count all remaining ties on the other two
predicted purchases separately.

If parity fails, compare the six-symbol x code, and the lowest-x
anchor in addition to parity. These are secondary repairs. Check
the number of additional symbols necessary at a fixed parity and
a fixed opposite input. Keep the true link out of the decision.
Test the structural explanation by giving the decoder the full
clean state of each y packet, while preserving the scalar error
allowance for x. Distinguish that observation model from any
channel that supplies an additional association to x.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify241.py --check
hardware dependency: none
