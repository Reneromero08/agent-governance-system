# How far apart can observers be?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B drift.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset

This is a calibration of communication under a common discrepancy.
At `3d8ed385` the [one-bit audit](transfer.json) depended on identical
offsets modulo 64. Keep the exact primary families. Ask only on the 576
cases where the primary offset A is 0 or 32 modulo 64 and an ordinary
probe cannot separate the alternatives. Now suppose all auxiliary
observers share B = A + d with a fixed unknown integer d in [-r,r].
The absolute offsets, commands and operands are unavailable. Each peer
has one 64-command tray, unrelated unknown operands, arbitrary new
permutation and one binary reply per contact. Raw transcripts, timing
and costs remain private. The sender chooses contacts adaptively.
No absolute reference is available after training.

## Prediction to test

There are n = 2r+1 possible discrepancies. For a peer with old origin z
and any t, if z+t is nonzero modulo 32 there should be an odd unit taking
z+t to z+t+32 modulo 64. Look for two fully consistent worlds at
A = 0 and A = 32 with the same d = t. Choose peer operands and new labels
so that all peers except ones with z = -t modulo 32 see identical replies
to every possible experiment. Use the previously indistinguishable
primary worlds. If this works simultaneously as a family of hard
instances, **n distinct peer origins modulo 32** are necessary. A binary
decision tree of height h has at most 2^h-1 contact nodes. Each can
separate at most one required pair. Predict a tight worst-case depth
of ceil(log2(n+1)) for radii 0 through 15.

Try this constructive strategy. Order the remaining paired discrepancies
as a progression with step 2^j and use its first entry t as the next
pivot. Contact the peer calibrated to z = -t modulo 64. When B and t
agree modulo 32, report whether B = t or t+32. Otherwise distinguish the
two classes modulo 2^(j+1) relative to t. Keep previously split singleton
hypotheses together on the branch whose answer they already imply.
Check every leaf for all surviving hypotheses and compare worst depth
to the information bound. At r = 16 the cases A = 0, d = 16 and
A = 32, d = -16 give the same B. Exhibit a complete collision.

## Realization and controls

Count which residue classes are covered by the earlier 24 equations.
For the full test allow purpose-built instruments. Use the smallest
positive b in each required residue t modulo 64 for which 1+b=b+1
uses only the original 16-prime panel. This is an explicit extension
of the instrument set. At training, permit a known shift -t and verify
the origin through its single and double replies. Count this new
calibration. Rewire arbitrarily afterward. Use seeds 2181000 and up
in ascending t order for training. Use seeds 2182000 and 2182001 for
deployment operands and wiring. Check each public decision on raw
binary purchases. Send one bit back per contact. Charge all local
pulses separately.

Run every combination of A and d at every radius through 15 with at
least four independent wirings. Replay all 576 disputed primary records
at r = 15 across every d using the same primary evidence per record.
Require exact decisions and unique correct logical input rows throughout.
Check the worst case at every radius, all omitted-pivot counterexamples,
and the collision at 16. Report the behavior of the original one-bit
zero-origin check under the same deviations. Do not interpret an
exhaustive synthetic stress sweep as a fault prevalence estimate.

carrier: catalytic_tape
geometry: joint command cycles and a shifted addition law
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B drift.py --check
hardware dependency: none
