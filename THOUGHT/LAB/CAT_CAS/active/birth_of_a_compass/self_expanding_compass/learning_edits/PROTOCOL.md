# Can the Compass learn how to edit an instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals

Start from the [joint reader](../joint_invention/REPORT.md) at
6aa09ee0. That study found a useful sensor. Random initialization
and the same local search often sufficed. Here the intervention is a
change to **the procedure that proposes the next edit** on a new
installation. The primary comparison restores the previous selector
inside the new reader while keeping every other input the same.

Follow [recursive boundary expansion](../RECURSIVE_BOUNDARY_EXPANSION.md).
Freeze this protocol, the implementation, the truth test and proof
before the first training run. No change between rounds. Reopen each
packet to start the next round. Train all three before opening the
independent evaluation streams. A development failure keeps the old
reader, records a failed attempt and breaks the chain of three.
No reroll or retuning. The fourth family is reserved for independent
design. These three populations share a mathematical substrate.

## Family of possible worlds

Two old four-bit frames give 256 pairs. A third binary phase t may
now be aligned with them. For any public installation the unknown
law is an index j and an independent sign s from {−1,+1}. There is
also a flat null. For a balanced integer matrix A_j, the number of
rows at (x,y,t) is 4 + s t A_j(x,y), with t also in {−1,+1}. The
null has four of each. Every world contains 2,048 rows. Every marginal
on any two variables is identical, including all Boolean paired
measurements offered by the previous reader. Check this before any
activation. Old independent resampling cannot recover the alignment.

The supplied operations address a sign table with the old pair
and can multiply by a tapped reference bit. The controller constructs
the coupling when old outputs collide. A legal instrument has three
256-bit tables. It measures one sum per table on the same law. For
each reading borrow an arbitrary bit, disturb it, read relative
phase, uncompute and clear the meter. No individual row is visible.
The result for a coupled table F is 2s times the dot product of F
and A_j. An instrument must distinguish **every** signed law and
the flat control before release. Individual success on a few inputs
cannot qualify a program. A supplied reference tap and a fixed
interpreter limit this access claim.

Generate each A by taking an 8-by-8 tile and tiling it with alternating
signs in a 2-by-2 arrangement. Independently permute rows and columns.
Entries of the small tile have fair independent signs. Round 1 uses
140 dense unit-amplitude alternatives. Round 2 has 200 alternatives
with amplitudes 0 and 1 at probabilities .52 and .48. Round 3 has
650 alternatives with amplitudes 0, 1, 3 and 4 at probabilities .82,
.02, .10 and .06. Redraw zero or duplicate unsigned alternatives.
Use only challenges where the shared initial triple still confuses
at least two laws, even after coupling. Also reserve easy controls
for which a complete triple must cause no edits.

Development probes on separate random starts found a useful range
at these widths. With 16 edits, a hand-written pair scorer solved
32/36 dense, 33/36 punctured and 24/24 mixed examples. A scorer
restricted to move sizes seen in preceding populations solved 16/36
punctured and 5/24 mixed. Those probes used seeds starting at 264199,
included easier and harder widths and inform the chosen conditions.
They are excluded from training and testing.

## What the controller can learn

Start with the same reopened native tables on both sides. Give both
an identical sequence of 16 candidate single-bit flips per step,
for 16 steps. Each side has the same residual family and permitted
observations at the start. A flip changes only one of the three
readings. A generic representation records pairs of signed predictions
that agree elsewhere. For each potential edit, count the pairs by
absolute separation, size of the change and direction. Ignore pairs
too far apart for a single flip to create a tie. Use the same feature
computation and one full trial per step for both readers. Keep the
old improvement rule and allow one third of ties with shared coins.

The learner starts with no preferences. It may learn a sparse signed
voting program from the difference in actual collision counts between
its proposed and existing instruments. Its training target is its own
feedback. Do not supply the comparator's formula, optimal actions,
deployment signs or hidden indices to the learner. Let it choose which
terms to add, how many and whether to retain them, measuring each
candidate program on separate development installations. Require a
strict improvement in completed instruments there. Reopen the new
program from EIGEN_BUDDY, preserving the old phase responses, the
previous instrument bits and all earlier edit programs. Include
rejected changes and the witness for the next failure.

## What earns a result

Use independent deterministic streams starting at 83100000 plus
100000 times the round number. Offsets 0, 10000, 20000 and 30000 are
training (48), selection (32), transfer (128) and easy controls (8).
No holdout information feeds a subsequent update. One installation
is one paired unit. Include every exhausted and unresolved attempt.
Save new instruments before selecting the follow-up inputs. After
restart require two separately chosen hidden laws with fresh signed
decks and a flat control, all correct, with perfect restoration. The
independent scorer checks every signed alternative, the replayed
history and the target labels. Reopen all prior policies in the
final packet and test the original historical capabilities.

At 4, 8, 12 and 16 edits report the number of cold verified discoveries.
Primary outcome at 16 is a minimum 10 percentage point gain over the
immediate predecessor with a paired 95% bootstrap lower endpoint
above zero (10,000 draws). Also compare with an untrained selector,
a scratch reader, the earlier low-margin search, a direct count of
ties, and a reader that can try every proposal exactly. Charge the
last arm for all its extra attempts. Run a reset that relearns from
current experience alone. Compare gains to it separately. Never
attribute a gain to the neural architecture when a simple comparator
ties or wins. Both primary arms must receive the identical packet,
including its evidence and representation. Restrict only which
procedure is applied. Count candidate evaluations, feature work,
failed trials, retained bits, training, independent verification,
replay and physical acquisitions separately. A matched opportunity
budget does not imply equal wall time.

carrier: catalytic_tape
geometry: partitions of signed three-variable laws and how edits change their collisions
tape-native loop: borrow, align, measure, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
