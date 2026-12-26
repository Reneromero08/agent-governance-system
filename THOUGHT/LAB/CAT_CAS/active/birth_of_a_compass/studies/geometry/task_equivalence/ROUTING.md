# Ten replies on a task's minimum expanded bank

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer

The [fixed plan](README.md) asks all 93 to 108 observers. This
exploratory follow-up reuses the [address tree](../../cooperation/fault_depth/ADDRESS.md)
to give a working command in **at most ten binary replies** on the
same minimum expanded bank. One arbitrary reply may be wrong.

## Learning coordinates without the key

The address tree expects ordered pivots and named levels. The controller
sees anonymous symbols. Take one token from each of two different pivot
pairs. The set of columns separating them is exactly the set of pivots
with the same low bits as the two pivots up to their first differing bit.
All other pivots see the same divisibility level at both tokens.
These nested sets, together with singleton columns, recover a binary
hierarchy. [The alignment](retarget.py) assigns the larger child to the
even slots, then repeats the operation inside each child. Either order
works on a tie. The smaller anonymous family index goes first within
each quartet so the extra copy, when needed, is in the expected slot.

Swapping the two tokens at a pivot just swaps two private symbols.
A full pass over the measured matrix checks that each canonical level
has a unique local letter and vice versa on the observed support. The
unpaired pivot has one unobserved level, which never affects valid runs.
This recovers coordinates sufficient to use the template. Several
coordinate choices give identical measurements.

## How one edit works

Each quartet i can retain all four settings or designate any one of six
pairs with a witnessed common command. For full separation use the
original tree. For each of the 90 other choices, search that tree with
three available copies on each side. Track all four settings compatible
with a reply prefix under at most one inversion. At a question owned by
this quartet, try either pivot and every legal mask with the original
four low bits. Those low bits specify all answers outside this quartet.
At a question owned by another quartet, leave the question alone.

An earlier stop is allowed only where the original tree admitted this
quartet alone and the surviving local settings fit one output class.
Any prefix that could still be reached by a local setting must have
included the quartet in the original tree. The search counts used
copies even where the local settings have all been eliminated.

## Why the edits compose

[The verifier](route_audit.py) rebuilds the original prefix support from
honest and single-inversion walks. For each local choice it recomputes
disagreements from the entire prefix, checks every local stop, compares
each changed reply on all 58 exterior settings and checks path budgets.
It also checks the 15 unchanged choices and the unpaired family.
The [receipt](routes.json) covers 106 cases, 117,502 prefix checks,
816 changes and 47,328 exterior comparisons.

Fix a setting in group i. Up to the first stop, every question changed
by another group gives this setting the same expected bit it had under
the edit for i alone. Thus any observed prefix that tolerates one error
also occurs under the single edit for i. The original support at that
prefix includes i. An early stop by another group would require that
support to exclude i, a contradiction. Each family's copy usage is
determined by its own edit up to any earlier stop. These local checks
therefore cover all **7^15 = 4,747,561,509,943** combinations by
composition. The code checks the factors. The argument above connects
them. This part is outside the Lean proof.

Finally the controller can stop whenever all remaining tokens share
a tested success. That last step saved 224 clean replies on the panel.
[The driver](routing.py) checks every reached answer against its
training record and against the hidden task oracle.

## Measured cost

Across 6,944 clean trials on 112 tasks, reply count fell from 686,774
for the fixed plan to 55,105. Every one of 693,718 no-error or
single-copy-error assignments succeeded. There were 62,049 distinct
setting and path combinations, since a fault at an unused observer
has no effect. The first task of each tray count also ran through
the pulse model, totaling 3,872 paths with 35,504 honest readings
including controls and 3,438 inverted readings. All 150 tape loans
restored. Both the original and adapted policies used identical
training and installations.

The [next comparison](PLACEMENT.md) reduces the worst case to nine
on some placements. Each task may be easier than its class guarantee.
Run `python3 -B routing.py --check` here to reproduce the ten-reply run.

carrier: catalytic_tape
geometry: learned response partitions and common actions under one error
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B routing.py --check
hardware dependency: none
