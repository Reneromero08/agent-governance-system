# How much can one exact comparison buy?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

**The Compass still needs six questions on the 32-family panel
and ten on the 64-family panel.** Any pair of families can now be
tested. Each question may return its entire frequency, and the next
question may depend on the answer. On these two records, the worst
case costs exactly as much as a fixed list of one-bit partner checks.

| Frozen square pattern | Families | Initial answers | Installed copies at one fault | Any exact pair, minimum worst case |
| --- | ---: | ---: | ---: | ---: |
| Modulo 7 | 32 | 28 | 121 | 6 |
| Modulo 11 | 64 | 66 | 245 | 10 |

The goal is to identify the target family and its private setting.
With the same target and faults the entire deployment transcript must
be identical across the wirings still possible after calibration.
The table counts **extra reliable calibration questions**. The stock
and initial answers come from the [previous study](../probing_cycles/README.md).
The price holds for every fault allowance f with 2f+1 copies of each
low family and 2f+2 everywhere else.

## What kept the price from dropping

Suppose an observer sees the same letter for target A in one possible
wiring and target B in another. To hide the wiring it must handle that
letter consistently. A chain of these overlaps can force the same
answer across a whole group of targets. Different links can have
different witnesses. This works even if no single letter is shared
by the whole group.

The search followed a possible answer at each comparison. Even after
five or nine questions there was always a way to keep a cycle of
these overlaps alive. The decisive small case was easy to miss.
On one seven-index history, placing two pairs at a time left 504 of
5,040 labelings without a cycle. Putting three pairs together in one
eight-leaf block recovered **two possible cycles for every one of
the 504**. We checked the letters in actual address permutations
with independently renamed alphabets.

The upper bound is simpler. Ask about every designated partner
except one. A single bit says whether the two members are siblings. The
original controller then works for every answer string. No choice
of a later calibration question is needed.

## What was checked

| Check | 7 indices | 11 indices |
| --- | ---: | ---: |
| History shapes over all depths | 850 | 107,288 |
| Distinct choices after grouping equivalent successors | 3,191 | 949,531 |
| Graphs after accounting for diagonal checks, summed over depths | 493 | 81,491 |
| Layouts reconstructed independently for representative graphs | 1,935 | 170,205 |

The [census](census.json) is a finite computer-assisted argument.
The [tape replay](results.json) covers 72 anonymous charts, 2,176
deployment programs and 65,486,848 target and fault assignments.
[FormalGen](proof.json) verified 88 Lean declarations including five
new ones. [Exact.lower](Exact.lean) proves that a family of compatible
answers retaining the specified cycles rules out every cheaper
adaptive policy. The concrete tree search and its connection to those
hypotheses are checked outside Lean. See the [audit](AUDIT.md).

An [independent count](bounds.json) checks how many missing links
any order without a cycle would require. It settles all 3,583 graphs
at eleven, counting each depth separately, and 115 of 119 at seven.
A separate reachability check covers the last four, with the same
three-pair exception.

The two exact prices are specific to these synthetic panels, this
purchase and the identical-transcript requirement. They leave open
the cheapest average cost, noisy calibration and other geometries.
In particular, the observer may learn useful facts about the wiring
from an exact answer even when that answer fails to reduce the
worst-case question count.

The [capacity study](../../geometry/observer_capacity/README.md) changes the
panels and the purchase. It finds a different limit when every group
admits a split but one observer must supply all the distinctions.

## Reproduce

The [protocol](PROTOCOL.md) was committed as `ce6143c7`. Run here
with the Lab Python environment and the existing FormalGen toolchain.

```sh
python3 -B census.py --check
python3 -B experiment.py --check
python3 -B bounds.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: exact pair distances, compatible wirings and unavoidable disclosure
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
