# When does overlap cost an extra copy?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

**Four shared letters fit. Five can be too many.** On the 6 x 6
panel with one possible bad reply, even reciprocal uncertainty
between observers can be harmless. What matters is how many letters
must still be treated alike at the moment an observer is used.

Each observer sees one coordinate of 36 squares. The two observers
are also possible targets, each with two private settings, just like
every square. When one observer is the target, its signal at the
other belongs to a known set of letters. The true letter can vary
with the wiring. The controller must name the target and setting,
and keep the entire transcript identical across those wirings for
the same target and faults.

### Minimum installed copies with one fault

Rows give the number of possible signals from B at A. Columns give
the number from A at B. One copy answers a binary question once.

| B at A / A at B | 1 | 2 | 3 | 4 | 5 | 6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 116 | 116 | 116 | 116 | 116 | 116 |
| 2 | 116 | 116 | 116 | 116 | 116 | 116 |
| 3 | 116 | 116 | 116 | 116 | 116 | 116 |
| 4 | 116 | 116 | 116 | 116 | 116 | 116 |
| 5 | 116 | 116 | 116 | 116 | **117** | **117** |
| 6 | 116 | 116 | 116 | 116 | **117** | **117** |

The [earlier controller](../distributed_capacity/README.md) handled
the corners of this table. The new [planner](partial.py) can start
with whichever side has fewer tied letters. With four copies at A,
two negative membership answers rule out A as a target. The two
remaining bits at A can wait until B is settled. They can distinguish
four letters then. The other two letters can be handled earlier by
including them in the second membership question. The controller
handles false positive replies as well. [The audit](AUDIT.md)
explains why changing the question order cannot beat this cost.

### The same individual uncertainties can give different prices

Use three observers. At each, the other two can each produce three
letters. Every set includes the local baseline 0. The following
changes keep the number of families, supports per observer and
letters per support fixed.

| Two supports at each observer | Union size | Minimum at one fault |
| --- | ---: | ---: |
| {0,1,2} and {0,1,2} | 3 | 60 |
| {0,1,2} and {0,2,3} | 4 | 60 |
| {0,1,2} and {0,3,4} | 5 | **61** |

The overlap at 0 forces one answer across both sets while both other
observers remain possible. The third row blocks all three starting
choices. Moving the first policy to this last panel exposed a
wiring-dependent question in both shuffles. All correctly scheduled
policies passed every single fault.

### One missing target gives a global constraint

Take three coordinates with letters 0, 1, 2. Keep just six ordinary
peers, each differing from 000 in one place. At most one coordinate
can reuse its baseline code for a nonzero letter. For instance,
merging 0 with 1 on the first coordinate makes 100 read like 000.
If the second does the same, 010 would also read like 000.

The striking part is that the one-coordinate limit holds **even for
adaptive strategies with no fixed code**. Feed any controller the
baseline answer at every step. The resulting path ends at a single
family, even when no such input exists. The [Lean argument](Shared.lean)
shows how that single endpoint limits the savings on every axis.

In the clean three-letter test, keeping 000 costs 16 copies. Omitting
it costs 14. One saving is the removed peer's private copy. The other
is the opportunity to reuse one signal. All 4,096 support patterns
gave these prices. The extra saving need not exist for every alphabet
or fault budget.

### Evidence

The [protocol](PROTOCOL.md) was registered at `82148b37`. The
[run](results.json) covered 8,380 anonymous panels, 25,208 policies
with symbolic checks, 918,610 concrete target and fault assignments
and 535,167 independent small-game states. [FormalGen](proof.json)
verified 113 Lean declarations, including 27 new ones. The lower
bounds are conditional on the panel and minimum-price hypotheses.
The finite optimization and executable upper construction have
[separate checks](AUDIT.md#checks).

This result needs a common baseline at each coordinate, reliable
calibration, distinct tuples and all single-coordinate witnesses.
It covers panels containing the baseline tuple, and panels with
only the single-coordinate witnesses. It leaves open the case of
additional mixed tuples without the baseline. The [next study](../peer_projection/README.md)
solves that case at zero or one fault, drops the common-reference
assumption in its search and proves an all-budget rule for a family
of reciprocal squares. Planning time, calibration and actual
questions in a run are outside the purchase.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: unions of live supports, coordinate words and a common baseline
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
