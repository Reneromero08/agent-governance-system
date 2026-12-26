# What separate observers lose when they forget the shared examples

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B holdout.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

In the [original apparatus](README.md), two descriptions predicted the
same optimal cost every time two panels shared a description. **Both
broke one level deeper.** Five pairs of panels even agreed on both
descriptions simultaneously while needing different numbers of replies.

## Frozen experiment

[HOLDOUT.md](HOLDOUT.md) at `e75953a1` records prior information,
including the pilot. [deeper.py](deeper.py) generated all 111,460
unordered binary shapes of height at most six with up to 25 terminal
families. The [priced sample](holdout.json) consists of all 1,324
through size 14 plus all 842 shapes at sizes 15 through 25 sharing
a frequency description with another shape. This includes 455 controls
from the original census. Coverage above size 14 is selective for the
two-split test. All frequency collisions in this domain were covered.

The labels came from a synthetic tree with up to eight letters per
instrument. Training was reliable. Each test resolved an exact setting
with at most one false binary reply at minimum stock. The search
saw only the hierarchy recovered from the calibrations. We expanded
the Rust input guard for one additional level. Stable label permutations
and reordered controller charts had to give the same optimum. The
simulation used the catalytic tape for the synthetic matrices. We make
no pulse claim for the added level.

| Description | Groups in 2,278 original shapes | Mixed there | Groups in 2,166 priced shapes | Mixed here | First failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two splits with branch counts | 1,596 | 0 | 856 | 22 | 14 families |
| Separate letter frequencies | 2,272 | 0 | 1,740 | 18 | 24 families |

A mixed group has more than one optimal worst-case reply count.

* [GEOM-02](../../../../../../HORMIGUA_MESSAGE_BOARD.md) suggested retaining
  two levels of splits from the root, with the number of families and
  sibling pairs below each branch at the cut. Eleven groups broke at
  size 14, six at 24 and five at 25. One size-14 example leaves two
  successive single families above a 12-family branch with five sibling
  pairs. All four shapes cost 47 installations. Three permit eight
  replies. The fourth needs nine.
* Sort each observer's letter counts and then sort those lists across
  observers. This forgets which settings correspond across columns.
  Fifteen groups broke at size 24 and three at 25. All 18 were pairs
  requiring nine versus ten replies. The first example has 48 settings,
  eight sibling pairs and 80 installed copies. Five size-24 pairs also
  match on the two-split description.

## A single shared example

This part is exploratory. Given two candidate shapes with matching
frequencies, specify source and recipient by their local count lists.
The source chooses either of the two settings only it recognizes
uniquely. Ask the other observer how large the letter class containing
that same setting is. Count a success only if the two sets of possible
answers are disjoint for all distinct choices of observers of those
types. This requires a reliable way to present a common setting.

In the first mixed pair the source counts are `1 1 2 2 2 16 24` and
the recipient counts are `1 1 2 2 4 6 8 24`. The answer is always
**8** for the nine-reply shape and **24** for the ten-reply shape.
Even a yes/no answer about membership in a largest class separates them.
The association of a particular size with a particular cost can reverse
in other panels.

[shared.py](shared.py) tested all 435 unordered pairs with equal
frequencies. A suitable single recipient distinguished 420, including
every one of the 18 pairs of different cost. The other 15 were tied in
cost. Asking every other observer about one common setting and sorting
the resulting pairs of profile and size separated all 435 comparisons.
A suitable experiment for each pair need not give a single procedure
for a larger group. Neither test measures the cost of finding or
transmitting that setting. These tests use the same matrices retrospectively.

## Checks

Two independent name assignments produced 4,332 policies with 1,176,952
clean or actually inverted paths. These cover 9,029,052 combinations of
setting, assignment and fault location including no fault. Faults on
unused copies preserve the clean run. The verifier checked 299,653 loss
records and 35,623,743 remaining split obligations. All 4,332 tape loans
were restored. The separate [tests](test_holdout.py) count shapes
independently, repeat the comparisons with new names, corrupt a link
while preserving every frequency, and reject a policy that works only
on clean readings.

```sh
python3 -B holdout.py --check
python3 -B -m unittest -v test_holdout
```

carrier: catalytic_tape
geometry: partitions learned from paid letters and decision trees under one fault
tape-native loop: borrow, disturb, extract, restore, learn, plan, verify and replay
repro: python3 -B holdout.py --check
hardware dependency: none
