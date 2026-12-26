# How much of the observer network does the Compass need to learn?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

**Two counts determine how many copies to install. They leave open how
many replies the Compass will need.** In one pair of panels the Compass
had 16 possible settings and exactly 26 copies to spend. The best
guarantees were seven and eight replies. The difference survived
arbitrary renaming, one bad reply, and replay in the pulse simulator.

The [earlier study](../../geometry/task_equivalence/PLACEMENT.md) used 31 fixed
families and varied the actions that would count as success. Here every
setting has to be recovered exactly. We vary which families exist and
hide their arrangement. The [protocol](PROTOCOL.md) was recorded in
`f372ab02`. A [second experiment](HOLDOUT_RESULTS.md) asks what happens
when observers cannot line up their calibration examples.
The [one-bit test and its limit](RELAY.md) show when a single shared
example prices both budgets and how repeated independent ambiguities
force more observations.

## The general law for installations

Each terminal family in a finite binary tree has two private settings.
It sees a different letter for each of those settings. Climb toward
the root. At every fork, everything on the other side gives it one more
letter. An installed copy of a family answers any one yes/no question
about its letter. Each copy can be used once per run. An adversary
can invert up to f replies. Calibration and routing are reliable.

Let n count families and c count forks whose two children are both
terminal families. These sibling pairs are disjoint. The exact minimum
number of copies is

$$
M(T,f) = n(2f+1)+c.
$$

* Every family needs at least 2f+1 copies because it alone can tell
  its private settings apart. More generally, give each surviving
  setting one plus its remaining error allowance. If both private
  settings are alive with values u and v, the family needs at least
  u+v-1 unused copies. An honest reply from another family can keep
  both alive. Spending a copy of this family can be met by a reply
  that reduces the total allowance by at most one.
* Sibling families need one more between them. Other families see
  their four settings identically. If both families are at the lower
  limit, answer each question from either family as the other family
  would. Both families can keep at least one possibility alive, or
  an individual lower limit is violated. An adaptive policy cannot
  escape this obstruction.
* A fixed list attains the bound. Without errors give each family one
  question and add one per sibling pair. Three questions can encode
  the four settings of a sibling pair and leave at least two answer
  patterns unused. Use spare patterns for the exterior of a branch
  when combining lists, maintaining distinct answers and two spares
  on every multi-family subtree. Then add f copies of a private
  indicator for each setting. Every two words now differ in at least
  2f+1 positions, sufficient to correct f inversions.

[Hierarchy.lean](Hierarchy.lean) proves both directions in
`Hierarchy.minimumStock` for every finite full binary tree and every
natural f. [FormalGen's record](proof.json) covers 26 declarations
checked by Lean 4.35.0, with dependencies limited to `propext`,
`Classical.choice` and `Quot.sound`. The theorem concerns this query
model. It assumes the tree and legal questions. Geometry inference,
optimal reply counts and the pulse implementation have separate
computational checks. [stock.py](stock.py) verifies the fixed lists
for f from 0 through 3 on all 2,278 original shapes. Their minimum
distances were 1, 3, 5 and 7 respectively.

## How we hid the geometry

The [pulse model](../fault_depth/README.md#what-can-a-peer-see) has 31
pivots p from 0 to 30. A retained pivot keeps both settings p and p+32.
On setting x, pivot p observes a private renaming of gcd(64, x-p).
Agreement in successive low bits gives a binary hierarchy. After
removing pivots, empty branches disappear and a fork with only one
remaining child carries no information. This leaves a reduced tree.

We calibrated the complete instrument once for 5,766 binary replies,
375,374 ordinary pulses and 1,044,914 composed pulses. Each panel
uses a restriction of this archive, with independent shuffles of
rows, columns and each local alphabet. [partitions.py](partitions.py)
uses the measured cells of equal letters. It checks that cells nest
or are disjoint, that every split has two children, that the two
singleton cells in each column identify a unique private pair, and
that the recovered tree predicts every partition. Absolute addresses
and suppressed levels are unobservable here.

[panels.py](panels.py) counts all 2,147,483,647 nonempty labeled
subsets. The weights at each n sum to the corresponding binomial
coefficient. One representative of each of 2,278 reduced shapes went
through the search. To see completeness, start with one shape at
height zero. At the next height take a leaf or any unordered pair
of previous shapes, allowing repetition. This gives 2,279 shapes
through height five. Only the perfect 32-leaf tree is excluded.
Embed any smaller tree in 32 slots and use child swaps to put one
unused slot at 31. In [census.json](census.json), a dot means a
family and a plus precedes two sorted subtrees.

## The price in replies with one error

With d binary replies each setting needs d+1 possible transcripts,
one clean and one for each location of an inversion. Shorter policies
can be padded for this counting argument. Thus 2n(d+1) must fit
within 2^d. On a minimum installation, **2,096 shapes reached this
bound and 182 needed one more reply**. Weighting by multiplicity,
256,021,447 labeled subsets needed the extra reply.

| Families | Shapes | Counting bound | Needed one more |
| ---: | ---: | ---: | ---: |
| 4 | 2 | 6 | 1 |
| 8 | 17 | 7 | 15 |
| 13 | 93 | 8 | 2 |
| 14 | 121 | 8 | 99 |
| 24 | 99 | 9 | 15 |
| 25 | 66 | 9 | 50 |

All other sizes attained the bound. At every size in the table
except four, some panels with equal n and c differed in depth. For
example, pulse panels 27 and 30 have eight families and two sibling
pairs. The full 31-family panel needs 108 installations and ten replies.

Four families show how geometry can obstruct a question. Six replies
require a 4/4 opening. A 5/3 split leaves one branch needing at least
5 times 6 plus 3 transcripts, more than its 32 slots. In the balanced
tree `++..+..`, a pivot sees the other quartet as a single letter.
A 4/4 split would keep its own quartet together and spend a copy
without resolving any of those four settings. On the branch where
they remain clean the quartet now has too few copies. The unbalanced
tree `+++....` can finish in six. Both were also tested by direct
enumeration without hierarchy pruning.

## What was checked

[policies.rs](policies.rs) searches for a legal policy on each inferred
shape. At a prefix with d replies left, F clean and S already contradicted
settings require F(d+1)+S transcript slots. Remaining copies must also
meet the local lower limits. A sibling pair's extra can be on either
side by symmetry. Swapping sibling subtrees together with their
remaining copies and allowances preserves the game.

* Positive evidence consists of a question tree compiled back into
  local letters. A separate arithmetic scorer checked all 5,593,864
  combinations across 83,306 setting occurrences including no fault
  and every faulty installed copy. There were 682,539 distinct paths.
  An error on an unused copy gives the clean path.
* [rejections.py](rejections.py) checks the exclusions at one reply
  less. For each legal split up to complement, some child must fail
  the volume or stock bound or already be excluded at smaller depth.
  A constant on live settings can be skipped by following its honest
  child. The verifier checked 44,376 loss records and 3,974,056
  remaining splits after pruning and deduplication. Raw trees and
  exclusions are regenerated and hashed on replay. An independent
  enumeration order gave identical optima.
* Fourteen panels also ran through the pulse simulator, including the
  matched cases at all five sizes. This covered 3,391 paths, 28,669
  honest readings including controls and 2,975 deliberate inversions.
  Extra registration took 2,992 ordinary pulses. All 2,359 tape loans
  were restored, with a separate 93-loan registration record.

## Replay

Run in this directory with the managed disk-backed Scratch environment,
NumPy, rustc, Lean 4.35.0 and the Lab's FormalGen setup.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B -m unittest -v test_panels
python3 -B holdout.py --check
python3 -B -m unittest -v test_holdout
```

carrier: catalytic_tape
geometry: partitions learned from paid letters and decision trees under one fault
tape-native loop: borrow, disturb, extract, restore, learn, plan, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
