# When the location of two observers costs a reply

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer

**The 95-observer case depends on placement.** In the same anonymous
calibration, family 22 is the single family with no partner. Consider
two [matched tasks](matched.py), each with 62 settings, 49 distinct
commands and exactly one working command per setting. Each needs two
new copies. The pairs of expanded families look equally similar to
each other.

| Expanded families | Mutual overlap | Overlaps with family 22 | Sum | Necessary and sufficient worst replies |
| --- | ---: | ---: | ---: | ---: |
| 0 and 6 | 2 | 2 and 3 | 5 | 9 |
| 0 and 2 | 2 | 2 and 4 | 6 | 10 |

These numbers name anonymous columns in this run. The rule is
invariant under shuffling. Family 22 can be found by counting its six
distinct letters, where every other family has seven.

## Exact scope

Fix the set H of [hard quartets](README.md#the-exact-installation-rule).
A hard quartet has four pairwise disjoint menus. The observer starts
with three installed copies per family, adds the minimum of one per
hard quartet and tolerates one arbitrary wrong reply. Each observer
answers at most once. For each task allow its own deterministic strategy.
The table gives the **largest optimal depth across tasks with that H**.
The constructions give a uniform guarantee for every task in a row.
The lower bounds use particular tasks attaining it.

| Hard quartets | Installed | Condition | Worst replies | Number of placements |
| ---: | ---: | --- | ---: | ---: |
| 0 | 93 | Any | 9 | 1 |
| 1 | 94 | Any | 9 | 15 |
| 2 | 95 | Overlap sum at most 5 | 9 | 60 |
| 2 | 95 | Overlap sum at least 6 | 10 | 45 |
| 3 to 15 | 96 to 108 | Any | 10 | 32,647 |

Here a placement specifies the quartets. Either member can receive
the extra copy by exchanging the two pivots within its quartet and
renaming their symbols. A task with a universal command takes zero
replies once that command is known. Nothing in this table makes nine
necessary for every individual task.

## An observable in anonymous letters

The GEOM-01 suggestion on Hormigua's board was to compare partition
projectors. Given a column p, put Pp[x,y] equal to the reciprocal of
the size of the shared letter class when tokens x,y agree at p, and
zero otherwise. Score two columns by the sum of products of matching
entries in their matrices. This is the Frobenius inner product.
[Two computations](profile_audit.py) use joint letter counts and
[direct matrix entries](matched.py) respectively, with exact fractions.

The mutual score 6 identifies the 15 paired families. For different
quartets, the score between their representatives leaves exactly the
same proportion of nine-reply placements at every value.

| Mutual score | Nine | Ten | Fraction at nine |
| ---: | ---: | ---: | ---: |
| 2 | 32 | 24 | 4/7 |
| 3 | 16 | 12 | 4/7 |
| 4 | 8 | 6 | 4/7 |
| 5 | 4 | 3 | 4/7 |

For the predictive score, compare each expanded family with the
unpaired family and add those two overlaps. The counts at sums 4,
5, 6, 7, 8 and 9 are respectively 28, 32, 22, 16, 5 and 2.
The first two counts give all 60 nine-reply placements.

Why does this work? For distinct canonical pivots p,q, let j be the
number of trailing zero bits of their difference. There are j common
exterior classes before the first differing bit. Each contributes one
to the inner product. At that bit there are two nonempty branches.
On each one a single class of one partition is subdivided by the
other. Summing the contributions of the subdivisions gives another
one on each branch. Thus the score is **2+j**, independent of class
sizes. The unpaired family is pivot 15. An even quartet scores 2,
a quartet congruent to 1 modulo 4 scores 3, and the rest score 4 or 5.
The sum is at most 5 precisely when at least one quartet is even
and neither is congruent to 3 modulo 4.

This explanation was developed after the initial tree search. The
matched tasks are finite controls constructed to check the rule.
The exercise uses the same synthetic geometry throughout.

## How to attain the bounds

[Ten replies](ROUTING.md) always suffice. To do better, choose exactly
one witnessed pair in every non-hard quartet. Count the decisions
separately even when two decisions happen to share a command.
There are 47+h classes, with h the size of H.

For a quartet with three classes, designate one class for each pivot.
If the tied pair spans the pivots, each can single out its remaining
private setting. If the tied pair belongs to one pivot, that pivot can
single out the tied class and its partner can single out one of the
other settings. Each pivot can now ask whether the class is its
designated one, independently setting the exterior bits. Hard quartets
retain their four labels and the two private settings per pivot.
The unpaired family retains both labels.

[The search](nine.py) orders the binary subtrees of H while fixing
the unpaired family. It produced nine trees covering one empty shape,
four single additions and four shapes with two additions.
[Translation](quotient.py) uses the learned hierarchy and the selected
pair in each quartet. The [checker](profile_audit.py) verifies that
each reordering preserves all exterior levels. It checks every node
against its inventory and every local pair choice against its expected
decision. The low four bits are invariant for other quartets, so the
local choices combine independently. There were 7,741 prefix checks
and 30,180 replays including unused flip positions. All 76 placements
also passed a separate test on shuffled charts with mixed pair choices.

## Why fewer replies cannot always work

Use a distinct command at each setting except for one shared command
**across** the two families of each non-hard quartet. Every setting
has one command. This realizes 47+h labels, and both settings at any
single pivot require different commands. Choose one representative of
each label. In a binary tree with d replies left, each clean label
requires d+1 possible transcripts and a label that already used its
error requires one. Pad early stops to length d. An error at any
position differs from all other schedules at its first changed bit.
Distinct labels require disjoint transcripts, as in the
[address bound](../../cooperation/fault_depth/ADDRESS.md).

* Eight replies cannot hold 47 labels because 47 times 9 exceeds 256.
* With at least 51 labels, one child of the first question has at least
  26 clean labels. Even on 51 representatives it needs at least
  26 times 9 plus 25, or 259 transcripts. Eight remaining replies give
  only 256. This rules out nine for h at least four.
* For 49 and 50 labels a count alone leaves room. The [relaxation](exclusion.py)
  allows unlimited copies after the first move. A question may divide
  the labels in one group arbitrarily. It must give one common answer
  within each of the four exterior branches met on the way to that
  group. Every original predicate satisfies those restrictions.

For 49 labels the first question must split the focused group in the
adversarial task. A constant answer within the group would keep it
entirely clean on one branch. Spending one of three copies leaves too
few to distinguish the two settings at that pivot. Spending the fourth
copy in a hard quartet leaves the original impossible stock there.
[FirstMove.lean](FirstMove.lean) proves this step for general f under
the stated local stock and incompatible same-pivot menus. It also proves
that two differing answers can be witnessed on different labels.
Choose those representatives after seeing the first question.
Six placements, represented by (1,5) and (1,9), become feasible in
the relaxation if this first restriction is removed. For 50 labels even
an unrestricted first move fails.

For each group retain counts of clean and spent labels. If the honest
zero subset contains x clean and y spent out of F and S, the zero child
gets x clean and y+F-x spent. The one child gets F-x clean and S-y+x
spent. Exchanging isomorphic branches preserves the game. The search
combines possible moves recursively, merging identical states.
Failure is certified only when **every** allowed question has a child
that exceeds capacity or has a previously certified smaller-depth
failure. [The independent check](profile_audit.py) enumerates the
focused group, all 16 exterior bit patterns and every allowed local
split from the stored rows. It uses depth-first leaf order and the
highest differing bit to find the exterior branches.

The [certificate](frontier.json) has 516 rows and 535,056 question
checks. Its roots cover 45 two-addition placements and all 455
three-addition placements. The first-move restriction, the earlier
installation result and the [three new declarations](opening.json)
have Lean kernel checks. The disproof table, nine-reply witnesses,
overlap calculation and composition arguments use executable checks
and the reasoning above. The full placement theorem has no Lean
certificate yet.

## Deployment

On the 112 original tasks, the new policy reduced the maximum from
ten to nine on 44 tasks. All 693,718 assignments succeeded. The clean
total moved from 55,105 to 55,032 replies over 6,944 trials, a small
average gain. The four original 95-observer tasks all had sums above
five. [The matched panel](matched.py) supplies the missing comparison.
It uses synthetic singleton command menus and the same paid sensor
matrix. It tested all 105 placements with 214,207 binary training
queries and 624,960 successful fault assignments. Both the upper
construction and the lower bound apply to those specific menus.

The [driver](frontier.py) also exercised nine original and two matched
tasks through the pulse model. It replayed 6,094 paths, with 54,892
honest readings including controls and 5,412 actual inversions.
The 261 tape loans in this follow-up restored exactly. Off-path faults
reuse the clean path. The counts describe exhaustive cases within each
panel. Multiple assignments can share a transcript.

Run the [reproduction commands](README.md#verification-and-limits)
from this directory.

carrier: catalytic_tape
geometry: learned response partitions and common actions under one error
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B frontier.py --check
hardware dependency: none
