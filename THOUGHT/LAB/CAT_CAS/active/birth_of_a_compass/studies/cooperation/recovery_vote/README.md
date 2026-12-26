# A wrong reply can be checked before choosing the branch

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting

**Compass can now optimize this purchase at any finite fault budget.**
It can take a tree that tracks ordinary targets only on their honest
paths, then add the checks needed for recovery using the copies it
already bought. The tree's most dangerous mistake is committing to an
answer before it can afford to lose the alternatives.

## A concrete failure and its repair

An informative receiver has six copies. Two ordinary receivers have
five each. Any family can be the target, with a private bit to read.
Up to two answers can be inverted. The [earlier study](../peer_projection/README.md)
found an apparent solution at 16 copies with a fatal branch.

Suppose the first reply says the informative receiver is the target.
That reply could be the first error for an ordinary rival. If all five
remaining informative replies agree with the first private setting,
the informative target could still have two errors available. The
ordinary rival could have one. Settling just those three labels needs
six private questions at the rival, which has only five.

**Keep the same tree.** Before accepting that first reply, ask the
opposing rival whether it is the target.

* A no means the rival would already need two errors to explain the
  replies. Its four remaining private copies are enough.
* A yes costs every other candidate an error. Take the other branch
  of the original tree. If the informative target is true, the error
  spent on the membership reply pays for the reversal.

The controller repeats this check whenever another rival would be
left with too few copies. On one recorded path it reversed a decision
twice after a single physical error. Disabling reversal in the two-fault
example reproduced a shortage of one copy.

| Allowed faults | Original purchase | Exhaustive assignments on the lifted tree |
| ---: | ---: | ---: |
| 2 | 16 | 822 |
| 3 | 22 | 10,764 |
| 4 | 28 | 144,948 |

These are the original failing trees, including the old answers after
a false positive. Their questions and stock stayed fixed. The new
controller changes when to ask a private question and which branch
to follow.

## What is now exact

Given the calibrated support table, minimize the **total number of
installed single-use copies**. Each copy asks one binary question.
The answer must identify a family and its setting. All possible
wirings must give identical transcripts for a fixed target and
fault schedule.

An ordinary receiver always sees the same exterior letter when it
is not the target. Each ordinary target must also have a stable letter
at each informative receiver. Informative targets can have arbitrary
nonempty exterior supports at each other. They need no common origin.

In this model, the [projected game](../peer_projection/AUDIT.md#the-projected-game)
and the full physical game have **equal minimum purchases for all f**.
The lower direction follows from the earlier projection. The new
[controller](deploy.py) realizes every winning projected tree at its
own purchase. The [proof](AUDIT.md) shows why repeated reversals
cannot run through a peer's private stock.

The [search](purchase.py) can still be exponential. Calibration cost
and the number of questions on a particular path are separate from
the purchase.

## The cube experiment

Two ordinary targets occupy 000 and 111. Three observers each see a
binary coordinate. Each of the six directed signals between observers
can be 0, 1 or either, giving 729 panels. At two faults, five families
need at least five copies each to protect their private bits.

| Extra copies above that floor | Minimum stock | Panels |
| ---: | ---: | ---: |
| 0 | 25 | 2 |
| 1 | 26 | 48 |
| 2 | 27 | 336 |
| 3 | 28 | 343 |

Only two assignments need no extra copies. In one, the three pairs
of private settings lie on the disjoint cube edges (x,1,0), (0,x,1)
and (1,0,x). Reversing the fixed bits gives the other one. These
six vertices and the two ordinary corners fill the cube exactly.
The [classification](AUDIT.md#why-the-cube-counts-are-2-48-336-343)
also explains the higher prices.

## Follow-up

[Ambiguous peers](../ambiguous_peers/README.md) removes the fixed-letter
restriction. It also proves both directions down to a physical decision
plan. A rival with enough stock to settle later can still invalidate
the very next question, so the new controller resolves all live
opponents before committing to a branch.

## Evidence

* [Protocol](PROTOCOL.md) registered in `6335f4ec`.
* [Results](results.json) include 765 optimized plans. Replays used
  3,337,794 exhaustive and 5,316 sampled target and fault assignments,
  including the three control panels in the exhaustive total.
* [FormalGen](proof.json) verified 137 Lean declarations, including
  11 [new declarations](Recovery.lean). The new kernel proof constructs
  the adaptive checks through the point where the remaining stock
  covers a private decision. The executable optimizer, final decision
  algorithms and concrete table interpretation have separate
  [arguments and checks](AUDIT.md#scope-of-verification).

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: honest paths, paid disagreements and private reserves
tape-native loop: borrow, disturb, extract, restore, optimize, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
