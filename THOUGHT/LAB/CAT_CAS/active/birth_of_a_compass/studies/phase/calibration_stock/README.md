# What an extra calibration answer buys

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

**The Compass can trade a reliable question for a copy.** On the
original eight-family tree it can keep every surviving wiring hidden
through deployment using one more copy in the worst case, provided it
can relocate an existing copy. If placements are fixed it needs two
more. The [previous study](../../cooperation/wiring_invariance/README.md) supplied
the alternative of asking one extra question on 16 of 315 wirings.

A larger example exposes a limit of pairwise geometry. With 16 families
the Compass can act correctly even as the wiring changes, yet need
another copy to keep the transcript identical. One reliable question
removes that cost **without changing which pairs are distinguishable**.

## The registered eight-family test

A perfect tree has eight named families, two private settings each and
315 possible wirings. Local letters have counts 1, 1, 2, 4 and 8. Each
family can tell its private letters apart. A calibration answer tests
the size of the letter one named family produces at another. During
deployment each purchased copy can answer one binary question about
its own letter. The goal is to name the family and its private setting.

* **Reliable recovery under switching** allows any surviving wiring on
  each reply. The target and purchased copies stay fixed.
* **Identical transcripts** require correct recovery and the same
  questions, replies and stopping time for the same target and fault
  assignment across all surviving fixed wirings. This suffices for
  switching. It protects the ambiguity left by calibration. The target
  itself may be apparent to anyone reading the transcript.

Both requirements have the same minimum inventory here. Calibration
and purchases are charged in the worst case. The plans below use the
first budget in each interval.

| Reliable answers available | Copies with no faults | Copies with one fault | Calibration leaves | Wirings still ambiguous |
| --- | ---: | ---: | ---: | ---: |
| 0 to 2 | 15 | 31 | 1 | 315 |
| 3 to 5 | 14 | 30 | 6 | 315 |
| 6 to 8 | 13 | 29 | 50 | 315 |
| 9 or more | 12 | 28 | 208 | 214 |

With allowance f and calibration limit k, the exact inventory is

$$
16f + 15 - \min(3,\lfloor k/3\rfloor).
$$

At six answers the **29-copy** controller recovered the target in all
151,200 fixed-wiring assignments, including unused faults, and all
24,000 paths under switching. Every endpoint retained three to nine
wirings. The two counts use different denominators. Each switching
path is counted once per endpoint, target and named fault, regardless
of how many wiring histories produce it.

These plans minimize copies. They can spend eight replies without
faults and 24 with a one-fault allowance. The earlier ten-reply policy
at nine calibration answers remains faster. The nine-answer row here
reuses the selective calibration tree so the comparison preserves its
214 ambiguous wirings.

### Retain the original eight-answer calibration tree

On 198 of the original 203 endpoints the earlier 28-copy placement
works with a new policy. On the other five, the table below
counts the additional copies after allowing for relocations.

| Remaining wiring IDs | Fixed placement | With relocation |
| --- | --- | --- |
| 51, 264 | Add at 1 and 5 | Move 3 to 1, add at 5 |
| 103, 106, 148, 151 | Add at 2 and 5 | Move 6 to 2, add at 5 |
| 104, 107, 149, 152 | Add at 2 and 5 | Move 6 to 2, add at 5 |
| 124, 133, 286 | Add at 2 | Add at 2 |
| 134, 242, 287 | Add at 2 | Add at 2 |

Family numbers start at zero. The table gives alternative purchases
after calibration. All original assignments were recovered from the
previous controller and checked against its program hash.

## The exact rule for eight families

Take any nonempty set of possible wirings, even one no calibration
tree would ever produce. For each pair of families ask if some third
observer sees **disjoint sets of letters** from the two. If none does,
draw a conflict edge. Every family needs 2f+1 copies. Give one extra
copy to each family in a minimum vertex cover, a smallest set touching
every conflict edge.

That is both necessary and sufficient for either requirement. For
example, at the 51 and 264 endpoint the old placement leaves families
0, 1, 4 and 5 without extras. Only two of those four can simultaneously
stay at base stock. Moving the extra away from 3 permits three families
to stay at base stock instead.

[The audit](AUDIT.md) explains why testing 1,027 maximal cases
certifies the rule over all nonempty subsets of the 315 wirings, and
why no different adaptive calibration strategy improves the staircase.

## Where pairwise geometry stops predicting the cost

This was an exploratory follow-up. Start with the perfect 16-family
tree. Designate families 0, 1 and 2, with outside observers 3, 4 and 5.
For each entry in the next two columns, the named observer reports
whether that family produces a letter of size 2 or 8.

| Observer | Yes | No | Third family still able to give either reply |
| --- | ---: | ---: | ---: |
| 3 | 0 | 1 | 2 |
| 4 | 1 | 2 | 0 |
| 5 | 2 | 0 | 1 |

These six specific answers leave **9,015,300** compatible wirings.
For example, observer 3 can always separate 0 from 1. Family 2 can
produce either answer. A controller that tolerates changes can ask
anyway. After a yes it only needs to distinguish 0 from 2, and after
a no it only needs to distinguish 1 from 2. A controller that promises
the same transcript for family 2 cannot use that split while all
three remain possible. The [proof](Sixteen.lean) handles every
adaptive question and every allocation, including the option of
starting with a different family.

| One possible fault | Reliable recovery under switching | Identical transcripts |
| --- | ---: | ---: |
| After the six answers | 61 copies | 62 copies |
| Also ask observer 3 about family 2, yes | 61 | 61 |
| Also ask observer 3 about family 2, no | 61 | 61 |

The extra answer partitions the population into 1,786,050 and
7,229,250 wirings. Both branches retain exactly the same six pairs
with an outside separator as before. Which observers can separate a
pair does change. Information about a third family makes a previously
unusable split safe.

The two requirements cost **32f+29** and **32f+30** copies on the
six-answer branch. With m independent such blocks under a known upper
tree the extra cost is m copies. The [construction](AUDIT.md) includes
a two-block replay at 122 versus 124 copies. These are results for the
specified calibration answers. The best worst-case calibration tree
for 16 families remains open.

The [cycle experiment](../../geometry/collective_obstruction/README.md) extends
this example to every group size from three upward. In that construction,
the extra cost of identical transcripts is determined by which directed
cycles of ambiguity survive calibration.

## Evidence

* [Protocol](PROTOCOL.md) at `50b6d383`, [measurements](results.json)
  and [verification notes](AUDIT.md).
* [FormalGen audit](proof.json) of 50 Lean declarations, 25 new.
  [Inventory](Inventory.lean) gives the general obstruction and stock
  accounting. [Sixteen](Sixteen.lean) certifies the two concrete lower
  bounds. The eight-family enumeration and constructive controllers
  are computational checks.

These are synthetic panels. They assume reliable calibration, stable
addresses, local frequency lists and at most the stated number of
faults. The tests concern what can be inferred from this interface.

carrier: catalytic_tape
geometry: external letter supports, installed copies and calibration costs
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
