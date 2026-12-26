# Knowing the price still leaves a placement problem

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

**All 3,781 possible worlds agree on 707 copies. A buyer who must
choose the locations before learning which world is real needs 737.**
Revealing the whole world immediately after the purchase still costs
those extra 30 copies.

This is an adversarial example in the finite [Compass calibration
game](../../cooperation/blind_supports/README.md). It tests what an observer has
learned when every plausible explanation predicts the same optimum.
Knowing the answer to "how much?" can leave "where?" unresolved.

## What forces the extra purchases

Number 62 ordinary targets along the path seen by the first observer.
The second observer usually separates neighbors by parity. One bad
calibration reading anywhere could hide a shared letter between
neighbors. In the 31 disjoint pairs (1,2), (3,4), ..., (61,62),
**each pair has its own compatible world** that forces an extra
copy at one of its two locations. A fixed purchase has to cover all
31 pairs. No single world needs 31 upgrades.

There are also two observers, each a possible target. Five inverted
deployment replies require a private minimum of eleven copies at each
of 64 locations. Upgrading both observers and one ordinary target
brings 704 to 707. Upgrading both observers and 31 ordinary targets
brings 704 to 737. One controller works on every compatible table at
that higher price.

## How much location matters

With 12 targets, confirming four distinct secondary letters always
leaves 379 possible tables. Of the 210 ways to choose four positions,
43 require four target upgrades, 151 require five and 16 require six.
For instance, confirming positions 2, 3, 4 and 5 costs 104 copies.
Confirming 3, 5, 7 and 9 costs 106. The direction of the path can be
reversed without changing either price.

With 62 targets, confirm secondary letters from one end inward.

| Further confirmations | Compatible tables | Shared copies | Extra vs informed |
| ---: | ---: | ---: | ---: |
| 0 | 3,781 | 737 | 30 |
| 1 | 3,718 | 736 | 29 |
| 2 | 3,655 | 736 | 29 |
| 29 | 1,954 | 722 | 15 |
| 58 | 127 | 708 | 1 |
| 59 | 64 | 707 | 0 |
| 60 | 1 | 707 | 0 |

A confirmation is a favorable further reading at a chosen site.
The raw query might repeat the already common letter instead.
There is no promise that 59 calls suffice.

## Verification

[Protocol](PROTOCOL.md) registered at `d19ace5e`. The [derivation and
audit](AUDIT.md) distinguish the general family, the finite census
and the [Lean lower bounds](Placement.lean). Across eight sizes the
[experiment](results.json) constructed and checked purchases in all
8,450 compatible initial tables, including singletons. For the
shared purchase it tested 142 points on the confirmation curves
and all 1,364 confirmation masks through 12 targets. The 64-letter
test alphabet limits this implementation to 62 ordinary targets.
The unbounded mathematical gap allows the alphabet and fault budget
to grow.

A [follow-up](../placement_advice/README.md) found that a collaborator
can close the 30-copy gap with six trustworthy bits before purchase.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: world-specific forced pairs and a shared stock vector
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
