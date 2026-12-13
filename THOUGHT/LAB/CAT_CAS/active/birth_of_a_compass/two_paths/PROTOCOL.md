# Can the smallest collective obstruction be arbitrarily large?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting

Keep the [ambiguous-signal model](../ambiguous_peers/README.md)
at `3c202e4f`. This calibration resolves a private setting. Use two
designated observers with full reciprocal supports and m ordinary
targets. Each observer has a hidden ordering of the targets. At position
j a target may emit either letter j or letter j+1. Neighbors share
a letter. No other targets overlap there. Buy single-use binary tests.
Retain the private markers, f inverted replies and the identical
transcript requirement.

## Prediction

The smallest obstruction need not stop at four. For every even m >= 4
take natural order at one receiver, evens followed by odds at the
other, numbering from 1. Both rows are connected. Predict the whole
set cannot be separated recursively but every proper subset can.
Deleting targets leaves the original supports intact. Never close gaps
by renumbering positions. Every pair should be distinguishable in at
least one row. Predict a premium above the private floor of three
copies on the full panel and two on every nonempty proper restriction
when f >= ceil(log2(m/2)). Try to prove minimality for all even sizes.

More generally, predict that the groups connected in both rows are
exactly the common intervals of the two original orders. Minimum
exclusions should equal the maximum number of disjoint nontrivial
common intervals, counting the whole panel and ignoring singletons.
Try a greedy purchase by earliest right endpoint. By the previous
price result, enough questions after membership screening should make
the exact premium two plus this packing number.

## Tests

* Fix one order and try every second order at lengths four through
  eight. Compare greedy packing with a separate subset recursion on
  the two overlap graphs. Count orders whose only obstruction is the
  full set. Check the even construction on larger examples as well.
* Give the algorithm only anonymous support masks. Recover orders,
  choose a minimum deletion set, build a projected controller with
  enough post-screening stock, then use the existing guarded physical
  deployment. Test full panels, proper restrictions and order pairs
  with several disjoint obstructions. Include cases with the same
  individual row geometry and no common adjacent pair.
* Check deployments by exhaustive serial faults where small and
  deterministic samples for larger purchases. Compare with the
  previous exact minimax optimizer where tractable. Separate
  combinatorial counts, actual replays, analytic price arguments
  and any Lean claims. Check how small the sufficient fault allowance
  can be made without treating it as necessary.

carrier: catalytic_tape
geometry: shared intervals in two orders and minimum private stock
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
