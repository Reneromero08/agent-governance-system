# Selective reentry into a previously evaluated subtree

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reentry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error reentry_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds, no tuning

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Can a later
question recover only what matters from a prior subtree, with all
borrowed bits returned exactly? Follow the [single-entry result](SUBTREE_ONCE_RESULT.md)
and [board reply](../../../../_refactor/handoffs/KBQA-20261222015452.md).
Distinguish a partial revisit, a catalytic advantage and a transfer to
general simulation. Do not retune the old traversal. Require fewer
clean bits without compensating address, frontier or replay storage
and an advantage over direct evaluation with equal access. No crossing
from the eight-lane wrapped score. Count work at the gate and word level.

## Ten-line screen

1. The old proof loses control when future reads can inspect old leaves.
2. Withhold one bit of a completed child's b-bit result, b ≥ 2.
3. Let an arbitrary bit choose the first side and then carry a prefix bit.
4. Restore it from the second-side address. Keep the address in the bill.
5. If both completions give the same parent answer, skip all reentry.
6. Else revisit one grandchild chosen using the second value.
7. Enumerate the other possible grandchild values against the prefix.
8. If one completion survives, stop. Otherwise pay the other visit too.
9. A Latin gate makes every forgotten input influential. Check whether
   any different encoding can avoid full replay at a one-child handoff.
10. For arbitrary orders, test whether rare reentry preserves enough
    of the earlier residual argument to bound the number of reread leaves.

## 1 · Operational test

Use every internal node above pairs. Replay requested grandchildren by
direct evaluation. Exhaust all 4,096 width-three four-leaf assignments
and both seeds for the unrestricted core gate and the previous rigid
Latin gate. Include a projection control permitting genuine partial
reentry. Erase the carried bit or suppress restoration separately. Check
direct oracle, actual probes and calls, all normal returns and tape hashes.
Count no, half and full revisits. Measure a direct version with the same
decision rule and fixed first side, plus plain packed postorder.

## 2 · Falsify any generalization

With uniform arbitrary leaf words and dirty seeds, derive a bound on
the probability of leaving even one old leaf unread at a fixed cut
after a complete Latin subtree. Allow arbitrary adaptive follow-up
probes. Check finite two-leaf strategies exhaustively at a small width.
For arbitrary interleaving, seek a height-independent disagreement
bound between unequal residuals of the frozen eight-symbol Latin gate.
Check the permutation certificate and every four-leaf cut. Test a
coupling of continuations and an alternating-bit cut inside disjoint
blocks to bound distinct repeated addresses. If the reasoning needs
an unproved independence assumption, report it as inconclusive.

## 3 · Transfer and stop

Width three, true heights 3, 5, 7, 9 and held-out 11. Four fresh leaf
vectors per height in order from Random(220202), both seeds, core and
Latin laws on the same vectors. Count node calls, every read and distinct
repeated positions, frames, replay and full live state. Run the unchanged
tall-skinny harness in two-level blocks, including both dirty seeds and
a direct rolling control. Compare with the prior in-place control. Reject
any gain coming from shared lanes, unpriced addresses or oracle tables.
No fourth round. No parameter search or timing claim. OFF-FRAME for a
complexity crossing.
