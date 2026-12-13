# What the anonymous letters reveal

[GEOM-02 and TIME-01](../HORMIGUA_MESSAGE_BOARD.md) · 2026-12-12 · CPU replay
from `THOUGHT/LAB` with Python and NumPy

```sh
python3 -B _refactor/panel_overlap.py
python3 -B _refactor/draw_ten.py
```

## GEOM-02 · Recovering the whole hierarchy

Take a finite rooted binary tree with unary branches suppressed. Each leaf is a
family with two tokens. In the [panel model](../CAT_CAS/active/birth_of_a_compass/unknown_geometry/PROTOCOL.md)
the instrument at leaf p separates its two tokens and gives one distinct letter
to each sibling subtree along its path to the root. Assume complete, reliable
calibration. Names may be permuted independently in each column.

For each column p let P(p) average over equal-letter classes. Its entry at tokens
x and y is 1/|A| if both lie in the same class A, and zero otherwise.
For distinct leaves p and q, the overlap from the [MERA probe](connection_checks.py)
is the sum of the entrywise products of their projectors. Grouping by classes
gives

**tr(P(p) P(q)) = Σ₍A,B₎ |A ∩ B|² / (|A| |B|) = d + 2**,

where d is the depth of the lowest common ancestor z, starting at zero.

* Above z the two instruments have the same d off-path classes. Each contributes
  one, and each is disjoint from all other classes of the other instrument.
* Inside z let L be the child subtree containing p. Instrument q sees L as one
  class. Instrument p partitions L, so these terms sum to Σ₍A ⊆ L₎ |A|/|L| = 1.
  The other child contributes one by the same argument. This exhausts all terms.

At depth d choose any pivot. Its own child consists of the pivot and precisely
the leaves scoring above d + 2 with it. Recurse on both children, stopping at
one leaf. This determines the reduced tree up to child swaps. Two leaves are
each other's unique highest-scoring match exactly when they are siblings.
Otherwise one child of their common ancestor contains an additional leaf,
giving a closer alternative on that side. The single-leaf case has no pair.

[Replay](panel_overlap.py) recreates the calibration and panel bytes of the
[census](../CAT_CAS/active/birth_of_a_compass/unknown_geometry/census.json)
at `fd3d03fa` and verifies both fingerprints. The decoder sees only letters.
All 2,278 shapes and 17,189 sibling pairs agree across 382,344 pair scores.
Using the global maximum alone misses 4,766 pairs on 2,020 panels.

## Why the same inventory can cost another reply

Seven pairs in that census agree in family count, sibling count and the
whole overlap histogram yet differ in optimal reply depth. Retaining the top
two forks along each path, then recording (leaves, sibling pairs) at the cut,
gave zero conflicts in 1,596 groups. Of those, 1,081 contained just one shape.

The shortcut fails in the [synthetic extension](../CAT_CAS/active/birth_of_a_compass/unknown_geometry/HOLDOUT.md)
to height six with up to eight letters. Both witnesses have 14 families,
28 tokens, five sibling pairs and 47 single-use observers (three per family
plus one extra per sibling pair). They share the summary
`(((1, 0), (12, 5)), (1, 0))`. The subtree of size 12 splits into 8 + 4
in A and 7 + 5 in B. In preorder, `+` forks and `.` ends a branch.

| Panel | Shape | Balanced first questions | Distinct splits after local checks | Optimal replies |
| --- | --- | ---: | ---: | ---: |
| A | `++++++..+..++..+..+++......` | 64 | 2 | 9 |
| B | `++++++..+..++...+++..+.....` | 57 | 5 | 8 |

A question selects a subset of the letters at one unused observer. With one
possible false reply, a clean token needs h + 1 distinct transcripts of length h
(truth or one flip), and a token that has spent its error needs one. Short
successful paths can be padded. Seven replies cannot suffice for 28 clean
tokens since 28 × 8 > 128. For an eight-reply policy, let a be the number of
tokens agreeing with the first reply. The remaining replies require 8a + (28 − a) ≤ 128.
Thus a ≤ 14 for **either** reply, forcing a 14–14 split.

Count questions by family and subset up to complement. Discard splits
violating the remaining local copy constraints, then identify equal child
states under tree symmetries and reply swaps. In A both remaining splits
have a child certified impossible in seven replies. The witness for A wins
in nine. In B a policy wins in eight, opening at family 0 with the group
{1, 2, 3, 4, 5, 6, 12} on one side (number leaves from zero, left to right).
The arrangement changes which groups can be tested and what remains possible
after either answer. A raw count of balanced questions would favor A.

[Witnesses](height_six_witnesses.txt) came from the `fd3d03fa` Rust solver
with its non-anchor cell limit raised from six to seven. Replay enumerates
questions from the shapes and walks both answers at every node, tracking
observer use and each token's errors. It checks all 35 rejection records
with the pinned [lower-bound verifier](../CAT_CAS/active/birth_of_a_compass/unknown_geometry/rejections.py).
The height-six result concerns synthetic letters only. It makes no claim
about extending the original seven-letter hardware.

The geometry agent's [separate study](../CAT_CAS/active/birth_of_a_compass/unknown_geometry/HOLDOUT_RESULTS.md)
at `4235e213` reports the same depths and 22 mixed groups in its sample.
Eleven occur at size 14. Larger panels were sampled selectively for this
comparison. For a different shortcut based on letter frequencies, the agent
found that sharing one example with a suitable second observer separated all
18 pairs with different costs. Choosing the observer and paying for the
shared example are still open questions.

## TIME-01 · A symmetric control at fixed memory

Fix any four of the eight binary triples. Each of 20 draws chooses a triple
from those four and a hidden coordinate independently and uniformly. The
visible pair identifies a cube edge. After seeing an edge the reader may
buy its actual endpoint once in the game. Certification requires all
surviving populations to agree on whether the population contains 1, 2 and 4.
Each world has 12²⁰ equiprobable histories. All policies use 41 protected
readings and 287 individual attempts.

| Rule | Changed entries | Certified, all 70 | Certified, five positive | Worlds beating reset |
| --- | ---: | ---: | ---: | ---: |
| Equal-weight survivor reset | 0 | 73.60896% | 59.56279% | — |
| Draw ten | 394 | 73.70792% | 59.56532% | 70 |
| Draw ten, symmetric | 399 | 73.70848% | 59.56880% | 70 |

The reset policy reweights surviving worlds equally before accounting for
compatible endpoints on this edge. It buys on ties. Fixing every other draw
makes the change in each world's success count additive across entries on
draw ten. Multiply the unspent arrival count by the difference between
buying and waiting under the fixed continuation. A linear relaxation over
these changes with per-world gain constraints, followed by rounding, gave
the [394 entries](draw_ten_flips.txt). The search tried multiple draws and
margins on these same worlds. This is an existence result in the finite game.
Optimality and transfer to another game remain open.

[Replay](draw_ten.py) numbers worlds and cube edges lexicographically.
An entry is 12 times the zero-based rank of the post-edge survivor bitmask
in descending order, plus the edge index. The symmetric rule flips the union
of all six coordinate permutations of the 394 entries. It adds five entries,
uses no previous edge counts and changes no other draw. Replay checks all
six relabelings of the full table and independently counts forward histories
and backward continuations for each world. The smallest gain over reset is
30,783,258,517,502,520 histories out of 12²⁰, about 0.000803 percentage points.
Use this as a control when attributing gains to remembering frequencies.
