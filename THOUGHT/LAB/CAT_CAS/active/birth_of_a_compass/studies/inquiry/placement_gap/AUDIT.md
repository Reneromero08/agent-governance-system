# Shared purchases across incompatible explanations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

## What the buyer hears

Use [the earlier physical rules](../../cooperation/blind_supports/AUDIT.md).
There are m = 2k ordinary targets, k >= 2, plus two addressed
observers A and B. The observers are themselves possible targets.
Each location has two private settings, distinguishable only there.
Every ordinary receiver has a common exterior reply. Each observer
can see the other observer emit any exterior symbol. On an ordinary
target it can receive one of at most two letters. Masks on private
markers do not touch the exterior alphabet.

Calibrate with a global allowance of **one substituted observation**.
Index the targets in path order from either endpoint. Randomly rename
the addresses and the symbols separately in each row. At A, target i
has letters i-1 and i, each observed twice. At B use two distinct
letters for the odd and even classes and one distinct bridge letter
shared only by the two endpoints. The endpoints show each letter
twice. Every interior location shows its parity twice and its own
fresh secondary letter once. There are 7m+2 readings.

Two observations of a letter force its presence. All A cells and
both B endpoints are fixed. In an interior B cell the support could
be its parity alone or its parity plus any other letter. The zero-cost
explanation includes the observed secondary in every such cell. All
alternatives spend the only possible substitution in exactly one
cell. For alphabet size q and u unconfirmed interiors, the exact
number of distinct tables is 1+(q-1)u. This counts support tables,
independent of how many error histories produce one. The implementation
uses q=64 and no more than 62 ordinary targets.

One favorable confirmation repeats a singly observed secondary
letter once more. A parity repeat leaves that uncertainty intact.
A third distinct letter would change the global slack, so that
continuation is outside these curves.

## Three different quantifiers

After calibration install a stock of single-use binary queries, with
up to f reply inversions. Write N=m+2 and F=2f+1. Require identical
transcripts across possible wirings within a table. Compare

1. A table revealed before purchase. Both stock and decoder can vary.
2. One stock. A different decoder is allowed in each table.
3. One stock and one stable controller on the union of all supports.

The third construction solves the second problem, which in turn
suffices for each individual table. We prove lower bounds on the
second and construct upper plans for the third. We never charge a
pair merely because it overlaps in an artificial union table.

### What every individual table costs

The [private bound and conflict rule](../../phase/calibration_stock/Inventory.lean)
require F at each location. Two distinct locations conflict when
every third receiver admits a shared letter on the two targets.
At least one of the pair must have more than F. The observers
conflict with one another and with every ordinary target. If any
ordinary target is at the floor, both observers pay. If all m
ordinary targets pay, at least one observer pays as well. Thus for
any lower bound h < m on ordinary extras the total is at least
NF+2+h.

The full target set is connected under support overlap at each
observer. A has a path and B has two cliques linked by the bridge.
A substitution cannot remove any of these connections. By
[TwoPaths.pay](../../geometry/two_paths/TwoPaths.lean) at least one ordinary
target pays. This also handles the completely confirmed case.

For the upper bound upgrade both observers and the exceptional
target, or any one target in the clean case. Screen the three by
membership using the [guarded controller](../../cooperation/ambiguous_peers/AUDIT.md).
At a positive answer it can switch to private tests. Otherwise
f+1 negatives eliminate each screened family, leaving f+1 calls
at each observer. A splits the two sides of the deleted position.
No side contains both endpoints. B separates parity on that side.
A can then name any member within a parity class using at most
ceil(log2(k)) further questions, because their supports are disjoint.
This fits when f >= ceil(log2(k)). The exact individual cost is NF+3.

### What a shared purchase costs

Mark each unconfirmed interior. For every path edge incident to a
mark, replace the marked secondary by the neighbor's parity. This
spends one substitution and produces a genuine conflict. Edges may
use different tables. Since the same stock must work in each, every
one of these edges needs a paid endpoint, even with decoder revelation.

Take the first such edge from the left, pay its right endpoint and
skip all edges already hit. Repeat. Each selected edge misses the
previous selected endpoints, and the selected edges are disjoint.
They prove a matching lower bound and the chosen endpoints cover
every threatened edge. Write h for their number, or 1 when there
is no mark. Then the shared price is exactly NF+2+h.

Here is a construction for **every** such placement. Pay both
observers and the chosen endpoints, using any one ordinary target
when there are no marks. Screen them as before. The remaining
components at A are consecutive runs. Every surviving mark is
isolated, since all its neighbors were paid. Every longer run has
known B supports, excludes at least one bridge endpoint and splits
by parity. For a run of length s reserve w words, the least power of
two at least ceil(s/2). Then w <= s, and the sum of all w is at most
m <= 2^(f+1).

Sort runs by decreasing w. Assign consecutive blocks of w words
starting from zero. Each start is a multiple of its width, so every
run has a distinct binary prefix of length f+1-log2(w) and no prefix
extends another. Ask A for that prefix on the active runs. For a
singleton stop. For a longer run ask B once for parity and use at
most log2(w) more A questions within the chosen class. All A splits
are between disjoint supports. All questions are stable even on
the union. This proves the claimed upper bound.

### Best and worst placement with the same evidence count

If u>0 marks remain, their u left edges and the right edge of the
rightmost mark are distinct. One paid vertex covers at most two of
these edges. Thus h >= ceil((u+1)/2). Leave consecutive marks in
positions 2 through u+1 to attain this bound. At u=0 connectivity
still costs one. With r confirmed interiors the optimum is

    h_best = 1 + floor(u/2) = k - ceil(r/2),    u = m-2-r.

At most k disjoint edges fit and each uses a distinct mark. Conversely
place marks on interior endpoints of different pairs (1,2), (3,4),
..., (m-1,m) until all marks or pairs are used. Hence

    h_worst = max(1, min(k,u)).

The worst-placement expression and the general prefix construction
were developed after the initial curve. They extend the registered
best-price test. At r=0 the difference from a table-specific purchase
is k-1. For an arbitrarily large gap allow at least m+1 letters and
the stated growing f. No fixed-alphabet or fixed-f claim follows.

## Audit scope

* [Numerical checks](experiment.py) score every singleton and pair
  out of 64 symbols in each initial cell. They verify both envelopes
  independently, then enumerate every feasible change. A separate
  [verifier](../../geometry/two_paths/witness.py) floods the relevant graphs
  and checks leaves, widths, stock and active supports. The ordinary
  prices at m=4,6,8,10,12,16,32,62 are 21,43,53,87,101,129,309,707
  when informed and 22,45,56,91,106,136,324,737 before confirmation.
* The two policies in [placed.py](placed.py) implement the simple
  end-inward construction and arbitrary masks. The latter also
  checks against the earlier interval packing. Totals count 8,450
  initial worlds, 142 path edges, 142 end-inward price points and
  1,364 masks through m=12. These are different checks with overlap.
* For the clean, singleton and neighboring-letter example per size
  and every end-inward curve point, the physical test tracks both
  private settings and each consumed serial. Through m=8 the prior
  optimizer agreed on 24 instances, six of which also agreed with
  direct physical minimax at m=4. Across those 24 instances the
  replay exhausted 421,864 assignments. At larger sizes it sampled
  441,167 using boundary faults and random serials. Curve replays
  used the entire support envelope. Individual purchases outside
  these examples had structural checks only.
* [FormalGen](proof.json) verified 181 declarations including 13
  [new theorems](Placement.lean). `Places` allows a separate decoder
  per world. `pair`, `matchingBill` and `premium` charge conflicts
  with different witnesses. `joinedBill` uses the earlier obstruction
  for a connected group. `incident`, `pathBill` and `gap` prove the
  lower bounds under the stated conflict, path, count and individual
  price hypotheses. Bill lists enumerate locations once in this
  application. Instantiating those hypotheses from raw readings,
  constructing the prefix code, proving attainability, and relating
  Python to Lean remain mathematical or executable checks.
* Calibration records, extra confirmations and constructed purchases
  pass through the existing borrowed tape. The [receipt](results.json)
  records 16,636 loans. Its bytes count tape traffic, separate from
  the number of calls or installed copies.

carrier: catalytic_tape
geometry: world-specific forced pairs and a shared stock vector
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
