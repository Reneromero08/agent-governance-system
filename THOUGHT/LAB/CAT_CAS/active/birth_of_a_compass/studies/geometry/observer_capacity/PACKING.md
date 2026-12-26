# How much calibration is worth keeping?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting

**Keep one representative of each group.** In the [64-family
experiment](README.md), the Compass can forget 60 of the 63 group
assignments and still guarantee exact identification with one bad
reply using the minimum **253 installed copies**. A blind calibration
procedure asking for individual assignments may need **54** reliable
answers to have enough information for the same purchase.

[Registration](EXTENSION.md) at `3b3f8995` - [Run](packing.json) -
[FormalGen](packing_proof.json)

| Allowed inversions | Optimal copies | Fewest deliberately retained entries | Blind queries for a guarantee |
| ---: | ---: | ---: | ---: |
| 0 | 126 | 2 | 36 |
| 1 | 253 | 3 | 54 |
| 2 | 381 | 3 | 54 |
| 3 | 509 | 3 | 54 |

These are two separate costs. Someone who has the full record can
choose what to retain. A blind observer has to ask for a named
peer's part without knowing which peers are useful. One disclosure
can have three possible answers. It is reliable. The reference
observer, available parts and quotas are known during collection.
No extra information is inferred from the way a subset was selected.
The deployment algorithm gets only the resulting support table,
with shuffled observer names and shuffled exterior letters.

## Why a partially known group can hide a distinction

Suppose A always signals red, B can signal red or blue, and C always
signals blue at the only observer that can tell any two peers apart.
While B remains possible, a question that distinguishes red from
blue can reveal the hidden wiring for B. The first planner rejected
this overlap pattern. The new one **asks about B first**. If B is
ruled out, color is safe to use. A positive reply has its own
continuation, even if this reply is the fault.

The same logic handles the 60 unnamed peers. Each can still belong
to any of the three parts. Check them for membership using their
own private markers before asking the reference observer to tell
the three retained representatives apart.

## Exact price for arbitrary overlaps at one receiver

Use the [same model](AUDIT.md). There are n families with two
private settings each. Single-use copies answer binary predicates
of a local letter. Up to f replies may be inverted. The target and
private setting must be recovered. For each target and inversion
schedule the transcript must be identical across all allowed wirings.
Each support is the set of possible letters for one target family at
one receiver. An exterior letter never coincides with a private marker.

At every receiver other than q, assume each pair of exterior supports
intersects. The pairwise intersections may use different letters.
Allow arbitrary overlaps at q. Let a be the largest number of peers
whose supports at q are pairwise disjoint. If no receiver separates
a pair, any q works and a = 1. With the same ball volume as before,

    B(c,f) = sum of binom(c,j) for j = 0,...,f
    b = least c >= 2f+1 such that 2^c - 2 B(c,f) >= a
    minimum installed copies = (n-1)(2f+2) + b - a.

**Necessity.** Each peer needs at least 2f+1 copies. Let d peers
have exactly this many. Any two of those peers must have disjoint
supports at a third receiver by [Inventory.cover](../../phase/calibration_stock/Inventory.lean).
Only q can do this, so d <= a.

The [volume proof](AUDIT.md) still works with pairwise overlap.
At any other receiver the question must be constant on the support
of each live exterior candidate by transcript equality. Any two
of these constants agree on their shared letter. Thus one answer
preserves all live exterior candidates, even without a single
common signal. The same induction gives 2 B(c,f) + d <= 2^c for
c copies at q. As in the earlier proof, each extra width frees
at least one further word. Hence c - d >= b - a, including when
c < b. The [Lean proof](Packing.lean) allows arbitrary interleaving
and adaptive choice of questions.

**Sufficiency.** The [planner](screen.py) finds q from supports and
computes a maximum disjoint set by branching on inclusion of each
peer. It keeps one representative for identical closed neighborhoods.
Such peers overlap one another and have the same conflicts with all
others. Worst-case search time can still be exponential.

Give the selected peers 2f+1 copies each, q gets b, and every other
peer gets 2f+2. Screen those other peers in any fixed order. Ask each
whether the target belongs to that family until the first yes anywhere
or f+1 no replies there. A completed negative screen rules out its owner.

* **No positive reply.** Only q and the selected peers remain.
  Run the [original policy](AUDIT.md#attaining-the-bound) on these
  families with one distinct word per peer. The full stock of this
  smaller problem is intact. Questions at q need only be constant
  on the supports of surviving candidates.
* **First yes after r no replies at that receiver.** If the target
  is this owner, it has f-r inversions left. For every other surviving
  family it has f-1. Discard negative budgets. For each possible
  setting, repeat its private indicator exactly as many times as
  its remaining allowance e. If T indicator replies are positive
  and h land in this setting's block, it would have spent e+T-2h
  inversions on the indicators. A viable setting needs 2h >= T,
  so a block with a strict majority must be correct. Otherwise the
  truth has spent its last inversion. Finish with honest membership
  and private questions, leaving the owner of the first yes for last.
  The owner needs at most r+1 + 2(f-r) + 1 <= 2f+2 copies. Other
  survivors need at most 2(f-1)+2 <= 2f+1 when f > 0. For f = 0
  only the owner survives.

All membership and private predicates are constant for each target
regardless of wiring. This construction works for any f in this
model. The general construction is a mathematical argument, with
the finite runs below checking the implementation.

## What the blind observer can guarantee

The three parts are {1,4}, {2,5}, {3,6} with sizes 9, 18, 36.
For a partial record, allow every completion respecting these quotas.
The [support calculation](disclosures.py) unions all feasible pairs
of levels. Two different unknown names can use the same part only
if at least two places remain there. At ordinary receivers the
complete-record intersections persist because forgetting constraints
only enlarges supports.

At q, each disclosed peer has the support of its part. Every
undisclosed name has the same union of parts with spare places.
We can keep one disclosed peer per represented part. An unknown
adds one more exactly when at least one name is unknown and no
represented part has spare places. If it overlaps a represented
part, including it would displace at least one known peer.

| Maximum disjoint peers a | Partial count records | Clean copies | One-fault copies |
| ---: | ---: | ---: | ---: |
| 1 | 61 | 127 | 255 |
| 2 | 1,134 | 126 | 254 |
| 3 | 5,835 | 126 | 253 |

The counts cover all 10 x 19 x 37 triples, each in an anonymous
naming. Names carry no information about undisclosed parts.
At each step any part with remaining places can be the next answer.
The solver takes zero additional questions once the optimal price
is available, and otherwise one plus the maximum continuation cost
over these answers. It agrees with the worst price at each fixed
depth and the following direct bounds.

* Up to 35 disclosures might all come from the largest part. At
  36 either a second part has appeared or that largest part is
  full and every remaining name has a disjoint support.
* After 53 answers the counts could still be (0,17,36). The
  undisclosed union intersects the second part. At 54 either all
  parts have appeared, or the two largest parts are full and any
  remaining name is known to be in the smallest.

**Additional calculation after the registered test.** For a uniform
random assignment and distinct queries, the one-fault optimum is
available after 7.66 disclosures on average, with median 6, 95th
percentile 17 and 99th percentile 24. Three blind queries suffice
only 14.69% of the time. The clean mean is 2.84. These probabilities
assume a distribution over assignments. The guarantees above hold
without one. The following calculation weights each count record by
its number of subsets and sums the tail of the stopping time.

```python
from fractions import Fraction
from itertools import product
from math import comb, prod
from disclosures import distinct_count, SIZES

for r in (2, 3):
    good = [0]*64
    for x in product(*(range(n+1) for n in SIZES)):
        if distinct_count(x) >= r:
            good[sum(x)] += prod(comb(n,j) for n,j in zip(SIZES,x))
    cdf = [Fraction(v,comb(63,k)) for k,v in enumerate(good)]
    print(r, float(sum(1-z for z in cdf)), float(cdf[3]),
          [next(i for i,z in enumerate(cdf) if 100*z >= t)
           for t in (50,95,99,100)])
```

## Evidence and limits

* [The run](packing.json) used all 1,098 labeled overlap graphs on
  two through five peers at q. Each edge gets a fresh shared signal.
  At other receivers every pair has a shared signal. When at least
  three peers are present no single signal belongs to all of them
  at such a receiver. These are abstract support tables. An
  independent subset enumeration computed a from graph bits.
* Across the 1,098 graphs, the 48 previously declined path controls
  and two sparse tree namings, allowances zero through three gave
  4,592 plans. The checks covered 37,560 possible first-positive
  positions and 395,376 words at q, using remaining-budget and
  distance inequalities for subsequent questions. The first run
  spent excessive time on interchangeable graph branches and was
  interrupted. After merging identical closed neighborhoods, the
  same registered sweep completed and replayed.
* Separate concrete execution checked 38,368 assignments on the
  three-peer path over allowances zero through three. At one fault
  the sparse tree covered 128 targets times 254 fault choices
  (including none) in each of two namings. All 65,024 passed,
  using 3 to 128 replies per run. This counts faults placed on
  unused copies too. Every question was checked for stability
  on the actual target support. Changing one bit of a predicate
  exposed wiring dependence and was rejected in both namings.
  A table with two separating receivers was declined.
* The [FormalGen certificate](packing_proof.json) covers 69
  declarations including eight additions. The adaptive lower
  bound, screen budget and majority arithmetic are checked by Lean.
  Recognition, the full upper construction, the disclosure game
  and the executable replay remain outside that proof. Neither
  planning time nor collecting reliable disclosures is included
  in installed copies. The exact price for several informative
  receivers remains open in general.

The [distributed study](../../cooperation/distributed_capacity/README.md) prices
multiple coordinate observers with a directed graph of dependencies.
It includes a matched comparison with either or both signals hidden.

```sh
python3 -B packing.py --check
python3 -B packing_proof.py --check
```

carrier: catalytic_tape
geometry: overlap classes, private alternatives and remaining binary replies
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B packing.py --check
hardware dependency: none
