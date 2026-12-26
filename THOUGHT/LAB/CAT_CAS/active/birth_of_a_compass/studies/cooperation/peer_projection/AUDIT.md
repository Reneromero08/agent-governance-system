# Proofs and scope of the deferred code

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting

[Report](README.md) - [Protocol](PROTOCOL.md) - [Game](project.py) -
[Grid](conditional.py) - [Proof](Projection.lean) - [Audit](proof.json)

## The projected game

Use the [previous deployment model](../partial_overlap/AUDIT.md).
A calibrated table gives each receiver's support for each possible
target. Private markers 0 and 1 occur only at the addressed receiver,
which knows its setting. Any other receiver sees an exterior letter
independent of that setting. Each query uses one installed copy at
its receiver. The true setting can have at most f inverted answers in
total. Require exact identification and the same entire transcript
on every allowed wiring for a given target and fault pattern.

Call a receiver ordinary if it gives a single common exterior letter
for all other targets. All remaining receivers are informative. Each
ordinary target must give a fixed exterior letter at each informative
receiver. Those vectors may coincide. Supports of the informative
targets at one another can be arbitrary nonempty sets. We assume a
finite table with at least two families. Calibration is reliable and
outside the bill.

Every family needs at least 2f+1 private copies by
[Action.demand](../blind_deployment/Action.lean). Call a family at
this floor low. Consider a game using only informative receivers.

* For each informative family keep both settings. Start with f+1 lives
  per setting. Each disagreement removes one life until zero. Every
  test must be constant on each surviving setting's support.
* Each low ordinary family carries just one obligation. Follow its
  honest letter at every question. An ordinary family with extra
  stock has no obligation.
* At a leaf at most one setting or obligation may remain in total.

### Necessity at every fault budget

Take a successful tree with arbitrary interleaving. At every ordinary
question take the branch corresponding to its common exterior letter.
This consumes no lives of any informative target. At informative
questions retain both branches. A live informative setting forces the
same bit throughout its support by transcript equality. Otherwise two
wirings with the same earlier answers and inversions differ now.

On the projected path of a low peer, the sum of its two lives always
exceeds its remaining private stock. Initially it exceeds that stock
by one. Outside its receiver we follow its honest exterior answer.
Even at the peer's own receiver the strict inequality persists under
the chosen exterior answer by [Action.preserve](../blind_deployment/Action.lean).
Otherwise a child cannot distinguish its two settings. Thus at least
one setting of this peer survives all the way. A leaf cannot contain
two such peers, a peer and an informative setting, or two different
informative settings. This is exactly the reduced game.
`Projection.reduce` and `necessary` formalize the construction.

### Sufficiency at zero and one fault

Install 2f+2 copies for each unselected ordinary family. Check them
first, with up to f+1 membership questions apiece. A run of negatives
excludes that family. A positive at f=0 leaves only its private bit.
At f=1 a positive after a negative makes every remaining candidate
honest. Use membership and a setting bit. A positive on the first
question leaves every other candidate honest and the addressed one
with up to one error. Test each alternative with two membership
questions. Two positives certify it and its third bit is honest.
If all alternatives fail, take the majority of the addressed setting
over its three remaining copies. This never splits an exterior support.

After all screenings fail, use the projected tree. The entire physical
stock of every low ordinary receiver is untouched. With no faults the
leaf gives the informative setting or leaves a single private bit to
read. With one fault any ordinary peer that lost its honest path has
spent the fault if it is the truth. Use the same two-membership test
to check those peers. The possible remaining default is the single
informative label or one low peer with its three copies. If neither
remains, a surviving honest peer must be found. The plans therefore
lift with no stock increase. The unique setting returned does not
identify a hidden wiring.

### Searching the game

For fixed informative stock, maximize the number of low ordinary
peers. Each has only one honest child, so the two child scores add.
Any unchosen peer can be screened first. A leaf may retain one peer
if no informative label is alive, even when several peers have the
same vector. Keep a single representative per duplicate vector.
The recursion also allows dropping every remaining peer in favor
of one surviving informative label.

At each receiver merge intersecting live supports into components.
Enumerate all partitions of the components into two nonempty sets up
to complement. A constant question can be replaced by its honest
child, retaining every live label, every honest path and one spare
copy. Costs are counts of remaining private and external queries
at the same receiver. The state is finite because every question
spends a copy. The optimum bill for the chosen informative stock is
its sum plus (2f+2) per ordinary peer minus the number retained.
Enumerate allocations above the floor until no better bill is possible.
Giving every family one extra copy suffices by sequential membership
tests with the above positive branches.

For pruning, group peers into fibers that agree away from receiver p.
With c copies remaining there, at most 2^c peers in each fiber can
survive as obligations. If this fiber agrees off p with a possible
letter of p at every other informative receiver, subtract the private
volumes of p's two settings from that bound. A setting with v lives
occupies the sum of binomial(c,j) for 0 <= j < v. Indeed a question
at p splits volumes by Pascal's identity. At other sensors take the
shared answer, which preserves both volumes and all those paths.
For zero lives the volume vanishes. Adding the per-fiber upper bounds
and taking the minimum over p remains an upper bound. The code treats
negative private room as infeasible. This pruning requires no common
letter across all owners.

## The two square prices

Take f >= 1, put b = 2f+2, U = 2^(f+1), k = U+1 and take any m >= 3
distinct cells of the k by k square. The two coordinate observers have
full reciprocal supports. Then the minimum installed stock is

    (m+2)(2f+1) + 2 + h

where h is one if there is both a full row and a full column, zero
otherwise. Axis witnesses and a distinguished origin are unnecessary.

### Lower bound

If no ordinary peer is low, the m extras alone pay at least three.
Otherwise that low peer conflicts with each observer. Outside either
pair every receiver can give a common letter, so both observers need
at least b copies by [Inventory.cover](../../phase/calibration_stock/Inventory.lean).
This proves the base price. An improvement over the higher price would
require **every** ordinary peer low and both observers exactly at b.

Take a full column and a full row. At each receiver use the letter
of their intersection as baseline. Until the first private setting
of either observer becomes impossible along the exterior path, the
other observer is still possible. Its entire support must get the
same answer. Every low peer therefore retains its obligation. Losing
a setting costs at least f+1 questions at its owner. If this owner
reads rows, all k members of the full column must still separate at
that owner alone. But at most b-f-1 remaining bits give U words.
If it reads columns use the full row. This contradiction is
`Projection.overflow`, using [Shared.first](../partial_overlap/Shared.lean)
with these two lines. `Projection.price` handles all reallocations.
The Lean inputs specify the lines, conflict witnesses and the two
distinct observers. The grid interpretation supplies those hypotheses.

### Attainment

First use the observer p whose largest fiber is smaller, with b+h
copies. Ask up to f+1 membership questions. On a first yes after r
negatives, p has at most f-r errors left and the other families have
at most f-1 each. Use the [earlier marker finish](../distributed_capacity/AUDIT.md)
with p last. The purchased stock suffices since

    r+1 + 2(f-r)+1 <= b,       2(f-1)+2 <= 2f+1.

On all negatives this observer is excluded. At the second observer
q use b bits, the two constant private words, and distinct words of
weight f+1 for its exterior letters. There are at least k such words.
Choosing one member from each of f+1 disjoint pairs gives U of them.
For one more choose both in the first pair and neither in the second.

If a private word lies at distance j <= f, it is unique. Every peer
has spent at least f+1-j errors by the triangle inequality. Use the
earlier finish with private allowance f-j, peer allowances j-1, or
return the private setting immediately if j=0. Otherwise only peers
survive. Use the observed second word to choose a code at p for its
fiber. There are U slots if h=0 and 2U if h=1. A word with no assigned
fiber can skip that question block. Count each peer's mismatches with
the actual predicates including the selected code. Only one peer can
have zero cost, because this code separates the actual fiber of the
observed word. The marker finish can put that peer last. Its proof
requires only this uniqueness and the valid remaining allowances.

## Two checks beyond reciprocal grids

### Ternary grids without the center

The following characterization was developed after seeing the sweep.
At zero faults take all four neighbors of (0,0) in a ternary square,
omit (0,0), and add arbitrary mixed cells. Each observer's support at
the other includes 0. A fiber varying coordinate p is compatible when
its fixed coordinate is among the possible signals of p at the other
observer q. Apart from one copy per cell, the price is five, rising
to six if each direction has a compatible full fiber.

The [earlier sparse lower bound](../partial_overlap/AUDIT.md) gives
five even before adding the mixed targets. Extra mixed targets each
need their private copy. To realize five choose p for which no
compatible fiber is full. Give p two copies and q three. Test q's
membership first and on yes read its bit. On no, if p's support at
q is proper, spend one q bit to ask whether the fixed coordinate
belongs to that support. Either part now has at most two values.
Outside the support both owners are impossible. Use q's last bit
and both p bits to locate the cell. Inside, or if the entire alphabet
was supported, test p's membership. A yes leaves its private bit.
A no leaves enough bits at q to name the fixed coordinate. Its
compatible fiber has at most two cells, so p's final bit suffices.

If both compatible full lines exist, at a receiver with c copies
each low peer on its line needs one of the 2^c-2 nonprivate words.
This follows from the same fiber bound. With one copy all three
peers on its line need upgrades. Two one-copy receivers would require
upgrading the union of both lines. With two copies at one and three
at the other, at least one upgrade is required. With two copies at
both, the only way to spend just one upgrade is at the intersection
of the two full lines. That intersection is mixed since neither
baseline line is full. The earlier sparse bound already requires five
on the observers and axis witnesses above the witnesses' private
floor, before this extra payment. This rules out five. Three copies
each suffice by membership then two deferred bits per coordinate.

The zero-fault sweep used all 16 selections of mixed cells times
16 support pairs. The missing-center price rose in 25 cases. Four
choices of exactly three mixed cells each have one full row and
column, compatible for four support pairs. With all four mixed cells
there are nine more cases. All 256 anchored controls cost six above
the peer floors. The sparse and anchored cases agreed with the old
planner.

### Three receivers without a common reference

In the first binary panel, reserve 000 and 111 for the ordinary peers.
The informative families A, B, C can send (x,1,0), (0,x,1), (1,0,x)
respectively for their private setting x. These are exactly the six
other vertices. Repeating the bits three times handles one fault.
Changing both incoming exterior signals to full supports at C, then
B, then A creates the four conditions in the [report](README.md).
Every low pair needs disjoint supports somewhere outside the pair.
Enumerating the minimum number of families to upgrade to meet those
pair conflicts gave 0, 2, 3, 3 at both budgets. The search attained
those lower bounds. Both namings were replayed. The raw game also
agreed at zero faults. No sufficiency claim for this pair bound in
general follows.

## The private margin

This is an exploratory extension of the registered local check. Let a
projected leaf have just one informative setting left with delta errors
available. Limit further questions to untouched low ordinary receivers.
Each surviving rival i has disagreed d_i times with the actual questions.
Either setting has e_i = f-d_i errors left. The following criterion is
necessary and sufficient for a finish using those receivers alone.

    delta < 2*d_i     for every surviving i

### Necessity

Restrict to the fixed label and peer i's two labels. At any other
remaining receiver all three can follow the same exterior answer.
At i they give three distinct signals, so allow every binary test.
If at least two of the three labels have positive lives, the minimum
number of such queries is total lives minus one. Each nonconstant
split of live labels decreases total lives by at least one on either
branch. Conversely, while total lives exceed two, some reply removes
at most one life and leaves at least two labels. With three live labels
use the majority bit. With two choose to charge the larger allowance
on a split. Two unit lives require one last question. This proves the
claim, formalized by `Projection.adversary`, `lower` and `upper`.

Here the three lives are delta+1, e_i+1 and e_i+1. Thus 2f+1 copies
suffice for that triple exactly when 2e_i+delta+2 <= 2f+1.
`Projection.margin` gives the equivalent strict inequality above.

### A simultaneous finish for any number of peers

At peer i test each private marker e_i times. Let T count all positive
answers and h the positives in one label's block. This label disagrees
with e_i-h+T-h replies. It survives exactly if 2h >= T and has 2h-T
errors left if alive. The fixed label has T mismatches.

* A strict majority is unique and rules out every other peer label.
  If T > delta, it wins. Otherwise distinguish it from the fixed
  label by testing its marker (2h-T)+(delta-T)+1 more times. More
  than delta-T positive replies select it. Since h <= T, this uses
  at most delta+1 extra copies.
* Without a strict majority every surviving peer is honest. For each
  such family require max(delta-T,0)+1 positive membership replies,
  then read the private bit. This costs at most delta+2 extra copies.
  If none passes, the fixed label is the only possible truth.

The margin guarantees 2e_i+delta+2 <= 2f+1 at each peer. This proves
sufficiency. `tallies`, `unique`, `affordable` and `decideBit` check
the arithmetic. [The controller](margin.py) is checked by replay.
For f=1 a peer off its honest path automatically satisfies the margin.

### A projected tree that cannot finish, and its repair

Give one informative observer 2f+2 copies and two peers 2f+1 each.
The observer first answers membership, then gives 2f+1 bits. For its
private targets the suffix repeats the setting. After no, the two
peers get distinct words of weight f. After yes, neither peer is on
its honest path. Give them both the all-zero word in the control.
The projected game succeeds. Yet yes followed by all zeros leaves
the owner at delta=f and both peers at d=1. Every informative copy
is gone. At f=2 a single peer already needs six copies and has five.
The projected obligations alone cannot certify this policy.

For the repair, after yes give both peers a word with f-1 ones.
If the owner survives at distance h from the nearer constant suffix,
delta=f-h. A peer needs at least 1+max(0,f-1-h) errors. Thus d is
at least max(1,delta), which gives the strict margin. On the no
branch the owner has already spent one error, and every peer suffix
is distance at least f from both private suffixes. Hence every live
peer there needs at least delta+1 errors if the owner survives.
Without a surviving owner the honest path is unique when present
and the earlier marker finish applies. This changes no honest
transcript. For f=1 the two after-yes words coincide.

The counterexample addresses the lift of a specific policy. It does
not separate the optimal bills of the two games. The repaired tree
pays exactly the same. A future search can enforce the private margin
at every leaf, then compare its price with the projected lower bound
and with arbitrary interleaving.

## Evidence and limits

* [Registration](PROTOCOL.md) is commit `28f20c42`. [The first run](results.json)
  contains 574 projected plans, 145,492 memoized states and 12,824
  tree nodes checked independently from both branches. Twelve raw
  comparisons covered 317,745 states in the [original game](../distributed_capacity/game.py).
  The game retains both settings of all families, allows interleaved
  questions, and uses the old private demand bound. It checked four
  binary tests at zero faults and four smaller panels at both budgets.
* We generated all 53,130 five-hole placements. Sorting the five
  row masks after each of 120 column permutations gives an exact
  canonical representative up to row and column renaming. No transpose
  equivalence is needed. The independent projected game solved one
  anonymous representative per class. The cheaper cases have a hole
  in every row or every column. Inclusion and exclusion gives
  2 times 5^5 minus 5! = 6,130. Every placement was checked against
  its class price. The static negative control in the matched diagonal
  case collides on the code check. In the physical replay it first
  asks for a fourth copy at receiver 6, target label 12, fault at
  zero-based serial 10.
* The first run covered 139,298 target and fault assignments in
  exhaustive panels and 24,616 sampled assignments on the two
  larger sides. [Checks](audit_plan.py) reject any queried support
  split, stock overrun or wrong private decision. Faults attach to
  physical serials, including unused copies. Every allowed pattern
  of at most f inverted replies on a path can be produced this way.
  [The follow-up](margin.json) checked all 1,360 initial answer words
  per policy variant across f=1 to 4. It exhausted 156,600 assignments
  on the repaired panels and 431,870 assignments in 198 local profiles
  of one through three peers with varying allowances. These totals
  count replayed assignments, including repeats across controllers.
* Anonymous tables and plans passed through the inherited
  [catalytic tape](../../geometry/observer_capacity/shells.py). The records include
  the tape receipts, input hashes and replay digests. The [kernel audit](proof.py)
  verified 126 declarations and checked their axiom lists. It does not
  run the search inside Lean. The finite mapping from the geometric
  data to the hypotheses, projected-game sufficiency, the simultaneous
  finish as an algorithm, and upper constructions are supported by the
  arguments and checks here. Bounds concern installed copies only.
  No inference about physical systems or general hidden geometries
  follows without a calibration obeying these assumptions.

carrier: catalytic_tape
geometry: missing cells, coordinate fibers and adaptive transcripts
tape-native loop: borrow, disturb, extract, restore, plan, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
