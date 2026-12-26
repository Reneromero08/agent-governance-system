# Price of a dependency cycle

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

[Result](README.md) - [Protocol](PROTOCOL.md) - [Run](results.json) -
[Lean](Grid.lean) - [Kernel receipt](proof.json)

## Model

Keep the [single-observer assumptions](../../geometry/observer_capacity/AUDIT.md).
Every target family has two private settings. Its own receiver sees
distinct markers, and every other receiver gets an exterior letter
independent of the setting. All possible letters form a support.
One installed copy can answer one arbitrary binary predicate on
its local letter. For a fixed target and up to f inversions the
entire transcript must be independent of the allowed wiring. This
is the [earlier transcript model](../wiring_invariance/README.md).

There are r >= 2 coordinate observers and N ordinary peers. At
ordinary receivers all exterior targets have a common fixed letter.
Each peer has a distinct tuple over r alphabets with even sizes
k_i >= 2 and one designated baseline in each. Observer i sees
coordinate i of the tuple. For every i, include all k_i-1 peers
differing from baseline in precisely coordinate i. Call these
peers L_i. They are disjoint across i. The all-baseline tuple
and any other distinct tuples are optional.

At i a different observer j either signals the baseline or can
signal any of the k_i letters. The latter means j -> i. Supports
can be realized, for instance, by independent choices of the
unrestricted entries in a wiring. No independence is used by the
lower bound. [Inference](planner.py) checks these conditions under
shuffled names. It tries a baseline one change away from some
ordinary tuple, since the required witnesses guarantee such a
tuple. The input contains neither a coordinate list nor an order.

## Exact rule

Write X = 2f+2 and let B(c,f) be the number of binary words of
length c with at most f ones. Define

    M(c,f) = 2^c - 2 B(c,f)
    U(c,f) = 2^(c-f-1)
    b_i = least c >= X with M(c,f) >= k_i
    h_i = least c >= X with U(c,f) >= k_i.

The first capacity reserves both private balls. The second pays
for f+1 membership questions first. At c >= X, fix the first
2(f+1) positions in pairs, each pair 01 or 10. All suffix bits are
free. This supplies U(c,f) words with more than f ones and more
than f zeros, so b_i <= h_i.

For any set F meeting every directed cycle, its cost is the sum
of h_i on F and b_i elsewhere. The minimum total installed stock is

    N(2f+1) + minimum cost over such F.

This includes the cost of identifying private settings at the
coordinate observers. It allows arbitrary redistribution of copies
and adaptive stopping. The planner uses subset enumeration, which
can be exponential in r.

## Why every controller must pay

Let c_i be the stock at observer i. Each family needs at least
2f+1 by [Action.demand](../blind_deployment/Action.lean). Call a
peer with exactly that stock low. Write d_i for the number of low
peers in L_i.

**One coordinate at a time.** At every receiver p other than i
there is a common letter possible from i and every exterior peer
of L_i. At another coordinate receiver it is the baseline. Apply
the [volume argument](../../geometry/observer_capacity/AUDIT.md#a-volume-bound-with-adaptive-questions)
to these candidates alone. Extra candidates outside this list do
not interfere with the adversarial answer. Thus

    d_i + 2 B(c_i,f) <= 2^c_i.

At a partial history, charge one unit to a peer when its two
remaining lives sum to more than its remaining copies. A setting's
lives are one plus its remaining error allowance, or zero if dead.
Even later, the sum of such charges on L_i alone cannot exceed
two raised to the remaining width of i. This follows by dropping
the nonnegative private terms from [Grid.bound](Grid.lean).

**Follow a cycle.** More generally take a nonempty set D of
observers with an incoming edge from D at every member. Keep the
first private setting of each member as a reference until one
dies. For any next receiver p choose a member m of D as follows.

* If p belongs to D, take a predecessor m in D. Its support at p
  intersects every exterior support on the chosen axes.
* Otherwise take any member. At any coordinate outside D all
  chosen witnesses have the baseline, and it belongs to every
  chosen observer's support. At ordinary receivers all exterior
  letters agree.

Answer as m's first setting. The transcript condition makes the
predicate constant over each living setting's support. Intersection
therefore makes this one answer honest for all live exterior
members and all live exterior witnesses on these axes. A charged
peer whose own copy was spent also keeps its charge by
[Action.preserve](../blind_deployment/Action.lean). Thus every axis
retains at least d_i charges along this history.

A terminal node cannot have the first setting of two distinct
members alive. Some i in D must have lost its first setting, and
this can happen only after at least f+1 questions at i itself.
The remaining width bound now gives

    d_i <= U(c_i,f).

This argument can follow different paths for different cycles.
The predicate above depends only on the initial stock and the
witness lists. The set F of **all** i satisfying it meets every
cycle at once. [Grid.chase, breakCycle and blockedBy](Grid.lean)
formalize this point.

**No saving through reallocation.** On each axis the k_i-1-d_i
non-low witnesses already pay at least one extra copy apiece.
We claim

    c_i + (k_i-1-d_i) >= b_i, and >= h_i if i belongs to F.

At c = 2f+1 the two private balls fill the binary cube. From this
width onward M increases by at least one at each step, by
[Capacity.increment](../../geometry/observer_capacity/Capacity.lean). It is
always even. At width b_i-1 the capacity is below k_i and hence
at most k_i-2. Each further step down costs at least one more
possible low peer. This proves the first inequality. For h_i > b_i
apply the same reasoning to U, which doubles each step and is
even at h_i-1. For h_i = b_i the first bound suffices. This is
where even alphabet size matters.

The lists L_i do not intersect. Summing these charges, then
charging 2f+1 for each remaining ordinary family, gives the stated
lower bound. [Grid.lower](Grid.lean) sums bills in this grouped
order. Its hypotheses include the local overlap conditions, width
floors and a lower bound on the cost of every cycle-hitting set.
`Grid.evenFloor` converts the threshold conditions to floors for
k_i-1 witnesses. The three six-letter thresholds also have direct
certificates. Identifying the grouped lists with a given panel and
computing the finite graph optimum are separate checks.

## A controller attaining the bound

Give every ordinary peer 2f+1 copies. Give each observer in an
optimal F its h_i copies and the others b_i. The latter observers
admit a topological order after removing F. The controller uses
three operations.

1. Screen each i in F with membership tests. If any test returns
   yes after r negative replies there, the owner has at most f-r
   errors left and every other surviving target at most f-1. Use
   the [positive branch](../../geometry/observer_capacity/PACKING.md#exact-price-for-arbitrary-overlaps-at-one-receiver).
   After f+1 negative replies the owner is impossible. Retain the
   remaining copies for step 3.
2. Process all unscreened observers in topological order. Whenever
   a block starts, all its incoming blockers are impossible as
   targets. Its exterior letter is stable on every survivor. Assign
   the two settings of its owner the constant zero and one words
   of length b_i. Give each exterior letter a different word with
   more than f zeros and more than f ones. Send the bits by predicates.
   If the received block is within distance d <= f of a private
   word, that is the only possible setting of the owner. At d = 0
   return it. Otherwise the owner has at most delta = f-d errors
   left. Every other possible target needed at least f+1-d
   inversions in this block, leaving at most d-1. Finish as below.
   If both private words are impossible, continue.
3. All coordinate owners are now impossible targets. Read the
   coordinates of screened observers with their remaining h_i-f-1
   copies, using distinct binary words. The aggregate coordinate
   words across steps 2 and 3 distinguish the peers because their
   tuples are distinct. Give each peer the allowance e = f minus
   its Hamming distance from the actual aggregate replies. Drop
   negative allowances. At most one peer can have e = f.

**Finishing a branch.** If a coordinate owner survives in step 2,
leave its known setting for last. In all other finishes put delta
equal to zero. For each remaining family with both settings possible,
test each private setting's marker e+delta times. The marker blocks
for different labels have disjoint positions. A label with u tests
and a hits in its own block disagrees with u+T-2a indicator replies
when T are positive overall. A viable label must have disagreements
at most its allowance. If strictly below, it is unique by the
[marker distance argument](../../geometry/observer_capacity/AUDIT.md#attaining-the-bound).
This includes the fixed owner's zero-length marker block with
allowance delta. Otherwise the true label has spent its allowance,
so an honest membership scan followed by the private bit suffices.

In step 1 the screen owner goes last and needs at most
r+1+2(f-r)+1 <= 2f+2 copies. The other families need at most
2(f-1)+2 when f is positive. At zero faults only the owner remains.
In step 2 each remaining exterior family needs at most
2((d-1)+(f-d))+2 <= 2f+1. In step 3 save a peer with largest e
for last. It needs 2e+1 copies, and all others have e <= f-1.
All tests are constant over the supports of surviving targets,
including when the earlier answer was a lie.

## Independent checks

* [Graph sweep](experiment.py). All loopless directed graphs on
  2, 3 and 4 labeled observers use six letters and the disjoint
  axis witnesses only. Across the 4,096 four-observer graphs, the
  extra prices at one inversion were zero, one, two and three on
  543, 2,632, 920 and 1 panels respectively. At two inversions
  all extra prices were zero. This agrees with the capacities at
  X = 6. [The independent pricing code](coordinate_cases.py)
  enumerates legal words by width and checks reallocations below
  the thresholds. It minimizes over elimination orders by dynamic
  programming. An observer whose predecessor remains when removed
  pays h. Such observers meet every cycle. Conversely placing a
  cycle-hitting set first and then using topological order incurs
  at most that set's cost. This verifies the equivalence of the
  two finite optimizations.
* Six other named cases and 100 seeded mixed-size cases cover
  up to ten observers, alphabet sizes through 20 and allowances
  zero through three. Missing witnesses, duplicate coordinates,
  an odd alphabet and a partial overlap were declined. Declining
  indicates that the pricing rule was inapplicable.
* [Verification](validation_grid.py) checked 1,276,320 live
  support cells in the registered policies, including exterior
  constancy, distance from private words, unique signatures,
  30,336 first-positive positions and 38,647 private-distance
  cases. The inequalities above check continuation budgets for
  all answers. This avoids exhaustively running every long path.
  The concrete trials include 36,024 assignments on the paired
  6 x 6 panels at allowances zero and one, 59,598 on the full
  6 x 4 x 4 at one, 214,280 on the sparse 10 x 10 at two and
  170,820 on the full 2 x 2 at three. A first attempt overflowed
  a one-byte serial in the log. The final run and replay use
  32-bit serials. Fault choices include unused copies.
* [Small games](game.py) use two binary coordinates, the two
  ordinary axis witnesses and all four directed graphs. The
  independent search tries all copy allocations starting at the
  private minimum and all binary predicates constant on current
  live supports. A constant question can be skipped by following
  its honest child and saving the copy. Complementary predicates
  have exchanged subtrees. The two private settings at any family
  can also be swapped. All eight prices agreed at zero and one
  inversion. These games check the method on small examples where
  the cycle surcharge itself is zero.
* [Added comparison](comparison.py). Replace each disabled coordinate
  row by a single exterior letter. The [earlier packing bound](../../geometry/observer_capacity/PACKING.md)
  now applies. With one active coordinate the six distinct ordinary
  letters exhaust the possible separation at that observer.
  With neither active only one low peer is possible. The same
  shuffled records, private markers, target definitions and fault
  rule are used. Each joint replay digest matched the registered
  result. The 135,584 additional assignments count both graph
  variants and both namings, including repetitions where disabling
  a signal removes the distinction between the variants.
* [FormalGen](proof.py) checks the full Lean source and declaration
  list and limits the axiom dependencies to propext, Classical.choice
  and Quot.sound. The general lower argument is formal conditional
  on the stated hypotheses. The word-count interpretation, network
  recognition, finite minimization, full constructive strategy and
  agreement with actual Python execution are outside the kernel.
  The tape transports anonymous panels and policies in the same
  [loan apparatus](../../geometry/observer_capacity/shells.py) as the previous
  experiment. The clock cost of this procedure is outside the bill.

carrier: catalytic_tape
geometry: directed overlaps between coordinate observers and a fault budget
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
