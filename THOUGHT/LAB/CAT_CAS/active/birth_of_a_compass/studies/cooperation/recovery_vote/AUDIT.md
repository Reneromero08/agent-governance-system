# Why early checks preserve the minimum

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting

[Report](README.md) - [Protocol](PROTOCOL.md) - [Controller](deploy.py) -
[Search](purchase.py) - [Proof](Recovery.lean) - [Receipt](proof.json)

## Claim

Use the finite calibrated model of the [preceding study](../peer_projection/AUDIT.md#the-projected-game).
There are at least two families. Each target has a private binary
setting visible only at its own receiver. The two private markers
are stable and disjoint from all exterior letters. Each receiver has
an installed stock of single-use binary predicates on its letter.
At most f physical replies are wrong, in arbitrary positions.
For any target and fault pattern the whole path must be identical
across every wiring consistent with the supplied supports.

An ordinary receiver sees one fixed exterior letter whenever any
other family is the target. An ordinary target has one fixed letter
at each informative receiver. Repeated vectors are allowed. All
other targets can have arbitrary nonempty exterior supports. No
distribution on targets, errors or wirings is used.

For every nonnegative integer f and stock vector at or above the
private floor 2f+1, the following are equivalent.

1. A physical strategy works.
2. There is a successful projected tree using the informative stock.
   Each informative setting remains possible for f disagreements
   and requires a constant answer over its support while live.
   Each ordinary target at the floor, called a low peer, follows
   just its honest path. Each leaf contains at most one informative
   setting or one low peer, counting them together.

The forward implication is [Projection.necessary](../peer_projection/Projection.lean).
Private stock below the floor is impossible by
[Action.demand](../blind_deployment/Action.lean). We prove the reverse
implication constructively. In particular any ordinary stock above
the floor can be reduced to 2f+2. The two optima are equal. All
claims concern installed copies. The search may be expensive.

## First remove the extra-stock ordinary targets

For each such target ask up to f+1 membership questions. All no
answers eliminate it. On the first yes after r negatives the owner
has at most f-r errors left and everyone else still in the game has
at most f-1. Use the [marker finish](../../geometry/observer_capacity/AUDIT.md#attaining-the-bound)
with this owner last. It has at least 2(f-r)+1 copies remaining.
Every other remaining family has at least 2(f-1)+2. When f=0 the yes
simply requires reading that owner's private bit. All these tests are
constant on exterior signals. Thus only the all-negative path needs
a projected tree. It leaves the remaining stocks untouched.

## A physical branch and a projected branch

Keep a set K of low peers whose honest path agrees with the simulated
tree so far. Track three physical quantities even for peers outside K.

* d_i counts mismatches if low peer i were the target. All early
  questions have the same answer for its two private settings.
* s_i counts early membership questions used at i.
* D begins at f. Every positive membership check reduces it by one.
  Any informative target must pay for every such reply.

At the beginning of every simulated step we require

    s_i <= d_i                             for every low peer
    s_i + D < 2 d_i                        for i outside K.

Also, any physically possible informative setting is alive in the
projected tree and has at most D errors remaining. These conditions
hold at the root with K equal to all low peers.

Ask the projected question physically. Let b be the raw reply,
initially also the tentative branch. Add one to each d_i whose fixed
letter predicts the other reply. The old inequalities still hold,
and inside K every peer currently opposing b satisfies d_i >= s_i+1.

While some opposing j inside K has 2d_j <= s_j+D, ask j's membership.
Such a peer must have s_j+2 <= D and d_j < D. Hence it has spent at
most f-2 of its 2f+1 copies and is still possible.

* On no, increment d_j and s_j by one. It remains an opponent, and
  its advantage 2d_j-s_j grows by one.
* On yes, increment s_j and every d_i for i other than j. Decrease
  D by one. Flip b. Peer j now agrees and still satisfies s_j <= d_j.
  Every newly opposing peer received a mismatch, giving d_i >= s_i+1.
  The strict inequality for departed peers is preserved in either case.

No new informative copy is used by a reversal. Each check decreases
the sum over peers of f-s_i by one. With positive f no peer uses more
than f-1 such checks, and D can never go below zero. For f=0 or 1
no check is needed. At termination retain only the members of K that
agree with the final b. Every departing peer has the strict inequality.

For an informative target each membership check has honest answer
no. An actual yes therefore costs one error, which covers the change
of the simulated bit. More formally, a setting's physical lives after
the raw reply are bounded by its projected lives on the raw child.
On a reversal the projected count changes by at most one and the
physical count drops by one, floored at zero. This preserves domination
over any number of reversals. The same inequality holds for D+1.
Thus every physically live informative setting remains covered by
the projected support constraint at every next question.

This is a controller on observed bits. The possible wiring never
enters its state. The arguments above ensure that the next predicate
is constant over the support of every possible target. Induction on
the path gives transcript equality for fixed physical faults.

## Leaves

Discard any low peer with d_i > f. Write e_i = f-d_i for remaining
errors and c_i = 2f+1-s_i for remaining copies.

**One informative setting.** Every low peer has left K. The strict
inequality gives

    c_i >= 2 e_i + D + 2.

Use [settle](../peer_projection/margin.py) with allowance D for the
informative label. It may be an overestimate. Its proof first tests
each peer's two private markers e_i times each. The remaining contest
costs at most D+2 more copies at each peer. This is exactly the
[private margin proof](../peer_projection/AUDIT.md#the-private-margin)
with actual remaining stock, even if some private copies have already
been spent. The previous failure occurred when this inequality was
postponed until after the last informative question.

**No informative setting.** At most one low peer can remain in K.
Its weak inequality gives c_i >= 2e_i+1. Every other surviving peer
has c_i >= 2e_i+2. Use [finish](../distributed_capacity/planner.py),
placing the member of K last when possible. If no such peer remains,
any survivor can be last. When no target is possible the path is
irrelevant and may be completed arbitrarily.

## Physical control

Rebuild the original failing tree using the same [masks](../peer_projection/margin.py)
and the same anonymous tables. Its membership question is followed
by 2f+1 informative bits. When the membership answer is yes, ordinary
targets all send zeros for the rest. The control reserves no early
checks. One all-zero suffix leaves a private shortage for each of
f=2,3,4. We keep that suffix in the projected tree.

At f=2, target label 0 and physical error at serial 10, the first
informative answer is a false yes. A check of receiver 0 gives an
honest yes. With reversal disabled the terminal label is 4. Under
that hypothesis one error remains and peer 0 has one error left as
well. Its four remaining copies cannot cover the five required.
Enabling reversal follows the no child and identifies label 0.

At f=3 with only serial 15 inverted (see the recorded physical serial
list), the second informative reply separates the two peers. A false
positive check reverses the tentative branch. The other peer's honest
yes brings it back. Both checks remain in the actual transcript.

## Purchase search

[The optimizer](purchase.py) tries increasing total extras over the
private floor. For a fixed informative allocation, every ordinary peer
left out of the projected game costs one extra. The budget sets a
minimum number of ordinary targets to keep.

At a node store informative stock, informative lives, the honest
peer pool and a required count. Every peer has exactly one honest
child. To keep k peers under a question, try all splits k0+k1=k
within the child capacities. Each child may keep any qualifying
subset of its own disjoint pool. Feasibility is monotone in the
required number. If a child has failed at a given count, do not
ask it for more. A successful root identifies the purchased subset
by its marked leaves. The schedule is transmitted with the fixed
peer letters on the catalytic tape.

The search covers binary partitions of the connected components
of overlapping live supports, up to complement. A test needs the
same bit on every support and therefore on every such component.
A constant question can be dropped by taking its honest child.
Its two settings use a family's private markers only at its owner.
Distinct ordinary targets with identical vectors cannot both stay
on the same honest path, so one representative suffices.

Two low families must have disjoint supports somewhere outside
that pair by [Inventory.cover](../../phase/calibration_stock/Inventory.lean).
Discard conflicting low allocations and peers incompatible with a
low informative family. The [fiber bound](../peer_projection/AUDIT.md#searching-the-game)
limits each child's count further. Along a line differing only at
a receiver with w copies, at most 2^w distinct obligations fit.
When all other coordinates on that line can support the receiver
as a target, subtract its two remaining private volumes. These
are the sums of binomial(w,j) for j strictly below each setting's
current lives. Each private volume splits by Pascal's recursion.
These bounds only remove infeasible demands. The first successful
price is minimal, and giving every family one extra copy is a
finite ceiling by ordinary membership screening.

## Why the cube counts are 2, 48, 336, 343

This classification was derived after the sweep. It concerns just
three binary coordinate receivers and two opposite ordinary targets
000 and 111. The six directed exterior signals among the observers
can each be 0, 1 or either. Each receiver sees the corresponding bit
of each ordinary corner. Each family has a private setting.

Call an observer free if its two signals at the other receivers are
fixed and opposite. Of the nine possibilities per observer, two are
free. A free observer is exactly one that can coexist at the floor
with both corners under the pair conflict test.

Two free observers can coexist if the remaining receiver sees them
as opposite. When two observers can coexist with just one ordinary
corner, the remaining receiver must also see them as opposite.
One of those two signals matches the corner. Its sender must differ
from that corner at the other receiver, so at least that sender is
free. When all three observers coexist at the floor, their signals
at each receiver must be fixed and opposite. At least one observer
must then be free. Otherwise each observer would send a constant
bit to both others, requiring three pairwise distinct binary values.
If the three coexist with a corner, each observer must send the
opposite of that corner at least once. There are exactly three
such signals among the six, so each sends one and all are free.

Consequently a maximum set allowed at the floor by the pair test
can always include both corners. With no free observer it has size
two. With a free observer it has at least three. Reaching four
requires a coexisting free pair. Five requires all three pairs.
There are 7^3 = 343 panels with no free observer. For each of three
pairs, two choices of their signals make a coexisting free pair,
with nine choices for the third observer. If two pairs qualify then
all three qualify, since each of the three observers must send
opposite fixed bits and the two pair conditions force the third.
This happens in two cyclic orientations. Exactly one pair qualifies
in 3*(2*9-2) = 48 panels. The other 336 have at least one free
observer and no qualifying pair.

### Attaining the pair bound for any f in this family

Give all upgraded observers 2f+2 copies. Keep both corners low.

* **Three low observers.** The three private edges and both corners
  partition the cube. Each receiver sends its coordinate, using the
  setting as its own coordinate. Repeat 2f+1 times and take the
  majority at each receiver. An ordinary corner still has its full
  private stock.
* **Two low observers.** The upgraded receiver sees all remaining
  families at fixed binary letters. Encode its private settings by
  constant words of length 2f+2, and those two letters by complementary
  words each with f+1 ones. Within distance j <= f of a private word,
  the owner has at most f-j errors left and each alternative at most
  j-1. Use the earlier private marker finish or return immediately
  when j=0. Otherwise the upgraded family is impossible and the
  exterior bit is determined since the two exterior words differ
  everywhere. Use majorities at the low observers. Their private
  edges are disjoint at the upgraded coordinate and avoid both
  corners because the two senders are free.
* **One low observer.** First screen the upgraded observers as in
  the opening argument. With all negatives there are f+1 copies
  left at each upgraded receiver. Repeat each of their coordinates
  f+1 times and the low observer's coordinate 2f+1 times. Its two
  private words differ in 2f+1 positions. Both corners are at least
  f+1 away from either private word because the low observer is
  free. The corners are at least 2f+2 apart. Use the same private
  marker finish near a private word. Otherwise only one corner can
  remain, and it still has its full private stock.
* **No low observer.** Screen all three. After all negatives the
  remaining f+1 copies at each receiver distinguish both corners
  by repetition, followed by private majority.

This all-budget argument is specific to the opposite corners. The
729-case numerical test used the general optimizer and controller
at f=2. The column classification and direct constructions were
not used to choose questions.

## Scope of verification

* The [protocol](PROTOCOL.md) at `6335f4ec` preceded the run.
  [Results](results.json) contain 765 optimized purchases. Sixteen
  prices agree with the earlier optimizer at zero or one error.
  Independent bounds checked 753 prices, overlapping four of those
  comparisons. These include all 729 opposite-corner panels and the
  earlier [reciprocal squares](../peer_projection/AUDIT.md#the-two-square-prices).
  At side nine, two fresh names for each geometry gave 372 copies
  for diagonal gaps and 373 for clustered gaps.
* The optimized plans used 232,597 memoized states. Exhaustive
  physical replays covered 3,181,260 assignments, with 2,844,930 in
  the cube alone. The three historical controls add 156,534 for a
  total of 3,337,794. The 5,316 sampled assignments are separate.
  [The inherited replay](../peer_projection/audit_plan.py) exhausts
  combinations of physical copy serials through the allowed budget.
  [Additional checks](testbeds.py) track actual and projected bits,
  membership use, support constancy and private answers. Sampling
  uses every label and every fault count on the indicated panels.
  Assignments include unused faulty copies and repeated cases across
  namings or controllers. Only the explicit broken control disables
  reversal. The optimizer rejects changing ordinary peer letters,
  private alphabet overlaps and negative fault budgets.
* The [Lean proof](Recovery.lean) uses the earlier projection stack.
  `process` proves a check phase terminates and preserves the
  invariants. `lift` and `compile` construct `Ready` certificates from
  arbitrary projected trees. These allow only informative questions
  constant on live supports, early membership within the reserve,
  and leaves with the correct residual stock and informative setting
  bounds. `normalize` combines this with the earlier necessity theorem.
  [FormalGen](proof.json) checked 137 declarations, including the
  11 new ones. The interpretation of peer counters as actual mismatches
  under stable letters, the initial screening, final marker algorithms,
  cost search, cube classification and Python execution are separate
  arguments or checks. The kernel certificate ends at the paid private
  decision. No formal equivalence between Python and Lean is claimed.
* The [tape transport](../../geometry/observer_capacity/shells.py) carried anonymous
  inputs and controllers. A fault changes a reply without permanently
  changing calibration. The result leaves open efficient search on
  larger alphabets and how much of the reduction survives when an
  ordinary target can send several letters at a receiver.

carrier: catalytic_tape
geometry: honest paths, paid disagreements and private reserves
tape-native loop: borrow, disturb, extract, restore, optimize, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
