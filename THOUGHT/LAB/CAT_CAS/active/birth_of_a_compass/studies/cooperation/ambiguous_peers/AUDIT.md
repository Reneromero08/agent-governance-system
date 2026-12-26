# Proof and checks for ambiguous exterior signals

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting

## What is being priced

Fix a finite nonempty set of families. A target consists of a family
and one private bit. Each family owns a receiver. Its two private
letters have masks 1 and 2. All other families emit letters from known
nonempty subsets of that receiver's exterior alphabet, disjoint from
the private letters. The exterior signal hides the private bit.
The possible letters may depend on an unknown wiring. The support
of each cell includes all its possible letters and no others.

One installed copy asks one yes/no question about the current letter
at its receiver. Each copy can be used once. Each root-to-leaf path
must fit the purchased stock vector. Up to f replies can be inverted.
For every target and fixed inversion schedule, require the correct
final pair and an identical transcript across wirings. The
[earlier lockstep lemma](../wiring_invariance/Switching.lean) then
allows the wiring to switch between questions. Calibration itself
is outside the price.

The [formal model](Ambiguous.lean) uses a reference wiring and functions
from wirings to letters. The marker assumptions ask for reliable
membership predicates and a way to read an owner's bit in isolation.
A support table has such a realization by taking wirings to be all
choices of one letter per exterior cell. Correlations are also allowed
when the cell supports are exact. The uniform transcript requirement
is essential. Correct output alone would allow two different
subtrees on different wirings.

## What the projected tree has to do

Designate a set of observers. At every remaining receiver the exterior
supports must intersect pairwise. Call those remaining families peers.
The solver makes every eligible receiver a peer. The theorem allows
keeping any of them as an observer as well.

A setting with v positive lives can still explain up to v-1 further
inversions. Initially each setting has f+1 lives. Subtract one from
an inconsistent setting, flooring at zero. A private bit can be queried
only at its owner. [Action.demand](../blind_deployment/Action.lean)
therefore requires at least 2f+1 copies everywhere. A peer at this
floor is low. A higher peer has at least 2f+2.

The projected tree asks only observer questions. Track both settings
of each observer and their lives. Track each low peer **only on its
honest path**. Every test must give a single value across the whole
support of every live observer setting and every tracked peer. Both
children must win. A leaf leaves at most one observer setting or a
single peer, or nothing.

### From a physical plan to the projection

Take any fitting successful physical plan. Follow a reference wiring.
When the plan asks at a peer, exterior settings still alive have a
common answer. Indeed, each live setting forces one value on its
support by transcript equality. Each pair intersects, so the two
values must coincide. This works even for {a,b}, {b,c}, {a,c}.

Take that exterior answer, suppressing the question. Maintain for
each tracked peer that the sum of its two physical lives exceeds
its remaining private stock. The inequality starts strict by one.
On its own question [Action.preserve](../blind_deployment/Action.lean)
keeps it strict in any winning continuation. At other receivers,
following the honest path leaves its lives unchanged. At least one
setting stays live, so every observer test really is constant on
the peer's support. This gives `agree`, `reduce` and `necessary`.

### From the projection to a physical plan

For an unresolved peer the two settings have equal physical lives v
until private readout. Maintain **2v <= c+1** for remaining stock c.
Call a candidate strong when it also has **2v <= c**.

1. **Screen high peers.** Ask membership of a high peer until a yes
   or until it dies. A no consumes one copy and one life. A yes
   leaves the tested candidate within the weaker bound and makes
   every other family strong. In that event finish by repeatedly
   testing any live rival to the current default. A yes changes the
   default. A no keeps the rival strong. When one family remains,
   repeatedly ask for the private bit until one setting dies. For
   unequal remaining lives this needs at most their sum minus one.
2. **Ask the next observer question.** Start with the raw reply as
   the intended edge. Every peer whose honest answer disagrees has
   just lost a life without spending a private copy. Such a peer
   is strong. The actual lives of each observer setting are bounded
   above by its lives in the intended projected child.
3. **Resolve every live opponent.** Ask membership of one such
   peer. A no leaves it strong. A yes flips the intended edge.
   The queried peer now agrees and still satisfies the weaker bound.
   Every other family loses one life, so newly opposing peers are
   strong. For any observer setting, switching the projected child
   can lower its allowed lives by at most one. This is exactly what
   the positive membership reply has already charged it.
4. **Commit only when all survivors agree.** Each check spends a
   copy. The loop terminates with every live peer on its honest path.
   Thus the next predicate can safely ignore every departed peer.
   At a projected leaf one observer setting suffices, or the sole
   surviving peer can afford its private bit.

The stronger rule supersedes the [earlier reserve check](../recovery_vote/AUDIT.md)
for this input class. Even a rival with enough private stock for a later
decision can invalidate the very next question.

In Lean, `Safe` records these bounds. `arbitrate` proves the loop by
induction on total remaining stock. `lift` recurses on the projected
tree. `screen`, `sweep` and `solo` cover the private phases. `realize`
converts the winning derivation into an actual `Wiring.Plan` with
a pathwise stock guarantee, a correct answer and a uniform transcript.
`equivalence` gives the iff for each stock vector and each finite f.
It uses a finite list containing all family names. The two directions
together give equality of minimum installed costs.

## Why the optimizer can search fewer states

[resolve.py](resolve.py) enumerates stock above the floor by increasing
total. It suffices to spend at most n-1 extras for n families. Giving
all but one family an extra copy allows the private sweep. Each high
peer needs only one extra by the construction above.

* Pick the low set **before** merging overlaps. Removing a high peer
  may disconnect two previously linked supports. The earlier
  [pair bound](../../phase/calibration_stock/Inventory.lean) rejects any pair
  at the floor that intersects at every third receiver.
* At each node merge the currently live supports that intersect.
  Every union of components is a valid yes set and every valid
  predicate agrees with such a union on all live letters. Complement
  swaps the branches. A constant test can be removed by following
  the unanimous honest reply.
* Check private capacity. For w remaining copies at an observer and v
  lives at one of its settings, reserve the sum of binomial coefficients
  C(w,j) for 0 <= j < v. The two settings' reservations must fit in
  2^w. To see this, take truthful replies elsewhere and pad early
  stops to width w. Each allowed subset of wrong answers gives a
  different word for that setting, and correctness makes the two
  word sets disjoint. The bound is used only to reject a bank.
* Memoize remaining observer widths, observer lives and the tracked
  peers. A separate [checker](validate.py) traverses both children,
  recalculates live labels and tests constancy without that pruning.

## When the graph gives the price

Take r designated observers with full support for each other and m >= 1
peers. At each observer, draw an edge between peers whose exterior
signals intersect. A subset can be separated recursively if it has
size at most one or some observer partitions it into two nonempty
parts without cutting an edge and each part can be separated recursively.
Let t be the largest size of such a subset.

**Lower bound.** Low peers must be recursively separable. Restrict
the projected tree to their honest paths and contract one-child
steps. Every split respects the live overlaps. A low peer forces all
r observers to pay an extra copy by the pair bound. Without any low
peers, all m peers and at least r-1 observers pay an extra, since any
two observers conflict. Either way, at least r+m-t extras are needed.

**Attainment.** Keep a maximum separable subset low. Give each
observer and each excluded peer one extra. Test membership of those
upgraded families first. Any positive goes to the private sweep.
After f+1 negatives per upgraded family only the selected peers
remain, with f+1 unused copies at each observer. Use the recursive
splitting tree in the projection and apply the physical construction.
This works when a maximum tree uses at most f+1 questions per
observer along every path. A sufficient condition is f+1 >= t-1.
Under this condition the price is

    (r+m)(2f+1) + r + m - t.

For two complementary graphs a split without an edge across it in
one graph is either a disjoint union or a complete join in the other.
This is precisely the recursive definition of a cograph. Equivalently,
it contains no induced four-vertex path, a standard characterization
reviewed by [Contreras-Mendoza and Hernández-Cruz, pp. 1-2](https://arxiv.org/pdf/2104.07852#page=2).
The quantity m-t is the minimum number of vertices to delete to get
a cograph. In the experiment those vertices are screened individually
and remain valid targets. The graph characterization is established
mathematics. The model-specific result is the purchase formula.

### The four-peer boundary

At m=4 and f >= 1, two spare questions per observer suffice for any
maximum separable subset. For three or fewer peers any binary tree
has depth at most two after contracting redundant steps. For four,
a 2+2 split also fits. Otherwise single out an isolated vertex in
one graph. If the remaining three form a connected component, split
them using the other graph, then split the last pair wherever possible.
If there are two isolated vertices, a 2+2 split is available. These
cases exhaust disconnected graphs on four vertices. Thus all twelve
labeled paths require one exclusion and all 52 other graphs require
none. At the two extremes one designated observer is itself eligible
for projection as a peer. The bound with both designated still applies.

At f=0 and eight copies, all four peers have to be low and both
observers have two copies. Until one observer is ruled out, the full
reciprocal supports force the same answer from every peer at both
receivers. Ruling out that first observer on their common branch
uses at least one of its own copies. Call the retired observer A.
While the other observer B survives, A cannot split the peers. Thus
at the first peer split, either both observers have retired and at
most one copy each remains, or B alone survives and has to be the
one splitting them.

If B has only one question left and still has a live setting,
whichever child contains that setting cannot keep even one peer.
A cannot distinguish that setting from any remaining peer, so this
cannot be a nontrivial first split. With both copies unused, B can
use its two private settings to share the first split. If B sends **both** settings to one side then that side
has room for no peers there. While B lives, A still cannot split
those peers and the last bit at B must distinguish the settings. If
B divides its two settings between sides, each side can accommodate
at most two peers. The final question at B must isolate its remaining
setting from all peers there because A sees B's full exterior support.
After that, A has at most one question for those peers. Hence eight
copies require a 2+2 split in one graph followed by two pair splits
in the other. This forces a matching and its complement. These
six arrangements also suffice by testing the observers first.
The remaining 58 prices of nine are checked by the full projected
search. This clean classification was identified after the run.

## Scope and receipts

* [Protocol](PROTOCOL.md) at `5e83d08a`. [Results](results.json)
  store the plans and traces for both matched examples. Graph masks
  use the edge order AB, AC, AD, BC, BD, CD. The triangle is 11 and
  the path is 41. Each graph edge gets a fresh shared letter and
  each peer support is padded to three. All ordinary receivers have
  pairwise intersecting exterior supports with empty total intersection.
* The solver used 56,814 distinct memoized states summed across
  295 optimizations. Every original graph was replayed at f=0,1,2
  and 72 additional renamings were replayed. These 264 runs cover 470,172
  assignments. Nine old prices, six small raw games and 16 additional
  noncomplementary replays contribute 226,582. The latter include a
  three-fault case. A replay enumerates every target and every set
  of at most f faulty installed serials, including unused ones.
  It checks stock, correct decoding and the entire support at each
  question. The count includes repeated tables and traces.
* In the [negative control](validate.py), the one-fault controller
  from the previous domain takes the first answer and settles
  remaining rivals at the leaf. We deliberately supply it with
  multiletter signals. In 184 assignments it splits a still-live
  support. Each such case stops at the first invalid question.
  These are transcript failures. A wrong final label is not inferred.
  In the triangle trace the target is family 5 with bit zero, serial
  2 is inverted, and mask 392 cuts support 28 at receiver 1. The
  repaired trace checks membership, reverses the branch and resolves
  the private bit with no new stock.
* [Direct minimax](direct.py) retains both settings, every remaining
  stock and all faulty branches for all six families. It independently
  generates assignments to whole supports, rejects inconsistent
  assignments and uses the earlier private and two-family bounds.
  Reordering banks and trying the reply preserving more tight
  families first made the matched comparison tractable. Initial
  exploratory runs of the old unrestricted search and the first
  direct ordering were interrupted for resource use. The final
  direct solver completed all four matched prices. Six smaller
  instances also agree with the [old raw search](../distributed_capacity/game.py).
* [graphs.py](graphs.py) checked 2,097,150 nonempty subsets across
  33,866 labeled graphs of order two through six. Recursive splitting
  agreed with scanning for induced four-vertex paths on every subset.
  On six vertices 5,504 graphs need zero exclusions, 23,880 need one,
  and 3,384 need two. These are combinatorial checks. The experiment
  did not deploy every graph of order five or six.
* The [FormalGen receipt](proof.json) checks the pinned Lean stack
  and its axiom lists. The graph formula, numerical search and the
  correspondence between the executable and Lean remain separate
  mathematical arguments or checks. The [tape](../../geometry/observer_capacity/shells.py)
  transports inputs and plans and verifies restoration. The formal
  proof and the graph census run independently of that transport.

carrier: catalytic_tape
geometry: live support intersections and recursively separable subsets
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
