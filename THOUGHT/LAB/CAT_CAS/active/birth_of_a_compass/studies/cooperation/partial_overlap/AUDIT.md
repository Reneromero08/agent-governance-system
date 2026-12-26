# The common baseline and deferred measurements

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

[Result](README.md) - [Protocol](PROTOCOL.md) - [Run](results.json) -
[Proof](Shared.lean) - [FormalGen](proof.json)

## Model and exact price

Use the [distributed model](../distributed_capacity/AUDIT.md#model)
with r >= 2 coordinate observers. Each ordinary peer has a distinct
tuple of local letters. Alphabet i has k_i >= 2 letters, of either
parity. Call one letter at each receiver its baseline, denoted 0
in local coordinate notation. When observer j is the target, the
exterior signal at i can belong to any nonempty set S_ij containing
this baseline. In code the private markers use bits 0 and 1, while
all exterior letters including the baseline have higher indices.
Every ordinary receiver has a single exterior letter.

Require every peer with exactly one nonbaseline coordinate.
Write L_i for those varying coordinate i. These disjoint lists
each have k_i-1 members. We study two cases.

* **Anchored.** The all-baseline peer is present. Any other
  distinct tuples may also be present.
* **Sparse.** The only ordinary peers are the lists L_i.

The learner sees a table of possible letters with anonymous rows
and shuffled local alphabets. It must name the family and one of its
two private settings using binary queries on installed, single-use
copies. Up to f replies can be inverted. For a fixed target and
fault schedule every allowed wiring must give exactly the same
transcript. The planner receives the supports reliably. A witness
for each calibration class can be made by choosing the ambiguous
exterior letters independently, but the proof only needs their
supports. No claim of realization in a binary tree is needed.

For an order of the coordinate observers, take D to be the remaining
set when i is next, including i. Define

    H_i(D) = {0} union all S_ij with j in D other than i
    t_i(D) = size of H_i(D)
    B(c,f) = sum of binom(c,a) from a=0 through f
    M(c,f) = 2^c - 2 B(c,f)
    U(c,f) = 2^(c-f-1).

Pay the least c >= 2f+2 with M(c,f) >= k_i and U(c,f) >= t_i(D).
In the sparse case, on **at most one** axis allow k_i to decrease
by one and t_i(D) to decrease by one with a floor of one. The
minimum price is the minimum sum over orders and allowed adjustments,
plus 2f+1 per ordinary peer. The adjustment can save at most one
copy because each capacity gains at least one slot per additional
copy. [The solver](partial.py) uses dynamic programming on the
remaining receivers and whether the adjustment is still available.
The [independent check](checks.py) enumerates all orders on the
generator labels and counts words explicitly.

## One common path through every controller

Assume a correct arbitrary adaptive strategy. Name the installed
copies per receiver c_i. The [private demand argument](../blind_deployment/Action.lean)
requires c_i >= 2f+1. Say a peer with exactly this stock is low.

Choose the same artificial reply process throughout. At each
coordinate receiver, apply its binary predicate to the local
exterior baseline. At each ordinary receiver, apply it to the
common exterior letter. Follow these answers to a terminal name u.
The choices are defined even at an impossible history. An algorithm
can be completed with arbitrary terminal answers there. In particular
the construction of this path does not assume a baseline target.

For any sublist L of L_i let e_i(L) be one if u lies outside the
family set consisting of i and L, zero otherwise. Let d(L) be the
number of low members in L. We need two inequalities.

### Every axis must reserve the same terminal answer

    2 B(c_i,f) + d(L_i) + e_i(L_i) <= 2^c_i.

The [old volume argument](../../geometry/observer_capacity/AUDIT.md#a-volume-bound-with-adaptive-questions)
charges the two private settings of i their remaining ball volumes
and each peer one unit when its lives sum to more than its remaining
copies. Lives count remaining errors plus one when possible, zero
otherwise. Initially exactly the low members carry units. At a
partial history, add one more unit if the terminal name from
following the baseline from that history is outside i and L.

At a leaf outside this set all other charges vanish, so its one
unit fits. A leaf inside uses the old bound. At a receiver other
than i, the baseline is possible from i and every exterior member
of L. Transcript equality makes this answer honest for each such
live setting. Even a charged peer whose own copy was spent retains
its charge by [Action.preserve](../blind_deployment/Action.lean).
The extra unit follows this very child. At i the private volumes
split exactly, each charged peer keeps its unit on at least one
child, and the extra unit follows the baseline child. Add both
child bounds. This proves the inequality at every node, including
the root. See `Shared.terminal`, `bound` and `reserve`.

### Some receiver can go first in any remaining set

For any set D with at least two observers, let T_i be the sublist
of L_i using the nonbaseline letters in H_i(D). We claim that some
i in D satisfies

    d(T_i) + e_i(T_i) <= U(c_i,f).

Follow the same baseline path until the first private setting
of any observer in D becomes impossible. This must happen before
or at termination because only one family can be returned. Each
such setting is being tracked in a fixed reference wiring. Outside
its owner it can always emit the baseline in some wiring. Transcript
equality thus makes the baseline answer honest while it is live.
Losing the setting costs its owner at least f+1 queries.

Until this event, every charged peer in every T_i keeps its unit.
At i itself each such peer shares its signal with some other live
member j of D, and j can also emit the baseline. The member j can
be different for each letter. The test must take the same value
on both letters since j remains possible. Away from i use the
ordinary exterior and private preservation argument above.

At the first affected i, apply the strengthened volume bound to
the remaining tree with T_i and drop the nonnegative private
charges. Its remaining copies number at most c_i-f-1. The extra
unit still refers to exactly the original terminal name. This
proves the claim. See `Shared.chase` and `Shared.first`.

### Reallocation cannot erase the bound

Let m_i be the number of non-low peers in L_i. Each pays at least
one extra copy. Account for those copies by setting w_i = c_i+m_i.
The first inequality gives

    w_i >= 2f+2
    M(w_i,f) >= |L_i| + e_i(L_i).

Indeed M(2f+1,f) is zero and L_i is nonempty. Increasing width
by one increases M by at least one. The second inequality gives,
for some i in each D,

    U(w_i,f) >= |T_i| + e_i(L_i).

Here at most m_i witnesses from T_i were non-low, U doubles at
each increment, and the extra unit for a sublist is no smaller.
For a singleton D the required one delayed slot is automatic.
Choose an eligible i and remove it, repeating on the remaining
set. These conditions give an order with those widths.

The lists consisting of i and L_i are disjoint, so at most one
can contain u. All the others have e_i(L_i) = 1. We have exactly
the ordinary thresholds, except that one axis may save one letter
in both. This proves the sparse lower bound. In the anchored case,
a low baseline target forces the baseline path to end at that
target by the same charge preservation argument. Every axis then
gets the full thresholds. Otherwise the baseline peer has at least
one extra copy, enough to raise the single exceptional width by
one. The price lower bound follows in both cases.

## Attaining the price

In a sparse panel one coordinate may merge its baseline with
a nonbaseline letter in H_i(D), or with any other letter when
t_i(D) = 1. Only one ordinary peer now sends the all-baseline
tuple. Every other peer still differs in some coordinate. This
realizes the possible adjustment to both thresholds. Repeating
such a merge on another axis would collide. The lower proof
applies even to strategies that do not use explicit merges.

Use a minimizing order. At a receiver with c copies assign the
entire tied set H to the branch with f+1 successive no replies.
Pad it with other letters if useful. The remaining c-f-1 bits
can encode U(c,f) values. Wait to ask those bits until all other
coordinate owners are impossible.

For each r from zero through f, the first yes after r no replies
has d = c-r-1 bits left and the owner has g = f-r inversions left.
This branch can take M(d,g) distinct untied letters. These slots
and the deferred ones add up exactly to M(c,f), by Pascal's
recursion for the two private balls. See `Shared.branches`.

The r-th test answers yes for either private marker and for the
letters assigned to this branch. If yes, send the two constant
suffixes of length d for the two private settings, and distinct
suffixes having more than g ones and more than g zeros for the
assigned letters. Every other exterior letter paid at least one
error to reach this branch, so use a common suffix with g ones
and at least g zeros for them. All predicates are constant on
the supports of every other live observer.

If a private word remains possible, write h for its suffix
distance and delta = g-h for its remaining allowance. The other
private word is impossible. Every exterior candidate has spent
at least delta+1 errors by the triangle inequality, including any
prefix mismatches. Give these candidates at most f-delta-1
inversions each. Finish with the [previous marker strategy](../distributed_capacity/AUDIT.md#a-controller-attaining-the-bound).
If delta = f, return the owner immediately. If neither private
word survives, or there were f+1 no replies, continue to the
next receiver.

After all owners are impossible, ask the deferred questions.
For each ordinary peer, compare its known letters to the actual
path of queries and subtract all mismatches from f. A negative
allowance rules it out. At most one peer retains the full
allowance since honest paths distinguish tuples. The same marker
strategy can now put that peer last. All ordinary peers have
2f+1 copies. Questions remain stable across every possible wiring.

## Checks

* The prior test's two six-letter observers were extended to
  every ordered pair of support sizes. All 36 full grids were
  renamed twice. Replays covered every target at zero or one
  faulty serial under the one-fault budget, including unused
  copies. Each size pair also had a sparse panel in one naming.
  The full and sparse trials account for 674,552 assignments.
* Three six-letter observers used the baseline and the 15 axis
  witnesses. Three matched sets of supports in two shuffles
  changed only three ambiguous table cells at fixed sizes. The
  replay covered 13,984 assignments. Transferring the smaller-union
  policy to the larger union failed the wiring check in both
  shuffles. Two further examples with alphabets (5,7) and (2,3)
  covered 59,254 assignments at two faults and 170,820 at three.
* For three ternary coordinates each of six directed supports
  has four options containing zero. The run covers all 4^6
  choices twice, with and without the baseline peer. The prices
  for f from zero through two were 16, 33, 53 with the baseline
  and 14, 30, 48 without. There were also 72 seeded panels of
  two through seven observers with mixed sizes. The analyzer
  refused disjoint supports without a common baseline, a missing
  witness, a duplicated tuple and an unsupported mixed panel.
* [Symbolic checks](checks.py) covered 1,299,603 first-yes branch
  and live-support combinations. They check the actual predicate
  values, prefix mismatches and distances to both private words.
  They verify the uniqueness of honest paths, transcript safety
  and budget inequalities. Concrete replays additionally call the
  controller on every listed assignment. The [small search](../distributed_capacity/game.py)
  tried all useful adaptive questions and all allocations through
  the first winning price on eight cases. It uses the earlier local
  private demand bound and no new price rule. The counts cover
  535,167 memoized states. All prices agree.
* The [Lean audit](proof.py) uses the existing pinned proof stack.
  `Shared.certificate` constructs the common widths and single
  exception from an arbitrary successful controller. `sparse`
  and `anchored` give the two lower bounds under the stated
  list, sensor and price-floor hypotheses. `branches` checks
  the suffix capacity identity. The identification of the lists
  with a concrete input, equivalence of the eligible-subset rule
  with a minimizing order, binomial interpretation, actual cost
  search and full correctness of the executable upper algorithm
  are separate mathematical and program checks. The catalytic tape
  transported the anonymous inputs and policies using the previous
  [loan apparatus](../../geometry/observer_capacity/shells.py).

carrier: catalytic_tape
geometry: unions of live supports, coordinate words and a common baseline
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
