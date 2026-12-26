# Audit of the single-observer price

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting

[Results](README.md) - [Protocol](PROTOCOL.md) - [Machine record](results.json)

## Assumptions

Let n >= 2. Each family has two private targets. The owning receiver
sees distinct, stable private markers 0 and 1. Any other receiver
sees the same external letter for both settings, with a nonempty
support across wirings. No external letter equals a private marker.
The planner is given the support table, in a different local alphabet
at each receiver. Calibration is fixed and reliable.

An installed copy answers a binary predicate of that observer's
letter once. Up to f replies may be inverted. The decision must be
correct, and for the same target and faults the entire deployment
transcript must agree across all wirings. This is the earlier
[identical-transcript requirement](../../cooperation/wiring_invariance/README.md).
Every constructed predicate has a fixed value for each possible
target over its support, so it also works under switching.

Assume that at every receiver except q there is a common letter
possible from every other family. Different targets can realize it
in different worlds. At q suppose the exterior families have t groups.
Supports within a group intersect pairwise. Supports of distinct
groups are disjoint. The [planner](capacity.py) checks the common
letter condition, finds the candidate q and tests that its support
overlap forms disjoint cliques. If every receiver has a common
letter, any q gives one group.

## A volume bound with adaptive questions

Write

    B(c,f) = sum of binom(c,j) for j = 0,...,f
    M(c,f) = 2^c - 2 B(c,f),    for c >= 2f+1.

Let b be the smallest c >= 2f+1 with M(c,f) >= t. The minimum
number of installed copies is

    (n-1)(2f+2) + b - t.

Each family requires at least 2f+1 copies to distinguish its own two
settings. Call a family at this minimum low. Among the n-1 peers of
q let d be the number of low families. Two low families need
disjoint supports at some third receiver by the earlier
[conflict theorem](../../cooperation/wiring_invariance/Switching.lean). Thus d <= t.
If q has c copies we also have

    2 B(c,f) + d <= 2^c.

Here is why this holds even if no block of c consecutive questions
is ever asked. Choose a reference wiring. At a partial history, a
target has one plus its remaining inversions in lives, or zero if
impossible. Charge each setting of q the volume B(a,v-1), where
a is its remaining stock and v is that setting's lives. Use zero
volume for zero lives. Charge a peer one unit when its two lives
sum to strictly more than its remaining stock. Initially these are
exactly the d low peers. Total charge never exceeds 2^a at a valid
node, by induction from the leaves.

* At a terminal node only one setting can be alive. A single private
  volume is at most 2^a and a single peer costs at most one.
* At any other receiver take the answer for its common external
  letter. Every living external target gives that answer in the
  reference wiring by transcript equality. Both volumes at q stay
  fixed. A charged peer at the queried receiver keeps its unit by
  [Action.preserve](../../cooperation/blind_deployment/Action.lean), since otherwise
  some continuation lacks enough copies for its private settings.
* At q sum the two child bounds, each 2^(a-1). The two private
  volumes split exactly by Pascal's recursion. A charged peer
  retains its unit at least on the honest child.

[Capacity.reserve](Capacity.lean) formalizes this argument for every
finite list of distinct peers excluding q. The two private volumes
are necessary under any binary strategy. No Hamming-distance
assumption on an adaptive controller is used.

A purchase costs at least (n-1)(2f+2) + c - d. For c >= b, use
d <= t. Below b, each successive width frees at least one more
word. In fact M(c+1,f) = 2 M(c,f) + 2 binom(c,f). Increasing width
one step can pay for one more low family until b, so b+d <= c+t.
This proves the total bound even for arbitrary reallocations.
`Capacity.classLimit`, `compare` and `lower` check this step.

## Attaining the bound

Install b copies at q. Give one peer in each group 2f+1 and the
others 2f+2. The first b questions are at q. Give the two private
settings the all-zero and all-one word. Assign a distinct remaining
word to each group. These words have more than f zeros and more
than f ones. Each coordinate is implemented as a predicate on the
union of the corresponding group supports and the second private
marker. No question can expose further wiring information.

For an observed word y and a proposed target x, let e_x be f minus
the Hamming distance between y and its assigned word. Discard negative
values. Peers retain either both settings or neither. At most one
private choice at q can survive. Put delta equal to that choice's
e_x if present, or zero otherwise.

For each surviving peer setting x, ask its exact private marker
e_x + delta times. The possible setting at q gets no marker. Denote
these counts by u_x. The marker reply words for two labels x,z
have disjoint one-sets, with distance u_x + u_z >= e_x + e_z. If
T answers are positive and h are inside x's block, the number of
marker disagreements for x is

    (u_x - h) + (T - h).

If this number is strictly below e_x, no other label is possible.
Otherwise the true label has spent its entire allowance. All further
replies are honest. This also covers zero-marker blocks and zero
errors. `Capacity.tie` checks the distance argument in counts.

There is always enough stock for a clean finish.

* If q remains possible, a peer's word differs from that private
  word in at least f+1 positions. By the triangle inequality
  e_x + delta <= f-1. Each peer has at least two copies left. Ask
  membership and then the private setting on a yes. All no replies
  leave the single private possibility at q.
* If q is impossible, only one group can have e_x = f. Every other
  group has at least two copies left per surviving member. Even in
  the full-budget group, at most one member has just one copy left.
  Save that member for last. After all other membership checks fail,
  its final copy distinguishes its private choices.

This proves sufficiency for arbitrary f. The code verifies all
prefix words, even those with no possible target. On impossible
histories any answer may be designated without further cost.

## Physical witnesses in the binary-tree model

In a perfect tree of height h put the reference family at address
zero by an XOR translation. Level j contains 2^(j-1) addresses with
bit length j. Level j gives external frequency 2^j. Disclose only
the part containing each family's level under a partition of
1,...,h. The record allows every bijection filling those parts.
The planner gets the resulting supports, with the names and local
letters shuffled. It does not see the reference identity, parts,
tree, addresses or any witness permutation.

For families on different levels a,b the bit length of their XOR
is max(a,b). On the same level a, the possible distances between
distinct addresses have levels 1 through a-1. Each is attainable by
choosing the desired differing bit below the top bit. The remaining
addresses can always fill the unused positions. [Shells](shells.py)
takes this union, also treating the reference address as level zero.
Brute enumeration of all permitted bijections checks the support
formula at heights two and three.

The criterion for this experiment is

    largest part minimum < smallest part maximum.

When it holds, every part spans a common cut. Put any receiver other
than the reference at its highest allowed level. Every peer can
individually be placed below it, so that highest level gives the
required common letter. When it fails and two parts are strictly
ordered, a receiver from the lower part distinguishes the reference
from the higher part. At the reference itself the two parts are
also disjoint. If the extremal levels tie, the common extremal part
is a singleton level. Two families confined to that same level see
one another closer than the reference. A singleton at level one
with other parts would already give a strictly ordered pair.
Thus the negative cases have more than one possible separating
observer and fall outside the rule.

At height six the parts {1,4}, {2,5} and {3,6} give 9, 18 and 36
peers. A library of 122 actual permutations rotates one group at a
time. Two complementary shifts in the other groups let each
receiver occupy its upper level while any specified other family is
below. All charts use fresh private alphabets and are decoded by
frequency after tape restoration. Their supports lie inside the
computed table. The library realizes every pivot letter and every
needed common letter. It need not realize the entire table.

## Checks and limitations

* At heights two through six the run includes every partition, with
  2, 5, 15, 52 and 203 records respectively. At heights seven and
  eight it samples up to eight records per supported class count and
  up to eight unsupported records. The sample is stratified, with
  25 and 33 records. [Results](results.json) give the actual parts.
  Two independent shuffles are used in every case.
* In a separate synthetic family, each of 1 to 24 classes has
  three members. Their supports at q are the three two-element
  subsets of a class-specific triple. No one letter need be common
  to the class. Each other observer has one external symbol. These
  are abstract sensors, separate from the tree construction. Forcing
  a three-vertex path of overlap in one class made the original
  recognizer refuse all 48 renamed negative controls. A changed
  predicate in the tree example leaked the wiring and was rejected
  in both namings.
* [Validation](validation.py) recomputes the minimum by enumerating
  binary words and allowing every possible width until saturation.
  It checks each predicate on every possible letter, all 77,176
  first words in the 880 plans and all viable continuations by
  inequalities. To test all pairs it suffices that the two smallest
  values of u_x - e_x sum to at least zero. This verifies the marker
  argument for all fault patterns without enumerating every long
  transcript. Each possible tie has a separately checked clean
  continuation under the exact remaining copy counts.
* Concrete execution on both namings of the 64-family example covers
  65,280 assignments including zero and one allowed fault. On a
  four-family deterministic model with three singleton groups it
  covers all 69,392 assignments for allowances zero through three
  over two namings. Counts include faults assigned to unused copies.
  The independent [small game](small_game.py) tries all useful
  predicates and stock allocations up to the proposed optimum for
  six deterministic groupings with zero and one inversion. It
  evaluates 217,910 memoized states in total. Reversing both answers,
  swapping private names, permuting within groups or exchanging
  equal-size groups preserves the question menu. A constant honest
  answer can be omitted because its honest child has all the same
  candidates and fewer copies. The search uses the prior two-setting
  demand bound, without the new volume bound.
* The [FormalGen audit](proof.json) covers all 61 declarations in
  four files. It allows only propext, Classical.choice and Quot.sound.
  The lower argument and several arithmetic checks are in Lean.
  The correspondence between the recursion and binomial sums, the
  recognition and construction on actual charts, and complete
  correctness of the executable policy are outside the kernel.
  The charging model assumes reliable support data and binary
  deployment questions. The cost of collecting the table is open.

carrier: catalytic_tape
geometry: overlap classes, private alternatives and remaining binary replies
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
