# Can repeated promotion beat the cost of global consistency?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_promotion
CORE_TARGET: unrestricted multitape C-Wall 2, global tableau solver
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: general obstruction to a proof budget, no candidate solver
Research-Gate: diagnostic mathematical transfer, no performance promotion
REPRO: python3 -B global_promotion.py --check

## Fixed test

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Prior solver](GLOBAL_TABLEAU.md).
Test the actual coverage condition for R rounds of promoting derived
values, including arbitrary reaccess and cross-time products with at
most k wires. Try to flatten the rounds, then falsify a sub-square-root
bound on Rk for one fast deterministic source. Permit full truth-table
equations and arbitrary coefficients in one field. Seek a single
instance resisting the choice of field. Show every generator cost.
A bound on proof parameters alone cannot lower-bound simulator space.

Prediction: a layered sum with sparse spreading from each output
backward to its inputs forces large Rk in mismatched characteristic.
An arithmetic matched to the layer should escape. Try to break the
argument with nonmonotone paths of local updates, output negation,
global cancellations, alternative inputs, and local implementation
wires. Check a clean and a restored version of the escape. A proof
must apply to a real uniformly clocked multitape source. Stop the
fixed-field program on a valid counterexample to its sufficient budget.

One theory test. Exhaust small additive examples over 2 and 3 symbols,
including every support at widths 2 through 3 through two transitions
as feasible with sparse search. Check the path argument independently
via exact local spans on tiny cases and all small layered path
components. Use a fresh width-4 transfer and an identity-layer negative
control. Check loss of restoration. Revisit both directions of the
unchanged S5 law as a falsifier of easy linear recoding. No tuning,
no chip or general separation claim. Large-size conclusions require
proof independent of finite data.

## Result

**No choice of a single field makes the previous sufficient budget
universal.** There is a fixed deterministic multitape program of
T = O(n² log³ n) steps on the inputs below. Its one-bit answer has a
direct O(log² n) space algorithm. Yet on certain public wiring lists
and every accepting data assignment, the local-tableau method needs

    k₁ + ... + k_R = Ω(n).

Here k_i is the maximum number of wires in a product in round i. Each
round allows unlimited linear combinations, arbitrary cross-time
contexts, all local truth-table identities and promotion of the
preceding rounds' consequences. The field can be chosen after seeing
the input but is fixed across the derivation. The statement covers
the explicit gate encoding and the local multitape implementation in
section 5. It allows any number of input rereads. A different encoding
can change the conclusion.

For equal budgets, Rk = Ω(n). Hence R k² log² T cannot be
O(T^(1/2−ε)) for fixed ε>0 on this family. The same holds for the
sum of per-round budgets k_i² log² T. This rules out the coverage
hypothesis needed to use the [previous discovery bound](GLOBAL_TABLEAU.md)
as a universal crossing. **It does not turn that upper bound into a
space lower bound.** Reusing solver space, changing arithmetic during a
proof or exploiting program semantics can evade the argument. The
[persistent goal](GLOBAL_CONSISTENCY_GOAL.md) stays active.

The graph returned [global readout constraints](PHASE_CANCELLATION.md)
and the [access result](../../../../_refactor/handoffs/KBQA-20261224091916.md).
The [latest board source](../../../../_refactor/handoffs/KBQA-20261224093108.md)
and committed solver were newer than the graph snapshot at intake.
The [research horizon](RESEARCH_HORIZON_2026.md) suggests testing
proof complexity. [De Rezende et al.](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CCC.2019.18)
relate Nullstellensatz refutations to reversible pebbling for pebbling
contradictions. The argument below concerns deterministic total gate
tables, even when all their linear identities are permitted. We give
the derivation from scratch, without a priority claim or formal proof.

## 1 · A path bound with a free top boundary

All vectors in this section are over the same prime field of size
q = 2 or 3. Write |x| for Hamming weight. Suppose every matrix A_j
satisfies

    |A_j x| ≥ 4 |x| whenever 1 ≤ |x| ≤ max(1,s).

Consider h+1 vector registers a₀,...,a_h of length n. One move changes
one coordinate in one register by any amount, in either direction.
Pauses are allowed. The only charge is the simultaneous disagreement

    e_j = a_j − A_j a_(j+1),    0 ≤ j < h,
    sum_j |e_j| ≤ s.

There is **no charge for the top register itself**. Start anywhere.
Define D(0)=1 and D(s)=D(s−1)+ceil(log₄(s+2)) for s≥1.

**Lemma.** At h≥D(s), within any such path the top register has
diameter at most s in Hamming distance. Moreover any two instants
with zero disagreement everywhere have *identical* top registers.

**Proof.** At s=0 a change at the top would change its image in the
next register, since every column is nonzero. One-coordinate moves
cannot also update that register. For s>0, put r=ceil(log₄(s+2)) and
l=h−r. Call a time clear when the top r interfaces j=l,...,h−1 have
zero disagreement. On any contiguous stretch of nonclear times the
lower l interfaces have budget s−1. Projecting the path onto registers
0 through l gives the inductive diameter bound s−1 on a_l.

If there are no clear times, compare every state to a fixed one.
The variation at l is at most s−1. Propagate this bound up one layer
at a time. If the next variation first reached s, expansion would
give at least 4s, while the lower variation plus the two error weights
is at most s−1+2s. This is impossible. A coordinate move changes
distance by at most one, so a first hit is necessary even if much
larger differences would no longer expand. Use any starting state as
reference, traversing either way.

Otherwise consider an excursion from a clear time through nonclear
times up to the next clear time, or ending at the end of the path.
Also run this argument backward from the first clear time to the
start. Include adjacent clear times. Throughout an excursion a_l
differs from its value at the clear anchor by at most s+1. Indeed
the interior diameter is at most s−1 and the two end moves cost at
most one each. For an empty interior the difference is at most one.

Propagate upward again. The anchor has zero upper errors, so at each
step the image of the difference has weight at most (s+1)+s.
It cannot first reach input weight s, as 4s > 2s+1. Expansion
therefore applies throughout. The new variation is at most
floor((2s+1)/4)=floor(s/2). This bound holds at the top too.
Between clear endpoints all r error differences vanish, so their
top distance is at most (s+1)/4^r < 1. All clear anchors agree.
Any two states are then within 2 floor(s/2) ≤ s at the top. This
also proves the second assertion. No monotonicity, time limit, fixed
route or restriction on revisiting an equation was used.

## 2 · Sparse public wiring, no field choice that handles both parts

Choose n sufficiently large, s=floor(n/1000) and
h=1+n ceil(log₂(n+2)). Then h≥D(s). Use 13 public permutations of
n positions. Column i of A has a contribution 1 at each image of i,
with multiplicity. There exist lists satisfying the expansion in
section 1 over **both** fields at once.

For a set U of u≤s columns, a fixed set of 9u rows contains all
images under 13 independent uniform permutations with probability
at most (9u/n)^(13u), by sampling without replacement. Union bound
over U and the rows gives at most

    binom(n,u) binom(n,9u) (9u/n)^(13u)
      ≤ [e^10 · 9^4 · (u/n)^3]^u.

The bracket is less than 0.39 even using e<3. The geometric sum
over u≥1 is less than one. Thus some lists have more than 9u
neighbors for every such U. Among 13u incidences, more than 5u
go to rows hit exactly once (at least twice the neighborhood size
minus 13u). Each such position survives over either field, for all
nonzero coefficient choices. This proves the required factor four.
The proof uses random lists only for existence. The source reads its
lists as ordinary input and works for all lists.

The two circuits use independent input vectors, one binary and one
ternary, and the same wiring. In each part compute

    x_(j+1) = Aᵀ x_j   for j=0,...,h−1.

One output coordinate is one sum gate with at most 13 inputs. The
answer is one iff **both** final coordinates at position zero equal
zero. A uniform shift of all inputs by t shifts every later coordinate
by t because 13 equals one modulo both 2 and 3. Each part therefore
attains every value, and one sixth of data assignments accept.
No input distribution assumption enters the bound.

## 3 · Even arbitrary local linear identities have a barrier

A static proof of budget K is a sum of functions, each depending on
at most K wires and vanishing whenever one designated gate or input
equation holds. This generous convention includes context multiples
of a local truth-table identity. The target difference is between the
claimed output indicator and 1. Work in *any one* field F. Choose
q=3 in characteristic 2, and q=2 otherwise. Its characteristic is
different from q. Fix an accepting input. Substitute the true values
in the other part and replace the final Boolean gate by the indicator
of zero in the chosen part. Its own gate identities vanish. Agreement
with the answer requires deriving the chosen zero indicator minus 1.

Translate the chosen part by its true assignment for the **proof of
the obstruction only**. All input and sum equations become homogeneous,
and the final coordinate on this assignment is zero. This change is
a per-wire permutation of labels. Enlarge F, if needed, to contain
a primitive q-th root ω. Any derivation over F remains valid there.
On all assignments X to the layer wires, use the characters

    χ_v(X) = ω^(v·X),    v in (F_q)^(n(h+1)).

They are a basis by summing the geometric series in each coordinate,
as q is invertible in the coefficient field. A function on K wires
uses only frequencies supported on those wires. On one gate hyperplane
g·X=0, two characters agree exactly if their indices differ by a
multiple of g. Indeed subtracting a multiple of g eliminates a pivot
coordinate, leaving ordinary distinct characters in the free variables.
Thus a function vanishing there has coefficient sum zero in each
such coset. This argument permits every local identity simultaneously.

Make a graph on all frequencies of weight at most K. Join two whenever
they differ by a multiple of one input or gate equation. Every allowed
summand has zero coefficient sum on each connected component. This
is also true of any linear combination. Conversely each edge difference
vanishes locally, with its two terms individually supported at weight
≤K. For a support convention counting the entire union one might need
more wires for this converse. The obstruction uses only the necessary
direction. The actual finite audit uses the per-term convention.

Consider the q frequencies supported only at the requested top
coordinate, including zero. They are in distinct components when K≤s.
Indeed, along a path starting at one of them, accumulate the multiples
of the equations added so far in registers a_j, grouped by the layer
whose values the equations define. Normalize the coefficient of each
defined variable to one. Input equations are the rows at j=0.
The frequency below the top is then exactly

    v_j = a_j − A a_(j+1).

At the top it is the starting frequency plus a_h. A graph move changes
one register coordinate. Both endpoints have zero disagreement below
the top, and the path budget of section 1 holds. The lemma forbids a
change of a_h between endpoints. Finally the zero indicator equals
(1/q) times the sum of those q characters. Subtracting 1 leaves a
nonzero coefficient 1/q on each nonconstant one, isolated from the
others. Hence the desired identity has no such derivation. This also
handles characteristic 2 where the constant coefficient can cancel.
Complementing the output and changing the claim to zero only changes
the sign of the query.

## 4 · Charging promotion rather than just the final solve

Flatten a proof by expanding every promoted unit back into its
previous proof. A first-round row is a local identity times a context.
A product of at most k_i facts in round i can add at most k_i wires
to any earlier local summand. Products use indicator idempotence and
incompatible labels give zero. If a context already has more than k_i
distinct wires, every nonzero surviving term still has those wires.
Such a row cannot contribute under the cap. A linear combination
does not increase the maximum support of its individual summands.

More precisely, take b to bound a gate scope. Every term in the
flattened sum is a function vanishing on one original gate or input,
depending on at most b + sum_i k_i wires. This follows inductively
even if an earlier linear consequence rather than just a unit is
multiplied by a new context. It assumes actual prior identities and
linear combinations in the same field. It does not allow a new
unproved semantic implication, a change of field, or a free
nonlinear inference from a rank test. The previous solver promotes
only proved units and meets these conditions. The argument is
independent of which units were chosen, possibly adaptively. Width
reductions by cancellation after each solve are fully allowed.

Consequently a successful proof on this gate family needs
b + sum_i k_i > s. Guessing a small list of promising promotions,
reordering or rereading them has no effect on this necessary bound.
The solver could prove other things, including the answer after
changing its proof language. The claim concerns its specific
membership test for the requested literal.

## 5 · Fixed multitape program and its physical tableau

Use a public unary size header, the 13 lists of binary addresses in
output order and two input strings with one alphabet symbol per value.
The machine can check permutation validity while sorting. Its runtime
bound need only cover this fixed format, with rejection on invalid
symbols, lengths or public lists. It can use the following schedule
on valid lists.

1. Keep an ordered row of marks on one work tape. For a layer, copy
   the public requests (source index, destination, slot) and merge-sort
   by source using alternating pairs of work tapes. Merge the ordered
   marks into this stream, copying one mark into each request. Sort
   back by destination and slot. Stream each group of 13 values into
   a finite-control sum and write a new ordered row. Reset the sum
   after **every** group. Repeat for h layers and then the other
   arithmetic, saving just the first result's zero flag. Combine at
   the end. No early exit on the marks.
2. There are O(n) records of O(log n) bits. One pass of merging runs
   uses O(n log n) moves including comparisons, rewinds and counter
   changes. Binary indices can be compared by parallel scanning,
   rewinding the two records and then copying one. O(log n) passes
   per sort and O(n log n) work space suffice. Counter maintenance
   for h iterations fits this time. Thus the total source takes
   O(n² log³ n) steps on fixed tapes, including input and setup.
3. Fix the public lists. Use data-independent scans, padding and
   head movements even for the three-valued arithmetic. Key
   comparisons inspect only public indices. Route each payload
   separately, carry no summary of earlier sums beyond the named
   output symbol, and use fixed reset times. Only a constant number
   of mark symbols are ever combined in a transition. The schedule
   does not require a table of input-dependent choices.

**Why the ordinary simulation wires cannot undo the proof.** Use
the [prior circuit generator](GLOBAL_TABLEAU.md) with a literal head
flag multiplexer (mask first, then OR) and fixed finite transition
tables. Assign every physical wire a function of the free *logical*
layer variables. The following is a substitution in the proof, not
an algorithm that knows these variables.

- Public control, positions, routing keys and head flags get their
  scheduled values. Holds and copies of a payload use the corresponding
  single logical variable. Initial marks use layer-zero variables,
  with their input units still enforced. A fixed input supplied as a
  literal constant can instead enter at the first copy, using its one
  input equation on that write.
- During each sum, use functions of its at most 13 incoming labels
  for the finite partial totals. At the write to the new row switch
  the written payload to the named logical output variable. This
  write is consistent whenever that **one** sum equation holds.
  Keep subsequent transitions as copies, reset the partial total
  independently, and never replace two fresh results in one step.
  A visible final zero flag is its indicator. Keep the final Boolean
  result as the logical conjunction until the restriction in section 3.
- In a head multiplexer every masked unselected cell contributes zero.
  Each internal OR therefore needs at most one payload. A local
  transition, including its constant-size implementation gates, sees
  a fixed number of tape symbols plus a fixed control state. Define
  its internal wires by evaluating their truth tables on these
  substituted inputs. If a cell-write symbol passes through several
  copy gates, choose the single interface where the symbolic change
  to the logical output takes place. Bit encodings of one symbol
  all change under the same gate equation. No unmasked OR of an
  entire row or input-dependent addressing oracle is used.

Thus each physical wire depends on at most a fixed C logical wires
and every physical gate equation holds identically after substitution
or follows from one logical equation. This is a statement about the
program just specified. An arbitrary optimized implementation might
supply additional relations. Flatten the physical proof **before**
substituting. A summand on d wires pulls back to a function on at
most Cd logical wires, irrespective of its truth-table complexity.
Section 3 now forces C(b+sum_i k_i)>s. The same argument tolerates
any bounded-local definitional extensions satisfying this substitution.
It does not assert a lower bound for all compilations of the source.

For any fixed 0<ε<1/2, T^(1/2−ε) = o(n) on these runs. Therefore
even a cost estimate linear in the sum of supports cannot establish
the desired exponent by a universal small-sum guarantee. This says
nothing about a generator which can represent those supports implicitly
and avoid paying their sum.

## 6 · Where the obstruction disappears

**Direct solver.** In each part separately compute the wanted row
of (Aᵀ)^h against the input, one entry at a time. Split exponent l
into floor(l/2) and ceil(l/2). Loop over a midpoint index, recursively
generate two scalar entries, multiply, accumulate modulo q and discard.
At exponent one scan the public lists counting incidences at the
requested pair modulo q. No graph construction, full power, residue
table or preprocessing advice is supplied. The identity case is a
coordinate comparison. A single bit holds the first zero test while
the other runs.

Each of O(log h) frames keeps O(log n) bits of indices, exponent,
control, one partial result and a constant-precision accumulator.
Input and work head descriptions, rewind counters and finite control
fit O(log² n) total bits. The two passes use 2n top-level coefficient
queries and 2n mark reads if each mark is held during its contribution.
Each query has at most (2n)^ceil(log₂ h) leaves for h≥1. Each leaf
can rescan O(n log n) physical symbols with logarithmic counter cost.
Including stack navigation and physical input movement, time is
2^O(log² n). This is a worst-case upper bound. The source with the
stored row is faster. No speedup is claimed.

**Restored version.** For each bit v of the q-ary mark let c be the
entry times the bit's place value. Subtract c z from the accumulator,
toggle dirty bit z by v, add c times the toggled bit, restore by the
same toggle, then add 2c(z AND v) using the restored value. The net
increment is c v since (z XOR v) − z = v − 2zv. This works per bit
and for each starting z including rejected instances. It uses one
additional dirty bit, one held mark, two toggles and three modular
updates per bit. Omitting the last correction is unsound in the ternary
case at z=v=1 and c=1. The clean direct multiply-add is simpler.
No additional bank is needed and any untouched bits return identically.

**An escape within the proof method.** In characteristic q, the
numerical coordinate is a linear combination of its q labels.
Add the gate equations to express the requested numerical value as
a consequence of the input units. This uses support one per term.
For q=2 that also gives its exact indicator. For q=3 let Y denote
the numerical output minus its actual value. The correct indicator
is 1−Y². Multiply the consequence Y=0 by Y and expand in indicators,
costing support two. This is a static linear combination of original
rows times contexts. To discover the correct value try all q possible
claims. No knowledge of the answer is required.

Consequently a solver permitted to prove a label in each part in
its own arithmetic and then use both Boolean facts handles the mixed
instance with constant support. For a new source, deciding *which*
relations to communicate, finding proofs and keeping generators
available still have to be paid for. A single field extension, even
one with all the desired roots, preserves characteristic and does
not give this freedom.

## 7 · Checks, controls and scope

    python3 -B -W error global_promotion.py --check
    python3 -B -W error global_promotion_audit.py

[Paths and restored readout](global_promotion.py) · [Receipt](global_promotion.json)
· [Independent truth-table and port checks](global_promotion_audit.py).

- For q=2,3 and widths 2,3 at depths 1,2 the finite check uses each
  position plus its cyclic successor. It builds all-frequency components
  at **every** cap including nonmonotone changes. For width 4 it also
  checks depth 1 against identity wiring. These small cases test the
  algebra, not asymptotic expansion. Mismatched characteristic first
  proved the zero indicator at caps 2 and 3 for depths 1 and 2
  respectively. The identity control needed only 1.
- A second program never uses characters in its rank calculation.
  It builds a basis of gate dependencies by truth-table elimination,
  multiplies by outside contexts and checks both the quotient dimension
  and target membership. All 26 comparisons through first success
  agreed. An initial control incorrectly required the ternary zero
  **indicator** at support one in characteristic three. Five of the
  six ternary instances failed that expectation. All 12 matched
  numerical queries passed at one. The ternary indicators passed at
  two, as the square argument predicts. No cases were removed.
- In all four depth-two cases, at cap two in mismatched characteristic,
  the first solve proved every middle value but failed on the target.
  Promoting exactly those proved labels with context multiples made
  the second solve succeed at cap two. This is a real support saving
  per solve. The sum of the two caps was four versus three statically.
- For two interfaces of width four and budget one, direct enumeration
  of all register arrays under the cap gave 144 binary and 1,377
  ternary states. With the all-ones matrix (factor four for one-sparse
  changes), 80 and 729 components respectively had top diameter zero.
  For identity wiring the entire graph connected in both cases, with
  diameter four. This tiny control cannot validate the induction
  for general s. That obligation is mathematical.
- The cyclic direct test passed 3,096 seeded mixed executions at
  widths 2–4. Erasing the bit after computing the correct answer
  damaged 1,548 returns. A separate width-4 test used the first 13
  lexicographic permutations at h=13. It checked all 1,296 mixed
  inputs by exhaustive independent component evaluation, with 216
  accepting, comparing both seeds and clean evaluation to direct
  iteration. No claim that this small public list expands asymptotically.
- On the [immutable S5 law](../moonshot_core/core_wall2_harness.py),
  the XOR difference of the written bit at the two old-bit values
  was zero for 56 incoming heads and one for 64 forward. Reverse
  counts were 82 and 38. A product-affine map into a binary output
  has a constant derivative in its binary input, even with an arbitrary
  bijection on the head labels and bit complements. This rejects
  simple separate relabeling. It says nothing about a joint recoding,
  other gate bases or full-core workspace.

**Stop** the fixed-field support-budget approach on this encoding.
The crucial distinction is between changing arithmetic once for the
whole instance and transferring certified facts between different
arithmetic systems *within* a computation. A useful further test
must charge discovery, conversion and the continued availability
of those facts. An unbounded collection of free conversions would
just reinstate ordinary gate evaluation. No QEMU or Lean result here.

carrier: catalytic_tape
geometry: propagation of sparse disagreements through additive layers
tape-native loop: observe, toggle, observe, undo, correct, return
repro: python3 -B global_promotion.py --check
hardware dependency: none
