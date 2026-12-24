# What survives when a proof can relate the head to the tape?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_joint
CORE_TARGET: general deterministic multitape and balanced S5
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: uniform proof algorithm and two transfer obstructions, no new core solver
Research-Gate: diagnostic branching rank and semantic projections with unlimited rereads
REPRO: python3 -B global_joint.py --check

## Frozen test

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Separate assertions](GLOBAL_BRANCHING.md).
Allow every joint predicate of the head and an adjacent tape pair,
at every position with arbitrary overlaps. Charge deterministic
discovery, local semantic checks, all control and suspended work,
input movement, precision and exact return. Can a single chain of
such joint deductions carry information through arbitrarily many
S5 sweeps? Try to prove that any three successive projections forget
the entire initial joint condition, for sufficiently large widths.
Use exact-length mixing, inverse local transitions and both turn
directions. Check all positions required by the argument. If the
sufficient fixed-word witnesses fail, test the full set of free
bits in those projections. Keep failures. Test a surviving two-step
condition and a joint fact that separated assertions cannot transport
on one chain. Verify full oracle outputs at fresh widths 70 and 71
on zero, one, alternating and last-single-one words.

General test. Seek a linear number of required branching levels even
when a predicate can adaptively select a growing set of positions and
the inference can combine arbitrarily many claims. Use evaluations on
two halves of a binary field, with public additions between stages.
Require a near-linear multitape implementation per stage. Prove
coverage of every small mixed projection. Check the transform against
independent interpolation at lengths 2, 4, 8 and 16 and exhaustion of
small projections through 8. Test a direct low-space escape, a failed
return, both borrowed starts, and removal of the mixing. Count why
an arbitrary predicate or an alternative stage boundary could escape.
One mathematical test. Stop after these controls. No tuning.

## Decision

**Joining head and tape does help. A single joint condition can
survive two sweeps. After three, it cannot constrain even one such
observation.** On the unchanged S5 machine the three-sweep result
holds for any nonempty starting assertion about the head and an
adjacent pair, any changing sequence of observed pair positions,
both directions and every width w≥70. Even with all overlapping
predicates and arbitrarily many premises, a proof of the last write
needs branching rank at least floor(w/3). This is a lower bound on
this proof system. The rank-based space guarantee cannot give the
desired exponent here.

A separate fast multitape family defeats a much broader class of
small observations. Even adaptive, arbitrarily scattered probes
of half a row per assertion can require one branching level per
stage. Yet **one bit of information obtained by scanning the entire
row** carries the exact final answer at every stage. We derive its
weights from the public dynamics, check its transport and evaluate
it directly in O(log n) workspace. No previous row is needed. This
separates how much an observation reads from how much it retains.

The [general goal](GLOBAL_CONSISTENCY_GOAL.md) stays active. The
new positive direction is a joint condition computed by a small
streaming procedure, with its generator and implication test both
charged. Section 5 gives a deterministic discovery bound. No
general coverage theorem for those procedures is established.
The graph returned [global constraints](PHASE_CANCELLATION.md)
and the [branching handoff](../../../../_refactor/handoffs/KBQA-20261224104208.md).
The [prior recovery analysis](../../riemann_holtz_2612/observer_minimum/REGEN_RESULT.md)
supplies context for moving through S5 cells backwards. Its row of
suspended heads is never granted here.

## 1 · The inference rule and its cost

Keep the [previous proof rule](GLOBAL_BRANCHING.md). A boundary
assertion is now **any subset of the 480 labels** (head, first bit,
second bit) at one chosen adjacent pair. Ignore coordinates for a
smaller assertion. No restriction on which pair is chosen, how many
overlap or how the subset was chosen. Any family at one boundary
implies any single assertion at the next if every legal row satisfying
the family maps to a row satisfying the conclusion. Intermediate
rows need not be reachable from the given input. Axioms are true
initial assertions. Rank zero allows a single chain. Rank ≤ r allows
one premise of rank ≤ r and any number of premises of rank ≤ r−1.
There are no lower premises when r=0.

This is a real extension of the prior search. For each candidate
continuing premise, include all provable lower-rank conditions on
the preceding row. Enumerate the 120 possible incoming heads. At a
fixed head every incoming mask is just a restriction on two letters.
Guess the outgoing head among 120 choices, interpret the negated
conclusion at that head, and require the sweep to finish there.
Forward propagation of possible states (current head and last
input and output letters) decides whether a violating row exists.
Reverse the physical indexing for the other direction. Regenerate
all lower facts by their rank tests, in sequence. There are at
most 2^480 masks per position. This fixed constant makes literal
enumeration impractical. The finite checks below use a direct
set argument instead.

A path of continuing premises is found by directed reachability
on the implicit layered graph, bisecting the stage range and trying
every middle assertion. At each rank the retained stack takes
O(log² T) bits, with the mask constant included, and a step test
costs O(log T) additional bits plus the calls it suspends. The
[proof of the recurrence](GLOBAL_BRANCHING.md) therefore still
gives O((r+1) log² T) total bits and 2^O((r+1) log² T) time.
Input rereads, arithmetic, program control, failed searches,
head positions and suspended calls are included. Axioms reread
the actual input as needed. The method can use all clean space,
leaving every external dirty tape unchanged on every outcome.

## 2 · Exact lifetime of a single joint condition

Write L=13. Use offsets starting at zero in the current direction
of travel. Each [immutable cell](../moonshot_core/core_wall2_harness.py)
takes p,x to h=p g_x and y=x XOR f(h). For fixed x, the head map
is a permutation. For given h,y, recover x=y XOR f(h) and then p.
Thus the full cell is bijective. The [finite laws](global_joint.json)
are checked again in both implementations:

* L consecutive free bits can reach any head from any starting
  head. It suffices to check the identity by left multiplication.
* For a fixed input pair and arbitrary incoming head every output
  pair occurs. This also holds after any fixed preceding word.

A projected step takes all complete rows extending one allowed
label, applies the sweep, and retains a label at a chosen new pair.
A subsequent step may use **any** row with that label. This loss
of information is precisely the semantics of following one premise.
A valid implication must include at least this image. Proving
full image from each singleton thus covers every nonempty subset,
arbitrary weakenings and all intermediate choices. Importantly, we
do not replace the physical trajectory by independent random rows.

### Two steps can carry one bit

Fix the initial head and first pair. The first write y is then
known. Retain just this bit. After reversing, its cell is the last
visited. The new head h and new last bit z must satisfy

    z XOR f_reverse(h) = y.

The condition excludes half the possible joint labels. All heads
and both z values separately occur, since all other cells are
unrestricted at the second implication. No proper assertion on
the head alone or this bit alone expresses that condition. This
also shows why three steps below cannot be replaced by two.

### After two steps only the far end can carry a condition

In the second direction let i be the position of the intermediate
pair and j the next observed pair. Call j early if there are at
least 2L+1 positions **after** j+1. The available suffix contains
a free consecutive run of L even if both positions i,i+1 are fixed.
Thus after obtaining the required pair we can always choose the
terminal head independently. We show that every pair is possible.

After the first step every head occurs at the turn. Fix the initial
pair and vary a free L-run, then continue with fixed bits. If
j+1<i, choose the input through j+1 fixed and vary this incoming
head. The intermediate pair can take whatever value is required
later. The fixed-pair law covers all four outputs. If i≥L+1 and
j≥i−1, the first L positions precede both pairs. Fix a permitted
intermediate label, use this free prefix to supply any head, then
use fixed bits through the target pair. If j≥i+L+2, a free run of
L lies between the two pairs and does the same job.

It remains to check i≤L and j≤i+L+1. The following finite witness
covers every possible first pair position and value, independently
of w. Number the old input in the second direction, starting at
the turn. The first sweep visited these offsets in reverse.

1. Suppose the initially fixed pair overlaps i,i+1. On the first
   sweep choose old bits at i,i+1 as a,b consistent with it. Set
   offsets below i to zero except possibly i−1, whose bit is c
   if present. This accommodates an overlap on the near side.
   A fixed bit at i+2 can be set separately on the far side.
   Well before reaching this short suffix, at least L consecutive
   unconstrained positions allow any head at its entrance. Thus
   every turn head p is available for this same chosen old word.
2. Starting at p, undo the first sweep's **head** changes using
   the old bits at offsets 0 through i+1. Recover the two writes
   at i,i+1. If the initially fixed pair was disjoint, these same
   two writes can still be realized for each p. Respect any fixed
   old bits nearer the turn first. Then the old bits at i,i+1 are
   free and each required write determines the old bit by XOR with
   the known post-step flip. The remaining prefix of the first
   sweep has room to reach the required head even with two fixed
   positions elsewhere. The intermediate assertion knows only p
   and those two writes.
3. At the second step fix those two input bits and use zero for
   every other bit up through the observed pair. Vary p over all
   120 heads. Every output pattern occurs for every i,c,a,b,j.
   The smallest count for a pattern is 7 in one orientation and
   9 in the other. The final free suffix supplies every requested
   terminal head as above.

There are 2,408 histograms in each orientation, including some
redundant checks and c unused at i=0. The [reference](global_joint.py)
uses inverse head changes. The [independent audit](global_joint_audit.py)
starts each suffix from every possible entrance head and moves
forward. The full counts match. All positions left outside this
finite check were handled by free runs, with no extrapolation from
a particular large input.

### Step three and the branching lower bound

If the second projection is early it is already full. A full set
of rows maps onto all rows by reversibility. Otherwise reversal
puts its position i at most 2L from the new start. A non-early
third target has j≥w−2L−2. Thus j−i−2≥L for w≥70.
There is a free L-run before the target. Choose a terminal head
and output pair. Fix the input suffix after the pair and undo its
head changes. Invert the two cells at the pair from the required
outputs. The free run can reach the needed incoming head. An
early third target is already covered by applying the two-step
lemma to steps two and three. This proves the three-step claim.

Induct on r. At t≥3 a rank-zero statement is tautological, since
three single implications suffice to erase its starting restriction.
For rank ≤ r and t≥3(r+1), all lower premises on the last three
steps have times at least 3r and ranks at most r−1. By induction
they are tautologies. Only one continuing premise per step can
matter. The same three-step argument applies. An empty continuing
premise is the full set. Therefore every proper true final claim,
including one bit, needs rank at least floor(t/3). At t=w this
rules out a sub-square-root rank bound. It does not prove that
every simulator needs this space, or that the exact minimum rank
equals this lower bound.

## 3 · Let the assertion choose scattered cells adaptively

The preceding proof needs adjacent pairs. Here is a different fast
source for which even fully adaptive probe selection is insufficient.
It also shows why a larger proof rank need not be a hard problem.
The elementary evaluation property is the one used by
[Reed–Solomon codes](https://pfister.ee.duke.edu/courses/ece590_ecc/rspoly.pdf).
The fast change of basis follows the [binary subspace polynomial
method](https://arxiv.org/abs/1404.3458). We give the resource
argument because a dense matrix per stage would invalidate the test.

Let n=2^h, h≥1. Use the binary field K of degree m=2h+1. Represent
its elements by m bits with addition by XOR. For t=0,...,n use
the n evaluation points with integer labels tn through tn+n−1.
These disjoint sets C_t are translates of the low h-bit subspace.
For a row v on C_t let P_t(v) be its unique interpolating polynomial
of degree <n. The public input supplies rows a_0 through a_n of
independent m-bit additions. Start v_0=a_0. Each stage computes

    v_(t+1) = P_t(v_t) evaluated on C_(t+1), plus a_(t+1).

Request the low bit of the first symbol in v_n. All additions are
available read-only. At each named boundary the logical state is
the n-symbol row, with fixed public control. Work tracks may be
reset by a linear pass. The transition relation is imposed on all
possible predecessor rows, for the actual fixed additions. A proof
cannot consult true earlier rows in its implication test.

**All small joint views are independent across a stage.** Prescribe
any k symbols before and any l after a transition with k+l≤n.
Subtract the known additions. The resulting requirements fix values
at k+l distinct points. Interpolate to meet all of them. The same
property holds between any two different marked stages because the
intervening additive polynomial is known for fixed public input.
The result concerns feasible pairs, with no probability assumption.

Allow each assertion a procedure that adaptively reads up to
floor(n/2) distinct symbols in its row. Give it unbounded private
computation, unrestricted rereads, public data and arbitrary
descriptions. For a true predecessor assertion choose its accepting
path on the actual row. For a proper successor assertion choose a
rejecting path on any rejected row. The two paths prescribe at most
n symbols altogether. A consistent pair exists by interpolation.
The same adaptive choices recur because all the inspected symbols
agree. Hence the predecessor **cannot imply** the successor.

This is stronger than a limit on the length of the program or its
number of probes with repetition. All that is needed is a small
accepting cylinder on one side and a small rejecting cylinder on the
other. An arbitrary number of overlapping side premises may still
be used. Induct on stage t as before. At rank below t all the
lower premises are tautologies, leaving at most one useful premise.
The cylinder argument defeats it. Conversely exact information
about all symbols is expressible by single-symbol assertions, giving
rank at most t. The final bit has **exact rank n**. Without mixing,
v_(t+1)=v_t+a_(t+1), the final bit has a rank-zero proof by following
the corresponding bit backwards with its known offset.

The proof uses **the stated row boundaries**. Granting a single
semantic implication across the entire computation can immediately
reduce rank by taking every exact initial datum as a premise. Its
verification would then have to perform real work. Even a proof
allowed to look back at most d stages, using facts from any of those
stages and the corresponding dynamics, needs at least ceil(t/d)
rank for a proper assertion at t. For t>rd at proposed
rank r, all lower-rank facts are trivial by induction and the one
remaining fact is defeated by the two-boundary projection property.
Use t>0 for the rank-zero base. The bound may weaken for arbitrary
internal stages of a different implementation.

### An actual fast multitape source

Choose the first irreducible monic binary polynomial of degree m.
Enumerate odd candidates and reject if the gcd with X^(2^j)−X is
nonconstant for any j from 1 to floor(m/2). Repeated squaring modulo
the candidate suffices. Each irreducible factor of degree j divides
that expression, since every element of its field is fixed by
the j-fold squaring map. A reducible candidate has a factor in the
tested range. An irreducible of degree m cannot divide any tested
expression since its root has degree m. The one-time search uses
O(m) working bits and O(2^m poly(m)) time, which is O(n² polylog n).
Field multiplication, inversion by binary powering and all counters
use O(m) bits each. All arithmetic is exact.

Let S_i(X) be the monic polynomial with roots the low i-bit
subspace. Starting with S_0(X)=X, split that subspace extension
into two translates to get

    S_(i+1)(X) = S_i(X)² + S_i(2^i) S_i(X),

where 2^i denotes the field basis element at that bit. This also
proves additivity inductively and S_i(2^i) ≠ 0. Products of S_i
indexed by the one bits of j have distinct leading degrees j,
giving a basis for degree < n. At a block of size 2^(i+1) write
the polynomial as A + S_i B with both child polynomials of
degree < 2^i. On the two child cosets S_i is constant, taking
different values α and β. Transform the two coefficient lists
to A+αB and A+βB. The inverse recovers B by adding and dividing
by α+β and then recovers A. This gives h levels of n/2 independent
two-symbol operations, in both directions.

On fixed tapes store the O(h) subspace constants as a short table
built incrementally in polylog n time. Evaluate each block constant
by the recurrence with that table. At a level, split each block's
two halves onto two tapes in order. Scan them together, emitting
the two results on two more tapes. Rewind and interleave whole
half-blocks into the next layout. All blocks have known power-of-two
lengths. Count the rewinds, copies, bit operations and table scans.
Each layer costs O(n polylog n) time. No random-access assumption.
Invert on C_t then evaluate on C_(t+1) and add the public data.
The whole fixed machine uses O(n log n) bits for the rows and
T between Ω(n²) and O(n² polylog n) steps, including field setup
and input motion. Thus n is larger than T^(1/2−ε) for any fixed
ε>0 at sufficiently large n. The rank theorem is not obtained
by making a stage artificially slow.

## 4 · Deriving one sufficient relation by a broad scan

Let z be point n², the first point of C_n. For a row a define
E_t(a)=P_t(a)(z). The interpolation operator is linear. At every
stage the following is the **same field element**:

    E_t(v_t) + sum over j>t of E_j(a_j).

Indeed the next interpolant is the old polynomial plus P_(t+1)
of the new addition. In characteristic two the offset cancels in
the displayed expression. Its low bit is the answer. At t=n
evaluation is just the requested coordinate. At each preceding
boundary the predicate asserting that low bit is a single joint
condition. Each transports to the next without side facts, giving
**rank zero**. The affine identity verifies the implication for
every row. No universal quantifier over stored histories is needed.

Here is the charged generator. For a point x of C_t and t<n the
weight of the symbol at x is

    S_h(z + tn) / ((z+x) S_h'(0)).

This is the Lagrange basis evaluated at z. The vanishing polynomial
of C_t is S_h(X+tn), its derivative is a nonzero constant by the
recurrence, and z lies outside C_t. For t=n the weights are
one at z and zero elsewhere. One can compute these weights directly
by products of point differences, using O(log n) bits and O(n)
field operations apiece. This is the receipt's method. Alternatively,
evaluate the displayed formula by recomputing S_i(2^i) when needed
or retaining the O(log² n)-bit table. With that table the entire
direct evaluation takes O(n² polylog n) time, including initial
field search, and O(log² n) workspace. The simple constant-register
version takes O(n³ polylog n) time and O(log n) bits, including
field search. To verify an individual boundary predicate, regenerate
its suffix offset by scanning the remaining public rows and then
stream the candidate row. Repeating such scans at all n+1 boundaries
can cost another factor n. For the requested output, evaluate at
t=0 directly in **one** pass over the additions after setup. This
gives the stronger direct baseline with no decoder.

Every weight on an earlier coset is nonzero. Multiplication by a
nonzero field element is invertible, so changing any one earlier
symbol can change the requested low bit. A reader of an arbitrary
hypothetical row needs all n symbols to decide this predicate.
It can retain one parity bit alongside the coefficients, indices
and field scratch. The clean implementation wins on constants. For
the borrowed version retain the seed, XOR the low-bit contributions,
take the difference and restore by XORing that difference before
returning. Count the loan, snapshot and output separately. All
other borrowed bits remain untouched. This works for both verdicts
and every initial tape. The proof-search procedure itself can
operate entirely on clean cells.

The adaptive lower bound would also survive an arbitrary bijection
of each symbol just after mixing, since assigned target symbols
can be inverted individually. The linear transport identity used
here would require a fresh proof under that change. We have no
universal scalar transport law for a nonlinear computation.

## 5 · A uniform search that admits broad questions

For general fixed multitape machines, take the polynomial-length
row representation and finite-state transition checks of the
[preceding study](GLOBAL_BRANCHING.md). A single step checks the
finite tuple of scanned symbols, control, writes, flag uniqueness
and local head moves on a pair of synchronized rows. The S5 sweep
itself is also such a check. A more complicated macro transition,
such as the transform in section 3, would need a separately priced
check. Section 4 supplied the particular identity directly.

Permit a bounded program at each boundary to decide a predicate
of the control and **the entire hypothetical row** by a deterministic
single scan. It may choose either orientation. A state includes all
local scratch carried to the next position. A step can use arbitrary
access to the actual read-only public input. Charge the program,
state, parameters, scratch, public input position and counters in
s≥log₂ T bits up to a constant. A step is a total bounded transition
including its position and scanned symbol. Implement malformed
descriptions by a fixed interpreter with private work space and a
2^O(s) configuration cutoff per step, using a default transition
if it fails. No guessed program touches an actual dirty tape.
Axioms can be evaluated by generating the initial row symbol by
symbol. No unpriced advice or long hidden precomputation.

Allow one continuing premise of this kind, or a local one. Side
premises are **only** the lower-rank joint control and bounded-window
facts of section 1. A local assertion can itself be derived by a
path through whole-row questions. The restriction avoids storing
the simultaneous states of a large set of live scanners. A claimed
target predicate can itself be a scanner. Allow a fresh description
on every layer. The following bound is for this precise system:

    space O((r+1) s log T),    time 2^O((r+1) s log T).

To check an edge, seek a pair of rows with the continuing predicate
true, all lower local premises true, the transition valid and the
target predicate false. In a graph layered by **position** use
vertices containing the finite-state step checker, local window
buffers, control guesses and the states of the two scanning programs
at that cut. Guess consecutive letters and test all corresponding
local constraints. Enumerate all lower local masks and ask their
provability when the window closes. For a reverse scanner the vertex
on the right contains its earlier state. Check the deterministic
update from right to left. Enforce initialization and output conditions
at the two ends. No inverse program is needed. Every accepting path
spells an actual violating pair of words, and every violation gives
such a path. Reject an implication exactly when such a path exists.

Now use deterministic midpoint reachability twice. The outside graph
is layered by **time** and its vertices name candidate continuing
assertions. The inside graph is layered by **position** and tests one
edge. Both graphs may be exponentially wide in s but their lengths
are polynomial in T. Enumerating a midpoint needs O(s) bits and
each bisection has O(log T) depth. The two stacks add at an edge
test. A lower-rank call retains both, giving the displayed bounds
by induction. Per-level branching is at most 2^O(s). The time
includes recomputing public symbols, machine transitions, mask
tests, head resets, failed descriptions and possible negative
answers. Try increasing rank up to a chosen budget and test both
terminal literals. Exact local facts alone guarantee success at
the ordinary stage count. An over-budget search can report failure.

A fixed number of prescribed passes costs a constant factor by
matching their end and initial states between passes. In general
p full passes can use O(p s) bits per position vertex, with all
their states and boundary matches charged. This does not grant
unlimited passes over a hypothetical row at no cost. Rereads of
the original input remain unrestricted. If every machine had
uniformly budgeted proofs with (r+1)s log T below T^(1/2−ε), the
search would suffice. That coverage is unproved. Exhaustively
testing a small set of programs would not establish it.

## 6 · Verification and next decision

    python3 -B -W error global_joint.py --check
    python3 -B -W error global_joint_audit.py

[Reference](global_joint.py) · [Independent checks](global_joint_audit.py)
· [Receipt](global_joint.json). The frozen prefix through “No tuning.”
has SHA-256 ba4db5c28abd7144c38b31ae86baaed54efbf10b679db565e0633cab3d8c2371.

* All 4,816 histograms had four positive counts. The test for two
  steps checked both incoming bit values and every starting head
  in both directions. All eight full S5 runs at widths 70 and 71
  matched the oracle and the independent tuple replay. These full
  runs check the transition implementation. The all-width statement
  comes from the proof and the finite witnesses above.
* For the first two cosets at n=2,4,8 there were respectively
  6, 70 and 12,870 ways to prescribe n distinct symbols. Every
  mixed evaluation matrix was invertible by elimination and by
  independent Vandermonde determinants. This includes the two
  unmixed choices per size. Smaller partial assignments extend
  to these. No such exhaustion is claimed at 16.
* At n=2,4,8,16 direct interpolation matched the forward and inverse
  transform composition at every stage. Regenerated contributions
  gave the full requested field element at every boundary, including
  the larger holdout. The low bits were 1,0,1,1. All eight starting
  bit checks returned their seed. Skipping the correction damaged
  exactly the six executions with answer one. The unmixed control
  matched the running coordinate sum. During the independent audit
  a check initially expected the sum after including row zero to
  vanish. That sum is the final value. Correcting that check left
  the original reference receipt unchanged.
* These dense verification programs retain rows and admissibility
  tables. The sequential algorithm and proof search space bounds
  are analytical. No performance promotion or complete three-task
  core solver is claimed. The [direct S5 baseline](TEMPORAL_REUSE.md)
  still costs w² visits and w+6 bit_length(w)+31 modeled bits. The
  [general comparison](https://arxiv.org/abs/2502.17779) remains
  O(√(T log T)) for arbitrary multitape time T.

**Stop.** Close joint pair projections and adaptive small-probe
coverage as universal proof guarantees. Enlarging a window on the
same fixtures cannot establish the goal. The next discriminating
question is whether an answer-specific scanner can be regenerated
across nonlinear steps with small total retained state, including
the program that generates its successive updates. The controller
must derive the scan from public dynamics and input. No supplied
trajectory, large invisible coefficient table or free recursion.

carrier: catalytic_tape
geometry: projected joint implications and streamed global linear forms
tape-native loop: accumulate weighted parity, observe difference, restore before exit
repro: python3 -B global_joint.py --check
hardware dependency: none
