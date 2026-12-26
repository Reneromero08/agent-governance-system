# How small a change can an exactly restored machine detect?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_channel
CORE_TARGET: general C-Wall 2 point recovery and the S5 residual interface
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator access lower bound and a transfer audit only
Research-Gate: diagnostic observational capacity with reference restoration
REPRO: python3 -B -W error global_channel.py --check

## Fixed question

Follow [CatOS's quantum question](../../../../_refactor/handoffs/CATOS-20261226020417.md)
and the [classical extractor](GLOBAL_PUNCTURE.md). Can quantum phase
readout circumvent the clean cost of extracting a fixed value of a
permutation from arbitrary borrowed state? Allow coherent paths and
adaptive instruments, exact return with an untouched reference, and
unbounded time until eventual halting. Count all live control and
positions. Compare an autonomous machine, an externally sequenced
circuit, and direct inspection of a known rule.

Predict that the rank of a perturbation of a stationary transition
must reach the dimension of the returned register for any observable
response. Try to break the argument with measurements, cancellations
between distinct transcripts, repeated use of the same oracle,
inverses, bypass, and a free time-dependent schedule. Test a family
of strictly triangular seams that are permutations in the immediately
previous head. Check if the change is actually rare for two physical
S5 rows. Identify precisely which restrictions are needed. No claim
about a complexity class from a protocol.

One algebraic audit. Check the d=1 Pauli experiment exactly for all
input pairs and basis amplitudes. Test the single-clock phase mark
and the translated external schedule at 1 through 6 address bits.
Compare transcript labels with commuting variables on a two-branch
example. Count changed permutation ranks in a binary triangular
family for k=2 through 10, in both directions. For actual S5 use
every width-4 input with identity start, three sweeps and all 120²
legal seam arguments, on both movement schedules. Compare all row
pairs with distinct target seams. Include the reference-free reset
and local rule access as negative controls. Stop after the proof
and checks. No algorithm tuning or changes to the peer lane.

## Decision

**An autonomous machine that returns an arbitrary D-dimensional
register exactly cannot produce a different observable distribution
if the two possible transitions differ by rank less than D.** Count
every live classical and quantum state, allow measurements and
feedback, and require exact return including any external reference.
The formal version below specifies precisely where rank is measured.
There is no limit on the number of steps before eventual halting.

For a hidden N-dimensional unitary whose two possibilities differ
by rank s, a stationary query implementation under the stated
interface needs **at least log₂(N/s) clean qubits or equivalent
control bits**. The number of additional arbitrary borrowed qubits
cancels. A common circuit sequenced from outside has a different
bound with a factor for the number of query slots. This distinction
matters for translating a circuit into a multitape computation.

For the binary degree-r point question there is a matching leading
term even with a quantum catalyst. A reversible implementation
of [the classical extractor](GLOBAL_PUNCTURE.md) returns an
entangled loan and uses r+O(log n) clean bits including counters.
For arbitrary triangular residuals there is a family that needs
linear clean space at this interface. **The family is an oracle
test.** The observed S5 maps at width four are far from the required
small perturbation. Neither a general classical space bound nor a
separation of complexity classes follows.

## 1 · The model and the operator bound

The [CatOS Wave 1 announcement](../../../../_refactor/handoffs/CATOS-20261226020417.md)
asks whether a phase measurement on the residual permutation could
help. The [quantum catalytic space paper, §3.2, Definition 25](https://drops.dagstuhl.de/storage/00lipics/lipics-vol350-tqc2025/LIPIcs.TQC.2025.11/LIPIcs.TQC.2025.11.pdf)
describes the untouched-reference test for return of a quantum
catalyst. Here we derive a bound for a stationary instrument under
a specified pair of possible operations. This is a mathematical
argument with finite checks. No priority or Lean certification claimed.

Let the two settings be j=0,1. A fixed isometry E puts any unknown
D-dimensional input into a finite live space of dimension at most
D C. Include **all** other writable data, control, clock, classical
positions, retained measurement outcomes and input heads in C.
Calculate at a fixed input length with the same public data and
initialization for both settings. A shared read-only input can be
rescanned. Its contents cannot silently identify j.

At each tick apply the same instrument for setting j. Use a common
finite list of continuing Kraus matrices A_(a,j) acting on the live
space and exiting matrices B_(b,j) from the live space to the returned
D-dimensional register. Include verdicts and discarded environment
coordinates among exit labels, resolving all unobserved outcomes
when necessary. An exit is absorbing. Assume normalization of the
instrument and halting with probability one. A machine can condition
its next action on any live control. A later dependence on a discarded
record makes that record live. The clock cannot select a different
instrument for free. Fresh noise and unread records can be included
as Kraus labels. One can also store a coherent controller in the live
space. The statements below allow an arbitrary finite number of
internal branch labels.

Let Δ be the **vertical stack** of all A_(a,1)−A_(a,0) and
B_(b,1)−B_(b,0) in the same physical implementation. If the observable
output distributions differ, then

    rank over the complex numbers of Δ ≥ D.                         (1)

Use a chosen common Kraus implementation, for example the same
post-query operations after either hidden unitary. Rank of this
stack need not be invariant under relabeling environments separately.
Only a necessary condition is claimed.

### Why the conditional output acts as a scalar

Feed one half of a maximally entangled state into E. For a finite
exiting history h with last label b, the unnormalized returned vector
is the action of

    K_(h,j) = B_(b,j) A_(a_last,j) ... A_(a_first,j) E

on that half. Summing the positive outer products over all histories
must reproduce the pure entangled input. Every vector therefore lies
on the original line. Comparison of its coefficients on the reference
basis gives K_(h,j) = α_(h,j) I_D. This includes impossible histories
with α=0. The argument works for countably many exiting histories.
Two different observable distributions require a difference of
scalars on at least one finite history. Equality of probabilities
is weaker than equality of amplitudes, which only helps this step.

### Why repeated queries and measurements do not invalidate (1)

A direct expansion by time can pay for every query separately.
Instead keep order in a formal generating function and use **one**
copy of the difference in the stationary update.

Choose the least length L≥1 with a differing scalar. Use a separate
indeterminate x_(i,a) for every label and position i modulo L.
To each label associate an L by L matrix X_a mapping basis vector
i to x_(i,a) times i+1 modulo L. Include terminal labels as well.
The auxiliary positions are mathematical coefficient markers in
the proof. They never have to be stored by the machine.

With a formal variable z define

    A_j = z Σ_a X_a ⊗ A_(a,j),       B_j = z Σ_b X_b ⊗ B_(b,j),
    H_j = B_j (I−A_j)⁻¹ (I_L ⊗ E).

The inverse exists over rational functions by its identity constant
term. Formal expansion at z=0 enumerates finite exiting histories.
At order L the difference H_1−H_0 is block diagonal, with D by D
blocks p_i I_D. Each p_i is nonzero. From every starting marker i
a length-L history visits each position once, so distinct ordered
words give distinct monomials. A differing coefficient survives at
each rotation. Earlier orders cancel by choice of L. Consequently
the determinant has a nonzero leading term and the difference has
rank L D. Using a single commuting indeterminate per label here
would wrongly conflate histories AB! and BA!.

On the other hand the resolvent identity gives

    H_1−H_0 = [ B_1 (I−A_1)⁻¹   I ] [ A_1−A_0 ] (I−A_0)⁻¹ (I_L ⊗ E).
                                    [ B_1−B_0 ]

The middle stack is a left multiplication of I_L ⊗ Δ by a matrix
that shifts and weights label blocks. Its rank is at most L rank Δ.
Cancelling L proves (1). The argument only needs one finite differing
history. No precision, transcript, termination bound or matrix
inversion routine is granted to an algorithm.

## 2 · Exactly what counts as oracle access

One tick may perform a query on an N-dimensional subsystem, then
any common instrument. Other work can be broken into stationary
ticks with a query bypass. Let s=rank(U_1−U_0)>0. On a query sector
with multiplicity m, the changed rank is m s. The inverse gate
has the same changed rank by multiplication with two invertible
matrices. For a direct sum of controlled forward, inverse and bypass
sectors the sum of querying multiplicities is at most D C / N.
Fixed changes of basis, common preparations inside the same live
space and common postprocessing cannot increase the bound. The
whole stack satisfies

    D ≤ rank Δ ≤ s D C / N,        C ≥ N/s.                       (2)

The multiplicity count must apply where the query is actually made.
Count all temporary ancillas and control there. If many oracle
uses are hidden in a tick, expose them as separate ticks with their
controller or pay for their combined changed rank. A separate
unbounded controller reading the transcript is outside (2).

For a prescribed finite sequence of q arbitrary query slots supplied
from outside, purify all operations or use the same transfer proof
with a stage counter. At each staged cut include every pending
degree of freedom used to select the query. If discarded data must
be retained to realize a circuit, count them or model them as
irreversible instrument outcomes. The direct sum over query stages
gives **q C ≥ N/s**, with C the maximum other dimension per stage.
For varying multiplicities the more precise condition is s Σ m_i ≥ D.
This argument permits inverse and controlled calls in any order.

### Checks and escapes

- A phase oracle changes the sign at one of N basis addresses
  according to a hidden bit. Use a clean plus state as control.
  Conjugate the address by each of the N XOR translations in turn,
  query controlled on one, and undo the translation. Every basis
  component receives the phase exactly once on that branch. The
  loan returns with its reference, and a Hadamard reads the bit.
  A circuit supplied with the progression of translations uses
  N slots of changed rank one when D=N. An autonomous binary
  counter for the current address has log₂ N bits. It pays the
  missing factor. Unlimited uncharged external scheduling would
  invalidate the autonomous conclusion.
- Restoring only a maximally mixed marginal is insufficient. Throwing
  away the register and preparing I_D/D passes that test. Acting on
  half an entangled pair produces the product of two maximally mixed
  states, whose overlap with the original pure pair is 1/D².
- The [CatOS Pauli circuit](../../../../QCAT_HOLO/wave1/qcat_v1_holographic_catalysis_suite.py#L148)
  uses a stationary clean control on Bob's side. Bob controls both his
  actions. Alice needs no access to that qubit. For one dirty qubit
  the controlled branch obtains the sign (−1)^(xw+zy) from commuting
  X^x Z^z past X^y Z^w. Both branches return the dirty state. This
  is compatible with (2). Nonidentity Pauli changes need not have
  small rank. Zero clean qubits **crossing** a cut still allows
  private clean control. A fixed-port protocol comparison has a
  different scope from unrestricted complexity-class inclusion.

## 3 · The cost of one point and the triangular question

Take the reversible bit oracle

    U_F |Y,t⟩ = |Y,t XOR F(Y)⟩.

For binary degree ≤r on n variables compare F=0 with the indicator
of the first r bits being zero. Their values at the origin differ.
Out of N=2^(n+1) basis states there are 2^(n−r) disjoint transpositions
relative to identity. Each contributes rank one to the difference,
so (2) requires **c=log₂ C ≥ r+1** for autonomous access. This counts
the response bit. The argument lets the machine query the origin,
use the inverse, and distinguish with any nonzero probability gap
as long as return is exact. It does not assume low error on a
particular distribution of borrowed states.

For r<n the [zero-free classical algorithm](GLOBAL_PUNCTURE.md)
gives a matching leading clean cost. Replace the shift by swaps
with v+1 clean zero slots. Apply X at position v and perform the
binary triangular multiplication by controlled XORs. Use the real
XOR oracle on a single output accumulator. Undo the multiplication,
the constant toggle and the swaps on the prescribed schedule.
Equivalently keep the shifted state for the whole inner loop.
The retained high bits may be entangled with the rest. They cost
v+1 clean slots, while the independent suffix counter uses r−v.
The phase convention is the displayed oracle, without unknown
input-dependent phases. At the end every computational basis
word Y is mapped to itself with the **same** XOR on the output.
Linearity proves exact return with an untouched reference. The
controller is independent of the quantum data and can be charged
r+O(log(n+2)) total clean bits including the saved slots. There
are 2^(r+1)−1 calls with the polynomial overhead per call given
in that study. This does not assert that all quantum algorithms
need that many external calls.

### A hidden switch with every immediate-head map bijective

For k≥2 let Q be a binary seam, with a hidden bit h. Define

    M₁=0,     M_j=Q_(j−1) for 2≤j<k,
    M_k=Q_(k−1) XOR h [Q₁=...=Q_(k−2)=0].
    R(Q)=Q XOR M(Q).

The empty test at k=2 is true. Each noninitial update is a
permutation in its most recent predecessor. The triangular
contraction, residual bijection and exact fibre sizes of
[the seam study](GLOBAL_SEAM.md) all hold. The last coordinate of
R⁻¹(0) is h. The two permutations differ on just four arguments,
by swapping the last bit in two pairs of images. Their matrix
difference has rank two, as does the inverse difference. Therefore
**c≥k−1** for a stationary query implementation. Externally
scheduled circuits obey q 2^c ≥ 2^(k−1). Arbitrary additional
unknown quantum memory does not buy back that factor. Direct
inspection of the transition rule would reveal h immediately.

This also gives a classical obstruction when zero-address queries
are permitted. Every initial tape must visit one of the four
distinguishing arguments or the corresponding inverse images.
Count the direction and every other private state at the call.
The [configuration count](GLOBAL_PUNCTURE.md) needs at least k−2
private bits. There is no scarcity theorem for unrestricted source
access in either computation model.

### A test on the actual S5 operations

Fix the group and initial head. For two different public inputs
compare their residual permutations **as if** these were the only
oracles. On a k=2 seam the first outgoing head is constant in the
argument, and the second is Q₁ times a group element determined
by the row after sweep one. If the two zero-residual solutions
differ, then either the first head differs everywhere or the two
second-head multipliers differ. In the latter case the second
output differs at every Q₁ by cancellation in the group. Both
cases force disagreement at every argument. Each cycle of
P⁻¹Q for the two permutation operators has length at least two.
Its fixed vector space over the complex numbers has dimension
equal to the number of cycles. Hence rank(P−Q)≥N/2. For such
pairs (2) can force **at most one** clean bit. A lower bound on
changed rank limits the strength of the method.

More generally at a first differing true head j≥2, fix just the
first j−2 heads to their common true values. The two multipliers
then differ for every choice of Q_(j−1). At least a 120^(−(j−2))
fraction of legal arguments must differ. This is a lower bound
on support, without an example attaining the corresponding small
rank at large j. The hidden switch above concerns the abstract
triangular class. It has not been embedded in the S5 dynamics.

## 4 · Checks and transfer limit

[Replay](global_channel.py) · [Receipt](global_channel.json) ·
`python3 -B -W error global_channel.py --check` in this directory.
The fixed question through its final newline has SHA-256
`435b0a353f238dfe1e22870b60fa1de255426eb5d8abee55443741f3fa0bef09`.

- The d=1 Pauli sign and restored basis label agreed in all 32
  comparisons. The controlled-translation test worked at all
  addresses for both hidden settings through six address bits.
  The reset check computes the overlap from the Kraus traces.
- The two histories AB! and BA! cancel if markers commute with
  no position index. Cyclic position markers gave the diagonal
  entries −1, −2 and 3. These are exact algebraic controls on
  the proof technique.
- For each k=2,…,10 the two triangular permutations differed by
  rank exactly two in both directions. For the physical S5 audit
  all 16 rows at width four gave distinct two-head solutions on
  each movement schedule. Across 120 pairs per schedule on 14,400
  arguments, the smallest changed rank was 11,520 for both.
  This is evidence against importing the rare-switch obstruction
  into that physical panel.

For C-Wall 2 the important limitation is that unrestricted source
code and input rereads can bypass an oracle. A perturbation on a
tiny part of a compact representation can become a directly
readable bit in the actual program. Conversely the oracle's rank
does not price implementation of the oracle. The [persistent
goal](GLOBAL_CONSISTENCY_GOAL.md) requires both. Stop inferring
clean savings from convergence, phase changes or unpriced schedules
alone. An actual reduction must identify which control of the
input-dependent computation it can charge and still exploit.
