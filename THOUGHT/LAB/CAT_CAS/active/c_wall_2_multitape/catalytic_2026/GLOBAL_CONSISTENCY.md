# Which global constraints determine a single final bit?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_consistency_moments
CORE_TARGET: C-Wall 2, balanced_s5_pingpong final bit zero
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: theoretical transfer and falsification of a proof system
Research-Gate: diagnostic proof test without tuning or promotion
REPRO: python3 -B global_consistency.py --check

## Frozen first test

[Persistent goal](GLOBAL_CONSISTENCY_GOAL.md). The answer is the bit at
position zero, not the transcript. At a cut between two exact pieces,
allow a signed parity sum of histories on either side, over GF(2).
Demand matching mass for every pattern on any k tape cells, even
jointly with the full head. Use every such check at once. Can this
certify the answer with k small enough for sub-square-root workspace?
An accepted spurious answer rejects sufficiency. Seek an infinite
family, then test whether a different, compact global observable repairs
the failure. Compare with a direct computation of the same answer.

One bounded diagnostic. Use the unchanged balanced S5 law at even
widths 2 through 16, reserving 14 and 16 for fresh checks. Examine the
cut before the last sweep and its effect on the whole instance. Check
the exact scalar result, a linear positive control, removal of a needed
consistency relation and all possible one-bit borrowed seeds. Count
generation and verification, including any exponential expansion,
addresses, arithmetic, restoration, and continuation storage. Reject a
route with a surviving linear term. No local tuning or new solver claim.

## Finding

**The last missing correlation can change the answer even when every
proper subset agrees.** This holds at every even width of the unchanged
S5 machine. One extra Boolean check suffices for the requested bit on
top of those checks. Eight suffice and are necessary for all binary
output coordinates jointly at this interface. The base system is
exponential. It cannot be treated as free.

The [persistent goal](GLOBAL_CONSISTENCY_GOAL.md) remains active. Prune
the proposed bounded-order parity certificate. The restriction is to
linear constraints on formal sums of histories. There is no second
physical execution of a deterministic machine on the same input.

[Code](global_consistency.py) · [Census](global_consistency.json) ·
[Independent audit](global_audit.py) · [Audit results](global_audit.json).

## 1 · A constructive bridge for arbitrary machines

Fix the input and public time bound. Divide the run into deterministic
blocks. Pad a halted state by the identity. At each boundary let a state
be a control and head label q and m mutable bits y. An output bit already
emitted can be latched in the state at its actual cost. Enlarge the
finite state sets to include all assignments of the work bits, with
a total transition convention for out-of-range states. A single actual
state s is represented by its basis vector [s]. A deterministic block
then acts linearly by P[s] = [next(s)]. Use GF(2) throughout.

**What is being tested.** At boundary i the incoming and outgoing
descriptions may be different formal sums. They must agree on every
feature in a specified family Φ_i, including mass. Each block acts
exactly on its incoming sum. Start with the true initial state and
read the designated bit linearly after the last block. This system
does not demand positivity, a single supported history, extra cross-cut
identities or a proof that every summand is independently reachable.

Let f_i(s) be the requested bit after continuing from s. The following
conditions are equivalent.

1. Every globally consistent solution gives the true bit.
2. At **every** cut, f_i is in the row span of Φ_i.

To see this, write the discrepancy in the state vector at each cut as
d_i in the kernel of Φ_i. Propagate discrepancies through the remaining
blocks. The total change at the output is the XOR of f_i d_i. Row span
makes every term zero. Conversely, if f_i lies outside the span,
elimination over the finite field gives a kernel vector with f_i d_i=1.
Insert it at this one cut, then propagate it exactly. Every other check
still holds. This addresses global consistency, including constraints
on both sides, rather than a greedy rule for one location.

### When the equivalence gives a small-space algorithm

Take as features the full control label times a square-free monomial

    [q=a] product over j in S of y_j,   |S| ≤ k.

These span all patterns on up to k cells, since the factor for a
zero is 1+y_j. Assume a uniform, known upper bound k and that the
equivalence holds at the chosen cuts for the required answer.
Include the final observable itself as the last basis. The first
evaluation is on the known initial state. There is no assumption
that all other future questions are low degree.

For each block pull a basis feature backward and retain its coefficients
through degree k. This defines a rectangular transfer matrix, generated
entry by entry. Given a starting control a and monomial S, compute the
coefficient by XOR over all subsets U of S of the pulled feature on
(a,1_U). Indeed a monomial indexed by R contributes an odd number of
times exactly when R=S. The truncated representation is a linear
projection that leaves every degree ≤ k function unchanged. Even if
individual basis pullbacks have higher terms, their sum for the true
observable has none by hypothesis. Backward induction therefore computes
the answer exactly. This proof uses **actual coefficients of functions
on the Boolean cube**, with repeated powers reduced.

Set Q to the maximum control/heads count, D to an upper bound on
Q times the sum of binomial(m,j) for j=0..k, padded to at least 2.
Let L be the number of blocks. Multiply the transfer matrices by
recursive bisection, evaluating just the required entry. At each
split loop through a middle index and XOR products of the two scalar
subcalls. Store indices and the continuation at the parent. Never
allocate a matrix or store the history. Include the initial evaluation
vector as a factor.

For binary work tapes on a fixed multitape machine, m=O(T), Q=poly(T)
including all head positions and finite control, and a B-step block
can be replayed from a sparse initial assignment by keeping the ≤B
writes with addresses. Consult the last write or the given sparse
assignment and reread the immutable input as needed. Count real input
movement up to O(T) per access between reachable positions. No write
log survives the leaf. This gives the following conservative bounds.

    entry scratch = O((B+k+1) log(T+2)) bits
    peak = O((B+k+1) log(T+2) + log(L+2)(log D + log(T+2))) bits
    work ≤ (2D)^ceil(log₂(L+1)) · 2^k · poly(T+2).

Use a uniform, locally generated partition, for example consecutive
blocks of B steps. Charge other schedule generators separately. All
coefficients and accumulators are one bit. Subset lists, address decoding,
loop counters, initializer and final projection are included. With
B,k ≤ T^(1/2−δ) for fixed δ>0 this is sub-square-root space with
a smaller fixed exponent saving after logs. For k=0 use the same
formula with control labels only. This is a sufficient condition,
not a proof that such block bounds exist in general.

For a live product a·b, XOR z·b into the accumulator, toggle the
one borrowed bit z by a, XOR z·b again and toggle back. This adds
a·b and restores z for either starting value. The two subcalls finish
before this operation, with the first answer held in a paid bit.
Inductively the same bank suffices for all levels. Charge one borrowed
bit, two toggles and two masked XORs per product. Direct AND/XOR
removes this borrowed bit at identical asymptotic space. Temporal reuse
does not supply a separate advantage here.

The [executable positive control](global_consistency.py) uses this
entry recursion on a sequence of two-by-two maps for (parity,1).
At length 16 it made 256 leaf accesses and 170 product operations
per starting bank, with stack depth four splits plus leaf. The leaf
matrix needs a source read only for its off-diagonal entry. Direct
parity takes 16 reads and a running bit. The general proof above
is a construction on paper. This positive control exercises the small
matrix case, not a general machine compiler.

## 2 · A failure on the actual balanced S5 computation

Consider any cut in the last right-to-left sweep with m ≥ 2 unvisited
symbols, including bit zero. Hold all other cells fixed. The requested
bit is x₀ XOR F(q g[x_(m−1)] ... g[x₀]), where F is nlR in the
[original harness](../moonshot_core/core_wall2_harness.py). Products
use its exact order. For each head q define v_m(q) as the XOR of this
answer over all 2^m assignments of the remaining symbols. The x₀ term
cancels for m ≥ 2. Starting with v₀=F for the head-only recurrence,

    v_(j+1)(q) = v_j(q g[0]) XOR v_j(q g[1]).

**This vector never vanishes.** A finite certificate checks steps
0 through 32 and equality of steps 4 and 32. Determinism repeats
the last 28-step segment forever. The [independent program](global_audit.py)
instead propagates the set of group products of odd multiplicity by
right composition on literal five-tuples. The complete group-algebra
sets at steps 4 and 32 agree as well. This checks the period for every
terminal head statistic at once. It also checks all ranks below.
The parity orbit method has a [Lab precedent](../../riemann_holtz_2612/observer_minimum/REGEN_RESULT.md);
the earlier test concerned input probes for a first-return question.

Pick a head with v_m(q)=1. Insert at this cut the formal sum of the
entire remaining cube at that head. It changes the answer by one.
For each fixed pattern on fewer than m remaining cells the mass changes
by an even number. The total mass, head marginal and every lower-order
pattern, even conditioned on the full head, agree. The other cuts
may use exact continuation, just as in section 1. The construction
requires neither a second real input trajectory nor a missing final
condition. It exploits the freedom to use parity sums.

**Effect on blocking.** For T=w², even w and blocks of at most B<w
steps, take the first boundary at or after the beginning of the last
sweep. There are at least w−B untouched cells there. When w−B ≥ 2
the test requires k ≥ w−B. It follows that B+k ≥ w for this family
(up to a constant at the edge). This rules out the proposed simultaneous
small-block, low-order guarantee, including irregular predetermined
partitions. Even the full collection of proper observations fails
when just one required interaction is excluded. The explicit dense
middle-index enumeration has linear-size indices when k is linear.
This argument does not lower-bound arbitrary representations of those
indices or the work of all possible simulators.

**Coordinate changes.** On the free m-bit cube each proper pattern
indicator has even weight. A bijection of that cube preserves this
property. Even collecting proper patterns after many different such
bijections cannot detect the full-cube discrepancy. This statement
holds with head and fixed wires kept separate. It does not cover
mixing the head with extra state, recording a non-bijective feature,
or fixing an auxiliary initialized register and exposing new outputs.

**Why the field matters.** These are binary parity marginals. Over the
rationals a signed analogue uses alternating weights (−1)^popcount
whose proper sums vanish and whose pairing with this bit is odd,
hence nonzero. Rescale to obtain the desired sign of the difference.
With nonnegative probabilities and a fixed deterministic prefix, the
point mass is already forced by all its singleton marginals. This
counterexample cannot be used against that formulation. Whether those
constraints can be solved efficiently is a separate question.

## 3 · Exactly what was missing

At the cut before the final sweep, allow all proper patterns with
the head fixed separately. A weight difference invisible to these
observations has equal values at both ends of every cube edge, since
their XOR is a pattern sum after one coordinate deletion. Therefore it
is constant on the cube for each q. Conversely every such constant
is invisible. There are 120 independent ambiguity bits c_q.

The change in the requested output is exactly the inner product
of c with v_w. Add this one Boolean feature at the cut

    H(q,y) = v_w(q) AND [every y_i equals one].

It touches one corner per selected head. Its change under the
discrepancy is exactly the change in the answer. One added linear
check suffices and zero cannot suffice. This is for the specified
interface with **all proper checks supplied**. It is not one bit
of total workspace. Computing H given a stream of cut symbols takes
a flag, q and the width/phase index. The v vector can be generated
from two 120-bit buffers in 120w pair updates, or from the 32 fixed
vectors (3,840 bits of constant program data). The input-dependent
cut stream must still be obtained.

For the full output, each written cell except zero ignores at least
one unvisited symbol, so its cube XOR vanishes. For each bit of the
final head index apply the same group-algebra recurrence to its truth
vector. Stack those seven vectors with v_w. The eight rows have
rank eight over GF(2) at every w ≥ 2 by the finite certificate and
cycle. Thus exactly eight independent added binary linear checks are
necessary and sufficient to determine all output **coordinates**
on this cut. The same corner construction works once per row. This
does not force a matching joint probability distribution. When
requiring a single known head in the support, the ambiguity space is
only one-dimensional. Do not use the rank-eight result for that
stronger promise.

### A concrete failure with an actual prefix

| w=t | Input | Head before last sweep | Odd heads out of 120 | True bit | False bit | Repaired |
|---:|---|---:|---:|---:|---:|---:|
| 2 | 01 | 57 | 46 | 0 | 1 | 0 |
| 4 | 0000 | 102 | 64 | 1 | 0 | 1 |
| 6 | 000000 | 40 | 62 | 1 | 0 | 1 |
| 8 | 00000000 | 71 | 54 | 0 | 1 | 0 |
| 10 | 0000000010 | 36 | 74 | 1 | 0 | 1 |
| 12 | 000000000001 | 16 | 62 | 1 | 0 | 1 |
| 14 | 00000000000000 | 21 | 52 | 0 | 1 | 0 |
| 16 | 0000000000000000 | 3 | 66 | 1 | 0 | 1 |

The census looks for the first source in lexicographic order reaching
an odd head at each width. These are witnesses, not a random sample.
At width 16 the true intermediate tape is 1111100111001010. Keep head
3 and substitute the XOR of the other 65,535 tapes. On any deletion
of one coordinate the tape opposite the true one along that coordinate
remains, and all other projected terms cancel in pairs. Every proper
subset agrees. Yet the computed output bit changes from 1 to 0.
All eight examples use a reachable head, including the held-out widths
14 and 16. The general all-width proof permits arbitrary heads in
the relaxed vector space and does not require such a reachability claim.

### Full accounting

- For the explicit monomial basis at width 16, 120·(2^16−1) =
  7,864,200 proper coordinates before the one scalar repair. They
  are indexed by 23 bits. A dense packed parity vector takes
  983,025 bytes. This is a representation cost, not a lower bound
  on every implementation. The 120-head factor assumes the whole
  declared control alphabet. The concrete witness fixes one head.
- The test does not pretend to get a cut stream for free. After source
  selection it computes the prefix with the ordinary w-bit row and
  seven-bit head, plus counters, then enumerates the complement of
  that row with another w-bit word and charged control. It calls the
  full reference separately for verification. Each preceding candidate
  source costs w(w−1) additional steps in the witness search. At
  width 16 and per seed there are 240 prefix updates once the input
  is selected, 1,048,560 reverse updates for the complement, and
  65,536 product gadgets including the actual corner. The program
  shares the prefix between the two seed checks. A complete ordinary
  simulation needs just 256 updates. Direct evaluation of the signed
  sum can also replace the two-tap gadget with ordinary AND.
- Across the eight witnesses the complement loops executed 87,372
  terms per seed or 1,339,776 reverse updates per seed. Each term
  also requires up to w symbol checks for the corner, plus w for
  the linear parity control. An in-place binary enumerator needs
  w index bits, or equivalent traversal state. No scheduled list,
  external branch oracle, random success probability or real
  precision is assumed. Python tables, audit vectors and test
  materialization belong to the verifier. Its explicit enumeration
  is not the proposed small-space algorithm.
- The [direct baseline accounting](TEMPORAL_REUSE.md) reserves
  w+6·bit_length(w)+31 bits for the full rolling algorithm, 77 bits
  at width 16. This already includes counters, control and scratch.
  One can also stream the last sweep alone once its input exists,
  with one group state and counters. Its 120-state representation
  contrasts with its full Boolean degree. High degree is no general
  memory lower bound.

### Verification and next decision

    python3 -B -W error global_consistency.py --check
    python3 -B -W error global_audit.py --check

The first script uses the immutable transitions, produces the false
bit from the substituted tapes and repairs it without consulting
the true answer. The reference is used only for selection and checks.
Both seeds were returned exactly. The independent program composes
literal permutations, checks all 669,924 one-coordinate-deletion
pattern sums per encoding across the eight widths, repeats after a
bijective recoding (nonlinear from width four), checks every scalar
witness and validates the period and residual ranks. An initial audit
transcription of the reverse flip law disagreed with the orbit. After
correcting that transcription to the immutable definition both
derivations agreed. This is a mathematical argument with executable
checks, not a Lean proof or a new full-output solver.

The AGS graph led to the [local consistency study](PHASE_CANCELLATION.md)
and the [feedback handoff](../../../../_refactor/handoffs/KBQA-20261224084920.md).
The inclusion question remains open. **Stop increasing local order.**
The next distinct test is whether a compact family of global functions
can be generated and composed across *all* cuts. Require a uniform
entry generator before attributing space savings to its dimension.
A particularly sharp falsifier is low dimension with expensive entry
generation, including costs hidden in the basis itself. The one-corner
repair does not yet produce those entries.

carrier: catalytic_tape
geometry: kernel of joint parity checks at a history cut
tape-native loop: borrow, observe, toggle, observe, undo and verify
repro: python3 -B global_consistency.py --check
hardware dependency: none
