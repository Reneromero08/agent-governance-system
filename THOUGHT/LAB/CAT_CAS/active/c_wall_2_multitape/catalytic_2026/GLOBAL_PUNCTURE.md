# Recovering one answer while every query avoids the target

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_puncture
CORE_TARGET: uniform deterministic multitape simulation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional evaluation theorem, oracle limits and transfer check
Research-Gate: diagnostic exact point evaluation with restoration and no target query
REPRO: python3 -B -W error global_puncture.py --check

## Frozen test

[Active goal](GLOBAL_CONSISTENCY_GOAL.md) · [In-place seam](GLOBAL_SEAM.md)
· [State at a call](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md).
Can a calculation on an arbitrary borrowed word give a specified
answer even if **none** of its calls sees the desired input? Test
a uniform extractor of F(0) from F(Y) at nonzero Y for binary
degree r on n bits, r<n. Require exact restoration for every seed,
both answers and no clean copy of the word. Compare to direct zero
initialization, direct evaluation with code access, and any adaptive
algorithm limited to that oracle. Charge all private state, movements,
time, seed handling and caller retention. Seek a bound with leading
term r bits and an exact call threshold. Check whether the degree can
be discovered cheaply. Apply to a general time-unrolling and charge
the actual generation of each oracle.

Try to break transfer to the last study by proving high degree in
the **residues**, independently of its result about the public
input. In particular use all-ones input and the actual generator
action. Look for a repeating pattern of two-choice residue updates
over the binary field that preserves tape values. Track the parity
of the set of possible heads. Use one short exact search for a
repeatable witness on forward sweeps and try transferring it to
alternating sweeps. Separate legal states from 128-symbol padding.
A linear necessary value of r on even one family ends a universal
degree-based shortcut. No inference of general hardness from it.

One theory test with finite falsifiers. Compare all Boolean tables on
1–3 bits, every applicable r and every seed. Check the actual tape
map and all monomials through n=7, all r<n, all seeds. Remove one
point, skip inversion, try a degree beyond the promise and a hidden
single-point change. Independently check the minimum number of probes
through n=4 by spanning or dual constraints. On the registered S5
inputs compare unmodified head and tape against the oracle. For the
forward seam use both answers, all binary initial residues at one
head, the two-head degree census on the prior rows 1010 and 01001,
and two fresh rows 11111 and 100101. Check high-degree witnesses
from the actual transitions including at least one unseen width.
Stop after this diagnostic. No evaluator tuning on reduced controls.

## Result

Let F be any Boolean function of n bits of algebraic degree at most
r<n over the binary field. Given an arbitrary n-bit loan, **F(0) can
be recovered without querying zero, in 2^(r+1)−1 calls and
r+O(log(n+2)) private bits** outside the call. Every seed is restored.
There is no assumed distribution, seed search or table of good points.
Only one copy of the n-bit word is live. The method also applies when
F is a bit read between applying a permutation to the loan and undoing
it. The [forward seam](GLOBAL_SEAM.md) gives such a permutation.

These call counts are exact in a specified black-box model. Even
fully adaptive algorithms need that many nonzero calls on **every**
seed for the all-zero function, and at least r+1 private bits across
call configurations. Even allowing **queries to the origin**,
a separate bound of r private bits
still holds for the entire degree-r class. Additional arbitrary
borrowed memory does not reduce either private bound.

**Transfer fails for a blanket small-degree assumption.** In the
actual 128-code forward seam of the previous study, a single bit
has degree at least k−1 in the residuals after k sweeps, already on
a public all-ones row of odd width. At zero residual the very same
input has an elementary direct answer. On alternating sweeps a
finite transfer check finds high degrees too. No asymptotic claim
about them follows. The [goal](GLOBAL_CONSISTENCY_GOAL.md) stays open.

## 1 · A zero-free family for each starting word

Let X be a formal variable. Interpret the current n bits as a
polynomial Y of degree less than n, low bit first. For each nonzero
binary polynomial A of degree at most r query

    Z_A = A (1 + X Y) mod X^n.

For fixed Y this is linear in the r+1 bits of A. The constant term
of the multiplier 1+XY is one. Thus the map is injective and the
first set bit of Z_A is the first set bit of A. In particular **no
call sees the origin**, even for a completely zero loan. The sum
over the entire parameter cube of F(Z_A) vanishes modulo two. Every
term after substitution misses a parameter and occurs an even number
of times. The omitted A=0 term equals F(0), so XOR of the others gives
the required bit. The argument works output bit by output bit.

### Accounting for lost bits and simultaneous state

Write A=X^v(1+X B), where 0≤v≤r and B has r−v available bits.
Keep the highest v+1 bits of Y, then shift by v+1 places and put a
one at position v. This gives X^v(1+XY) modulo X^n. Multiply by
1+XB in the same word. For each destination i, XOR earlier source
bits selected by B into it in **decreasing** order of destination.
For inversion process destinations in increasing order, so the
earlier bits have already been restored. The input to this multiply
has its low v positions zero. They may be skipped. After the call
and inversion repeat with the next B. Finally undo the shift and
replace the retained bits. The extremes v=0 and v=n−1 use the same
schedule. The latter only occurs at r=n−1.

The B counter uses r−v bits exactly, terminating on overflow. Together
with the saved suffix that is **r+1** bits. Include direction, loop
indices, tape heads, parity, output and finite control. No n-bit copy,
second sample or multiplication table is resident. A sequential
implementation makes a forward and return scan of at most r+1 cells
per destination, with the same range on the counter tape. Shifting by
copying in the correct direction also takes at most this distance per
bit. Allow O(n(r+1) log(n+2)) work per call including binary counters,
position resets and all shifts. The equivalent word-level Python
loops check values. They do not measure bit space or speed.

If an invocation uses a extra private bits, d auxiliary dirty bits
and P steps including generating its input-dependent rule, charge

    n + d + a + r + O(log(n+2)) bits,
    O(2^r (P + n(r+1) log(n+2))) time.

Include any further read-only input addresses explicitly. The call
must return the actual argument and the d-bit bank. For a reversible
transformation, apply it, tap the selected bit, then run its inverse.
Each direction and all state needed to locate the tap count. The
algorithm never assumes a clean zero word. On an isolated evaluation
a clean n-bit register supplied instead can simply start at zero.
The potential use is **nested** access with the same borrowed bank
and no extra n-bit private frame per level.

## 2 · Why adaptivity cannot reduce the worst-case oracle charge

Fix n and r. Assume the only dependence on the unknown F is an
ordinary bit query on the physical n-bit argument, or equivalently a
reversible XOR of that value into a target. The algorithm halts and
restores the n-bit argument bank and all additional dirty bits on
every input. It may change the argument as often as it likes.
Count every other live bit, address, phase, program counter, external
clock if any, and pending datum in c. Hold unrelated read-only input
fixed across the choices of F. This model includes access to a
triangular reversible gate (Y,t) ↦ (Y,t XOR F(Y)) and its inverse,
since the gate is its own inverse. It does not give the machine the
code of F for inspection.

### A per-run lower bound on calls

On any fixed seed, follow the algorithm when F is identically zero.
If zero is never queried, the evaluations at the queried points
must linearly span evaluation at zero on the space of degree ≤r
polynomials. Otherwise some polynomial is zero at every queried
point and one at the origin. Every adaptive choice and the output
would be unchanged. Consequently a subset of distinct queried
points together with zero has zero parity on every monomial of
degree ≤r.

Any nonempty binary point set with this property has size at least
2^(r+1). For r=0 its size is even. For r>0 take a coordinate on
which two members differ. Both slices are nonempty. Each slice
annihilates through degree r−1 by multiplying the test by that
coordinate or its complement. Induction proves the bound, including
the case r=n−1. Therefore **2^(r+1)−1 nonzero calls** are necessary.
The adaptive transcript on the zero function suffices for the proof.

### Counting *all* seeded runs

On the same F no two distinct seeds can visit the same complete
pre-query configuration because the remainder would restore the
same tape. Within a run a repeated configuration would prevent
halting. Count these configurations over 2^(n+d) initial tapes.
With all calls nonzero,

    2^(n+d) (2^(r+1)−1) ≤ (2^n−1) 2^(d+c).

This even gives c≥r+1 for r=0. It holds when the number, timing,
or order of calls depends on the seed. Write-only output has no
readable cursor or external clock. This uses the same disjointness
as the [earlier restoration argument](GLOBAL_SEAM.md), now across
a complete adaptive query transcript.

Allow access to the origin. Compare the zero function to
∏_{i=1}^r (1+Y_i). Every seeded zero run has to enter its support
at some query. At most 2^(n−r+d+c) complete query states can do so.
Hence **c≥r**. This last argument also holds if the oracle allows
calls on freshly cleared addresses, provided all the storage needed
to preserve the original tape is charged. It is a statement about
query configurations with a physical argument. Code access to a
specific function can solve a task without making any such query.

The promise cannot simply be inferred by watching an apparently
simple function. A single hidden change at zero changes the desired
answer without changing *any* permitted nonzero reply. Even if the
origin can be queried, a procedure certifying degree ≤r against
arbitrary tables must examine every entry on the zero function,
since changing one entry gives degree n. A supplied degree bound
needs justification from the computation, or the cost of proving it.

## 3 · What the result buys for general multitape simulation

Take the [uniform circuit](GLOBAL_TABLEAU.md) for an arbitrary fixed
deterministic T-step machine with supplied T at least the input
length. A fixed number of tapes, bounded transition table, one head
flag and symbol per potentially reached cell, masked read trees,
updates, moves and freezing after halting suffice. Use m=O(T²)
bounded-fanin gates numbered in topological order, with O(log T)
index and read-only data generation. Let the desired answer be one
gate. Starting on an arbitrary m-bit word Y, toggle bit i by the
gate applied to already updated predecessors and input constants.
The result is the triangular computation with residuals Y.
Every toggle is an involution. Read the target and run the gates
in reverse order. This is a real generator for F and returns every
seed exactly. Even a sequential head may travel O(m) positions per
gate, so charge O(m² polylog T) per forward-and-return call including
regeneration and input scans. The address and control cost is
O(log T). The construction applies to adaptive sources because the
gates implement their state changes. It does not require knowing a
head trajectory.

With degree r in the **error variables**, the private cost is
r+O(log T), total m+r+O(log T). This construction alone misses the
target even at r=0. With a fresh clean bank just evaluate at zero.
For the decision problem the [Williams simulation](https://arxiv.org/abs/2502.17779)
uses O(√(T log T)) bits. In the error encoding even a streamed AND
of n input wires can have degree ≥n. Assign a separate residual to
each input wire and combine by a binary AND tree. Setting all other
errors to zero leaves a product of n affine factors. Direct execution
keeps one Boolean accumulator plus ordinary control.

The relevant conditional transfer uses [resumable calls](GLOBAL_BANDS.md).
For H consecutive stages suppose a stage needs n shared dirty bits,
a bits that can be released before a child query and c₀ additional
bits that must remain live at that query, including all details of
the oracle and its inverse. Include other shared dirty space in n.
If each coordinate is extracted at degree at most r with the same
bank, a sequential recursion charges

    O(n + a + H (r + c₀ + log(T+2))) total bits.

Include the routing and generation costs, and pass the current loan
down at each query. For at most q child requests and p local steps
per forward-and-return evaluation the time recurrence per coordinate is
O(2^r (p + n(r+1) log(n+2) + q R_(h−1))) with read-only input scans
at depth zero. A full output costs separate coordinate requests.
For H≈T/B, n+a=O(B^α) and r+c₀+log(T+2)=O(B^β) with β<1, balancing
gives B≈T^(1/(1+α−β)) when α≥β. A fixed power saving then requires
α+β<1 for this accounting. No such general representation was
obtained. This is why a private-space result alone is insufficient.

## 4 · A single head bit after k sweeps

Use the fixed 128-code extension in [the previous construction](GLOBAL_SEAM.md).
For the all-forward schedule let Y_j denote seven-bit residues.
Sweep j produces head M_j on the current row. The next starting
head is Q_j=(M_j+Y_j) mod 128. At the last step request a bit of Q_k.
The in-place forward and inverse each use 7k dirty bits and
O(log(wk+2)) clean bits in O(wk²) time. Thus at degree r the
total cost for one bit in this method is

    7k + r + O(log(wk+2)) bits
    O(2^r (wk² + k(r+1) log(k+2))) time.

The oracle work includes 4kw public-row accesses per pair of
permutations, before multiplying by the number of nonzero calls.
If the public row is supplied by a preceding stage, its requests
and suspension must also be charged. The direct rolling baseline
uses w+O(log(wk+2)) bits and O(wk) time. For a clean k-head bank
zero initialization and one traversal suffice.

### A repeatable high-degree restriction

Choose all ones, any odd positive width, and the identity start.
At every step using letter one the forward head multiplies by
a transposition. For the head pairs (0,24), (14,74), (20,98)
the forward flip predicate vanishes at both members, as
verified from the literal group table. Hence a sweep starting on
one of these six codes preserves the row and swaps the pair.
The first sweep ends at 24.

Keep Y_k=0. In each preceding slot choose one of the following two
offsets by an independent Boolean variable. This is an affine map
of the free variables into the physical binary word, even though
the subsequent update uses integer addition.

| Slot | Choices | Heads entering the addition with odd multiplicity | Surviving heads after the next sweep |
| --- | --- | --- | --- |
| 1 | 0, 118 | 24 | 0, 74 |
| 2 | 0, 74 | 0, 74 | 24, 98 |
| 3 and later | 50, 104 | 24, 98 | 24, 98 |

For example in a repeating step the four candidate starts are
74, 0, 20, 74. The two copies of 74 have the same complete state
including the row. Every later suffix therefore cancels them in
pairs. The other two give heads 24 and 98. The same calculation at
slot two gives the starts 0, 74, 74 and 20. Only the six legal
head codes above are needed on the parity support. Subsequent
continuations after cancellations may use spare codes. This proves
the result for the specified modulo-128 shifts and any consistent
handling of those paired continuations. It does not give a result
about replacing 128 by 120.

For k≥3 the XOR over all choices of Q_k is 24 XOR 98 = 122.
For k=2 it is 74. In particular bit 1, counting from bit 0, has
nonzero top coefficient on the k−1 free bits. Its binary algebraic
degree in the original residues is at least k−1. That bit at the
zero argument is **always zero** here, since the true heads alternate
between 24 and 0. The restriction diagnoses the cost of insisting on
one global degree bound even for a very easy answer. It says nothing
about a method which recognizes that special input, uses the actual
program or certifies only a particular family of queries. The bound
for arbitrary functions in section 2 cannot be applied to one known
S5 rule without a further reduction.

### Alternation and verification

There is no legal right-to-left starting head that preserves a run
of four ones. Consequently the all-ones induction does not transfer.
The same choices still give nonzero XORs of the final head in these
finite checks. Their set bits can differ by case.

| Width | Sweeps | All-forward XOR | Alternating XOR |
| ---: | ---: | ---: | ---: |
| 5 | 5 | 122 | 108 |
| 9 | 9 | 122 | 48 |
| 11 | 11 | 122 | 18 |
| 17 | 8 | 122 | 83 |
| 35 | 10 | 122 | 12 |

The two-residue census enumerates all 16,384 arguments on every
row and computes the binary multilinear expansion of each head bit.
The second row starts at the forward transposition. Others start at
identity. The maximum degrees are

| Row | All forward | Alternating |
| --- | ---: | ---: |
| 1010 | 11 | 11 |
| 01001 | 9 | 11 |
| 11111 | 11 | 11 |
| 100101 | 12 | 12 |

The transfer checks are direct finite computations. They make no
claim about an equally cheap alternating permutation oracle.
All ten complete head and tape comparisons to the registered
balanced S5 inputs passed at zero residual. These ordinary sweeps
are verification data. This is not a new solver of the full core.

## 5 · Replay and decision

[Code](global_puncture.py) · [Receipt](global_puncture.json).
Run `python3 -B -W error global_puncture.py --check` here. The
frozen section through the newline before the result has SHA-256
`e3277a1cac81104925e647fdb88c7cd22829282033e1755eefbf75650b64290d`.

- All 1,212 promised truth-table cases on one through three bits
  matched. Outside the promise 3,140 of 5,068 results were wrong.
  Every r+1 product of the lowest r+1 bits failed in the 1,538
  seed/size/degree checks since those bits range over all nonzero
  patterns. The indicator of zero is invisible on every query list.
- All 72,818 monomial values matched on one through seven bits.
  All 1,538 tapes returned exactly. Of 41,642 nonzero calls, 41,176
  presented a different word from the initial seed. Stopping there
  without undo would leave a changed loan. Deleting any one point
  fails the constant-one check. Independent subset enumeration
  recovered the minima 1, 3, 7 and 15 through four bits.
- At k=1 a fixed increment modulo 128 has degree ≤6 in the seven
  argument bits. A carry into bit i depends on at most i lower bits.
  The tap for each row combines all seven output bits at once.
  All 512 row/seed checks restored and matched the direct first
  head. The direct first sweep is cheaper. Tables, query lists and
  integer packs in these checks belong to the verifier.

**Stop using global binary degree as a universal guarantee.**
The useful general question is whether one can derive a smaller
set of identities from the particular computation, with a uniform
procedure that applies them from every seed. Such a procedure must
charge discovery, oracle generation and the size of the bank. A
short identity for one favored argument or a promise of low degree
in another set of variables is insufficient.
