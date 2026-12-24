# How cheaply can the simulator generate a global check?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_access
CORE_TARGET: general C-Wall 2, final verdict under adaptive order and exact restoration
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: a barrier for universal constructions and a direct escape, no new core solver
Research-Gate: diagnostic theory, one adversarial family, no performance promotion
REPRO: python3 -B global_access.py --check

## Fixed transfer test

[Active goal](GLOBAL_CONSISTENCY_GOAL.md) · [Previous failure](GLOBAL_CONSISTENCY.md).
Change the mechanism. Allow global functions on any number of variables
instead of a bounded interaction order. Test whether every fast source
has a small representation generated in one nearly read-once traversal.
Consider both a product of matrices in a chosen order and a deterministic
adaptive evaluator with arbitrary read-only program data. Charge scalar
precision, order selection, dirty return, addressing and any input-dependent
setup. A family where either live state or rereads must be linear rejects
a universal small-space, sublinear-extra-read guarantee. Arbitrary rereads
remain legal for C-Wall 2. Demonstrate an actual escape if the restriction
is essential.

One mathematical test. Use the bit asking if the marked vertices of a
bounded-degree graph are independent and their number is even. Graph
description is public. Only the marking varies at a cut. For finite
checks use the cube graphs on 4 and 8 vertices, then a fresh 16-vertex
cube and an edgeless control. Check every marking and every two-bit
dirty bank. Audit the adaptive proof by grouping accepting histories,
testing recovery of probed sets and splicing all compatible pieces
on the small cubes. Check the cut-rank bound by actual binary matrices
at small sizes and a fixed fresh 16-vertex cut. Negative controls:
remove exact return and remove the parity test. Stop after this test,
regardless of how well a restricted family behaves. No search for
favorable graphs or data. The general proof must stand independently.

## Verdict

**A universal simulator with sublinear clean state must revisit a linear
number of distinct data positions on some inputs.** This holds for a
particular near-linear-time source, even with arbitrary adaptive order,
unlimited public graph access, arbitrary internal computation and any
fixed-size borrowed bank restored on every run. Counting total workspace
only strengthens the obstruction. It applies even to a single output bit.

**The same problem admits a logarithmic-space direct solution** once
these revisits are permitted. The mechanism pruned here is the promise
of nearly read-once generation. The [persistent goal](GLOBAL_CONSISTENCY_GOAL.md)
allows unrestricted rereads and stays open. The [prior board result](../../../../_refactor/handoffs/KBQA-20261224090501.md)
rules out one particular local representation. Here the checks may be
global, nonlinear and chosen during execution.

## 1 · One hard family for all access orders

The input gives a simple graph G on n vertices of degree at most 32 and
n bits x. Accept exactly the independent sets of even cardinality. No
promise on x. Fix n a large multiple of 12. Use graphs having an edge
between every two disjoint n/4-subsets. Such graphs exist. Choose 16
independent uniform permutations and join i to each image, discarding
loops and merging duplicates. The maximum degree is 32. For fixed U,V
of size n/4, sampling without replacement bounds the chance of missing
V from U by (3/4)^(n/4) per permutation. There are at most 3^n ordered
disjoint pairs. The union bound is (243/256)^n < 1. Randomness is used
only to prove existence. The input carries G. No simulator receives
random bits or a favorable starting tape.

For a half partition, any set meeting every crossing edge must have
at least n/4 vertices. Removing fewer leaves at least n/4 uncovered on
each side, a contradiction. For sides of size at least n/3 the same
argument gives n/12. Both properties hold for **every** such partition.

A single uniform deterministic source computes this predicate in
T = O(n log² n) steps with fixed tapes. Encode up to 16n edges by two
binary labels each, then the marks in order. Sort the endpoint records
(vertex, edge number) on work tapes, merge in the marks, sort back by
edge number and reject any marked pair. Compute parity in the same
merge. Each sort uses O(log n) passes of merging consecutive runs,
O(n) records per pass, O(log n) steps per comparison, counter change
or copy and O(n log n) bits of storage. Invalid labels or degrees can
be checked during the scan. Parallel edges do not change the predicate.
This bound includes reading G and generating the checks. Thus the
target O(T^(1/2−ε)) is o(n) here.

## 2 · Adaptive access with every dirty seed

Fix G. Give the simulator unlimited graph access and any fixed
mark-independent tables for this lower bound. Permit arbitrary binary
queries to x, including in preprocessing. Let c bits cover every
non-bank component of the readable configuration, d the size of its
binary dirty bank. Use fixed containing intervals and charge variable
positions. Count program counter, stack, registers, heads, addresses,
control, held input symbols, setup results, mutable advice, arithmetic
precision, readable clock and any output latch. A one-bit write-only
answer can be postponed using a constant-size latch. All runs halt and
restore the d arbitrary bits. Let r be the worst number of **distinct**
mark positions queried more than once on accepting executions across
all x and seeds. Repeating one position many times only contributes one.

Write E(n,r) = sum over 0 ≤ i ≤ min(n,r) of binom(n,i) 2^i. Then

    c + 2 log₂ E(n,r) + log₂((n+1)(1+n/32)) ≥ (n/4) log₂(97/96).

**Recovering the visited set.** Every accepting run must see every
mark. An unseen flip changes parity and would give a false acceptance.
Stop just after n/2 distinct probes, whether or not the simulator
recognizes this event. Let A be the visited set. Identical states can
have different A. The [read-once argument](../../riemann_holtz_2612/observer_minimum/RETIRE_RESULT.md)
alone would lose this information.

Keep x on A and zero the rest. If the remaining weight is odd, keep
one originally marked position outside A as well. Such a position
exists by even parity. This subset of the original independent set is
accepted and reaches the very same state. Give a proof decoder the
optional position or a null symbol. Also give it the set and values
of the old positions in A queried by **this completed run's suffix**.
There are at most r of them. Simulate from the state, answering from
these exceptions and the optional mark, otherwise zero. The simulation
is exact by induction. The set of suffix queries minus the exceptions
is exactly the complement of A. So each state permits at most
(n+1) E(n,r) possible visited sets. The records are for counting only.
The simulator has no free history, second run or decoder.

**Splicing.** Group actual accepting (x,seed) pairs by state, A and
the set and values of old positions queried by the **actual** suffix.
This last dictionary costs another factor E(n,r). Take the marks on A
from one member and the rest from another. Starting with the first
seed yields the first prefix and then the second suffix, since the
overlap replies agree. This hybrid must be accepted. Thus on every
crossing edge at least one endpoint is always zero throughout the
group. Otherwise splice the two witnesses with marked endpoints.
These forced zeros cover the cut. There are at least n/4 of them.

For fixed x, two different original seeds cannot reach the same
state. The deterministic suffix would restore the same seed in both
runs. This is where exact return matters. Merely varying the route
with the dirty bits does not evade the count.

**Mass of a group.** Give independent sets probability proportional to
λ^size, with λ = 1/32. This measure is a counting device. Correctness
is worst case. Conditioning on forced zeros deletes their vertices.
In the remaining graph H, let Z be the sum of weights. Sets containing
v weigh λ Z(H−N[v]) in total. Those avoiding it weigh at most
(1+λ)^32 Z(H−N[v]) by bounding all choices of its neighbors. Since
(1+1/32)^32 < 3, conditional occupation is at least 1/97. Avoiding m
specified vertices has probability at most (96/97)^m. Even sets have
mass at least 1/(1+nλ), since deleting one specified occupied vertex
of each odd set maps to even sets with at most n preimages, each of
weight λ times its image.

Count x-mass once per original seed. The total accepted mass is at
least 2^d/(1+nλ). There are at most 2^(c+d)(n+1) E(n,r)^2 groups,
each of mass at most (96/97)^(n/4) by seed uniqueness. Cancel 2^d
and take logs to obtain the displayed inequality. For r>0, setting
t=r/(2n) gives E ≤ t^(−r)(1+2t)^n ≤ (2en/r)^r. For r=0, E=1.
So r=o(n) forces c=Ω(n), and c=o(n) forces r=Ω(n).
The constant in this bound is small. The little cubes below test
the proof steps, not this asymptotic separation.

## 3 · What unrestricted rereads buy and cost

Stream the parity once. For each graph edge fetch its two marks a,b
and accumulate the OR of the products ab. The clean implementation
uses one AND per edge. For a catalytic version alternate between two
dirty target bits z and use the other bit to choose endpoint order.
Compute (z AND b) XOR ((z XOR a) AND b) by toggling z with a between
observations and undoing it immediately. This equals ab for either z.
It costs two ANDs, two target toggles and an XOR per edge, plus order
selection and accumulation. Both banks return exactly on either verdict.
The clean version can simply fix the order. No catalytic saving.

For m edges both versions use n+2m logical mark probes, at most 33n,
one read of the list, O(log n) clean bits for labels, counters, head
positions, flags, control and scratch, plus zero or two dirty bits.
No compiled table, recursion or variable precision. The probe upper
bound meets the order of growth of the necessary revisits. With one
physical read-only tape, alternate between the next edge record and
its marks, counting distances and returning to the record. Even charging
O(log n) per unit move for counters gives O(n² log² n) time on this
O(n log n)-cell encoding. Ignored symbols still cost travel. Separate
graph and mark heads reduce travel to O(n²+n log n) moves. Python
integers holding x, truth tables, history logs and elimination matrices
belong to the exhaustive verifier. They are not workspace evidence.

**One physical mark head incurs a further cost even with unrestricted
rereads.** Put marks contiguously and fix a seed. At each cut through
their middle third, record the complete landing configurations on every
crossing in either direction. They include all readable work tapes,
control and any graph head. Fix the starting side. Equal transcripts on
accepted inputs permit splicing left and right by determinism, including
the final halt. Each class therefore forces at least n/12 zeros. Under
the *same* distribution on even independent sets for every cut, each
class has probability at most (1+n/32)(96/97)^(n/12). With C=c+d bits
per landing, there are at most 2^((C+1)(h+1)) transcripts of length
at most h. Taking h a sufficiently small constant times n/(C+1)
forces a constant fraction of runs to cross more often when C=o(n).
Sum expectations over the cuts. Some accepted run makes
Ω(n²/(C+1)) physical moves. This uses a single sequential mark head
and a fixed starting location. It does not price random access the
same way. The [tensor bridge](TENSOR_WORKSPACE.md) explains why a
traffic charge need not translate into a peak space barrier.

## 4 · A separate obstruction for linear representations

Take any binary tensor tree with one data bit per leaf and internal
degree at most three. Graph-dependent constants are free here. The
tree is fixed before seeing x. Allow repeated leaves for r distinct
marks. Give just one occurrence per mark unit weight. Some edge has
at least n/3 weight on either side. At a weighted centroid all branches
have weight at most n/2 and the largest has at least n/3. Such a vertex
exists by walking toward any branch heavier than half.

Fix all repeated variables to zero. Among remaining crossing edges take
a greedy induced matching. After selecting an edge delete the closed
neighborhoods of its endpoints in G. At most 66 vertices disappear per
step. Together with the r repeated variables the deletions cover the
original crossing edges, so at least (n/12−r)/66 edges were chosen.
Drop one if needed to obtain even k. Set all other variables to zero.

For k ≥ 2, index rows by even subsets of the k left endpoints and
columns by complements of even subsets of their partners. The parity
test always passes. The answer is one exactly for subset inclusion.
Ordering by size gives a triangular matrix with ones on the diagonal
of size 2^(k−1), over any field. Contracting through the cut with
dimension D factors this matrix through D coordinates. Therefore
log₂ D ≥ k−1, linear when r=o(n). A matrix product is a special case.
For K summands with the same partition and restrictions, rank adds
subadditively, so KD ≥ 2^(k−1) for maximum dimension D.

This rules out a universally small one-bond representation of that
kind, including explicit enumeration with a full bond index. It does
not charge log D to every implicit algorithm. The argument does not
cover incompatible partitions, freely shared variables at many leaves,
or arbitrary computations hidden inside the leaves. Input-dependent
tree selection must itself be computed. Section 2 covers a deterministic
selector and evaluator together when their combined read budget fits.

## 5 · Transfer to the immutable core

The graph is a necessary test for a universal simulator. It is not a
replacement for the [balanced S5 oracle](../moonshot_core/core_wall2_harness.py).
For the full S5 answer, extend the [last-probe test](../../riemann_holtz_2612/observer_minimum/CHANGED_RESULT.md)
to a cut after any a distinct positions, 0 < a < w. Suppose flipping
one free input bit j always changes the answer and its signed change
(the output bits rising and falling) identifies the other w−1 input
values for that fixed j. The [prior census](../../riemann_holtz_2612/observer_minimum/RETIRE_RESULT.md)
checks this premise only at finite widths. Allow early, addressed,
write-once outputs with no feedback. Count all readable sink state.

Let r bound the number of distinct old positions queried after this
cut on any continuation. Then

    c + log₂ E(w,r) + r ≥ a.

Indeed, the all-zero completion outside the prefix still requires every
bit to be read by sensitivity. From the state and its old-position
dictionary recover A as in section 2. Now repeat with the first index
j outside A changed to one. Supply at most r bits in order of first
query to old positions, padding if needed. The two output suffixes
give the signed change since earlier writes agree. Thus we recover
the values on A. Either simulation restores the original seed. The
original unseen bits cost w−a further description bits. The number of
descriptions must cover 2^(w+d) inputs and seeds, giving the inequality.
At the last fresh probe the earlier two-string argument is sharper.
This extension addresses intermediate cuts with forgotten read order.
It does not assume the injectivity property for widths beyond the census,
or for a single output bit.

## Replay and limits

    python3 -B -W error global_access.py --check
    python3 -B -W error global_access_audit.py

[Proof checks](global_access.py) · [Receipt](global_access.json) ·
[Independent enumeration and core replay](global_access_audit.py).

| Graph | Accepted marks | Seeded runs | Binary rank at half cuts | Splices checked |
|---|---:|---:|---:|---:|
| 4-cycle | 3 | 64 | 2–3 over 6 cuts | 12 |
| 8-vertex cube | 19 | 1,024 | 6–8 over 70 cuts | 180 |
| 16-vertex cube | 375 | 262,144 | 35 at the fixed cut | — |
| 8 isolated vertices | 128 | 1,024 | 2 over 70 cuts | 16,384 |

All 264,256 streamed answers and returns matched. Erasing the low bank
bit at exit preserved every verdict and damaged 132,128 returns. Without
parity, the empty marking and each singleton pass, invalidating the
isolation argument. In the small adaptive checker a hidden selector
determines which half to read and is reread once. Four accepting states
on the 8-vertex cube represented multiple visited sets. An initial audit
assertion demanding such ambiguity on every graph failed on the 4-cycle
(zero such states). We require a nonempty witness graph and report all
counts. No cases or methods were changed. The checker retains a large
neighborhood mask and serves only as a proof witness.

A separate program enumerated independent sets by extension and used
opposite pivot order for binary elimination. It also rechecked 30,944
oriented edges across balanced S5 widths 4, 6, 8, 10 and 12 using the
unchanged physical oracle. This replicates the previous finite premise.
There was no new solver submission, QEMU timing or formal proof.

**Decision.** Stop looking for a universal one-pass summary. The AGS
graph and board led back to [consistency across cuts](PHASE_CANCELLATION.md)
and [dirty feedback](DIRTY_FEEDBACK.md). The unresolved issue is whether
a uniform generator can supply repeatedly overlapping checks across
arbitrarily many time cuts without paying for an entire row or one
cursor per cut. Require a bound on the generator's own live state.
Give the clean baseline exactly the same reread schedule. A high cut
rank or a large travel bill alone cannot settle that question.

carrier: catalytic_tape
geometry: adaptive input partitions and repeated coordinates
tape-native loop: probe, toggle, probe the target, undo, accumulate
repro: python3 -B global_access.py --check
hardware dependency: none
