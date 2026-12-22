# One visit per subtree is possible. What must survive the visit?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_single_entry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error subtree_once_check.py --verify && python3 -B -W error subtree_rigidity.py
Research-Gate: diagnostic theory and falsification, 3/3 complete, stopped

[Goal](GOAL.md) · [Protocol](SUBTREE_ONCE.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_single_entry.py) · [Replay](subtree_once_check.py) · [Receipt](subtree_once_receipt.json) · [Independent check](subtree_rigidity.py)

**Yes to removing repeated subtree work. No to the C-Wall 2 transfer.**
One borrowed bit can guide a traversal that evaluates every node once
and returns the bit exactly. A direct traversal does as little work.
More importantly, for one fixed family of binary gates, every exact
deterministic algorithm that reads each leaf at most once requires
Ω(bH) clean configuration bits, even with arbitrary dirty capacity
and a data-dependent visit order. This bound applies to the model
below. It does not imply that an algorithm must recompute an entire
subtree. Selective reentry is outside the bound.

[Previous study](ADAPTIVE_STACK_RESULT.md) · [Board discussion](../../../../_refactor/handoffs/KBQA-20261222014342.md).
The old schedule's lower bound came from the length of its execution.
The new bound counts different remaining answers at one instant, even
if the time spent between probes is unlimited. The AGS graph query for
subtree had no direct match. The Lab's [future-answer test](FORGET.md)
and the [search ledger](../../c_wall_2_multitape/moonshot_core/TREE_LEDGER.md)
supply the local context.

## 1 · Use the path to restore the selector

Let a borrowed bit d pick the first child, with zero meaning left.
After that child returns x, save the high b−1 bits and put the low bit
in d. Visit the other child, whose own first move now depends on x.
On its return the low bit is intact by induction. Reassemble x. The
opposite of the returning child's address parity is the old d. Restore
it and combine the children in logical order. A leaf leaves d alone.
This proves correctness for every seed and arbitrary b-bit node laws.

The implementation uses one b-bit frame per level. Zero means the
first child is still running. Otherwise the leading one marks the
second child and the other b−1 bits are the saved value. The path costs
H bits. Thus the traversal pays bH + H plus O(b + log(H+1)) for the
running values, level, stack pointer and finite control. The seed is
not saved separately. Direct packed postorder needs bH payload bits
and an H-bit index. Its current ancestor address is a prefix of that
index, selectable by the level counter. There is no clean-space gain.
For example the height-12 width-3 traversal spends 36 frame bits and
12 path bits before scratch, just like the direct upper bound.

| Test | Result |
|---|---:|
| Unwrapped runs, both initial bit values | 840 |
| Distinct leaf reads summed over runs | 48,384 |
| Single evaluations of internal nodes | 47,544 |
| Exact subtree returns checked | 95,928 |
| Child entries with a different bit from the parent's entry | 23,440 |
| Omit restoration, damaged final bit | 428 |
| Of those, correct answer despite damage | 251 |
| Erase the carried low bit, wrong answer | 455 |

The reference uses a different iterative schedule. Every successful
run read each leaf index once, called each internal node once and
matched both value and restoration. The verifier inspected every
subtree boundary and compared original and final bytes and SHA-256.
All eight held-out runs at H=12 read 4,096 leaves and evaluated 4,095
nodes apiece. Both seeds produced different read orders on every input.
Changing the order does not change the function. No log or snapshot
is available to the solver. Direct traversal proves that borrowing is
not necessary for the visit count.

## 2 · A lower bound for adaptive visit orders

**Model.** A complete binary tree of height H has 2^H independent
read-only leaves of b bits each. H counts edges. A deterministic
machine reads leaf **words** at most once, in any order, interleaving
subtrees freely. It must produce the whole root at the end and restore
every one of d arbitrary initial bits. All other future-relevant state,
including control, addresses, heads, clocks and usable output, counts
toward C. There is no external history, advice about the leaf values,
or further input depending on them. The gate is fixed and public.

For b = 3m, m ≥ 1, the following gate family forces

    C ≥ b · ceil(H/4).

This is an existence statement about a hard family for the general
problem. It is not a lower bound for the harness's particular gate.
There is substantial prior work on [read-once branching programs for
TreeEval](https://doi.org/10.4230/LIPIcs.STACS.2014.409). The argument
here uses an explicit shared Latin gate, a prefix cut and exact dirty
restoration. No literature priority claim is made.

### A small witness

Use this table on triples of bits and apply it independently to all m
coordinates. Row and column indices start at zero.

    6 1 4 0 2 5 7 3
    5 3 2 6 4 7 0 1
    1 5 7 2 3 4 6 0
    3 6 0 5 7 1 4 2
    7 0 6 3 1 2 5 4
    0 7 1 4 6 3 2 5
    2 4 3 7 5 0 1 6
    4 2 5 1 0 6 3 7

Each row and column is a permutation. The only permutations α, β, γ
satisfying g(αx,βy) = γg(x,y) are all identities. The first Latin
completion from the frozen seed passed. Checking 8! × 8 choices of α
and β(0) suffices since column zero determines γ and row zero then
determines β.

A second check needs no enumeration of relabelings. For each pair of
rows match symbols in the same column. Any relabeling conjugates this
permutation, preserving cycle lengths. Each row's multiset of such
cycle types is therefore an invariant, and similarly for columns.
Rows 0,1,2,4,5,6 and columns 0,1,4,5,6,7 have unique signatures.
Their intersections contain every symbol. Thus every symbol is fixed,
which forces every column and row fixed using just one fixed row and
column. This argument concerns the eight-symbol gate only.

### Why information from separate branches cannot cancel

Fix a proper subset S of seen leaves. A residual is the function from
all unread values to the required root after fixing values on S.
Remove the fully seen subtrees. Nodes with two unread children are
splits. Nodes with just one are unary. A maximal consecutive chain of
unary nodes contributes a permutation of its remaining child's value.
Write k for the number of these chains. Every unread subtree is
surjective because changing any one unread leaf permutes its result.

For one coordinate, equal root residuals force the same permutation
on each chain. At the top split equality has the form

    U(g(L(x),R(y))) = V(g(L'(x),R'(y))).

Here x and y are disjoint sets of unread variables, and U and V may be
identity. Holding y fixed and using bijectivity gives L' = αL for a
permutation α. Holding x fixed gives R' = βR. Surjectivity and disjoint
inputs realize every pair. Rigidity forces α = β = identity and U = V.
Apply the same argument below each split. A chain ending at an unread
leaf has its permutation determined directly by the free leaf. For
multiple coordinates use componentwise equality of the residuals.
No rigidity assumption about the product gate is needed.

Under uniform independent leaf words, every completed sibling supplies
a uniform word. Distinct completed siblings along all these chains are
disjoint. Fix all but one such sibling per chain. Different values of
the remaining sibling induce different chain permutations by the Latin
property. Thus any specified residual has probability at most 2^(−bk)
for this fixed S. This counting distribution is only a proof device.

### Force many chains at one cut, without predicting the order

Stop immediately after j distinct reads, where j has alternating ones
at positions 0,2,4,... below H. Every input must reach the cut because
each individual leaf affects the answer for every setting of the rest.
A chain's completed siblings have consecutive heights, so their leaf
counts sum to 2^u − 2^v. All completed siblings partition the j seen
leaves. Consequently j is a sum of k such differences. Adding or
subtracting a single power of two changes the number of runs of ones
in a nonnegative binary integer upward by at most one. Add all positive
terms first. Hence ceil(H/2) runs require at least ceil(H/4) chains.

**Adaptive-order issue.** One full machine state at this cut determines
the seen set. Otherwise synchronize continuations on the common unread
leaves. The first probe in the symmetric difference would repeat a read
on one path. Halting before that is impossible by leaf sensitivity.
With the seen set fixed, all completions are legal. Equal states must
produce the same residual and return the same original tape. A state
therefore identifies one set, one residual and one original dirty word.

For independent uniform leaves and dirty bits the probability of a
particular state is at most 2^(−d−bk). This uses the bound for its
fixed seen set **without conditioning on the order chosen**. Reaching
the state is a subset of the event that this fixed set has that
residual and the seed agrees. There are at most 2^(C+d) states, so
the d bits cancel and C ≥ b ceil(H/4). The proof permits unlimited
internal computation and dirty capacity.

### Checks and scope

All 65,812 seen sets across heights 1–4 passed the chain-count check.
At H=4 the chosen cut has five seen leaves. Of 4,368 possible sets,
144 had two chains, 1,152 three, 1,280 four and 1,792 five. On the
four-leaf tree, enumerate all 4,096 assignments at each of 16 cuts.
For one seen leaf in each child pair, the witness gave 64 distinct
residuals. XOR gave eight. The latter permits cancellation and refutes
the same chain bound without the rigidity hypothesis.

**Whole subtrees.** Group the bottom r levels into blocks. If each
block is accessed in one uninterrupted interval, grant unlimited
internal rereading during that visit. Fix a representative input for
every possible block output by varying one leaf and holding the rest
fixed. Each block can now be simulated from one b-bit input, retained
only during the visit. At transition boundaries, immediately before
entering a new block, no extra unused input is required. The same cut
argument on the upper tree gives C ≥ b ceil((H−r)/4) there. The next
block address and control must be charged. The claim excludes neither
partial revisits nor access to encoded summaries supplied externally.

## 3 · The transfer test rejects a misleading pass

The immutable [core](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
wraps indices modulo eight at every height. Pair 2i, 2i+1 feeds both
parents i and i+4. Read the pair once and emit both parents. Each
algorithm evaluates all eight distinct nodes per layer once. At H=128
this is 1,024 calls. The adaptive version uses the dirty selector within
each pair. The direct version reads left then right. A second direct
version overwrites the pair with its two outputs and permutes the lanes
in place by moving the low index bit to the top. It follows cycles
from their least index without a visited array. This trades additional
index operations and buffer moves for one fewer frontier.

| Abstract live bits | H=8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Adaptive, one dirty bit included | 78 | 79 | 80 | 81 | 82 |
| Direct, two buffers | 75 | 76 | 77 | 78 | 79 |
| Direct, one buffer | 51 | 52 | 53 | 54 | 55 |

These are declared bounded-register budgets, including operands, lane
addresses, level and finite control. They are not measurements of
Python heap, wall time or QEMU speed. The same public gate primitive
is available to all. Every arm received CANDIDATE_CROSSING. Even
the direct two-buffer control performs the same gate and frontier
read counts for less space. The fixed-width score cannot establish
a catalytic advantage or general sublinear-height space. At growing
width the frontier cost grows with width. A literal unwrapped bottom-up
materialization would need 2^(H−1) results after its first layer.

Run the header commands beside this report. In moonshot_core run
`python3 -B -W error core_wall2_harness.py candidates/cand_treeeval_single_entry.py`.
The standalone check took 0.052 seconds. The untimed receipt includes
both initial seeds, both direct controls and the unchanged harness
thresholds. Core SHA-256
`beb11727f7d5f6674272faa135d26280ff731e54c849a555df1661c288b07dcb`.
The experiment was frozen at `5d47ee8fe`.

**3/3 complete.** Prune this transfer. Any stronger result must account
for how much past input can be recovered by selective rereads. Neither
the one-visit proof nor the earlier repeated-call proof settles that
middle case. OFF-FRAME for a complexity crossing.
