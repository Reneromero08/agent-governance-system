# What can a computation safely forget while it owes a restoration?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py
Research-Gate: diagnostic theory and exhaustive finite controls, no timing claim

[Standing question](GOAL.md) · [Earlier recovery distinction](CONCLUSION.md) · [Clock example](ADAPT.md) · [Executable checks](forget.py)

The clock could overwrite endpoint fields because the remaining commands
could never reach those endpoints again. A step reduced the remaining
horizon. Each first crossing used two fields that were guaranteed dead
by then. They might already have expired earlier, and a free reset would
invalidate the guarantee.

There is a more general rule. **At each point, merge histories only when
every allowed continuation agrees on every outstanding obligation.**
For a catalytic computation those obligations include returning the exact
borrowed state. An operand can stop affecting answers before it stops
affecting restoration. When it does, the timing of the last correction
matters.

## The geometry changes during execution

Fix a stage and publicly known control context. Treat a history x as the
information processed so far. Write F(x) for the function sending each
legal future command sequence and future input to its required remaining
output trace. Already emitted outputs are write-only. Histories being
compared must have the same legal continuations, or legality itself
must be observable and included. Charge any private control information.
Start with no rereads or other side channels.

Group histories by equality of F. This is the smallest predictive state
space at this stage. Distinct groups have a separating continuation. Equal
groups stay equal after the same legal next command and fresh input, by
prefixing that command to any suffix. Thus the groups form a sequence
of state spaces with well-defined transitions. A branch can be forgotten
as soon as its remaining behavior merges with another branch. Fresh
inputs can create new distinctions, so total width need not decrease.
Even two still-relevant operands may be replaced by their joint effect.

The [clock](CURSOR_COST.md) gets its shape from walk reachability.
For a reduction tree the corresponding shape is the set of unresolved
subtrees and what later queries can distinguish about them. A compiler
could compare evaluation orders by the peak number of bits required
between steps, then charge the actual work of crossing each step.
Counting states alone does not price transitions.

## The restoration condition

At this cut let d be the original b arbitrary dirty bits and let the
currently visible tape be z = P_x(d), where each P_x is a permutation.
Future answers are independent of d. Every history is possible for every
initial tape. For each fixed z count the distinct pairs

    (F(x), inverse(P_x)(z))  over all x.

The exact number of clean labels needed alongside z is the maximum of
this count over z. Different pairs require different future answers or
different returned tape. Conversely, number those pairs separately for
each z. With z and the label, an unrestricted decoder knows both
obligations. This is an information bound at a cut. Uniform code size,
construction time, transition workspace and reversible implementation
need separate accounting.

**The predictive label alone suffices exactly when histories with the
same F induce the same tape permutation.** If two permutations differ,
some z has different preimages, so a single label cannot serve both.
If each group agrees on a permutation, its inverse restores the tape.
This is about distinguishable states. Going from three labels to four
may still fit in the same two-bit field.

In particular, for an XOR mask G(x), the tape contains d XOR G(x).
The joint count is the number of distinct (F(x), G(x)) pairs. If
the old mask depends on information about to disappear, change it
while the operands are available. For an old mask g and a new mask h
computable from the surviving state, apply

    z ← z XOR g XOR h.

The tape now holds d XOR h. At the end choose h = 0. For general
permutations, compose the old inverse with the new permutation.
This describes a schedule, not a cheap implementation. A cheaper move
can exist if the combined correction simplifies.

### A counterexample with one dirty bit

The next answer is a AND b. The tape currently holds d XOR a.

| a | b | Original d | Answer | Current tape | Required return |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 | 0 | 1 |

Discarding a now leaves identical visible states with different required
returns. Before dropping the operands, toggle the tape by a AND (NOT b).
This turns d XOR a into d XOR (a AND b). The answer now suffices to
undo the mask. Restoring immediately while a is present also works.

## Transfer to a nonlinear tree

Take eight pairs of leaves (Aᵢ,Bᵢ). Combine each by AND, then repeatedly
AND adjacent results. At each level the caller may ask for any current
node before advancing. Thus the entire current vector F must remain
distinguishable. If only the final root were observable, this would
be a different task. Only the eight original dirty bits must be returned.

Compare leaving the original A vector XORed into the tape with updating
the mask to the current nodes, zero-padded to eight bits, before releasing
the previous nodes. A clean direct observer simply carries F.

| Stage | Delayed labels | Clean bits with delayed return information | Clean bits with updated mask | Direct bits |
|---|---:|---:|---:|---:|
| 8 pair results | 6,561 | 13 | 8 | 8 |
| 4 nodes | 625 | 10 | 4 | 4 |
| 2 nodes | 289 | 9 | 2 | 2 |
| Root before output | 257 | 9 | 1 | 1 |
| After root output, before final return if still owed | 256 | 8 | 0 | 0 |

For w nodes let s = 8/w. Each subtree has s original A bits. All
2^s patterns can yield a zero node by setting a B bit to zero. Only
the all-ones pattern can also yield one. The subtrees are independent,
so there are (2^s + 1)^w joint labels. The updated mask is a function
of the w current results, giving exactly 2^w. This argument works for
any power-of-two pair count. The numbers are joint fixed-width minima
at each cut, excluding public stage information. They do not measure
the peak scratch of the entire tree. The last updated mask is undone
while emitting the root.

## What if the source stays readable?

A source copy changes the lower bound. For a concrete tradeoff keep the
first mask A pending at the eight-pair cut. Require F immediately with
no probes, then permit at most r individual A-bit reads for restoration.
If k results are zero, their k A bits remain arbitrary. All other A
bits are forced to one. A depth-r binary query tree can distinguish at
most 2^r possibilities per retained label. Keep all but the first
min(k,r) unknown bits and fetch those later. The exact joint count is

    sum over k = 0…8 of binom(8,k) × 2^max(0,k−r).

| Restoration probes allowed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimum clean bits | 13 | 12 | 11 | 10 | 9 | 9 | 9 | 9 | 8 |

This tradeoff is specific to the stated probe rule. Rereading for the
answers, a different source interface or reversible recovery of the whole
input changes the problem.

## Where the catalytic question remains

Even without assuming a particular permutation, C future behaviors and
2^b arbitrary initial tapes give C × 2^b distinct obligations in this
no-reread model. With b dirty bits still present, at least C clean labels
remain necessary. A redundant mask can impose an additional cost.
The updated mask removes that penalty and matches the direct cut bound.
It establishes no advantage over the direct algorithm.

The useful question is whether borrowed space makes a costly transition
cheaper between two such cuts. Identify the last moment each correction
is available, test whether it can be combined with work already needed
for the next answer, and compare to the best direct schedule with the
same forgetting and reread rights. Include the cost of returning the
tape, moving data and reconstructing anything discarded. Keep the clock
timings closed.

## Verification

The [finite check](forget.py) covers all 256 Boolean output/mask pairs on
two-bit histories and 331,776 assignments of four tape permutations for
a two-bit borrowed register and AND output. Exactly 576 permutation
families let the answer label suffice. The four-pair tree exhausts 4,096
input/tape combinations through every level and checks every node against
its leaf product. The eight-pair counts use the formula. The first-level
reread table is independently enumerated over all 65,536 leaf vectors for
each probe budget. The verifier holds reference data for checks. No QEMU
benchmark or general complexity claim is made.
