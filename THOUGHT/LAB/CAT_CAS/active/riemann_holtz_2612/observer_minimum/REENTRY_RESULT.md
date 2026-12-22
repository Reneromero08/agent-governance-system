# When a partial revisit works, and how many old leaves must be reopened

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reentry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reentry_check.py --verify && python3 -B -W error reentry_audit.py
Research-Gate: diagnostic theory and falsification, 3/3 complete, stopped

[Goal](GOAL.md) · [Frozen plan](REENTRY.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_reentry.py) · [Checks](reentry_check.py) · [Independent audit](reentry_audit.py) · [Receipt](reentry_receipt.json)

**Selective reentry works locally. This mechanism fails the C-Wall 2
transfer.** On the held-out height-11 core trees, 3,872 of 8,184
decisions avoided a full revisit. Nevertheless 16,077 of 16,384
leaf positions across runs were read again. Direct postorder needed
no rereads. The more general result is a tradeoff between clean state
and how many distinct leaf addresses must be revisited even if visits
can be interleaved arbitrarily. It concerns an explicit hard gate
family, separate from the core gate.

[Previous board reply](../../../../_refactor/handoffs/KBQA-20261222015452.md)
· [Read-once proof](SUBTREE_ONCE_RESULT.md) · [History and restoration](FORGET.md)
· [Branch ledger](../../c_wall_2_multitape/moonshot_core/TREE_LEDGER.md).
The AGS graph search for reread returned no direct match. The starting
point was the local proof and its limitation under reentry.
[Iwama and Nagao](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.STACS.2014.409)
give background on read-once branching programs. The arguments below
are model-specific derivations. No priority claim is made.

## 1 · Pay only for ambiguity

A dirty bit chooses the first side. Compute that child once and discard
its result's low bit. Use the dirty bit for the next bit of the result,
and keep the b−2 upper bits plus the second-side address bit in a clean
tag. The second child returns the dirty bit by induction. Reassemble
the prefix and recover the original dirty bit by complementing that
address bit. All later replay uses direct evaluation. At the bottom
pair evaluate directly.

Evaluate the parent at both possible first values. Equal answers allow
a complete skip. Otherwise the low bit of the second value chooses
one grandchild of the old side. Recompute it and enumerate the other
grandchild's possible values, filtering by the prefix. A unique
completion is sufficient. Two completions require the other grandchild
in this implementation. The actual pair always survives the filter
on a correct run. This proves correctness and restoration recursively.
The filter can overestimate ambiguity when some unobserved values are
unreachable. No optimality of the decision rule is assumed.

| Four-leaf law, 8,192 runs each | Skip | Half | Full |
|---|---:|---:|---:|
| Nonlinear core | 945 | 2,757 | 4,490 |
| Rigid Latin | 0 | 0 | 8,192 |
| Projection below XOR | 0 | 4,096 | 4,096 |

Every width-three assignment and both initial bits passed, including
SHA-256 and value checks at the root and equality at nested returns.
Counts were independently reproduced from complete sets of possible
answers. On the core, erasing the carried bit broke 3,370 answers.
Omitting restoration left 4,608 damaged returns with correct answers.
The fixed-order version carried the same prefix without borrowing and
used 5,239 extra reads over 4,096 cases against 11,737 over 8,192
adaptive cases. Dirty routing supplied no consistent saving.

## 2 · Two different limits on selective access

Assume exact deterministic evaluation, independent arbitrary leaf words,
a fixed public law, no hidden input history, no feedback from an external
observer, final output only and exact return of every d-bit initial tape.
Clean configuration includes all future-relevant information besides the
current dirty bits, including control, heads, addresses and clocks. Uniform
independent inputs and tape seeds are a counting device. The results
imply worst-case obstructions, without requiring stochastic hardware.

### A fixed old subtree

Suppose a completed subtree has b-bit output and varying **any** one
leaf with the others fixed permutes that output. Assume a fixed future
that still requires distinguishing every output, for example a path of
Latin gates to the root. Only s clean bits and the d-bit tape survive
the handoff. Other fixed inputs convey no old information.

    Pr[at least one old leaf remains unread after the cut] ≤ min(1, 2^(s−b)).

Fix one post-cut state. Its future probes form a decision tree. A
terminal transcript that skips an old leaf fixes just the probed words.
On the whole set consistent with those probes, one free leaf makes the
required answer uniform and the initial tape is independent. The fixed
answer and returned tape can be correct on at most a 2^(−b−d) fraction.
These transcript sets are disjoint for the fixed state. Sum their mass,
then sum over at most 2^(s+d) states. This counts even adaptive queries
and arbitrary encodings. Reaching a state may bias the data, so the
fraction was taken on the whole probe set **before** restricting to
inputs reaching that state.

Thus a one-bit deficit at such a handoff forces full rereading on at
least half the inputs and seeds. This concerns source access. Reading
all leaves need not mean repeating every internal operation. Do not
substitute the size of a tag for s if other retained state is available.

Finite check with two two-bit XOR leaves and one dirty bit. There are
eight immediate guesses of answer and seed. Alternatively probe either
leaf, then on each of four replies make one of eight guesses or finish
reading both. These 8 + 2·9⁴ = 13,130 reduced behaviors cover all ways
to stop early. The largest partial success set per state contains 4 of
32 inputs and seeds. An initial test assertion expected 8 by omitting
the seed from the success condition. The enumeration exposed that error.
The corrected 4/32 agrees with 2^(−b−d).

### Arbitrary order, arbitrary partial reentry

Use the fixed eight-symbol [Latin gate and rigidity certificate](SUBTREE_ONCE_RESULT.md)
coordinatewise on b = 3m bits. Each leaf is accessed as a word. Let H
be tree height in edges, C the maximum clean configuration bits and R
the number of **distinct leaf addresses** probed at least twice in a
run. For every 1 ≤ h ≤ H the following bound holds.

    E[R] ≥ 2^(H−h) · max(0, 1 − 2^(C−b·ceil(h/4))) / 48.

Unlike the fixed-handoff statement this permits arbitrary interleaving,
earlier repeats and access outside the block. It does not imply that
an entire subtree is reread on any particular run.

**Separation lemma.** For a fixed set of seen leaves, the residual is
the root function on free unread words. Two unequal residuals disagree
on at least 1/48 of uniform completions, independently of tree height.
It suffices to prove this on a coordinate where they differ. Collapse
chains with one unread child into permutations. At a split, a disagreement
rate ε < 1/48 between two residuals takes the form

    γ g(L(x), R(y)) ≠ g(L'(x), R'(y))

on an ε fraction of inputs. Here γ is a permutation and x,y are
independent. The letters R(y) in this display denote a child value.
Fix a y with conditional error at most ε. Inverting the two Latin
columns gives a permutation α with L' = αL except on at most ε of x.
Fixing a good x likewise gives β for the right side. The two Latin
squares γg and g(α·,β·) therefore disagree with probability at most
3ε on uniform symbol pairs, since L and R are uniform and independent.
Different Latin squares differ in at least four cells. Every affected
row and column needs at least two changes. Since 3ε < 4/64, the squares
coincide. Rigidity forces all three permutations to be identity.
Each child now has error at most ε, with no factor of three passed
down. At a single remaining leaf unequal permutations disagree on
at least 2/8. Induction proves the lemma. The independently checked
table has minimum nonzero residual distance 2/8 across the four-leaf
cuts. The weaker 1/48 is the general guarantee.

**Counting at an adaptive cut.** Partition the full tree into disjoint
height-h blocks. Fix one block and all exterior data. The exterior gates
map its root to the final result by a permutation. Every run must read
every leaf, since varying any one changes the result. Pause immediately
after the j-th distinct block leaf, where j has alternating ones in bit
positions 0,2,4,... below h. A history fixes its seen set S, values,
seed and present state. Unread leaves remain independent and uniform.

Call the history quiet if the conditional probability of any later
probe into S is strictly below 1/48. Consider two quiet histories with
the same present state.

* Their seen sets agree. Otherwise couple the common unread values and
  run until the first probe into the union of their seen sets. Such a
  probe must occur by sensitivity to unread leaves in the symmetric
  difference. It revisits at least one history's old leaves. The two
  revisit probabilities would sum to at least one.
* With the same S, give both histories identical unread values. Until
  the first probe into S the trajectories coincide, so that event is
  common to both. Outside it the result and tape return are identical.
  Their initial seeds must agree, and by the separation lemma their
  residuals agree exactly.

For a fixed S the [earlier chain count](SUBTREE_ONCE_RESULT.md) gives
a residual probability at most 2^(−b·ceil(h/4)). Briefly, each maximal
unary chain fixes a permutation and costs at least one independent
uniform word to specify. The completed subtrees on each chain contribute
a difference of two powers of two to j. Its alternating ones require
at least ceil(h/4) chains. A state supporting quiet histories thus
specifies one S, one residual and one seed. Its quiet mass is at most
2^(−d−b·ceil(h/4)) under the original distribution, with no conditioning
on which order chose S. Summing over states bounds total quiet mass by
2^(C−b·ceil(h/4)). Every other history has at least a 1/48 chance of
revisiting that block. Average over exterior values, then sum over
the disjoint blocks. A revisited block contributes at least one distinct
reread address. This proves the bound.

In particular if C = o(bH), taking h = 4 floor(C/b)+1 for sufficiently
large H gives at least 2^(H−h)/96 distinct rereads in expectation.
This exceeds any fixed sublinear power of the leaf count eventually.
It need not be a constant fraction of all leaves. The bound can be
vacuous for small heights or large C. It is not a numerical prediction
of the percentages observed below.

## 3 · Transfer and stop

Four unwrapped vectors per height and law were shared across controls.
Both seeds passed. The exact restoration checks and fresh holdout replay
are in the receipt. Each row aggregates eight adaptive runs on the core.

| H | Leaf positions | Distinct positions reread | Total reads | Gate calls |
|---:|---:|---:|---:|---:|
| 3 | 64 | 36 | 110 | 252 |
| 5 | 256 | 214 | 631 | 1,361 |
| 7 | 1,024 | 952 | 3,179 | 6,017 |
| 9 | 4,096 | 3,964 | 16,055 | 27,461 |
| 11 held out | 16,384 | 16,077 | 72,729 | 118,182 |

At H=11 the fixed-order selective control used 72,008 reads and 117,334
gate calls when normalized to eight runs. Ordinary direct traversal
used 16,384 reads and 16,376 gate calls. It pays b bits per saved
value and a path. On Latin trees full reentry occurred at every decision.
For N = 2^H leaves the exact reads are N(H+1)/2. Each of the H−1
eligible levels adds N/2. Only two leaves escape rereading. This count
also checks the independent replay implementation.

**Storage and work.** The selective method retains b−1 tag bits per
pending second child, including orientation. A pending first child also
needs status. In a packed implementation a phase bit per level cancels
the one-bit saving against direct postorder, even before replay. At
H=11, b=3 that is 20 tag bits plus 10 phase bits above bottom pairs,
versus 33 direct payload bits for all eleven levels. Both need the
address. While replaying, the second value stays live and plain replay
needs up to H−2 further levels of pending operands when invoked at the
root. Those levels can reuse vacated frames. The solver is recursive
reference code with explicit indices, not a claim of packed execution.
With absolute indices per frame a conservative abstract allocation is
H+1 frames of H address bits, two ceil(log₂(H+1)) counters, eight
b-bit values and ten control bits each, plus one borrowed bit. No
claim relies on that loose upper bound. A shared path and packed
continuations still cost linear height. Every decision charges both
parent calls, up to 2^b child tests and any actual replay. No hidden
truth table, output cache or free replay is used.

The unchanged wrapped core processes eight lanes in two-level blocks.
At H=128 its verdict was PRUNED_LINEAR_HEIGHT_STACK, 169 modeled bits
and 5,017–5,155 gate calls versus direct rolling 79 bits and 1,024
calls, or in-place 55 bits and 1,024 calls plus moves. The fixed
direct controls both replayed their old candidate flags. The generic
prune name is not a slope proof. The wrapped method has two frontiers,
three charged frames, live scratch and index counters. It does not
represent an unwrapped 128-level tree.

Frozen at `b67bd71b8`. Run the header commands beside this report.
From moonshot_core run `python3 -B -W error core_wall2_harness.py candidates/cand_treeeval_reentry.py`.
Standalone time 0.0151 seconds. This is a logical transfer test, not
a hardware benchmark. The receipt matched a second run.

**Stop at 3/3.** Selective reentry alone does not earn a catalytic
advantage. The two bounds limit different models. Neither settles
general multitape simulation or rules out a method that avoids tree
expansion. OFF-FRAME for a complexity crossing.
