# What can a failed experiment generate?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_roles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem

Research-Gate: diagnostic finite implication and worst-case witnesses

**One learned four-entry rule transferred from two stock materials to
three and four.** It reproduced the purchase count of the unrestricted
two-operation menu on every fresh world, with 70.9% fewer physical reads
across the capped runs. Trying only stock pairs cost many fewer readings
again, but required 176 more external references.

[Persistent goal](GROWTH_TEST.md) · [Protocol](ROLE_TEST.md) 85d1f70ed ·
[Sealed generator](roles.py) and [rule](role_law.json) 72124bd2b ·
[Results](role_results.json) · [Witness construction](role_witnesses.py)

```sh
python3 -B train_roles.py check
python3 -B audit_roles.py check
python3 -B replay_roles.py
python3 -B role_witnesses.py
```

## A control that failed, then mattered

In star case 351 the initial lamp identifies a. Applying F(b,b) as a
control exposed nothing new. The learner nevertheless used that sample
as an ingredient in F(F(b,b),c). The new control moved a to a previously
unseen state. Following the existing controls from there reached b.
The learner needed only the marker for c. Trying every pair of stock
materials still required both b and c. In hidden indices the first
control was 3 and acted as the identity. The second was 4 and exchanged
0 and 3. Control b then exchanged 3 and 1.

In 132 fresh worlds a control that had added no states was a direct
ingredient of one that did. This is a trace of reuse. It does not prove
each such control was indispensable in that world.

## What the Compass learned

As in [Access](access.md), buying a reference adds a calibrated lamp for
one stock. A named sample has a positive test that uniquely identifies
it. The learner expands its named set K under every stock and named
control. At a stall we asked it to predict whether F(x,r) belongs to K
from the membership bits of x and r. We supplied this vocabulary, all
16 Boolean functions, the constructor and budget. The training code
replayed the previous 216 teaching cases. It passed only the learner's
certified multiplication tables and stock indices to induction.

| x named | r named | Result outside | Result named |
|---|---|---:|---:|
| No | No | 30 | 0 |
| No | Yes | 36 | 0 |
| Yes | No | 36 | 0 |
| Yes | Yes | 0 | 1,632 |

Exactly one function fit. **Membership follows the left ingredient.**
Transposing the training records gave the other projection. This is
finite induction over supplied features. We derived its scope separately.

For fixed r, the map x to F(x,r) permutes the underlying finite set.
If it maps K into K, it permutes K and preserves the complement.
That proves the rule whenever r preserves K. An untried composite
control can violate the premise. Its ability to violate the premise is
precisely what makes the experiment informative.

### From a classifier to a generator

Use one named representative per known value and a leaf for each missing
stock. Compose expressions from the leaves, keeping only new expressions
predicted to lie outside K. Previously unproductive expressions remain
eligible ingredients. Try the resulting controls, rebuild after expansion,
then allow the original paid fallback. Every accepted state still needs
a positive test. Learning the projection does not by itself tell us how
to use it. The backward use of the classifier was supplied.

Here is the preservation argument. If any control of size at most d
can move a sample out of K, take a smallest such expression. Every proper
subexpression preserves K as a control. Therefore its entire tree has
the predicted memberships, including the root value. Any internal
subtree evaluating inside K could be replaced by its named atom, making
the same control smaller. The root cannot itself be in K. Thus every
internal node survives the filter. This proves completeness for finding
an exit at a stall. Recompute the roles when K grows. Size counts
symbolic combinations over the current atoms. Actual expanded preparations
may cost more. A resource cap is not proof of closure.

## Transfer and costs

The test used all 3,124 nonidentity five-state star tables in the
protocol and 128 seeded seven-state worlds. The latter used four stocks.
A second run reversed the unmarked stock order. All 128 purchase counts
were unchanged. Replacing the alphabet preserved the mapped sensor and
purchase transcripts on all 3,380 runs, including the order control.
No learner received hidden values. An independent computation saturated
the physical sets backwards with **all** controls up to symbolic size
two. It recovered the filtered policy's purchase count on every world.

| Main policy | Certified / 3,252 | References bought | Sensor reads | Combinations with undo |
|---|---:|---:|---:|---:|
| No program memory | 3,252 | 4,041 | 241,663 | 1,696,400 |
| Two literal teaching recipes | 3,252 | 3,897 | 306,893 | 2,240,856 |
| Every stock pair | 3,252 | 3,621 | 551,787 | 4,369,224 |
| Reversed projection | 3,252 | 3,527 | 1,660,183 | 18,742,548 |
| Learned projection | 3,252 | 3,445 | 1,670,093 | 19,141,732 |
| All expressions through size two | 3,251 | 3,445 | 5,733,882 | 91,646,300 |

Seven-state world 102 capped in the full search, including on reorder.
The full row includes its partial spend. All other matched outcomes
agreed between full and learned. The component minimum was 3,408.
Compared with the literal bank the rule saved 452 purchases across
421 worlds. It saved 176 on 175 worlds versus all pairs, with no
purchase regressions. At a fixed price per marker ignoring computation,
that last trade requires a price above 1,118,306 / 176, about 6,354
readings per marker. No general efficiency win.

Teaching cost 20 paid references, 5,384 reads and 34,916 combinations
with undo, in addition to the earlier transport rule. The learned arm
considered 180,215 combinations, generated 113,176 fresh expressions
and tried 107,072. It reused 790,093 cached readings across passes.
Cumulative query text was 22,481,918 bytes, excluding interpreter and
cache overhead. In the full arm the corresponding counts were 433,503,
427,144, 389,043, 3,154,968 and 103,114,064. No wall-time claim.

The strongest strict probe chain had depth **two**, in two seven-state
worlds in ordinary order. The earlier three-link record stands. The
[existing strict grader](audit_reference.py) blocks the parent predicate
and its complement and allows replanning with the same proposed control
list. This is conditional on that menu. Its additional main-panel cost
was 220,830 reads, 2,016,698 operations and 1,985 markers. The separate
order control had three depth-two worlds. Extra expression depth alone
earns no wall credit.

## Where an exhaustive search really is necessary

Take one marked stock a and two missing stocks b and c. In a family
where K is just a, the retained forms of size d are exactly the trees
whose every internal node has an unresolved left child. At sizes one,
two and three there are 6, 30 and 186 respectively.

Build a different hidden state for every such form through size d.
For each right ingredient prescribe the corresponding combinations
on unresolved left states while fixing a. The partial columns are
injective because a product records both children. Complete each to a
permutation. The column for a size-d target was unconstrained except for
a, so we can take it to be the identity.

In one alternative world change only that column, exchanging a with a
spare state unavailable to shorter terms. At most d+1 combinations are
allowed per question, including the final application to a. Reaching the
target takes exactly d operations and that shortest spelling is unique.
The only changed reading is F(a,target). Alternatively exchange a with b
to connect the marked component to b. Then either a or b on the left
exposes the change. The changed question sets for distinct targets
remain disjoint. On the null transcript every target must be tested
to rule out an exit, even with adaptive queries. Testing each once
suffices on this family. This bound is about detecting exits under
a recipe-size limit, not a bound on all ways to learn a world.

The verifier enumerated all 3,873 raw recipes through size four against
each of the 186 alternatives of each type, plus the smaller sizes.
Thus pruning provably redundant questions can coexist with a large
irreducible menu. The next issue is which questions deserve their cost
when a reference is cheaper and what can be learned about that policy.

The board was checked before and after. OpenCode Go stopped before
dispatch because the automatic turn lacked a managed Scratch entry.
All implementation and verification were local.
