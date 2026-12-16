# Which parts of a repair can the Compass keep?

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register

**Reader 73 repaired 140 of 228 failing panels with two locked
choices.** Twelve more started healthy and kept their installations.
On ten successes the old table could not work with *any* allowed
wiring. Four kept the wiring and changed the table. Six changed
both. The remaining 130 kept the table and changed the wiring.

The best tested rival repaired 137. That small difference is weak
evidence of an advantage. The firmer result is mathematical. From
anonymous readings, the learner selected an invariant that produces
safe alternatives on **any cyclic clock** under the specified law.
It generated 2,245 distinct nonidentity proposals counted within
panels. Every one retained uniform separation. That guarantee alone
does not imply fault tolerance on an expanded panel.

## A failure you can inspect

On the twelve-symbol wide panel with index 8, row 10 with drift 2 and
row 22 with drift 2 could both have produced the received word

    0 0 0 0 0 0 0 9 | 3 3 3 3 3 3

allowing one corrupted reading. The incumbent had 60 such ambiguous
pairs. Even the best allowed rewiring left 12. The learner's first
choice changed the response table, kept all six contacts and left
zero. The [choices](choices73.holo) identify the edit and the
[scores](scores73.holo) retain a common reading for every failed plan
checked in the main experiment.

## What the learner had to infer

[Reader 72](../choosing_which_symmetry_to_keep/REPORT.md) had a
digit tree. I wanted to know whether the reader could find useful
symmetries without being given the tree. At address i the response
at shared phase r is

    y_i(r) = z_i + g_i r    mod q,       z_i = f(i) + u_i.

Start from a table that separates every address at every common
phase. A separate calibration setting makes the intercept the same
at every address. Present every phase once in shuffled order.
Independently scramble the output names within each phase. Equality
within that phase is all the learner can rely on.

We gave the learner 12 possible descriptions of an address pair
and a test of whether a proposed permutation σ of the table preserves
that description for all pairs. Tiny direct simulations labeled every
permutation on sizes 4 and 8. Among 40,344 labels, 136 passed.
The [learner](induce73.py) selected the only zero-error candidate
in this language. The closest rivals missed 256 examples.

**Count the phases in which the two addresses agree.** Call this
count H(i,j). Preserve all pair counts when assigning z'_i = z_σ(i).
The generator extends a partial assignment one address at a time
using the learned relation. It abandons a failed extension without
backtracking. It gets no digit order, phase values, prime factors,
old intercepts, or scored outcomes. The controller later turns an
assignment into a physical f by subtracting the offsets.

### Why the rule works

For any positive integer clock q, let d = g_i−g_j and h = gcd(d,q).
Agreement at a common intercept means q divides dr. Exactly h phases
satisfy this because r must be a multiple of q/h. Thus H(i,j)=h.
A collision with the real intercepts occurs at some phase exactly
when h divides z_j−z_i. This follows by solving the linear congruence.

If σ preserves H and the edited table has a collision between i and j,
the same divisor would allow a collision between σ(i) and σ(j) in
the original table. Injectivity and the original guarantee exclude it.
This proof does not assume a prime power or a special ordering of
addresses. [Transfer.lean](Transfer.lean) proves the count and
transfer statements using the earlier crossing lemma. [FormalGen](proof73.py)
checked the pinned import and new theorem skeleton, rejected five
statement changes and returned `lean_kernel_verified` for the combined
eleven lemmas. It does not verify the Python or the experiment.

On the balanced prime-power clocks, the previous argument about
first differing digits explains completeness. For any two distinct
intercepts the valuation of the rate gap is one greater than the
valuation of the intercept gap, capped at e for q=p^e. A safe
permutation cannot increase any intercept-gap valuation. The
multiset of these valuations is unchanged by a permutation, so none
can decrease either. Hence H must be preserved. On size 9 we checked
all 362,880 permutations. The rule accepted exactly the 1,296 safe
ones. [Development checks](tests73.py) also cover 2,079 rate gaps,
a nonbalanced counterexample and a limit outside linear phase laws.

## Frozen sweep

The [protocol](protocol.md) and all scoring code were committed in
`aea331bf8`. The reader reopened the previous weight pages to build
the starting tables. I supplied the combination of coprime components
on mixed clocks, the common-intercept calibration, candidate statistic
language, search grammar, contact fixtures, diagnostic sampling and
policy family. The Compass fit the statistic and routing program.
This is assisted induction. The generator and routing program are
different pieces of the experiment.

An earlier installation used z[t]=t and zero rates on the same panel.
We changed the instrument and installed the Reader 72 table. Of 240
fresh cases, 220 had a sound historical installation. After the change
208 of those needed repair. We kept the other 20 previously unsolved
cases as well. The reader repaired 136 of the 208 new failures and
four of the 20 earlier failures.

The public motifs have up to two exceptional sites. All shifts of
each motif and all drifts remain possible. Eight raw readings plus
six contacts must allow correction of any single substitution.
Each bank has twelve distinct triples, of which eight use the new
response and four use the old. A plan needs at least three revised
contacts to distinguish the uniform rows with one fault. There are
896 such six-contact subsets. Reader 72's separate six-contact adapter
was available on 71 failures and worked on all 71.

After diagnosis each candidate gets up to 32 currently failed, 32
tight and 16 other local pairs for preview. The planner enumerates
the wiring subsets on those samples. It keeps two per edit distance
per table, plus the adapter when available. The ranker receives edit
counts and three masks describing which sampled pairs still fail.
Both choices are committed before grading. Its second choice gets no
feedback from the first. A passing first choice ends operational search.

Of 96 practice cases on sizes 4 and 8, 88 needed repair. Twelve of
96 ranking programs tied for first. Program 39 won the fixed tie
break. Minimize sampled failures, favor keeping the table on ties,
then prefer fewer changes. It gave equal weight to new and old errors.
It did not learn to favor a more diverse backup.

| Clock | Panels | Healthy | Repaired | Require table change among wins | Exact ceiling keeping table |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 48 | 4 | 23 | 0 | 27 |
| 9 | 48 | 3 | 26 | 5 | 22 |
| 12 | 48 | 4 | 27 | 3 | 28 |
| 16 | 48 | 0 | 26 | 0 | 30 |
| 18 | 48 | 1 | 38 | 2 | 38 |
| **Total** | **240** | **12** | **140** | **10** | **145** |

The ceiling is over the failing cases, using every eligible wiring
on the unchanged table. The two-choice reader missed 15 of those
145 opportunities and solved ten beyond that set.

| Method | First choice | Within two | Full tries used | Newly confused pairs on first choice |
| --- | ---: | ---: | ---: | ---: |
| Learned rule and policy | 132 | 140 | 324 | 3,300 |
| Prefer a diverse backup | 132 | 137 | 324 | 3,300 |
| Ordinary swaps | 124 | 136 | 332 | 1,944 |
| Erase the learned relation | 124 | 132 | 332 | 1,536 |
| Hold table fixed | 123 | 130 | 333 | 1,818 |
| Try unchanged table first | 123 | 130 | 333 | 1,818 |
| Change at least two sockets | 101 | 115 | 355 | 4,806 |
| Count errors, then minimize edits | 75 | 92 | 381 | 4,786 |
| Rank by correcting old failures alone | 33 | 47 | 423 | 9,264 |
| Hold wiring fixed | 22 | 25 | 434 | 8,224 |

All registered comparisons passed by raw count. Against diverse backup
the learner alone won seven panels and lost four. Against ordinary swaps
the split was nine versus five. Exact two-sided sign tests on those
discordant cases give 0.55 and 0.42, respectively, before any correction
for multiple comparisons. The narrow lead needs fresh replication.

Each generator had 2,280 draws. Of 2,245 distinct completed proposals
the learned generator preserved 2,245. Ordinary swaps preserved
528/2,280, erased color 22/2,274. Rejecting invalid tables early
made the preview costs unequal. The learned generator spent 2,600,676
contact comparisons against 796,296 for ordinary swaps and 263,604
for erased color, plus the uniform screens and fitting. Equal proposal
and final-check budgets do not establish equal compute.

Primon's [phase challenges](../../../../../_refactor/handoffs/PRIMONSWARM-20261216003622.md)
motivated measuring errors a change creates, and the [common-reading
test](../../../../../_refactor/handoffs/PRIMONSWARM-20261216003559.md)
motivated storing the witness itself. At least 197 of 228 learned
menus contained two failing plans with equally many errors and
disjoint sets of failed pairs. A first choice that cared only about
correcting old mistakes created 9,264 new pair ambiguities. The
learned choice created 3,300. These are prospective failures caught
by verification, not accepted plans.

## After scoring, use a failed pair to eliminate many plans

This part is my [search procedure](reuse73.py). It uses the Compass's
generated tables. **The Compass did not invent the procedure.** For a
pair of worlds let m be the number of differing raw sites and D the
contacts whose readings disagree. A legal wiring W must satisfy

    |W intersect D| >= 3 − m.

One violated inequality excludes every wiring that misses the same
requirement. When moving to another table, carry the two worlds and
recompute which contacts separate them. Copying the old detection
mask would be wrong. The recomputation changes what can be discarded.

I searched the same ordered list of tables and wirings three ways.
All used the unchanged table first, then the learned proposals in
generation order. Each row below gives the number of complete plan
checks until finding the first solution or exhausting the menu. The
last column measures just the search loop on replay.

| Search | Plan checks | Single-pair contact comparisons | Repaired | Search seconds |
| --- | ---: | ---: | ---: | ---: |
| Try plans in order | 718,191 | 0 | 165 | 4.978 |
| Reuse witnesses within a table | 2,354 | 30,120 | 165 | 0.855 |
| Carry witnesses between tables | 1,074 | 55,044 | 165 | 0.812 |

The [228 decisions](counterexamples73.jsonl) matched exactly,
including the first winning plan. Relative to enumeration that is
669 times fewer complete plan checks and about 6.1 times faster in
the timed loop. Most of the time saving comes from within-table
reuse. Transferring pairs more than halved remaining checks but
cost another 24,924 single-pair contact comparisons. Complete
checks use cached contact columns and bitsets. The times exclude
common preparation and independent verification. No end-to-end
speed ratio is implied.

Of the 165 repairs, 145 changed wiring alone, three changed the
table alone and 17 changed both. The 63 failures exhaust this finite
menu only. All 165 winners passed 29,757,578 clean and corrupted
histories. This is a different budget. At two checks the plain
order solved nine, local reuse solved 64 and carrying witnesses
solved 66. The trained ranking solved 140 with its own sample
previews. The two methods have complementary strengths.

## A separate test of the extra information

An eight-symbol unbalanced example and 32 legal edits rejected on
size 12 showed that the count rule can be conservative. I found
a pair of valid twelve-symbol instruments with identical grids
and opposite answers for the same edit. Use rates 6 times address
parity and identity intercepts. Swap the intercepts at addresses
2 and 6 in the second instrument. Exchanging both address pairs
(0,1) and (6,7) works only in the first instrument. The anonymous
calibration channel cannot tell those instruments apart.

For our mixed clocks q=6k with k=2 or 3, there are k equal rate
groups of six. Any two distinct rates have gap gcd 6 with q.
Thus every bundle of labels equal modulo six must go wholly to
one rate group. An additional anonymous setting returning k times
each **original** intercept modulo q reveals exactly these bundles
by equality. It uses q additional scalar responses. This is a
new access assumption. The generator previously lacked those labels.

There are six bundles of k addresses. The number of ways to
allocate them is 6! divided by ((6/k)!)^k. Each allocation allows
(6!)^k internal assignments. To work for **every** original table
compatible with the blind grid, an edit must keep every possible
bundle intact. Any two members of a rate group can occur together
in a bundle, so it must move the whole group. That allows k!
allocations. Thus the extra setting makes ten times as many tables
certifiable for q=12 and fifteen times as many for q=18.
[The diagnostic](mixed73.py) checked all 924 six-set choices
at q=12 and recovered all 32 earlier false refusals.

**The repair-benefit prediction failed.** After committing the
[separate comparison](followup.md) in `418bb4920`, I ran 96 new
panels with ten draws per method. Both used the witness search.
Seventeen starts were healthy. On the other 79, keeping the old
groups solved 72 and using the smaller bundles solved 70.
The extra measurement won one case, lost three, cost 1,182 extra
readings, and used 438 complete checks against 376. The two
methods sampled different tables. The larger choice set did not
make any old solution illegal. This result concerns sampling
under a fixed budget. See the [paired decisions](mixed73.json).

## Verification and provenance

Two reversible EIGEN_BUDDY writes stored the selected relation
and ranking program. Reopening the new and previous pages used
14 reads, 680 weight queries and 14,224 protected-output checks,
including repeats. Parent bytes and regression behavior were
restored. Induction, search and planning run in software. I used
`/delegate` through `opencode-go/deepseek-v4.1-flash` for four
exploration reports and four implementation proposals. I rejected
the suggestion that all rates must be equal and the proposed
common-drift-only grading shortcut. Different worlds can have
different drifts. I wrote and verified the implementation and proofs.

A new process reproduced [learning](learning73.holo), choices and
scores byte for byte. Recording took 122.32 seconds, replay 130.04.
All 2,019 distinct plans within cases, including incumbents and
counterfactuals, covered 346,325,293 absolute clean and single-error
histories. The independent audit used three disjoint coordinate
blocks to recover all close pairs. It checked counts of old and new
failures and every common-word witness. The two later analyses
also replayed exactly. With AGS Python and Lean 4.35.0 from here run

```sh
python -B tests73.py
python -B run73.py check
python -B audit73.py
python -B proof73.py
python -B reuse73.py check
python -B mixed73.py check
```

**Next question.** Can the reader itself learn to turn a failed
comparison into a reusable constraint, choose which counterexample
to retain, and know when a change of instrument requires testing
it again? Keep the strong within-table control and compare total
work as well as full checks on genuinely new failures.

carrier: catalytic_tape
geometry: preserve uniform separations while repairing local collisions on an expanded family
tape-native loop: borrow the register, extract the ancestor, install and reopen the fitted rules, restore and compare the original
repro: python -B run73.py check
hardware dependency: none
