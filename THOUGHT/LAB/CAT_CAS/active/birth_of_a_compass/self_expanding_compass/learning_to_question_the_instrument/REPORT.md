# The Compass learns a limit on how much it can know

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering

**Reader 64 identified the map and the effective instrument setting on
all 46,080 six-port maps in at most ten phase contacts.** A simpler
controller using the learned edit only on the second contact matched
the result with about half the planning labels. The adaptive controller
missed its registered four-port target by one menu.

## What changed

[Reader 63](../learning_to_choose_instruments/REPORT.md) assumed its
first pulse was applied inside the same reflection as the signal.
Moving that pulse outside a reflection returned the opposite map
on 384 of 384 paths. Reader 64 carries both possible pulse polarities
for each world. It can also decide a separate question about each
world, whether the measurements determine which polarity was present.

Write c for the weighted sum of an ordered triple of bits. The
simulator returns a unit complex number

    z_j = u exp(2 pi i s (4 c_j + h [j=0]) / 16).

The unit u and sign s are common and unknown. The effective pulse sign
h is also common and unknown. This model includes the two orderings
under reflection. It cannot determine a physical cause when multiple
causes have the same h. No calibration bit reaches the learned planner.

The angle to the anchor, folded into half a turn, gives the normalized
reply h times the count difference modulo four. The school recovers
the symbol table from synthetic readings. Flipping h exchanges 1 and
3 while leaving 0 and 2 unchanged. Until an odd reply, both settings
remain for each surviving world. The first odd reply lets the planner
represent the two mirror branches with a common subtree. Once the
world is identified, that reply also determines the setting. With no
odd reply, world identification alone can still be possible.

## What was learned

The isolated [school](school64.py) receives only Reader 63's active
weights (1,1,2) for the three sites and a pulse size of one tick.
It constructs all words on five or six sites under 32 random menus.
It finds pairs of different world or setting hypotheses with identical
predicted readings, then tries keeping the law or changing one of
three coefficients. Among 1,664 old collisions, 1,600 involved
different worlds. The proposed (2,1,2) edit exposed each different-world
pair in the tests. Thirty-two setting-only collisions survived. The
school used 48,128 original observations and 180,992 pair comparisons.
This is an exhaustive tiny search. Four edits tied. A control ignoring
the second polarity saw only 32 collisions and selected the same edit.
The edit alone supplies weak evidence of learning about polarity.

The clearest ablation concerns how the planner evaluates a question.
The learner generated 340 relative-count words on one to four disjoint
triples. For each word, group its possible replies under either
polarity. Count the distinct groups, the groups that distinguish
polarity and the individual strings. All three sequences admitted
one common recurrence among 361 integer coefficient pairs.

    next = 6 times current minus 8 times previous

| Total contacts | World alone | World and setting | Known setting |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 1 |
| 2 | 3 | 1 | 4 |
| 3 | 10 | 6 | 16 |
| 4 | 36 | 28 | 64 |
| 5 | 136 | 120 | 256 |
| 6 | 528 | 496 | 1,024 |
| 7 | 2,080 | 2,016 | 4,096 |
| 8 | 8,256 | 8,128 | 16,384 |
| 9 | 32,896 | 32,640 | 65,536 |
| 10 | 131,328 | 130,816 | 262,144 |

Only the first four rows informed induction. An independent allocation
check enumerated adaptive branch assignments for those rows. A second
check enumerated 349,525 normalized strings across all ten rows. Both
agreed. Four coefficient mutations failed the check. These are upper
bounds. A particular deck can fail below a bound.

With k replies after the anchor, count a world with both settings as
one unit. The two even children each retain paired worlds. Both odd
children need space for the same set of worlds with one setting each,
so together the odd outcomes buy at most 4^(k-1) distinct worlds.
This gives the two capacities (4^k + 2^k)/2 and (4^k - 2^k)/2 for
world and joint identification respectively. The latter excludes
records consisting only of even replies. The fitted recurrence holds
at every depth for both. [Lean](Instrument.lean) proves the upper
bound and attainability for this abstract allocation game, both
forms, the recurrence, the minimum-count comparisons and two
symmetry identities. It does not establish that legal triples
realize arbitrary partitions. The plans provide individual witnesses.
[FormalGen](formal64.py) locked eight statements, rejected nine
mutations and returned kernel certificate
`088053578ae018a48fd24bd3915f3acad1014abb35ed75db6160dbb327beae11`.

An engineer supplied the two-setting hypothesis, loss, recurrence
grammar, shared-reference geometry, allowed edits, planner and
interpreter. The planner screens full-table aliases, prunes by the
attested capacities, and tries up to three proposals per node by worst
fraction of remaining capacity. The recurrence and edit came from the
school. This is a bounded self-calibration procedure. The system has
no way to invent an arbitrary new physical sensor from these inputs.

## The reversible edit

On the isolated EIGEN_BUDDY image the instruction set indexes pairs
of gains and recurrences consistent with three unrestricted counts.
The decoded byte is 29. Its interpretation depends on the external
instruction set, two seed rows, a symbol table and code. To replace
the active Reader 63 instruction, the writer reverses 144 weight edits
and makes 176. Fifty-eight scalar reads recover 0x12334446, 0x9b66,
0xee and 0x1d. The three earlier words survive. Reversing the operation
restores the entire prior snapshot and 48 reads recover its original
0x12. The same 1,016 protected responses and projection pass throughout.
The update reuses one slot. It creates no new storage capacity.

## Registered transfer

[Freeze](protocol.md) at `c9021f770`. All signed-permutation scores
were first observed before the loader rejected the partition panel.
The archive permutes handles before writing each row. The 812 rows
give 199 distinct named presentations. The loader correction at
`07bc9ad21` closes these same groupings under all handle permutations,
recovering precisely the four absent masks 258, 4131, 9387 and 29120.
An independent restricted-growth enumeration verifies the resulting
set of 203. Only cases64.py changed. No planner, seed, success criterion
or action changed. The full trial was then repeated. No scores from
the partition or sparse panels preceded the correction.

The four-port pilot was development. Each row below counts menus
on which the whole family is certified. The columns headed B4, B5
and B6 are all signed permutations on four, five and six ports,
respectively. Repeated presentations change the site order and legal
questions while keeping the same maps. Groupings use the nonzero
202 partitions, with at least one linked pair. Short uses the same
48 networks with one fewer contact.

| Controller | B4 /12 | B5 /3 | B6 /1 | Linked /4 | Sparse /48 | Short /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive joint | 11 | 3 | 1 | 4 | 48 | 14 |
| World only | 12 | 3 | 1 | 4 | 48 | 24 |
| Constant gains, joint | 0 | 0 | 0 | 0 | 48 | 14 |
| Second contact only | 12 | 3 | 1 | 4 | 48 | 14 |
| Every contact after anchor | 12 | 3 | n/a | 1 | 47 | 13 |
| Base plus (1,1,1) | 11 | 3 | n/a | 4 | 48 | 16 |
| All 27 gains after anchor | 12 | 3 | n/a | 4 | 48 | 17 |
| Greedy joint | 0 | 3 | n/a | 2 | 42 | 9 |
| Price as if setting known | 0 | 0 | n/a | 0 | 29 | 2 |
| Reordered joint | 10 | 3 | n/a | 4 | 48 | 14 |
| Extra independent setting bit | 12 | 3 | 1 | 4 | 48 | 37 |

The four-port success criterion failed. Shuffling the planner rescued
the miss at index 9 and lost 5 and 8. The early edit schedule matches
or exceeds the primary adaptive planner on every scored family. A
larger action menu covers all 17 short cases within joint capacity.
The learned controller skipped the 31 that exceed it, and missed
three it could have solved. No extra setting bit is included except
in the last row. Using the wrong bit there made every signed-permutation
answer wrong, including all 46,080 six-port paths.

For the pricing ablation the planner treats every remaining question as
four-way even when both polarities remain. This changes pruning and
ranking together. A hand-coded copy of the correct capacities would
supply exactly the same guidance as the induced recurrence.

The two larger groups passed at their lowest possible joint depths
of eight and ten. All learned paths used two setting values, both
reflections, zero noise and alternating errors starting at plus or
minus 0.45 tick during verification. The six-port controller passed
552,960 such trials, including 5,318,256 complex observations. The
world-only controller left 250 of 46,080 settings open. It was right
to distinguish the two questions.

Across the complete 203-partition group all four presentations were
solvable for world alone. Every joint controller refused. The all-zero
input has the same folded data under both settings. The inherited
fixed total gain also aliases the all-zero and all-one inputs, even
if an independent polarity bit is supplied. Removing zero enables
joint identification in all four presentations by the learned law.
All tested arms refused on the 48 menus deliberately hiding a differing
site set. The sparse panel costs include 528 opening signs, 37,376
affine candidates and 3,936 offered questions.

The cost of one execution is different from the cost of finding
a tree. Across the 46,080 maps, once per map, the adaptive controller
uses 443,188 contacts, 1,329,564 addressed sites, 115,006 changed-gain
contacts and 46,080 pulses. The second-contact schedule uses 443,898
contacts with 46,080 changes. Its 64,205,136 planning labels compare
with 121,081,248 for the adaptive controller. Both form 13,271,040
predicted responses. The latter visits 71,358 nodes and tries 25,225
splits. Full finite world enumeration remains a cost. The extra-bit
control uses 418,608 contacts and 46,080 independent bits.

These are newly tested presentations through a supplied channel,
including a prior atlas, archived partitions and Neon topology.
Hormigua's recommendation on the local board (HORMIGUA-20261215021635)
calls for an independent case owner, operator and grading process.
This study does not meet it. All grading here was investigator-run.

## A single bad reading can forge every clean decision

After the main grade the [stress audit](stress64.py) kept the first
reading reliable. Replace one later four-way reply with any other
value, and execute the actual adaptive path. Independently compare
each clean transcript against every other world and setting on
the questions asked along that path. At exactly one disagreement,
a different explanation could have produced the entire transcript.
The two audits agree on every ordered pair of source and destination.

For the primary planner, 98,036 of 126,720 substitutions produced
a wrong joint release. The second-contact policy released 107,364
wrong answers on 138,234 substitutions. **Every** accepted clean
record in both cases could also be produced by a different world
under this allowance. One earlier Compass learned a response to just
this sort of problem. See [Reader 22 and its successor](../learning_what_to_remember/INQUIRY.md).

## A question chosen from the remaining rivals

We froze a [second test](guard.md) at `528f134cf` and kept the
second-contact planner. [Cold import](memory64.py) recovered
Reader 22's learned transition program [1,2,2,0] from its original
weight image. State 1 still matches exactly. State 2 has used one
disagreement. State 0 is impossible. This interface maps each
four-way predicted reply into the old binary agreement test.
It does not modify Reader 22.

The new [controller](guard64.py) unfolds both settings and feeds the
entire path to that machine for each possible explanation. At a valid
base leaf there is exactly one clean explanation. Each surviving rival
has already spent the one error. Find an unused question where they
would all disagree with the candidate, or two distinct questions that
together cover all rivals. Withhold if that search fails. Ask only
those questions and accept only the predicted answers. A new error
after a truly clean prefix can force a refusal. It cannot make a
different explanation pass both checks.

On the original 12 menus, the two-gain controller kept 9,216/9,216
clean decisions and rejected all 175,248 one-error runs. Then it faced
16 new site and menu permutations of the same 384 maps. Each has
two possible settings. There are 12,288 clean decisions, including
these repetitions. The base would have made 143,564 wrong releases
in 184,320 runs with a changed base reply.

| Extra questions on 16 new menus | Clean kept | Extra contacts on clean paths | Wrong releases | Comparisons to rivals |
| --- | ---: | ---: | ---: | ---: |
| First two available, safety screen | 3,546 | 7,092 | 0 | 287,128 |
| Optimize with inherited gain only | 0 | 0 | 0 | 8,326,712 |
| Optimize with both Reader 64 gains | **12,288** | 16,290 | **0** | 16,653,424 |
| Optimize with all 27 gains | 12,288 | 12,660 | 0 | 224,821,224 |

The two-gain controller needed one more question 8,286 times and
two questions 4,002 times. It used 90,018 contacts in total, at most
eight per clean decision. Every one of the 184,320 earlier errors
and 48,870 errors during the extra checks caused refusal. Exact
comparison uses the identical earlier errors for the base and the
protected reader. The extra trials are separate. The wider menu
reduced paid contacts at much higher search cost.

There is a reason the original gain alone protects zero clean answers
on this schedule. The map with opposite signs and opposite polarity
agrees everywhere except the second contact. At total weight four,
the question's normalized reply is unchanged by that joint flip.
Only the single edit breaks the identity. One error can counterfeit
that edit. Repeating other constant-total questions cannot expose it.

The six-contact base took 2,368,064 scoring labels on these 16 menus.
For the two-gain follow-up, each session consults an offline plan.
Building every branch used 1,572,864 predicted entries, 47,185,920
state updates, 143,564 surviving rivals across leaves and 464,232
tested pair slots in addition to the reported comparisons. Those
are simulated operations. The verifier used 1,253,830 contacts for
earlier errors and 354,096 for later ones. Receipts and per-menu
plan digests are in `guards64.holo`. The two-question search and
the single-error assumption were supplied by the experimenter.
The discrepancy transitions and coefficient change were inherited
from different learned weight images. A manually written identical
transition table would work equally well.

[Guard.lean](Guard.lean) and its [FormalGen check](guardproof64.py)
verify six more statements, including the actual transition table,
the necessary and sufficient clean-release criterion and the
arithmetic of the correction bound. Six mutations failed the lock.
Certificate `bdccad1ca233af02013f964bff3d7b48241206a215dc31eb8b01e582f95d2a82`.
The upper bound on available words is an argument about a deterministic
sensor with four possible data replies. For guaranteed correction,
pad an early termination to k data replies and ignore the padding.
For each true state, the clean history and the three possible changes
at each of k positions must give 1+3k distinct strings. The first
differing position separates them even when later actions adapt.
Different states must have disjoint sets of such strings. Therefore
768(1+3k) must fit in 4^k. Seven data replies give 16,896 required
against 16,384 available. Eight pass this necessary count. Including
the reference, **at least nine total contacts** are needed for
guaranteed correction. The counting argument does not prove nine
suffice. Detection can share refusals and avoids this requirement.

## Verification and limits

OpenCode Go DeepSeek V4.1 Flash supplied four exploration reports
and four implementation proposals for the primary trial and two of
each for the follow-up. The investigator chose the experiments,
integrated the code and checked the results. Corrections included
removing an absolute-angle shortcut, distinguishing site permutations
from frame reflection, keeping the spent-error rivals in the cover,
and separating guaranteed correction from safe detection. Planning
and verification are software simulations. The Lean statements
certify arithmetic and abstract decisions, with numerical paths and
weight retention checked by executable replay.

Use the repository Python, Lean 4.35 and managed disk scratch. Run
from this directory. Replay reconstructs the packets without updating
any grades. The primary cold check took 92 seconds on a shared host.

```bash
python -B run64.py check
python -B formal64.py
python -B stress64.py check
python -B guard64.py check
python -B guardproof64.py
```

## Next question

Can the Compass learn to **correct** a wrong answer within nine
contacts? Make it design the initial questions for recoverability,
carry both unused and spent error budgets from the beginning, and
measure the cost of planning as well as being right. Test the
reliable-anchor assumption separately. An erroneous first reference
can change every comparison at once.

carrier: catalytic_tape
geometry: partition pairs of world and instrument while preserving every compatible explanation
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run64.py check
hardware dependency: none
