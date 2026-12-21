# Can an equation learned in one world become an experiment in another?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_transport.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof

Research-Gate: diagnostic finite law and counterexamples, no tuning

**Three successive walls on a fresh, exactly solved world.** The earlier
[Growth run](growth.md) reached two. Different panels preclude a scaling
claim. Here the same learner also stopped on 805 wrong predictions.
A separate proof explains when another measurement could certify the
entire model and when no finite sequence of successes could do so.

[Persistent goal](GROWTH_TEST.md) · [Protocol](TRANSPORT_TEST.md) 42340aab3 ·
[Learner](transport.py) and [learned laws](transport_law.json) sealed at
7513cf3d4 · [Census](transport_results.json) · [Independent checks](replay_transport.py)

```sh
python3 -B induce_transport.py check
python3 -B audit_transport.py check
python3 -B replay_transport.py
python3 -B dark_certificate.py
```

## What crossed three walls

Two stock samples a and b. A binary combination F(x,r) uses r to select
a permutation of x. The right ingredient is unchanged. A terminal lamp L
recognizes a alone. No intermediate state labels or hidden size. Every
query runs from stocks, records one bit and reverses all combinations.

In sparse index 1, put U = F(a,a), V = F(U,U). Starting with the lamp,
the Compass built these instruments during one uninterrupted session.

| New test on x | Pair it exposed | Minimum depth | Cumulative readings |
|---|---|---:|---:|
| P(x) = L(F(x,a)) | U and F(b,a) | 1 | 8 |
| Q(x) = P(F(x,U)) | F(b,U) and V | 2 | 21 |
| R(x) = Q(F(x,b)) | F(b,b) and F(V,b) | 3 | 48 |

The final five-state predictor agreed on **every finite recipe** after
93 readings and 1,144 primitive combinations including undo. Removing
P's behavior up to complement and replanning lost Q's distinction.
Removing Q's lost R's. Both reruns completed, at 8 and 21 readings.
Each pair was indistinguishable to every shorter single-hole test,
even allowing any reachable partner on either side for free. Two
independent methods checked these minima. This is a causal result for
this search rule. A planner given the final recipes could flatten them.

Only one of 2,545 main worlds passed three strict links. Another 82
passed two. In 346 correct worlds there were at least two dependent
steps when unnecessary wrappers were allowed. On the separate cycle
control the longest dependency was ten but **zero** chains met the
strict depth test there. Repetition can badly inflate the score.

## What the learner inferred

We supplied the inverse question, six command forms, a shortest-program
search and a fallback that tries prefixes of a repeating block when an
equation fails. The learner saw only stock indices and binary predictions
from the first 216 small Growth models. It had to choose which argument
could be recovered and how. With output z and other operand r, one command
can combine z on either side with r, a or b. Independent enumeration of
all 9,331 words through length five on the recoverable side found exactly
one solution. The opposite side already had a collision. Transposing the
input examples reversed the inferred slot and program.

Write T_r(x) = F(x,r). The program applied T_r five times to recover
x from T_r(x). On at most three states, every permutation raised to the
sixth power is the identity. Larger worlds break the equation. Five-state
case 32 contradicted the literal recovery at reading eight. Two parents
had different lamp values. After applying the operation and the predicted
inverse both went dark. The Compass switched to testing variable-length
prefixes, got a separating reading after two extra applications and
retained the strategy across the remaining main worlds. The cycle control
started independently.

The surviving invariant is weaker. Any fixed permutation returns both
members of a pair at some common positive time. If a prior experiment
distinguishes the inputs but their products currently look identical,
a future application count must make that experiment distinguish the
products. Finding a split does not establish the full inverse. Repeating
the learned block works here because it is the correct one-step operation.
The Compass did not derive a general proof, invent the fallback or edit its
own code. Its transferable state was a program and one strategy bit.
The empirical five-step law was useful even though it was false in general.

## Exact results and alternatives

| Family | Worlds | Lamp only | Frozen five | Persistent | Direct return | Earlier Growth |
|---|---:|---:|---:|---:|---:|---:|
| One active five-state column | 120 | 30 | 66 | 84 | 84 | 78 |
| Four states, independent identity or exchange | 2,401 | 669 | 1,633 | 1,633 | 1,633 | 2,317 |
| Dense eight states | 12 | 0 | 5 | 11 | 11 | 0 |
| Sparse ten states | 12 | 9 | 12 | 12 | 12 | 12 |
| Main total | 2,545 | 708 | 1,716 | 1,740 | 1,740 | 2,407 |
| Separate cycle control | 10 | 0 | 2 | 9 | 9 | 0 |

In the main panel the learned rule matched the direct rule on **each**
world. It gained 24 cases over keeping the original equation. Against
Growth it gained 41, lost 708 and tied elsewhere. In particular it lost
684 in the four-state census. Growth hit 11 caps on dense worlds. The
live main run had no cap. Cycle length 12 hit a cap. Mirroring the bench
and learned slot preserved all status codes. Keeping the original slot
on the reversed bench gave 260 correct, 215 wrong and 2,070 capped main
runs. These populations are deliberately different, with a large
four-state census. Their pooled fraction is not an estimate for new worlds.

| Main arm | Reads | Combinations and undo |
|---|---:|---:|
| Lamp only | 15,270 | 20,360 |
| Literal | 55,298 | 640,412 |
| Persistent | 53,118 | 328,280 |
| Direct | 53,110 | 328,064 |
| Earlier Growth | 1,467,563 | 18,975,650 |

These are exact interface costs. Acquiring the reused training predictions
had cost 44,850 reads and 376,668 operations. Synthesis proposed 708
extensions and retained 337 distinct vectors on the recoverable side.
The live arm cached 381,398 cumulative recipe text bytes. Replanning
without learned parents added 10,530 reads and 139,564 operations. The
separate cycle arm used 7,152 reads and 665,756 operations. Full-table
verification, machine time, allocation overhead and cache indexing are
outside these counts. No speed advantage is claimed.

The [grader](audit_transport.py) closes pairs of true and predicted
states under composition. A disagreement supplies a failing recipe.
The independent replay evaluates another syntax tree implementation,
checks all 17,885 arm-world outcomes including controls, and rechecks
3,958 learned and mirrored splits by successive equivalence relations.
The results store one outcome per run in generation order, trace hashes
and selected cases. Y is exact, N is refuted and C is unresolved.

## A certificate for the last dark group

I derived this result after scoring. It did not guide the learner.
[Executable check](dark_certificate.py). All 805 wrong main models still
had reversible columns. Recovering a necessary law does not prove a model.

In this experiment each learned probe applies a sequence of permutations
to the unknown sample, then reads a lamp with exactly one bright state.
A positive reading therefore identifies one physical state. If two
recipes share any positive reading, they have the same value. Initially
there is one all-dark group. Every promoted probe peels one positive
state away from that group and leaves a nonempty dark remainder. All
possible errors in the final representative table must enter through
this last all-zero signature d.

Suppose some represented right operand y maps d to a marked class.
Choose a probe P lighting that class. Then P(F(x,y)) lights the
representative of d and can light no other physical state. Run this
one new probe on the stocks and representative products assigned d.
If one fails, the table is wrong. Otherwise every stock and every
product has been matched to its representative by a positive test.
Induction on the recipe tree now certifies every future prediction.
The last probe can **add zero classes and still change the proof**.

| Post-run outcome | Main worlds |
|---|---:|
| Certified | 992 |
| Refuted | 345 |
| Open and correct by external grading | 748 |
| Open and wrong by external grading | 460 |

The diagnostic used 3,867 additional readings and 29,350 operations.
A single new probe is a reusable question, not a single query. All
twelve dense worlds were settled, including one refutation.

### Why some successes cannot close the question

When d has no such exit, it is fixed by every predicted right action.
All columns are permutations, so nothing else enters d. Since every
representative was made from stocks and a is bright, b must represent d.
Assume the proposed model really is right. For **any** finite transcript
pick a number n larger than its largest recipe size. Replace d by a
cycle of n+1 dark positions beginning with b. Every right action advances
the dark cycle. On other positions it acts as predicted, treating every
dark control as d. Change only the last dark control by swapping two
outputs to flip the lamp result on a. All columns remain permutations.

No tested recipe could have produced the last position. Repeating the
action of a on b exactly n times reaches it. Using that sample on the
right of a exposes the difference. The independent check built such a
twin and matched every training query in all 748 open correct main cases.
This proves no finite transcript can guarantee that proposed answer
over the unbounded family. It does not say every wrong answer is
unfalsifiable. A size promise or a second physical reference changes
the problem.

## Next boundary

Can the Compass decide when a new reference is necessary, construct a
test for the unmarked group and keep a certificate even when predictive
accuracy does not change? A second calibrated marker on b would cover
both stock orbits by reversibility. Supplying one is a change in access
and must be charged. A learned recipe cannot create a missing observation
from a finite transcript that admits the twin above.

The OpenCode Go dispatcher stopped before starting any worker. Managed
Scratch had no entry for this automatic continuation. The coordinator
implemented and verified the study locally.
