# The learner found a loop law and weakened it after a contradiction

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_chord.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing shared constraints from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim

Research-Gate: diagnostic exact closure and a negative result for action selection

**The Compass recovered two exact families of possible comparison
values from incomplete records.** It selected triangles and four-edge
loops without being given either shape. On the fresh streams it filled
178 genuinely missing comparisons correctly before incorporating the
new record. It solved 134 of 144 devices. The simpler policy using
only measured comparisons solved 135 at lower cost. Stop local tuning
of this action selector.

The live algorithm discovered sets of allowed tuples. I supplied the
six comparison coordinates, phase arithmetic, relabeling, affine
closure, the requirement that a retained constraint have no restriction
on any proper projection, and the program selection procedure. I
translated its tuple sets into the loop equations below after scoring.
The learner received no potential formula, sign, contexts, loop list,
device size or calibration boundary. These are exact, deliberately
structured software devices. No general autonomy or speed claim.

[Goal](GROWTH_TEST.md) · [Protocol](CHORD_TEST.md) 5b7916a4c ·
[Learner](chord.py) and [grader](audit_chord.py) 0f48311e0 ·
[Ledger](chord_stream.jsonl) · [Post-score checks](chord_identity.py)

```sh
python3 -B audit_chord.py check
python3 -B chord_identity.py check
```

## From measurements to constraints

Each device is a serial ring of two-letter cells. Each cell accepts
either order of a particular pair and has two nonzero complex gains.
A fresh learner in each stream has four attempts per encounter to
produce an ordinary returning word with the [Relay](relay.md) actuator.
Every ring contains three to five different pairs out of six. There is
no fully observed device. Probe each adjacent unequal swap of a
successful ordinary word once. A swap across cells extinguishes the
return. An internal swap gives a ratio of the two gains. Write the
oriented ratio from ab to ba as i^x(ab), so x(ba) = −x(ab) modulo four.

The learner considers all renamings of the four actions. For every
subset of two or more comparison coordinates it collects measured
projections and closes them under u − v + w modulo four. This gives
the smallest translate of an additive subgroup containing those
observations. It retains a restriction only when deleting any
coordinate leaves the full space, and revises it on new evidence.
One-letter shifts of the phases and order-two differences both matter.
No division modulo four is needed.

The intersection of these constraints is a family of complete
signatures. A partial record permits every agreeing member. The
learner fills a gap only if they agree on its value. On inconsistent
records it uses measured values alone. It then uses the same greedy
coverage rule as the control. This last step discards distinctions
between multiple possible completions that can matter for planning.

| Observation | Alternating | Mixed signs |
|---|---:|---:|
| Devices solved | 67/72 | 67/72 |
| First encounter after which the family stayed exact | 2 | 32 |
| Final signatures out of 4,096 | 64 | 128 |
| Correct unseen comparisons filled before update | 122/122 | 56/56 |
| Correct when masking one measured value at a time | 179/180 | 58/59 |
| Abstentions on those masked tests | 81 | 195 |
| Successful records incompatible with prior theory | 1 | 2 |
| Longest memory-deletion chain, counting encounters | 1 | 3 |

The gap counts refer to individual predictions on successful devices.
Neither the 178 predictions nor the 239 masked answers are independent
devices. Each masked test takes the other observed values in the same
record as given. The two mistaken masked answers preceded revisions.
An initially overconfident model can also reject the whole record.
There were no measurable gaps to score on unsolved devices.

## The invariant recovered

The generator has hidden letter phases d and a sign exponent c, giving

    x(ab) = c + d(a) − d(b) mod 4.

A negative swap has c = 2 and a positive one has c = 0. In the first
stream the inferred family started with 32 signatures, excluding 48
legitimate ones. Encounter 2 contradicted it. The replacement consisted
of four three-coordinate rules, each admitting 16 of 64 triples.
They select exactly the signatures with oriented sum 2 on every
triangle. Fixing one letter as the origin then recovers all relative
potentials. The grader checked all 4,096 signatures, including twists
never sampled. The family contains 64 possible signatures. Only four
were planted in this stream.

In the second stream the learner first retained 16 possibilities,
then 32 after encounter 4. A positive-sign device at encounter 9
broke eleven restrictions across their relabelings. The remaining
four triangle rules required only even sums, leaving 512 possibilities.
At encounter 32 it found three four-coordinate constraints, each
allowing 64 of 256 tuples. Their geometric content is simple.

**The phase sum around every four-edge loop must vanish.**

This alone leaves precisely the 128 signatures from both sign classes.
For a proof write A, B and C for oriented triangle sums on 012, 013
and 023. The three square equations are A+C = 0, B−C = 0 and
B−A = 0. Hence A = B = C and twice A vanishes. The remaining triangle
123 has sum A−B+C. All share one even phase. Subtract this phase and
all triangles have zero sum, so integrating differences from a fixed
origin gives the letter potentials. Conversely either sign class
satisfies every square. This argument extends to complete graphs with
at least four letters by applying it on overlapping four-letter sets.

The post-score checker reconstructed each learned family from the paid
tables. Relabeling and storing projections without affine closure ended
with 1,856 candidates on each sparse stream, with some true candidates
missing. On the separate exhaustive census of all five-coordinate
restrictions that simpler construction also recovered the correct
families. Historical Relay data recovered the 64-signature family at
encounter 15 using first-pass measurements. This historical replay
was excluded from the two fresh scores.

## Falsification and the importance of the reference

In the separate negative control I reversed one sign in the otherwise
constant negative five-edge record and withheld the opposite edge.
The prior theory rejected it. The learner relaxed four triangle rules,
retained all 64 old signatures and added 64. It then predicted that
the missing opposite sign had also reversed. That prediction is wrong
if the anomaly is isolated. The same five readings fit a coherent
change of convention. An actual test of the opposite edge separates
the two stories. The learner received no such test in that control.

The online records kept ratios. They discarded the absolute return of
the ordinary witness, which was already measured. With a trusted zero
for d(0), the grader can reconstruct the absolute return of the sorted
witness as i raised to the sum of the second letter potentials over
the cells. On 14 of 134 solved devices that reading alone selected one
frame among several. On seven it made a previously unavailable common
program possible for a future device containing all six comparisons.
Allowing an unknown common phase shift of all letter potentials removed
all 14 gains in this sample. These calculations assume the family
derived above. They were separate from online inference.

## A wall no further query on this device can cross

In mixed encounter 40 the pairs are 12, 01, 12, 13, 13, 01, 13, 01, 01.
Two conventions actually present in that stream agree on every
measurement here. One has d = 0111 with a positive sign. The other
has d = 0311 with a negative sign. Both have the same sorted return
i and the same ratio for every possible swap. All 512 supported
ordinary first laps matched exactly. The remaining words vanish.
Multilinearity fixes all mixed returns, and multiple laps multiply,
so unlimited queries on that device cannot distinguish the two.

On a future ring containing all six comparisons in the same convention,
the two settings admit 15 and 6 programs respectively, **with no
program in common**. This obstructs committing to one multiplicative
program before more evidence. The protocol permits four attempts.
A portfolio or a separate reference can still work.

More generally let b be the number of connected components of the
observed comparison graph, counting isolated letters. A compatible
fixed sign permits 4^(b−1) distinct signatures. Each component can
shift freely up to one common origin. A sign change is possible exactly
when the graph is bipartite, by shifting one side of each component by
two. Then the count doubles. With disconnected components, arbitrary
relative shifts defeat every single proposed universal program on
some missing pair. With both signs possible on a connected graph,
a program safe under the negative sign must use all four adjusted
phases. Under the other sign no two letters on the same side can have
opposite phases. A 2+2 split admits four common programs, a 1+3 split
admits none. The checker exhausted 6,802 viable partial records over
both family assumptions. This distinction between identifying the
world and finding a common action is the next planning question.

## Action results and cost

| Arm | Solved | Reads | Swap probes after isolation | Mixed | Applications | Vector adds | Weight products |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned constraints | 134 | 16,981 | 1,774 | 14,778 | 2,847,738 | 2,034,498 | 2,712,664 |
| Measured comparisons only | 135 | 16,270 | 1,786 | 14,051 | 2,649,672 | 1,885,410 | 2,513,880 |
| Recent successes | 120 | 18,549 | 0 | 18,166 | 3,820,190 | 2,814,828 | 3,753,104 |
| Shuffled programs | 113 | 21,023 | 0 | 20,655 | 4,513,040 | 3,334,668 | 4,446,224 |

Against the measured-only policy, the live learner uniquely solved
alternating 53 and mixed 55. It lost alternating 3, 9 and 20. The
arms acquired different histories. The three-encounter dependency
in the mixed stream includes 26 to 28 to 29. Deleting one earlier
memory rebuilt the rules and choices while holding other acquired
records fixed. This is a local dependency test. It does not show
that three distinct learning algorithms were invented or that the
rule itself was necessary for success.

All sensor costs include reverse replay. The grader checked each
reading from the known two-path gains and all 64 program memberships
per device. The complete record run including controls, grading and
historical and exhaustive checks used 9.01 s elapsed, 8.92 s CPU,
420,704 KiB peak RSS. Byte-identical replay used 8.78 s elapsed,
8.77 s CPU and 75,524 KiB peak RSS. Per-arm CPU was not isolated.
An import error was fixed before data collection. The post-score
graph and absolute-phase proofs are separate from those timings.
