# A necessary reference and a hard limit on the third discovery

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic information dependence and stopped planning comparison for compass-counterfactual/045

**STOP_LOCAL_TUNING.** The Compass exported a newly identified program
and used it to identify a different program at an untouched station.
In 2,400 of 62,208 assignments, at least one such transfer required the
reference information on every possible route. Across all 2,640 links
the recipient ran a program already certified elsewhere in that world.
No chain continued a second hop. A simple fixed order attained the exact
adaptive ceiling on both panels.

[Protocol](BEARING_TEST.md) · [Frozen plan](../../../../_research/gates/compass-counterfactual/045.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/045.result.json)
· [Choices and exports](bearing.holo) · [Ledger and twins](bearing_ledger.json)
· [Paired scores](bearing_pairs.json) · [Previous test](recourse.md)

## A concrete case

In the four-leaf star, world 49 runs clipped subtraction D at the center
and D, clipped sum S, maximum M, S at the leaves in order. One edge returns
the absolute difference of the two functions on every pair of bytes.
A zero reading says the endpoints agree. Each other reading identifies
an unordered pair of programs.

1. The first two replies are zero and {D,S}. The center could be either.
2. The third is {D,M}. The shared endpoint must be D. This first batch
   identifies all four touched stations together.
3. The [receiver](bearing.py) sees only D and the last reply {D,S}.
   It identifies S at the last leaf. Erase D and both assignments fit.
   Tell it the center runs S and it infers D at the leaf instead.

World 1512 runs S at the center and S,D,D,D at the leaves. It matches
every reading except the third and changes both answers. Any policy
avoiding that third reading gets the same transcript in the two worlds.
Every subset that fixes the last leaf also fixes the center. Yet asking
the final question before the third lets both answers appear together.
Even discarding the exported program costs nothing if the receiver can
replay the original evidence. The necessity concerns information. It
doesn't establish a required temporal order or the need for a particular
memory, learning procedure or representation.

## Frozen outcome

| Panel | Assignments | Exports | Strict links | Worlds with a link | All five identified |
|---|---:|---:|---:|---:|---:|
| Trees | 23,328 | 23,040 | 1,920 | 1,680 | 21,960 |
| One cycle | 38,880 | 23,760 | 720 | 720 | 36,600 |

The [planner](bearing.py) chose measurements without a named reference,
target station or lesson order. I supplied the sensor, compatible-world
inference, disagreement score, export rule and isolated decoder. The
library comes from 035 and 036. The general 044 substitution rule filtered
constant questions. This use reduces to testing for more than one reply.
No neural weights changed. No new program was synthesized.

Each credit is a certified station available at one deadline.

| Policy | Trees | One cycle |
|---|---:|---:|
| Compass | 204,120 | 484,800 |
| Entropy and minimum collisions, each | 204,120 | 484,080 |
| Immediate certificates | 226,440 | 560,400 |
| Best fixed order | 226,440 | 560,400 |
| Exact adaptive ceiling | 226,440 | 560,400 |

The deficits were 22,320 and 75,600 against a required gain of 390
on each. Reversing program names preserved every live action. The
immediate policy got the ceiling at exactly the same purchase count as
the Compass. A fifth edge never improved terminal knowledge. This
removes the case for further question-ranking work on these panels.

## The invariant found after sealing

[Component check](bearing_components.py) reads only the saved paths.
The 15 unequal unordered pairs have distinct nonzero signatures.
All six diagonal pairs have the same zero signature. Consequently
**a connected component certifies all its stations exactly when it
contains at least three distinct programs**.

Contract equality edges. With three or more programs, somewhere two
incident unequal edges have different unordered pairs. Otherwise every
edge in the connected graph would have the same pair. The intersection
fixes their shared vertex. Known endpoints propagate across every edge.
With two programs the global exchange of the two preserves all readings.
With one program every constant assignment fits. This proof applies to
any graph with these signatures, free assignments and at least two
programs in the library. A known anchor or extra observation can break
the exchange. Each complete layout leaves exactly 6 + 15 × 30 = 456
assignments unresolved.

**Why the chain cannot keep introducing programs.** Suppose both A → B
and B → C qualify. Remove the measurement that first certified A.
The two later edges AB and BC still connect all three. The required
rival changes A and B, so their remaining component contains at most
two programs. Neighboring programs differ on both links. Therefore
C runs A's program. The same argument forces alternation on longer
chains. This is a pen-and-paper consequence of the strict gate. The
Lean proofs below concern the two generic inference steps only.

The zero observed second hops are a separate result. For example a
path with programs M,S,D,S,D in order can use SD then MS to locate D,
then DS and SD down the path. Removing MS preserves the two-color
ambiguity on the right, and removing DS isolates the final pair.
The second hop can exist but repeats D. This is a logical counterexample
to impossibility of two hops, outside the scored policy comparison.

The component check reproduces every strict live event and the three
policies' total credits. All 2,640 senders were certified in the first
batch. Every recipient's program was already certified somewhere before
the new edge. At deadline two, the Compass had 25,920 station credits
on each panel versus 38,880 and 64,800 for immediate certification.
Disconnected pairs can remove many rival worlds and leave every station
unidentified. The sealed fixed and immediate paths each offered 6,360
and 6,120 potential links on the two panels under the same criteria.
Those are retrospective opportunities. Only live actually exported.

## Audit and cost

Preregistration dd804c9f8, execution source bfc109691. The first
[verifier](verify_bearing.py) compared step-major packets with world-major
reconstruction. It stopped after [sealing](audit_bearing.py). Sorted
the reconstruction by step and world and graded the original bytes,
SHA-256 3e9ccaa2cc478f9221bdae22a7fb57c19e15b9df9270b3de10fde59469999528.
Full replay reproduced that seal, ledger and pairs. No changed choices,
cases, thresholds or additional trials. Direct arithmetic checks every
program on all 65,536 inputs. Independent tuple grouping and bit masks
check conditional actions, credits, isolated predictions, erasure,
swaps, twins and all alternative subsets. [FormalGen and Lean](Bearing.lean)
checked the missing-measurement and transport implications with locked
statements and rejected a changed conclusion.

Each adaptive policy except the ceiling paid 93,312 and 155,520 logical
vectors. Fixed and ceiling paid 93,312 and 194,400. Each vector represents
65,536 bytes. Shared simulation uses six program tables and 36 ordered
pair comparisons. Per labelling, 48 and 160 partitions yielded 26,106
and 333,565 conditional action branches, shared by the planners. A second
compilation checks reversed labels. Replay of the full driver took 4.04 s
wall with 161,304 KiB peak process RSS, including proof, simulation,
serialization and scoring, excluding imports, separate independent replay
and post hoc analysis. No runtime advantage claimed.

From this folder run each with ../../../../../../.venv-linux/bin/python -B -W error

* verify_bearing.py
* audit_bearing.py check
* bearing_components.py

Paths are row-major byte edge indices with 255 for stop. Receiver packets
are little-endian uint16 rows of world, step, sender, recipient, reference,
signature, answer bitset. Witnesses are little-endian uint16 rows of
world, first step, cut edge, sender, second step, new edge, recipient,
rival world. Indices start at zero. Worlds are lexicographic base six.

**Next design criterion.** Require a learned executable to construct a
previously unavailable experiment and test whether deleting it removes
access even when all old observations remain. Static observations leave
the replay route open.
