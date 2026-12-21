# Rotor | A command can change meaning on the way to its destination

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_rotor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning context substitutions and recursively factoring actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim

Research-Gate: diagnostic exact inference, substitution and lower bounds

[Goal](GROWTH_TEST.md) · [Freeze](ROTOR_TEST.md) · [Learner](rotor.py) ·
[Auditor](audit_rotor.py) · [Receipts](rotor_stream.jsonl) ·
[Independent construction](rotor_proof.py).

**Verdict.** The same learner recovered every delay rule at every depth.
It applied up to five successive changes to a single incoming command.
It paid too much to learn them. In the largest devices, even deleting
every deployment command could not pay for its calibration on these jobs.
Close the dense calibration approach. The separate inference below changes
the order of growth, but I supplied it after the run.

I replaced the previous instrument and world between experiments. Inside
this run one procedure kept a learned table across jobs per device.
It received the delayed-letter grammar, inference rule, failure-graph
factorization, cancellation procedure, scalar readout and calibration
schedule. It learned the equations, obstructions, blocks and ordering
without access to a tree or a prescribed depth. A cold learner that
measures each rule also succeeds. **No new independently established
moonshot stages.** Neither the longest derivation of 11 inference steps
nor the five switches establishes five episodes of autonomous invention.

## What the observations bought

Freeze 97fef49cf, sealed implementation 17020f420. Run both commands here.

    python3 -B audit_rotor.py check
    python3 -B rotor_proof.py

The first replays all 19 rows byte for byte. The second checks the
counterexamples and reconstructs every changed equation independently
on the same relabelings. It is post hoc theory, with no new holdout
or optimization claim. FormalGen skipped this payload. These proofs
are by hand with executable checks.

The small device reached 102 states in 3,906 words. Breadth by length
gave the same minimum in every case. All 121,086 background comparisons
agreed. On 18 fresh devices all 54 jobs attained the independent height
bound and agreed on the sampled background. Every probe and comparison
restored the tape. Every uniform job at positive depth used its full
depth on at least one pulse. The fake exchange drops the replacement
and trusts that a height-one result means the original name still applies.

| Input | Original | Adjacent | Unchanged exchanges | Learned | Fake wrong / 18 |
|---|---:|---:|---:|---:|---:|
| Uniform | 36,864 | 26,596 | 20,066 | 1,576 | 15 |
| Reverse return | 18,432 | 0 | 0 | 0 | 0 |
| Repetition | 39,168 | 26,498 | 18,058 | 2,560 | 11 |
| Total | 94,464 | 53,094 | 38,124 | 4,136 | 26 |

Thirty strict wins against both reductions. The fake policy emitted 5,540
commands but failed on 26 jobs. The return jobs are weak evidence since
literal cancellation always suffices.

## What learning cost

All three sealed acquisitions recovered exactly the same table. The last
row independently reconstructs its changed entries. Totals below include
one deployment per job. Each measured command incurs an additional
restoring command during calibration. Deployment counts the requested
forward transformation once. Verification is accounted separately.

| Acquisition | Scalar reads | Setup pulses including undo | Setup fork visits | Setup + output | Devices beating raw / 18 |
|---|---:|---:|---:|---:|---:|
| No inference | 141,807 | 1,058,586 | 3,742,832 | 1,062,722 | 9 |
| Compass | 52,137 | 389,530 | 1,241,232 | 393,666 | 9 |
| Sealed tree control | 37,526 | 229,828 | 918,296 | 233,964 | 12 |
| My later construction | 4,222 | 25,332 | 83,028 | 29,468 | 15 |

Literal cancellation needs no setup. Unchanged exchange uses a subset
of the measured rules. Its 38,124 is an optimistic deployment-only cost
even if all those rules were free. The learner inferred 24,152 positive
cells and measured 8,680 off-diagonal successes. It stored 35,739 cells
summed over devices, 9,025 at peak, plus derivation levels, reverse indices
and a work queue. It attempted 5,398,600 equation transports. Compilation
used 1,125,686 block visits, 256,642 table lookups, 76,371 replacements
and at most 514 retained letters. The two reductions used 93,062 and
957,936 comparisons. The later proof retains a shape query cache and
1,980 changed entries summed across devices. The reference checker still
materializes the dense oracle. No conversion of software work into pulses.

Fresh verification used 632,024 pulses and 1,466,788 fork visits.
The small exhaustive verification added 2,666,282 pulses, 2,147,112
fork visits and 640 calibration pulses across three methods. Whole
sealed check including controls took 6.48 CPU seconds and 45,360 KiB
peak RSS here. These are replay costs, not a performance comparison.

| Depth | Buttons | Compass setup | Later setup | Output | Raw |
|---|---:|---:|---:|---:|---:|
| 0 | 2 | 72 | 0 | 82 | 15,744 |
| 1 | 5 | 646 | 162 | 846 | 15,744 |
| 2 | 11 | 3,346 | 720 | 670 | 15,744 |
| 3 | 23 | 16,876 | 2,196 | 490 | 15,744 |
| 4 | 47 | 66,556 | 6,228 | 708 | 15,744 |
| 5 | 95 | 302,034 | 16,026 | 1,340 | 15,744 |

## Why the shortest-program claim holds at arbitrary depth

Each addressed pulse is an involution. Executing a switch a before b
and again afterward toggles the same physical fork twice. If b is
below a, its physical address changes exactly at that fork. Thus aba
acts as a different command c everywhere. If b is disjoint, c equals b.
If b is above a, the two occurrences of a touch different locations
and the clean reading is three. Two different colors at one leaf also
give three. A height of one alone cannot identify c.

Every successful equation aba = c gives ab = ca. Conjugating the
equation by j replaces each name x by jxj whenever all three images
are letters. This proves soundness of the transport queue by induction.
Missing entries are measured. The failed moves point to strict ancestors
and, at leaves, to the other color. Mutual reachability groups just
the two colors at a leaf. Peeling groups with no outstanding dependency
therefore removes successive fork levels and finally the leaves.

In the resulting word, deeper actions precede their ancestors. Each
new letter travels left over earlier groups using ab = ca. A replacement
can change the destination block, so the compiler recomputes the rank.
A free leaf block commutes with every later block in the peeling order.
An internal block retains at most one pulse. A leaf retains alternating
colors. On clean input this normal word writes exactly one unit per
letter because ancestors have yet to run. Its height equals its length.
No equivalent word can be shorter since each pulse raises height by at
most one. Each rewrite holds on every background. In particular a
clean return reduces to the empty word and is identity everywhere.
This also justifies testing aba = c by a clean return on abac.

## A smaller experiment and the amount there is to learn

Swap the two color IDs of the right leaf of a single fork. Every
two-name sandwich aba has the same height as before. Yet 1,0,3 changes
from height one to three. Put the **switch in the middle**. For x and y
in opposite subtrees of a, xay reads one exactly when y addresses the
place x just touched after the switch. Otherwise it reads three.
This works at any depth. A four-pulse equality test is unnecessary.

The shortcut uses two types of three-pulse questions.

1. On a complete subtree scan a candidate x against each y. Replace x
   if xyx reads three. The root defeats every candidate and survives
   all later challenges. Remove it. The same scan on the two remaining
   halves finds one half's root, or a color when only leaves remain.
   Its blockers in the reverse test identify its half, including the
   paired color in the leaf case. Recurse. This costs linear work per
   level and recovers the unordered shape.
2. At a fork learn the map between its halves. Corresponding internal
   roots must match. Test one child against one opposite child with
   xay and recurse on the paired children. A leaf has no command for
   the whole leaf. Test either color for membership and reuse any hit
   when orienting its colors. Learn internal equations only in one half
   and carry them through the map to the other. Only changed equations
   need storage.

My first proof implementation tried to address a whole leaf. Its
replacement initially asserted that every instance must take at least
the worst-case information bound. A first color hit can reveal two
choices at once. Both errors were confined to the later proof script.

For depth d, n = 3 times 2^d minus one. After the unordered shape is
known, the map between the two halves has one binary choice at each
internal fork and color pair in one half, hence 2^d minus one choices
of bit. The rest is one smaller copy. All assignments are possible by
independently relabeling the other half. Different maps change a shortest
answer because abac can be empty for only the correct image c. Thus the
number of remaining bits is

    B(0) = 0
    B(d) = B(d-1) + 2^d - 1 = 2^(d+1) - d - 2.

At depth five that is 57 bits after shape recovery. The missing whole-leaf
button costs at most 15 extra tests there. Across the panel the proof
used 3,895 shape questions and 327 orientation questions.

There are n! labelings. Forgetting all orientations identifies classes
of size 2^(2^(d+1)-1), one flip per fork or leaf. Reinserting B(d)
independent bits leaves n! / 2^(d+1) distinguishable command laws. A
different shape changes a sandwich minimum. A different orientation
changes a return. Every three-pulse observation has only two outcomes.
Even a four-pulse observation has at most three. Hence exact universal
compilation with these bounded probes needs order n log n observations
in the worst case. The construction attains that order. This concerns
full program coverage. A given workload may need much less.

## A real boundary

Add one unobserved bit toggled by command 1. All scalar observations
remain identical at every length. On the first fork 0,1,0,3 now flips
that bit even though the visible stack is empty. Universal substitution
depends on the restoration promise. More trials on the same meter
cannot repair its absence.

The open question is whether a learner can generate a cheaper way to
organize its own experiments from the pattern of failed substitutions,
without a supplied tree parser. The expensive part here was repeatedly
asking about pairs whose answers were implied by a common structure.
