# Lineage | The learner overlooked a stronger search rule it already had

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lineage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing causal transfer of generated search rules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic planning in three finite domains, no hardware claim

Research-Gate: diagnostic cross-domain replay and failed causal criterion

[Moonshot](GROWTH_TEST.md) · [Plan](LINEAGE_TEST.md) · [Learner](lineage.py) ·
[Scorer](audit_lineage.py) · [Receipts](lineage_stream.jsonl) · [Audit](lineage_proof.py)

**Zero verified two-change chains. Stop this update mechanism.** The
Compass edited its executable priority 11 times, solved 34 of 54 problems
and paid 10,627 actions including plan execution. Counting mismatched
coordinates was available from the beginning. That fixed rule solved 48
and paid 7,657. The decision to select a rule was itself poorly informed.

Protocol 34d795069, sealed code bf8eb57e7. Replay in this directory

    python3 -B audit_lineage.py check
    python3 -B lineage_proof.py

The replay compares every receipt byte for byte. Each transition is
independently checked and the borrowed state restored. The second script
replays the real paid transitions for the missed cases, computes the
training comparisons, checks the relabeling example and profiles the
original arms. No new policy is fitted to the stream. FormalGen skipped
this payload.

## What changed without us

One immutable procedure and one growing memory received all 54 problems
in a single shuffled stream. It got an initial state, a target, the number
of actions and a paid successor interface. The controller never received
the schedule, the family identity or a teacher path. It retained contrasts
between choices made on a successful search and earlier expansions that
had delayed its eventual solution. A new arithmetic priority could use
an earlier invention as a subexpression.

I supplied the state coordinates, basic features, duplicate elimination,
frontier search, admissible arithmetic operations, retrospective labels,
loss, admission criterion and three world generators. The learner chose
its priorities and their timing. It could not change the mechanism for
assigning credit. It was not given a new grammar between jobs.

Of the 11 changes, ten had a subsequent job. Five changed a paid expansion
relative to restoring the previous priority with all observations and
programs intact. Three of those next jobs were cheaper, one cost more
and one tied. The control could learn again after that job. Only the
last two edits occurred on adjacent jobs, leaving no third job to test
them. There was **no eligible consecutive triple**, so the positive
criterion was unmet. That observation alone cannot exclude a delayed
causal effect outside the registered window.

## Why the training criterion was misleading

The learner produced only 58 training comparisons from 12 jobs. All
20 failures and 22 successes supplied none. On those 58 comparisons,
the final program made 20 ordering errors, Manhattan distance made 24,
and the strongest fixed policy made 26. This is an in-sample comparison.
The final program did not run on all 54 jobs.

On 16 of the 20 failed searches, counting mismatches solved the task.
In every one its successful trajectory queried an action at a state for
which the live policy never bought that answer. The first missing query
occurred between calls 7 and 81. The audit matches both action histories
to the sealed hashes. On the shelf tasks alone the fixed rule solved 17
against four. Their object names are arbitrary, so numerical proximity
between names has no intrinsic value.

The limitation is identifiable without further training. Given only
the observations of a failed deterministic black-box search, keep every
visited transition unchanged. At the first unseen state-action pair
on a rival path, one completion can return the target. In another,
all unseen calls return their input state. The rival then cannot reach
the target, since no observed call reached it. The two worlds have
identical live observations and different rival outcomes. This is an
argument about unrestricted black boxes. The completions need not be
legal shelf, floor or reservoir instances. Domain knowledge can defeat
the ambiguity. Retrospective scoring alone cannot settle it in general.

A second diagnostic connects this failure to symmetry. Under uniform
renaming of n distinct labels by consecutive integers, the expected
absolute difference for two unequal labels is (n+1)/3. Each nonzero
gap d occurs in 2(n-d) ordered pairs. Thus averaging Manhattan distance
over all renamings yields a constant times the mismatch count. The
checker exhausts all 5,040 relabelings on two shelf states, which can
swap their numerical ranking even though their mismatch counts remain
equal. This observation does not justify treating physical coordinates
as arbitrary labels. On the floor, both rules solved all 18 but mismatch
cost 1,313 versus 573 for Manhattan distance.

## Cost and residual limits

| Policy | Reservoir / 18 | Shelf / 18 | Floor / 18 | Total / 54 | Paid calls | Bill |
|---|---:|---:|---:|---:|---:|---:|
| Growing priorities | 12 | 4 | 18 | 34 | 10,418 | 10,627 |
| Primitive priorities only | 12 | 5 | 18 | 35 | 9,856 | 10,046 |
| Breadth first | 7 | 2 | 16 | 25 | 14,407 | 14,513 |
| Manhattan | 12 | 6 | 18 | 36 | 9,401 | 9,595 |
| Mismatch | 13 | 17 | 18 | 48 | 7,324 | 7,657 |
| Largest error | 10 | 2 | 18 | 30 | 10,791 | 10,939 |
| Depth plus Manhattan | 12 | 7 | 18 | 37 | 9,848 | 10,041 |

Each bill includes path execution on success and charges 384 on failure.
Live also used 29,939 score nodes, 197,064 comparison evaluations,
387,904 arithmetic evaluations and at peak 71,456 scalar slots for
candidate vectors. It restored 59,086 cells. Mismatch needed 3,588
score nodes, no induction work and 35,339 restored cells. These CPU
operations are separate from environment bills. The 38 intervention
replays cost an additional 8,929 units. Live and mismatch took about
0.098 and 0.031 CPU seconds respectively in the audit including checks.
A replay took 0.43 seconds wall time including startup, with 0.387
CPU seconds in the checker and 38,828 KiB peak RSS.
No timing qualification.

## Research decision

Do not add a feature, adjust a weight or extend the scoring window on
this stream. The missing capability is to recognize when its own evidence
cannot grade a proposal and turn that uncertainty into a paid experiment.
A future test needs a fresh stream, interventions that retain facts and
relearning, and a direct control that buys the same information without
the learner's proposed strategy. Merely recovering an available fixed
rule cannot establish recursive improvement.

OpenCode Go DeepSeek Flash supplied an earlier three-way exploration,
three text-only proposals and three fresh critiques of this direction.
I retained the matched adaptive intervention and simple controls. I
rejected replacing the learner's full memory in the control and using
archived tasks as fresh transfer. I designed, implemented and ran this
pilot locally. The new automated turn lacked an attributable Scratch
allocation for a fresh delegation.
