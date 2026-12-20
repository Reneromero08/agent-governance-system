# Reader 84 | Yesterday's guard becomes today's target

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: compass-semiosis/007

[Protocol](protocol84.md) · [Registered result](../../../../../_research/gates/compass-semiosis/007.result.json) · [Counts](counts84.json) · [Traces](traces84.json)

## One failure that changed a different repair

Machine 784003 started at state 153. Reader 83 tried switch 5 to
change lamp 4 while protecting lamp 2. Only lamp 2 changed. That was
a failure. Later, at state 186, the task was to change lamp 2 while
protecting lamp 0. No destination neighbor had been observed.

Replaying 5 did nothing. Forgetting the outcome or remembering only
failure led to switch 7, which also did nothing. Retaining that lamp 2
moved led to switch 1, the only successful action. All indices start
at zero. The [audit](audit84.py) reconstructs both neighborhoods.

## Paired outcomes

Each panel used 256 new simulated machines, 30 reset source goals per
machine and all source failures. No destinations were selected by
solvability. At distance three or five the entire destination neighborhood
misses all source observations. Each destination permits one actual flip.
The counts below are successful changes with the new guard preserved.

| Feedback available | Distance 3, 4,976 failures | Distance 5, 4,890 failures |
|---|---:|---:|
| Shared lamp bit, posterior update |2530|2259|
| Both source readings |2530|2259|
| Failure alone, exact posterior |2299|2083|
| Forget outcome |2273|2071|
| Repeat switch |791|757|
| Repeat if guard moved, otherwise exclude |2409|2152|

The strongest simple rival got the same bit and the same observations.
The candidate gained 206 and lost 85 decisions against it near, gained
209 and lost 102 far. Net gains of 121 and 107 both cleared the frozen
39-repair threshold. The result is eligible for review. Totals are exact
on these panels. The 30 goals per machine are dependent. Different
machines were used at each distance, so no distance effect is inferred.

Against forgetting, the gains were 363 versus 106 harms and 325 versus
137 harms. Of 4,789 successful repairs, 3,930 used a different switch
from the source. On 199 tasks the one-bit and full policies succeeded
where all four rivals failed. Source successes have no transfer score.
This experiment cannot establish that failure teaches more than success.

## Why a bit suffices here

The old guard is the new target. A new guard is drawn from four unrelated
lamps. Each lamp has an independent hidden rule. Given the visible data,
the old switch and both old readings, the likelihood from the discarded
old target multiplies every destination score by the same positive number.
Dividing it out preserves every ordering, including ties. With only the
failure flag the scores instead sum over three failure patterns. When
the old guard stayed fixed, failure implies the old target stayed fixed.
When the guard moved, either old target response was possible.

[Lean and FormalGen](Transfer.lean) verified positive-factor cancellation
and preservation of a common optimum under nonnegative mixtures, without
extra axioms. The independence assumption comes from the generator.
If both lamps depended on a common hidden rule, the discarded reading
could distinguish competing rules and change the best action.

With two unrelated destination lamps, retaining source feedback changed
zero choices. This is a consistency check implied by the model. The
empirical evidence comes from the actual repairs against the rivals.
A separate [compact replay](compact84.py) packed the 9,866 guard bits
into 1,234 bytes before generating destinations. It reconstructed all
9,866 full decisions without using the old target feedback. Source
context, switch identity and failure eligibility remain available. This
is a sufficient extra bit for this task family, with no minimality claim.

## Scope, cost and reproduction

We supplied the task mapping, independence, uniform support sizes 1–4,
fair random projected tables, likelihood update and decision rule.
Reader 83 chose the source switch without the future task. The Compass
applied an old observation to a changed goal on the same machine.
It did not discover the correspondence or train a new rule.

[Acquisition](source84.py) saved 15,360 switch and pattern pairs in
[transfer84.holo](transfer84.holo) before [scoring](run84.py).
The 75,115-byte packet reused EIGEN_BUDDY symbols. Two sets of 16
page reads cost 784 weight queries each. Recording took 63.22 s
and 512,396 KiB peak RSS. Scoring took 2.15 s and 24,996 KiB.
The compact replay took 9.06 s. The inherited reference counts in
Reader 83 originate from 2,048 training interventions and do not
determine its planning objective.

Six visible rows per machine and one new origin per failure are given.
Source flips include successful trials. Each of six policies gets
one terminal flip per failure, or 59,196 simulated terminal decisions
across the comparison. The bit and direct rule consume one extra bit
per failure, full feedback uses two, and other controls use zero beyond
eligibility. The erasure rule ignores eligibility when scoring.
The [reader](reader84.py) integrates compatible projections. The audit
independently counts truth-table extensions, obtains binary weights by
subtracting source successes, and checks each action and its outcome.
Each trace stores seed, old target and guard, switch, twice target change
plus guard change, new state, new guard, unrelated null target, actions
and successes in table order, then two null decisions.

OpenCode Go deepseek-v4.1-flash provided three explorations, three drafts
and three reviews. Review concerns about positional source alignment and
algebraic controls motivated checking every source action and packing
the feedback separately before destination replay.

Use AGS Linux Python and Lean 4.35.0 here.

    python -B source84.py check
    python -B run84.py check
    python -B audit84.py
    python -B compact84.py
    python -B certify84.py
