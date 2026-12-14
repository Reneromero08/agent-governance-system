# When four questions cannot work and five suffice

On 480 fresh two-law switch banks a local obstruction identified
**57 families before the next reading**. For each one, no four-step
adaptive strategy can guarantee identification of every surviving
singleton and pair. The Compass supplied a verified five-step strategy
on **all 57**. Any fixed list would need at least nine questions in
these families. This prices a particular boundary of observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds

## One example from the fresh panel

Seed 107160001 leaves four different possible sets. Call the
coordinates A, B and C (bit values 32, 128 and 64). The central
explanation says the hidden set is AB, the sensor tests containment,
and both possible future mistakes are still available. Its rivals
are A, B and ABC. Their remaining allowance is zero. The two sensor
laws coincide on singletons. The larger rival tests containment.

| What the next mask includes | Only rival it can distinguish from AB |
| --- | --- |
| A without B | A |
| B without A | B |
| Both A and B without C | ABC |
| Neither A nor B, or all three | None |

No matter what happens on any other coordinate, a question can
challenge **at most one rival**. Following the center's truthful
replies, eliminating the first two rivals needs at least two questions.
With one rival left, the center can imitate it twice. That requires
at least three more. If queries are fixed in advance, each rival
must differ from the center at least three times. Their separating
regions are disjoint, so the fixed schedule needs at least nine.
This is a lower bound on fixed schedules, not a claim that nine
are always available or sufficient.

A concrete branch shows what feedback buys. The actual first
question was mask 32, which tests A. If it gives the rival's reply,
two more distinct tests of that same distinction, masks 33 and 34,
resolve whether the center was lying. If it gives the center's reply,
the A rival disappears and the next question is mask 129, testing B
instead. The observed path used masks 32, 129 and 162 and identified
AB. Other possible replies need as many as five. The complete
[tree and opening](star_fresh.holo) are saved by seed.

## Method and proof boundary

The [detector](isolate_rivals.py) uses the recovered sensor compiler
and highest-credit small target. It partitions masks by membership
on that target's one or two coordinates. Forced votes give each
rival an outer approximation to where disagreement is possible.
A dynamic program on at most 16 subsets of the four cells keeps
one representative per required output. Larger sets share a refusal
label. If the chosen regions are disjoint, the true disagreement
sets must be disjoint too. The detector does not enumerate full
questions or depend on future readings.

The [Lean result](StarBound.lean) proves a lower bound of r + m
for a center with r possible mistakes and m positive, distinct
truthful rivals, when each question can differ from the center on
at most one rival. On the agreeing branch at most one rival leaves.
If the last one splits off while the center has credit, the opposing
branch keeps that rival and the center with one less credit. The
induction allows extra freedom after the center disappears. The
same bound applies when the rivals can also make mistakes, by
restricting them to truthful paths.

FormalGen checked the locked statement and a mutation. Lean also
checked the three-rival Boolean isolation identity and the arithmetic
underlying the fixed-list bound. The [independent grader](star_audit.py)
checks distinct representatives, credits, all masks including the
forbidden ones, and membership in the overestimated regions. This
full enumeration is for verification only. The [audit](star_rule.holo)
includes 480 constructed examples, 1,440 deletions and 480 changes
to the larger rival's law. The link from the live family to the
abstract proof is tested in code. The solver is not formalized
end to end.

## Measurement

[Conditions](STAR_TRIAL.md) and code froze at `0f0546e03`.
A [cold replay](run_star.py) used reader 32, the reader 31 selector
and four or five additional questions after the same inherited paid
opening. A guarantee refers to all surviving sets of size at most
two and all their valid remaining flip sequences. An actual answer
requires unanimity on a set of any size. The solver can refuse on
larger sets. Every claim and restoration was checked.

| Panel | Devices | Flagged | Five-step guarantee on flagged | Four-step preview calls avoidable |
| --- | ---: | ---: | ---: | ---: |
| [Fresh](star_fresh.holo) | 480 | 57 | 57 | 233 |
| [Past 31](star_past.holo) | 480 | 52 | 52 | 210 |
| Raw 31 | 480 | 53 | 53 | 204 |
| Raw 32 | 288 | 39 | 39 | 140 |
| Four-law small and wide 31 | 576 | 0 | 0 | 0 |

The earlier panels informed the design. On raw31 this accounts for
53 of the 85 capacity-admitted failures, leaving 32 unexplained.
No credit is claimed for generalization outside the two-law pattern.
On the new panel there were 196 guarantees at four, 176 rejected
by the initial capacity bound, 57 more ruled out by disjointness,
and 51 still unresolved by these tests.

**Cost at four.** The original search took 1,794 preview calls.
Routing the flagged cases directly to the learned fallback left
every paid action identical and avoided 233 calls. It required 304
local screens, 1,112 projected cells and 4,413 packing attempts.
These counts are different units. No measured time advantage is
inferred.

**Separate five-step allowance.** The same 57 flagged devices
yielded 54 actual answers at four and 56 at five. No answer was
lost. The total paid follow-ups fell from 198 to 186. Four devices
used the fifth question. The remaining refusal, 107160075, has
a larger target. Five-step previews cost 642 generator calls versus
233 in the original four-step search. This is a trade between planning
and measurements. The original four-step score stays unchanged.

**Who did what.** I supplied the disjointness test after inspecting
the earlier failures. The recovered Compass generated the strategies
and chose among them from the paid opening. It used its parent on
56 of the new five-step cases and the support proposer on one.
There was no new neural update in this test. The next challenge is
whether the learner can construct useful questions directly from
these regions instead of broadly previewing a strategy.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_star.py check
hardware dependency: none
