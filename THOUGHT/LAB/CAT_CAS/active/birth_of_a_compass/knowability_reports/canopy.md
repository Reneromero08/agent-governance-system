# Canopy | Could a technician have supplied every discovery?

FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic registered price failure and independent substitution test

[Moonshot](GROWTH_TEST.md) · [Protocol](CANOPY_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/015.plan.json) 5198cff33 ·
[Controller](canopy.py) and [grader](audit_canopy.py) feb1fbbd3 ·
[Decision](../../../../_research/gates/compass-counterfactual/015.result.json) ·
[Bills](canopy_pairs.json) · [Receipts](canopy_stream.jsonl) · [Packet](canopy.holo)

**Every live measurement could be replaced.** In a separate [shadow
replay](canopy_shadow.py), the Compass proposed its program before each
job, then a technician read the 64 individual channels instead. Only
those individual readings entered the update. All 96 proposals, all
96 packet digests and the final packet bytes matched. The technician
spent 70,050 versus 58,179 live. The cheaper path matters to a customer.
It gave the learner no exclusive evidence in this service.

This is a structural limit. Suppose the next incident is independent
of which successful procedure served the previous one. A planner with
state s proposes P(s) and updates by U(s, P(s), verified answer).
If any substitute can obtain that same answer within the resource caps,
induction gives identical states and proposals forever. Here even the
intermediate counts can be computed from the required final repair mask.
A failed job, an extra observation about the cause, a change in future
access, or a binding cumulative budget could break this argument.

This also narrows [the question about exceptions](chorus.md). A temporary
flip and a reassignment to a group with the opposite bit can leave the
same current vector. Every count then agrees, even adaptively. Future
observations may distinguish those stories. The learner had no action
that changed which future observations would arrive. It never had to
identify the underlying cause.

## One useful link, no chain of new evidence

The planner generated trees of subset counts, chose boundaries, and
decided when to reuse a previous layout. I supplied the language,
nearest-neighbor ordering, 16-incident memory, exact interval optimizer
and service. Rebuilding starts with the same observed history and
compiler and erases the previous program. Price includes every channel
visit, eight units per answer bit, all toggles and the final zero check.

| 32 jobs each, lower wins | Live | Rebuild | Midpoint | Identical histories | Individual | Saved vs rebuild |
|---|---:|---:|---:|---:|---:|---:|
| Stable groups | 17,256 | 17,295 | 17,904 | 18,921 | 23,290 | +39 |
| Changing groups | 20,126 | 20,046 | 20,990 | 21,699 | 23,396 | −80 |
| Overlapping causes | 20,797 | 20,710 | 21,340 | 21,854 | 23,364 | −87 |
| Total | 58,179 | 58,051 | 60,234 | 62,474 | 70,050 | −128 |

**Stop local tuning.** Each stratum missed the required 144. The gate
clips negative intervention values at zero. The signed losses above
come from the receipts. All jobs were exact in every arm. Complementing
the stream changed zero diagnostic traces. The live planner preferred
inheritance on 28 jobs. It saved money on ten, spent extra on seventeen
and tied once. Longest consecutive saving streak was two.

Of 163 isolated root erasures with replanning, 48 raised the bill,
42 lowered it and 73 tied. Only job 95 retained the erased tree literally
inside a larger root while changing reads and benefiting from it.
Job 94 had a 14-channel root with seven faults. The next program
added handle 15. It saw eight faults in the new group and one on
handle 15, inferring seven in the old group. Live cost 524, deleting
just that root cost 536, deleting all roots cost 527. Job 96 rebuilt.
The single price link fails the stronger test of necessary new evidence.

| Method | Count calls | Visits | Peak serialized state, bytes | Recorded process seconds |
|---|---:|---:|---:|---:|
| Live | 2,548 | 15,249 | 633 | 0.885 |
| Rebuild | 2,531 | 15,161 | 338 | 0.481 |
| Midpoint | 2,511 | 14,784 | 338 | 0.144 |
| Identical histories | 3,540 | 12,992 | 338 | 0.018 |
| Individual | 6,240 | 12,288 | 7 | 0.008 |

Live paid 3,234 flips. Per job it used at most 65 calls and 209 visits.
Packaging and reopening cost another 0.115 process seconds, 1,455,167
bytes across packets and 28,254 peak. Extra erasure controls cost 108,039
units, 5,205 calls, 26,586 visits and 1.532 seconds. The complementary
control used 57,855 units and 0.894 seconds. Timings exclude startup and
file emission. State sizes exclude planner workspace. A full order tests
43,680 interval splits plus 2,080 prefix choices on 64 handles. Live may
compile two orders. No speed claim.

## A sharp limit on what a test can tell apart

This is a separate derivation after scoring. Consider **historical
diagnosis bills** for arbitrary trees, excluding flips. For any nonempty
group S let M(S) count incidents with both bit values present in S.
A mixed node forces all ancestors mixed. The bill across h incidents is

    h × sum of root tariffs
    + sum over internal nodes S of M(S) × tariff(smaller child size).

This prices even a tree never executed. Conversely, compare a tree
against making its two children separate roots. All their internal
charges cancel. Removing the known root fees exposes M(S) times a
positive tariff. Thus two histories of equal length price every forest
identically exactly when all M agree.

**For 16 incidents, comparing groups of up to six handles suffices.
Five can fail.** Here is a constructive test for any two histories.

1. Include each incident and its complement in a histogram for each
   history. Equal histograms imply equal bills. This forgets order
   and each incident's overall orientation. Neither is needed to price
   a fixed forest retrospectively. Order still matters to rolling updates.
2. If the histograms differ, discard one handle whenever the projected
   histograms still differ. A failed deletion stays impossible under
   further projection. A single pass suffices.
3. On the remaining r handles every one-coordinate deletion gives equal
   histograms. In their signed difference each neighboring pair sums
   to zero. Starting at any nonzero cell, signs alternate on the cube
   with constant absolute value. Complement symmetry forces r even.
   Both constant cells therefore have the same nonzero difference.
   Their sum detects unequal homogeneous counts, hence unequal M.
4. This cube has absolute mass at least 2^r. Two doubled histories
   contribute at most 4h together. Thus 2^r ≤ 4h. At h = 16, r ≤ 6.

For sharpness take the six-bit strings with first bit zero and split
them by even versus odd parity. Each side has 16 incidents. Doubling
restores the two whole parity classes. Dropping any one bit makes their
histograms equal. Only the even side has an all-equal incident. Repeat
coordinates to embed in 64 handles. The construction works at every
even r with h = 2^(r−2), and padding both sides equally preserves it.
At r = 4 it already defeats all pairwise distances.

The [independent checker](canopy_check.py) reconstructed each tree,
receipt and isolated intervention, checked the sharp examples through
ten handles, then compared all 3,240 pairs of full windows in this
stream. **Every pair needed only two handles.** There is no empirical
case here for adding a six-way heuristic. The [Lean source](Canopy.lean)
and [FormalGen check](canopy_proof.py) verify mass spread, the six bound
and detection at the constant cells under the stated hypotheses.
Projection, sharpness and the connection to the tariff are argued above.
These results concern historical prices, with no guarantee of future gain.

## What changes for the moonshot

Before crediting an experiment with generating another, give a substitute
the same budget and only the required service outputs. If it can reproduce
the learner's future knowledge, score operational savings separately.
Look for two actions that both succeed now and leave different questions
answerable later. Then remove the earlier action and allow replanning.
The consequence to demand is a lost future capability on fresh jobs.

Replay here with `python3 -B -W error audit_canopy.py check`,
`python3 -B -W error canopy_check.py`, `python3 -B -W error canopy_shadow.py`
and `python3 -B -W error canopy_proof.py`.
