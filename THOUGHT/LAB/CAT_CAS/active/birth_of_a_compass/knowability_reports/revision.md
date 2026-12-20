# When a new capability changes what the old rule predicts

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_revision.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a predictive relation after acquiring new actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic register model, no hardware or learning-speed claim

Research-Gate: diagnostic finite identifiability theorem and counterexamples

**The Compass revised its prediction rule on all 19,040 tested changes
and recovered the old one on every return.** An error was evidence against
applying the current rule here. It was no reason to erase a rule that
could still be right elsewhere.

[Plan](REVISION_TEST.md) frozen at c8a22d407 · [Learner](revise.py) sealed
at b3b4fab0a · [Exact census](check_revision.py) · [Counts and trace](revision_results.json)
· [Additional uninterrupted replay](replay_revision.py)

Run both from this directory with Python assertions enabled.

```sh
python3 -B check_revision.py check
python3 -B replay_revision.py
```

## The invariant behind the revision

In the [previous 160 systems](wall.md) three input images determine each
old action h through the fourth-position completion rule. Let H be the
336 old actions. A newly built operation p runs **after** h. The same p
persists while h varies. The teacher reveals the outputs at inputs 0,1,2.
The learner chooses an exchange of two output positions. It receives
one bit telling whether that is the exchange of the outputs of 6 and 7.
It receives no change alert, program identity, class number or outcome
label for inputs 3,4,5. The same eight named positions persist.

The possible actions are now pH. Two different programs p and q give
exactly the same prediction law iff the relative move q inverse after p
belongs to H. This is a statement about **sets of possible behaviors**.
A new implementation may require no revision. Each set has exactly one
representative fixing 0,1,2. To find it, ask the old completion rule for
the unique action sending that triple to its preimages under p, then
apply p. This removes a distinction that cannot affect any answer.

The learner starts at the identity. It composes each realized adjacent
exchange with each discovered representative, normalizes again and repeats
until no new law appears. The 40,320 permutations collapse to 120 laws.
The old completion operation supplies all table entries. Equivalently,
the original rule F on inputs becomes a different output rule:

    y(F(i,j,k)) = Fp(y(i), y(j), y(k))
    Fp(a,b,c) = p(F(p inverse(a), p inverse(b), p inverse(c)))

where y = p after h. This explains why a relation can remain useful after
its original same-frame equation fails. The implementation caches complete
prediction rows. It does not infer p as a unique physical program.

## How it notices and changes

Keep the current law while its consequence is consistent. When feedback
contradicts every live law, reopen the generated library and retain only
laws compatible with that feedback. On the next triple, choose the exchange
that most nearly divides the remaining laws in half. Intersect with the
observed answer. Commit when one law remains. Preserve all old rules.
The size of the hypothesis set, its entries and subsequent choices follow
from executable operations and feedback. We supplied the composition model,
the normalization and revision algorithms, the repair question and a
reliable bit. This is automated model selection over a generated family.
The Compass did not invent its own revision algorithm.

In the first recorded change, the old prediction failed. The live set
went from 1 to 108, then 96, 85, 73, 63, 54, 8, 6, 3 and 1.
The first failure identified a problem long before it identified the fix.

## What was checked

The independent checker builds the old group by direct composition,
partitions all 8! actions and verifies the learner's entire prediction
table against those sets. All 120 laws have distinct signatures across the
336 different observed triples **even with only unordered repair goals**.
For a fixed triple all laws can give that same triple. With feedback
blocked the input sequence alone therefore identifies no law. Holding
the old predictor fixed gave 591,360 hits among 6,397,440 changed cases.
These are finite cases with shared structure, not independent samples.

Each system gets one fixed shuffle per direction, independent of which
law is active. Caps are two passes of 336 per stable segment. Grading
stops at the first correct singleton. The oracle comparison never enters
the learner. A correct singleton cannot leave under consistent feedback.
The continuous replay below removes oracle stopping entirely.

| Direction | Resolved | Mean replies | Range | Failed repairs | New triples checked after revision |
|---|---:|---:|---:|---:|---:|
| Old to changed | 19,040 | 10.88 | 4–23 | 161,469 | 6,190,193 |
| Changed to old | 19,040 | 10.94 | 4–24 | 162,939 | 6,189,095 |

The first contradiction took 1–6 replies on these orders. All predictions
for positions 3,4,5 on triples unused in the current segment agreed with
the independent table. These are new inputs to the feedback episode,
not previously unknown permutations outside the learner's library. The
return test reuses old knowledge. All 320 unchanged segment checks kept it.

**Uninterrupted control.** Feed 52,489 turns from varying unannounced
segments, using actual expanded motor words in the reversible simulator.
Two adjacent exchanges that cancel caused no alarms. One exchange, a
second composition and a return to the original law produced 480 alarms
and 480 resolutions. Across the 160 runs, 89 turns elapsed under a stale
rule before the first alarm. Post-alarm committed predictions matched on
27,172 turns including the commitment turn. Boundaries and withheld
outputs are inspected only after each stream. This is a separate audit,
not a second tuning round.

## Counterexample and costs

Swap **inputs** 3 and 4 before h instead of changing the output frame.
For all 53,760 old cases the visible triple and every possible repair
answer are unchanged. The withheld values at 3 and 4 are wrong. No
schedule of these same questions can expose that change. An occasional
question involving a withheld position would change the observation
contract. An unchanged success bit is not a general certificate of truth.

The primary test used 207,247 outbound replies and 208,345 return replies
on changed segments. Each reply requires a repair attempt after three
resolved images. The table audit prechecks all 28 repair commands on
both borrowed-bit values and scores by their exact effects. The stream
audit uses two phase readings per image plus a reversible excursion, and
executes the commands on all register states. The library stores 120
tables of 336 eight-entry rows per system plus response masks and frame
links. This is not a speed or memory win. A full labeled demonstration
(seven images suffice by bijectivity) would identify the law immediately,
and direct lookup is a valid alternative. The point here is the weaker
feedback channel. Noise or another change during revision can break it.

[Neon's consequence control](../../../../_refactor/handoffs/NEON-20261220222400.md)
motivated testing a bit with and without distinguishing power.
[KB151's timing caution](../../../../_refactor/handoffs/KBQA-20261220223508.md)
motivated separating the alarm from the time to a reliable replacement.
OpenCode Go DeepSeek Flash assisted with exploration, work and review.
The parent verified the finite claims, including the distinction between
a hidden input swap and a persistent output transformation.
