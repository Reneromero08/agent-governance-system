# Fork | A failed deduction changes the next experiment

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B audit_fork.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic exact access bounds, transfer witnesses and a counterexample to chain length as a measure of autonomy

[Goal](GROWTH_TEST.md) · [Frozen question](FORK_TEST.md) · [Slope](slope.md)

**A discovery on the second controller made the fifth identifiable
without switching on all nine inputs.** With history the Compass used
371 readings and at most eight active switches. Remove the second
controller and even a learner given every other earlier truth table
needs at least 381 readings and all nine switches. The exact number
of necessary readings may be higher.

The longest individually necessary transfer in six random streams
was **one link** under the tests below. A separate construction can
produce any length by arranging the tasks. It provides a way to
falsify an apparent autonomy result.

## How a failed prediction became a new rule

[Slope's first outside failure](slope_outside.json) was truth integer
6. Only settings 1 and 2 sound the alarm. The switches individually
raise the alarm, so Slope deduced that activating both must also raise
it. It never asked about setting 3.

Fork asked because the simplest theory and a larger class disagreed.
The answer was zero. Switch 0 raises the alarm from setting 0 to 1
and suppresses it from 2 to 3. Either switch 0 or 1 must be part
of the context. The learner kept both explanations and inferred the
entire function with ten readings and at most two switches on.

For a post-run counterfactual I changed just setting 3 to one.
The [same learner](fork.py) then needed six more readings at masks
7, 11, 12, 13, 14 and 15. Here the failure was more informative
than confirmation. The two devices have identical answers everywhere
else. This tests a change in the learner's subsequent questions.

## The representation and its limits

On each line the coordinator promised that some common set of at most
k switches serves as context. Fixing those switches makes every other
switch consistent in direction within that cell. The device, cell,
direction and response may all vary. The learner knows n and k. It
receives no list of context sets. I supplied the family of possible
repairs, the ceiling, the following branching rule and the test order.

Suppose the effect of switch i has opposite signs on two parallel
edges. Let H contain i and the other switches that differ between
the two settings. Every admissible context set must intersect H.
Otherwise both edges are in the same cell, i is free, and its
direction contradicts itself.

Conversely, meeting every such constraint suffices. On the entire
cube it eliminates every reversal within a cell. On an initial
segment ordered by number of active switches then numeric mask,
the measured or deduced points are closed under clearing switches.
Any two comparable points within a cell can be joined through their
physical intersection. That path stays in the segment, keeps the
context fixed and increases in the inferred signed order. Choose
either direction for unresolved axes. The upward closure of the
positives gives a consistent completion. This is why a decision
about both possible answers can be exact before the table is known.

The learner starts with the empty set. If a candidate misses H, fork
it once for each possible member of H, discard sets larger than k
and retain only inclusion-minimal sets. Every valid extension contains
at least one surviving candidate. Do this provisionally for both
answers. Buy the reading exactly when both still have a completion.
Use the actual answer to revise the surviving family. The packet
sent to the next controller contains the remaining minimal sets,
without earlier alarm values.

On the fresh streams the preferred explanation changed 26 times.
All 26 changes came from testing a prediction forced by that
explanation. The feasible size-k family narrowed on 31 devices.
The remaining alternatives determined the acquisition policy. The
learner did not invent the general idea of conditional directions.

## Which past observations were necessary?

All sizes k suffice for the independent analysis because adding context
can only relax the restriction. The [independent implementation](fork_check.py)
fits every size-k context directly on the raw readings, without the
learned constraints. It reproduces every decision and answer. This
separates the value of old information from the value of the compact
representation.

For every earlier service i and later service j in the same line, remove
i and grant the competitor all other earlier truth tables. Keep the
contract fixed and allow arbitrary replanning. This is a comparison
of available evidence, without an ability to revisit the missing
device. A correct learner must handle every world in the promised
class, not just the generator distribution.

* **Reading lower bound.** Flip one answer of j. If any remaining
  context can implement that alternative, a learner has to ask at
  that setting, since every other answer is identical. Take the
  union over contexts. This is a lower bound, not an optimum.
* **Peak width.** For a context fitting j, apply Slope's minimal
  width result separately within each cell, adding the cost of its
  fixed active switches. For a context contradicting j, the first
  layer containing opposing edges in one cell is necessary to exclude
  it. Every cheaper prefix admits a completion. Take the maximum over
  contexts. This bound is attained by the online learner.

Across 868 history deletions, the reading bound strictly exceeded
actual expenditure five times and the peak bound twice. One deletion
met both tests. Neither test certified a two-link path. Failure to
certify a reading link does not prove there is no such link.

### Four transferable readings

In the nine-switch conditional line, removal of service 2 leaves
18 possible size-three contexts before service 5. With service 2
there are two. The [post-run audit](fork_evidence.py) checked all
512 single-answer changes to service 5 against all 18 full models.
Three contexts, integer masks 25, 41 and 56, admit a flip at the
all-on setting 511. No other setting can reach width nine.

Four readings actually paid for on service 2 suffice to rule out
those three contexts given the other earlier services.

| Setting before → after | Alarm before → after |
|---|---|
| 21 → 23 | 1 → 0 |
| 337 → 339 | 0 → 1 |

The moving bit is 2. The constraint mask is 326. None of 25, 41
or 56 intersects it. Twelve contexts survive this one constraint,
so it proves the width result without identifying the actual context.
The full history reduces the count of individually mandatory readings
from 381 to 256. The four-reading argument alone does not establish
the full count reduction. I isolated this short explanation after
the run. The deployed learner retained the joint family.

## Controls and costs

| Frozen random line | Devices | Persistent readings | Empty memory |
|---|---:|---:|---:|
| Paired votes, 7 switches | 14 | 1,466 | 1,691 |
| Conditional thresholds, 7 | 14 | 1,432 | 1,634 |
| Paired votes, 9 | 18 | 7,184 | 8,430 |
| Conditional thresholds, 9 | 18 | 7,024 | 8,318 |
| Paired votes, 10 | 20 | 18,838 | 20,357 |
| Conditional thresholds, 10 | 20 | 15,847 | 19,585 |
| Total | 104 | 51,791 | 60,015 |

Both arms reconstructed every target. History used fewer readings
on 87 devices and lower peak on 16. On 32 devices the cold mandatory
count alone exceeded the live expenditure. Full lookup takes 62,976
readings. The zero-context control took 21,013 and got none of the
104 complete tables right. All six lines ended with a unique size-k
context. The shared structure was a real assumption. Of all 256
three-switch functions, 238 fit k=1. The algorithm matched all 238
and gave wrong answers for the other 18. Expanding the model moved
the blind spot. It did not produce an unrestricted falsifier.

The live learner made 4,007,139 comparisons of opposing edges and
82,392 branch insertions, with at most 40 retained masks. The raw
checker tried 795,723 context-prefix fits. Sensor calls use a borrowed
byte restored by reversing XOR. Record CPU seconds including the old
case were 0.018 setup, 1.422 live, 0.047 packet handling, 2.312 cold,
0.837 flat, 0.007 lookup, 2.234 bounds, 0.336 raw checks, 2.057
counterfactual checks, 0.101 small census and 0.014 archive. Serialized
packets totaled 405,845 bytes including history. Record peak RSS was
420,704 KiB and replay 60,452 KiB. Full lookup is cheap in software,
and the raw comparator recovered the same decisions with little CPU.
No speed or deployment claim follows.

## A way to manufacture any dependency graph

This is a **post-run theoretical counterexample**, separate from
the frozen random streams. Take n at least seven and k = n−2. Name
a context by the pair of inputs left free. It works exactly when no
two-dimensional face on that pair alternates like XOR or its inverse.

Give each vertex of an ordered acyclic graph a distinct pair b.
Reserve at least one unused pair for the shared context. For each
vertex, let P be the set of its parents' pairs. Define a service by
the set Z of switches currently off. It returns one when at least
two switches are off, except that it returns zero when Z belongs to
P. Also set the output to zero when the active mask is empty or b.

Before those last two edits, the function is monotone in the off
switches. The edits introduce an alternating square only on b.
The edited settings are distance two from one another and at least
three from any old zero. Any additional alternating square would
require another zero at distance two. Therefore this service rules
out precisely b.

Now flip only the all-on answer. The only changed squares are at
that corner. Their two neighbors are zero and their opposite corner
is one exactly for a pair outside P. The old distant square remains.
The alternative can be implemented exactly by the pairs in P.
In graph order, all those pairs have been excluded by earlier
controllers. Erasing one earlier controller makes the all-on answer
uncertain exactly when it was a parent. The strict width-necessity
graph therefore realizes the chosen graph.

[Mechanical check](fork_graph.py) exercised 441 empty or single-parent
identities and three 20-controller constructions with the unchanged
learner. The path and complete graph gave 19 successive links, the
branching graph four. Reversing the same controllers gave zero links
in all three cases. The forward path still used 2,539 of 2,560
possible readings. Neither length nor a rigorous deletion test alone
attributes the progression to the learner.

## Reproduce and continue

[Plan](FORK_TEST.md) at 6f52aa379 · [Driver](audit_fork.py) and
[learner](fork.py) at 16031b9e8 · [Stream](fork_stream.json) ·
[Three-switch census](fork_small.json) · [Final packet](fork.holo)

```sh
python3 -B -W error audit_fork.py check
python3 -B -W error fork_check.py
python3 -B -W error fork_evidence.py
python3 -B -W error fork_graph.py
python3 -B -W error fork_proof.py
```

[FormalGen](fork_proof.py) rejected a changed conclusion and the Lean
kernel verified [five lemmas](Fork.lean) covering a conflict, branching,
subsumption, mandatory observations and reopening a removed parent.
The link from the physical cube to those hypotheses, graph construction
and programs are separate arguments and checks.

**Decision.** Preserve the transfer finding. Reject chain length as a
stand-alone measure of autonomy. A decisive next task should give the
learner control over which experiments to acquire from an unordered
environment, with an external target hidden during acquisition. Test
whether the learner's choice makes later capabilities possible at
equal total cost, including against a direct planner with the same
information.
