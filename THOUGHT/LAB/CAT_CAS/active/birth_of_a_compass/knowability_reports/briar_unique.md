# Briar | The exact price of curiosity

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_unique.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic follow-up theorem on all possible substitutions

[Briar](briar.md) raised the possibility of choosing among equally
cheap forecasts to learn more for later. **The universally optimal next
question is unique.** One speculative reading instead costs exactly
one extra reading in the worst case, provided the learner returns to
the optimal policy afterward. This applies at every unresolved log
under the same extensive monotone contract. A reading means a new
paid experiment. Repeating a cached answer produces no information.

## A single pair rules out every substitute

Let l be the least possible terminal state from the requested seed.
Let U be the greatest compatible one-step map, computable from the
current observations. Since the forecast is unresolved, U(l)
strictly contains l. Otherwise iteration from the seed could never
leave l and the answer would already be known.

Create two processes from U. The first clips each output at l whenever
its input is contained in l. The second does this only on proper
subsets. Clipping means intersecting the output with l. Both are
extensive and monotone. The clipped region is downward closed and
the removed bits are outside the input. Every previous observation
inside l has its answer inside l because the least compatible map
stops there. Hence both processes preserve the log.

They agree everywhere except at l. The first replies l and settles
there, since l is also the common lower bound. The second replies
U(l) and cannot settle there. Even observing the entire rest of
the truth table would not distinguish them.

On the first process, asking l settles the prediction in one reading.
Any other first reading still leaves this pair. The extra cost is
therefore at least one in the worst case. It is at most one because
any previous optimal certificate remains sufficient after extra
information. Briar attains the minimum from the new log.

## What this changes

This is a guarantee over every possible process with the same history.
A particular process can still have many equally short certificates.
An explorer that insists on the per-request minimum in every world
has no freedom to pursue an alternative first probe at any unresolved
state. Even on a lucky path it must follow the induced policy to keep
that guarantee. It may still choose how to compute, represent and
reuse the evidence. Universal optimality explains why a hand-written
solver tied the induced method on every reading.

The [independent finite audit](briar_unique.py) found the single-point
pair for all 3,040 unresolved small states and seeds. All 21,178
other actions, repeats included, preserved ambiguity on the stopping
twin. On 2,420 cases the correct question always settles in one.
The argument applies beyond the census. The [Lean lemmas](BriarUnique.lean)
verify legality, equal answers elsewhere, preservation of prior
observations and the two terminal claims under the explicit lower-
and upper-bound premises. The payment argument is on paper.

    python3 -B briar_unique.py
    "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B briar_unique_proof.py

Next test whether an agent can decide when to risk one extra reading
for later jobs. Give a direct planner the same risk allowance and
future information. Charge the detour even if it teaches a useful
rule. The result would concern learning under uncertainty about future
demand. No further optimization on the Briar streams.
