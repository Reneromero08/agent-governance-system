# Thatch | Can a learner rewrite the rule that creates its next sensor?

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic exact finite synthesis, a generalization conjecture and counterexamples

[Goal](GROWTH_TEST.md) · [Earlier conditional failure](hedge.md) · [Sensor criterion](grain.md)

## Change the order of decisions

Hedge is closed. This time an outside party may choose **any nonempty**
deployment mask after the instrument is locked. Before that choice the
observer programs a binary encoder on a hidden state drawn from a known
finite set. The encoder sees only the state, with no access to the sign
or future action. The decoder sees only that code, action and public
receipts. Identify the cheaper policy for every state, action and sign.
Minimize worst-case bits. In the fleet model all sites outside the
deployment mask still report incumbent bills. Separately remove those
reports. The effect is common ±1 on top of 2 or 4. No statistical claim.

For general jobs take the directed graph of all pairs of hidden states
that can give the same public evidence with opposite decisions, oriented
from + to −. This construction and a raw receipt simulator are supplied.
Program synthesis sees only graphs on anonymous vertices. Arbitrary
binary sensors are legal, including a direct code by vertex. Seek a proof
of when the learner attains the information minimum and a falsifier of
that proof outside its conditions. Competitors include a direct
longest-path encoder on strict orders, raw indexing and an exact coloring
oracle on small graphs. No time or cost advantage is required or claimed.

## One uninterrupted synthesis

The learner starts with no cases. Generate all subsets of forward edges
on 1 through 5 vertices by size of vertex set then increasing mask on
lexicographic pairs. Take transitive closure and keep first occurrences.
Use exact minimum bits on these tiny games, obtained by trying partitions.
This is a supplied universe for counterexample search. No partition,
rank, sensor, next failing graph, iteration count or truth table is given.

Search programs in lexicographic order on (direction, repeat, f, g, h).
Direction is outgoing, incoming or either. Each emission starts with all
vertices in X and none in A. N marks vertices with a chosen neighbor in X.
Use any two-input Boolean table f on (X,N) for the next X, any table g
on (A,next X) for the next A. A constant-time program takes one step.
A repeating program stops on empty X or unchanged X, at most n+1 steps
per emission, otherwise fails. Emit A as one bit on every vertex.
A third arbitrary truth table h on the two endpoint bits decides which
working edges to keep for the next emission. Index a truth table at
2*left+right with least significant bit first. Always validate against
the original edges. Stop at a valid code or the bit budget. No emitted
bits are needed if the original relation is empty.

Try the first surviving program, find its first counterexample, eliminate
every survivor failing that case and repeat. Preserve each update in a
typed .holo and reload before continuing. Include an unresolved pair and
a replay of the new proposal. No changes to this machine between jobs.
This supplies register operations, direction, iteration, filtering,
verification and objective. It leaves finding and coordinating the three
updates to synthesis. The hypothesis is that this small language contains
a portable generator. Challenge the chosen solution even if training
succeeds. Empty survival or failure on transfer is evidence. No retuning.

## Tests and limits

One census. Check all remaining versions on the whole school. Suppress
each selected challenge individually and restart synthesis with every
other school graph available. Allow replacements. Measure the longest
consecutive set of updates whose removal individually prevents recovery
of the omitted decision at equal bit cost. Also remove repetition,
freeze the graph, erase orientation and erase learning by substituting a
direct planner. For tight deployments delete each emitted bit and seek
an actual ambiguous pair. Distinguish coding necessity, search trajectory
and induction of an irreplaceable capability. Include a check for an
equivalent bit partition with a different orientation or program.

Transfer without repair to every nonempty family at 3 sites, every
deployment, both signs. At 4 through 8 sites take eight random families
per size with independent membership probabilities 1/4 and 3/4 in
alternation, empty replaced by {0}. Random(372112), one continuous
stream. Run both public channels. Verify conflicts independently of
the simulator. Then shuffle the names of total orders at 8,16,32,64,
128,256, and of the product orders on grids 5×11, 12×12, 7×19 and
4×4×4. Interpret a second service as a traveler who moved from a hidden
endpoint in one of two directions on a public comparable pair with the
same ticket. Finally challenge on every forward graph through five
vertices with no closure. Compare to exact coloring. Seek a smallest
failure, including outside the transitive contract. Test a general claim
by proof or disproof. No follow-up fit to these panels.

Charge generated challenges, trials, register steps, sensor and packet
bits, decoded public outcomes, calls, CPU and peak process memory.
Nonzero tape loans must be restored. At most 24,576 versions, 1,100 school
graphs, 1,100 unclosed graphs, 256 vertices, n+1 inner steps, ceil(log₂ n)
bits per transfer attempt. External criterion is an exact answer over the
entire installation within the certified budget. Expose refusals and
any invalid decoded answers. Stop this diagnostic after the census.
