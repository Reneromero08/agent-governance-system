# Harbor | Can a learner discover the geometry of its own decisions?

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim

Research-Gate: diagnostic finite synthesis and exact counterexamples, no tuning

[Goal](GROWTH_TEST.md) · [Estuary](estuary.md) · [Grain](grain.md)

The Estuary switch took one bit. What must that bit become when
the next comparison could arrive arbitrarily far in the future?
A history can agree with two other histories that demand opposite
decisions. I predict a controller that allows a history of the world
to have more than one valid encoding can sometimes use fewer states
than any function of the current set of possible worlds alone.

## Job

An arbitrary positive number of readings precedes a choice between
two equally priced final experiments. At each reading, fresh independent
binary junctions replace the previous d junctions. The sensor emits
a symbol determined by the old and new population counts. All words
are possible before observing a reading. Keep the exact set of possible
(initial,current) words as in Estuary. When the menu arrives weight
distinct supported word pairs equally, with two extra fresh fair bits.
This is an explicit scoring measure, not the posterior on histories.

An experiment counts the first k current bits and r extra bits,
1 <= k <= d, 0 <= r <= 2. Pad the remaining slots up to d+3 with
known-at-reference final bits, identical in price. Select the experiment
maximizing the expected number of certifiable nonempty initial subset
totals after reference. Break ties freely. Every pair can be offered.
The deployed controller sees only symbols and the last menu. The scorer
retains the full information for certifying answers. Only the choice
has a memory limit. Test *all* finite feasible histories by closure.

## Mechanism

Give the learner anonymous reachable support handles with partial
symbol transitions and a callable comparison for a handle and menu.
Supply neither an encoding nor a preferred continuation. Start with
no forbidden merges. From the start handle greedily grow compatible
memory sets and map each symbol image to a containing set, growing
a new one when necessary. If a successor would force an incompatible
pair together, use a learned test separating that pair after the symbol.
Prepend the symbol to make a new experiment on current histories.
Any direct disagreement over a purchase can also start a test. Apply
each generated test to other pairs and rebuild. Allow overlap, verify
all simultaneous constraints and discard all handles for deployment.
Carry tested recipes between devices via .holo. Use them when they
separate a current conflict. Retest their outcomes on each device.

Record selected experiments, rejected merges, dependency and depth,
controller, failures, compilation work and packet costs. Compare cold
synthesis, ordinary equality refinement preserving all signs and
feasibility, keeping full support, and a direct test of the conjecture.
For every binary device at d=2 enumerate every deterministic transition
table with at most two codes and a fixed start, optimizing its final
actions freely. Require or relax one code per support. Use reachable
products to test the actual programs, stripping any compiled support
metadata. Check shortest separating continuations independently by
reverse pair search. Compare with the best direct construction before
claiming necessity. Reuse of a conflict is not an independent invention
if a replacement solver can generate it. Falsify with exact counters,
a memoryless ablation and harmless symbol relabeling.

## One finite test

In order, exact sums d=2 through 6. Then all 256 binary laws at d=2
with the first cell zero, little-endian row-major integer 2i for
i=0..255. This includes the constant negative control. Finally 24
new d=3 ternary laws with entries drawn sequentially by Random(411557)
using randrange(3), row major. No relabeling between training and
transfer, no feedback from the verifier. Limit to 160 reachable handles
per device including a separate start, 512 controller states, 512
new tests per attempt. Record refusals and stop that device at its cap.
Report any loss to simple alternatives. One certified strict separation
would settle the existence question here. Zero refutes it on the
exhaustive binary panel. Stop regardless. No optimization on this data.
