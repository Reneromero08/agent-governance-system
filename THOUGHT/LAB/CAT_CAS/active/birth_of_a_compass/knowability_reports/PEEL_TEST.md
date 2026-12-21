# Peel | Can failed plans generate their own replacements?

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B audit_peel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim

Research-Gate: diagnostic exact representation theorem and attempts to falsify it

[Goal](GROWTH_TEST.md) · [Shuttle](shuttle.md)

## New problem

Give one persistent learner a row of n independent q-valued sensors
and a black box. The hidden controller is a tree with each sensor used
once and fan-in at most r, all intermediate symbols drawn from q.
With all other leaves at zero each single sensor sweeps all q answers.
No promise that the controller itself is sequential. Allow at most
d = max(3,r) simultaneous nonzero readings per experiment. Pay per
distinct query on a device. Deployment is a fixed permutation of the
sensors, each read exactly once, with one q-state register and arbitrary
programmable, position-dependent updates. Either synthesize the exact
controller or certify that every order fails. No source tree, desired
order, table of answers, gradients or teacher in learning. Compared
to Shuttle the step language has changed. We supply a programmable
register, a test budget and the reasoning below. No speed claim.

At each cut use the answer with unread sensors at baseline as the state.
For a proposed last sensor i the update table is pinned by varying i
against any one surviving reference j. Try a whole provisional order.
Use a failed prediction to identify one step where the old and new
baseline answers violate its update law. Keep the counterexample
support together with its reference. Forbid i last in every remaining
set containing that obstruction. Replan, including reconsidering
previously rejected moves when the support disappears. If no next
choice survives, exhibit the resulting core. Order proposals are greedy
by sensor ID among surviving choices. Persist the support size and
nonzero value pattern of failed probes via .holo, most recent first
within each size. Revalidate from scratch. No inherited answers.

## Decisive predictions

Sparse agreement should imply total agreement. Move one sensor upward
through each ancestor. A sibling can supply every symbol through a
single leaf. Testing i against one leaf in each sibling checks a change
from neutral. Transport from arbitrary states should follow from an
additional three-leaf test. Seek a counterexample. Check every result
independently by testing last-step identities directly on all permitted
probes, with full replanning after forbidding the selected last sensor.
For small worlds compare with all orders by exact residual counts on
all inputs, without using a baseline convention. Count the longest
consecutive chain where every alternate last choice is impossible.
Do not count it as autonomous invention of a new learning method.

Replay with no carried memory, fixed ascending execution, and one fewer
simultaneous intervention. Test sham additive devices and an adversarial
pair of differently bracketed nonassociative controllers invisible to
pair probes. For each r >= 3 in the panel try an additive controller
with one changed full-support gate entry. Compare with a direct planner
given the same sparse table. Reject the mechanism if an exact oracle
disagrees. Reject a necessity claim if another plan survives. Report
the cost of both discovery and execution, retained bytes and checks.
No empirical optimization, tuning, or promotion from this census.

## Frozen stream

Three symbols. Use Random(1006101). First the two bracketings on three
leaves of the commutative operation with neutral 0 and products 11,12,22
equal to 0,0,1. Then for r in 3,4 use addition modulo three and the
variant adding one on the all-ones entry of that gate. Next for each
r in 2,3,4 make six blocks on six leaves. Each block has a shuffled
left fold of the earlier commutative operation, a shuffled binary fold
of independent random tables, a random tree of arity at most r, and
a shuffled additive fold. Generate a random table by independent
uniform cells in tuple order with zero and single active inputs
overwritten by their sum. Shuffle leaf indices before drawing gates.
For random trees repeatedly combine a random adjacent group, arity
uniform from two to the smaller of r and the remaining count, then
position uniform. Finally repeat one block each at (n,r) = (15,4),
(24,3), (37,2). Unfiltered. Check all assignments through n=6 and
64 additional dense random assignments per large device, Random(1006201).
One run, per mode per world at most 100,000 distinct probes, 4,096
plans and 30 million plan-example comparisons. A cap is unresolved.
No follow-on tuning on this stream.
