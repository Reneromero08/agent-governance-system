# Agreement on actions without agreement on names

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_consequence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 action transfer from local consequences without cross-observer event pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic observers and a common transition law

Research-Gate: diagnostic finite identifiability proof and counterexamples only

**The two observers sometimes agree on every physical move while neither
can tell which way the other numbers its motors.** The residual ambiguity
can reverse the meaning of both the internal message and the motor name.
Their composition stays fixed. Other worlds make transfer impossible.

[Protocol](CONSEQUENCE_TEST.md) and [planner](consequence.py) frozen at
83e0b0b0c. [Independent simulator and verifier](check_consequence.py).
Run the REPRO command here. One exact finite family, no policy tuning.

## The contract that replaced paired examples

The sender takes the [previous compiler's](invention.md) learned bit on
eight handles and uses it to choose one of two motors. This use of the bit
is a supplied task. Its aim here is to demonstrate a behavior for copying.
Each motor moves around the same eight-state cycle in opposite directions.
Three other local actions toggle the coordinates of a cube. Both parties
recognize the actuator families. Local names differ. The [earlier shared
reference](shared_reference.md) and the common late decoder are absent.

The receiver gets the sender's local demonstration table, including the
choice of motor, and complete local transition tables for the sender. It
has its own toggle table, arbitrary local state preparation and up to three
calls to one of its own motors. No receiver action label, cross-frame
event, reward, matching clock, named direction or vertex pair is supplied.
The parties share the schema and assume copies of the same dynamics.
A receiver reading is its next local state. No lookup from receiver to
sender is available. This is one-way transfer between finite programs,
not emergent communication or learning a shared goal.

## The invariant

Let p carry sender states into receiver states and b be one if the motor
names swap. At receiver state v the proposed action is

    local(v) = sender(p inverse(v)) XOR b.

Keep the joint alternatives. For any pair of surviving explanations, let
g be their relative state permutation and e the disagreement of motor
polarities. Transfer is certified exactly when, for every state x,

    sender(g(x)) = sender(x) XOR e.

Necessity follows by comparing the proposals at the same receiver vertex.
Sufficiency follows by substitution. Agreement on the message alone is
too strong when both orientations reverse, and insufficient if the motor
names can swap independently. This is equivariance of a policy. More
generally an output action permutation replaces XOR. For non-injective
actuators compare physical consequences if they alone define the task.

The planner picks the next local state minimizing the worst remaining
number of pairs that prescribe different policies. Ties use the sum of
remaining conflicts then the local index. It commits only to unanimous
policies. This is a heuristic for spending trials, not an optimality
claim. The [board's deferred-observation result](../../../../_refactor/handoffs/KBQA-20261220211720.md)
suggested preserving joint explanations until the action question.

## A shortcut and a hard limit

With full observations the motor cycle supplies its own coordinate system
up to a starting point and a direction. Lay out cube adjacency in cycle
order. An alternative correspondence must rotate or reflect that order
and preserve the adjacency pattern. Thus only 16 candidates need checking
on a single eight-cycle after one match is known. A surviving rotation must
preserve the action word. A surviving reflection must complement it. A
reflection fixing a vertex immediately rules out exact copying, since
a bit cannot equal its complement at that vertex. A fixed-point-free
reflection can succeed. This argument extends to arbitrary cycle lengths
with distinct clockwise and counterclockwise effects.

For the frozen sender word 10101001 in handle order, the loop
(0,1,2,3,4,6,7,5) admits just identity and the reflection t -> 1-t
modulo eight. The reflection complements the action word. The policy
transfers although orientation cannot be determined. On (0,1,2,3,4,5,6,7)
the reflection t -> 3-t preserves the cube but fails the action condition.
No sequence of the allowed experiments can distinguish the two full
tables. Additional sampling within this interface cannot solve that case.

| Full local consequences, up to reversal | Loops |
|---|---:|
| Transfer with motor polarity determined | 1,440 |
| Transfer with motor polarity still ambiguous | 288 |
| Conflicting policies under identical observations | 792 |

## What three local actions bought

All 2,520 undirected cycles on the labeled vertices, 48 state mappings
each and two motor namings give 241,920 cases. Counts include symmetric
duplicates, not independent trials. The source orientation is fixed per
cycle. Complementing its policy does not change identifiability.

| Local motor trials | Certified | Abstain | Calls used | Correct moves at untouched states |
|---|---:|---:|---:|---:|
| Choose by remaining conflicts | 144,552 | 97,368 | 688,524 | 494,112 |
| Fixed origins 5, 6, 7 | 101,976 | 139,944 | 697,824 | 336,840 |

The adaptive procedure certified **51,300** cases with both the message
and polarity still unresolved. These include 26,640 where even the full
tables leave that ambiguity. In 76,032 cases refusal was unavoidable.
The remaining 21,336 abstentions concern the procedure and budget.

One actual path on loop (0,1,2,3,4,5,7,6) observed 0 to 6, 6 to 1,
then 3 to 7 in receiver coordinates. Message 11100001 with unchanged
polarity and message 00011110 with reversed polarity both prescribe
11100001. States 2, 4 and 5 were untouched. The simulator checked
next states there and everywhere else under every surviving true map.

## What the controls rule out

- With zero trials the receiver finds both polarities possible for any fixed frame. With
  direction erased, even the full unoriented edge set admits the opposite
  policy. Both controls require abstention.
- A motor self-loop contradicts the schema and produces an inconsistency.
  Other violations could masquerade as a valid world. No robustness to
  unreliable reports or unknown laws has been shown.
- The independent checker generates all signed coordinate permutations
  and both motor assignments, compares the complete hypothesis multiset,
  and checks the physical successor from the sender's desired move against
  executing the chosen receiver motor. The separate dihedral test is for
  full observations only. It never substitutes for partial-observation checks.

The setup requires 24 toggle entries per observer, 16 sender motor
entries and eight sender choices, plus the earlier cost of training the
source rule. The receiver uses the known inverse law, no extra inverse
measurement. The three-call limit excludes setup, table communication,
state preparation and offline matching. OpenCode Go DeepSeek Flash assisted
with design criticism. In particular, a proposed universal reversal
symmetry fails for general loops. The proof checks each actual symmetry.
This result makes no hardware, scaling or neural transfer claim.
