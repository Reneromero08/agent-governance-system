# The same constraint predicts an action and guides a repair

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_wall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, build a new instrument from a preserved relation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible register model with explicit feedback assumptions

Research-Gate: diagnostic exact finite theorem and counterexamples only

**The relation that stopped the two motors from controlling a fourth
position also let the observer infer five unseen outputs of a hidden
operation from three examples.** With reversible feedback the observer
could then build an exchange of two of those unseen outputs. This works
within a specified family. The controller cannot manufacture information
that every legal interaction preserves.

[Original blind study](joint_control.md) · [Frozen design](WALL_TEST.md)
05361646f · [Compiler](wall.py) · [Register audit](check_wall.py) ·
[Follow-up prediction check](transfer_wall.py)

Run both checks from this folder with assertions enabled.

```sh
python3 -B check_wall.py
python3 -B transfer_wall.py
```

## From a failure to a reusable operation

The [independent observer objective](../../riemann_holtz_2612/observer_minimum/GOAL.md)
derives the smallest state from the questions that might come next.
The [latest reuse study](../../riemann_holtz_2612/observer_minimum/REUSE.md)
separates retaining that state from the cost of using it. We asked the
dual control question. What relation survives every available move but
would fail under the requested move?

1. **Find a witness.** Close an ordered tuple under the two motors. If
   its orbit omits a tuple, this relation is a constraint on all blind
   programs. Under the old interface no extra training creates a missing
   transformation.
2. **Extract a prediction.** If the relation assigns a unique completion
   to a partial tuple, keep that function. Use it to infer consequences
   of future actions known to preserve the relation.
3. **Construct a local move.** Test which sensor-selected exchange violates
   the relation. Move that exchange into other frames by reversible
   conjugation. Connected paths of exchanges give new exchanges.
4. **Reapply the procedure.** If the graph still splits into components,
   use a newly generated exchange *within* a component to change the
   sensor mask for the next construction. The child must return the
   borrowed bit before the parent continues. Verify the expanded word.
5. **Stop with a proof** if a symmetry commutes with the expanded interface
   and conflicts with the goal. Keep the alternatives unresolved.

This implements a bounded recursion in a finite compiler. We supplied the
feedback primitives, goal, closure algorithm and construction rules. The
program extracts the relations, checks witnesses, selects frames and
children, and emits words. The old blind motors alone still have the same
limits. This is not autonomous invention of the interface.

## Exact control census

Each observer sees its own position modulo four. Keep the earlier shared
home and calibration protocol. During deployment add the ability to XOR
one phase predicate into a bit of unknown initial value and to condition
a motor step on that bit. There is no measurement transcript or reset
during execution. Each word must map (x,d) to (swap(x),d) for both d.

| Oriented wirings | Outcome | Cumulative controllable |
|---:|---|---:|
| 4,704 | Blind words already suffice | 4,704 |
| 160 | A guarded exchange breaks the fourth-position relation | 4,864 |
| 128 | Reuse a generated exchange to reshape a second gate | 4,992 |
| 48 | Both motors preserve the same opposite pairs | 4,992 |

All 288 new words and inverses were checked on all 16 inputs, together
with every adjacent conjugate. Silencing sensor XORs broke every new
word. Removing the child in the 128 nested words broke each parent.
The parent does not store a saved copy of the bit. The child has to work
on the bit's actual current value, including mid-computation.

### First construction

Choose a phase r. XOR the equality test into the bit, turn A four steps
if the bit is set, XOR the test again, then turn A backward four steps
if set. A half-turn preserves r. Outside the selected pair the conditional
turns cancel. Inside, exactly one half-turn happens, in either direction.
This exchanges just the two positions with phase r. The witness test
uses the tuple relation. On all 160 fourth-position failures the first
phase already works and the repositioned edge reaches all 28 unordered
pairs. The test did not show that computing the full relation was necessary
for finding this move.

### Second construction

Think of two copies of the eight positions, lower and upper according to
the borrowed bit. V exchanges the layers at 0 and 4. T does so at 1 and 5.
The child swaps 5 with a different position while fixing 1 and restoring
the bit. Surrounding T with this child changes its second endpoint.
Conjugating that gate by a conditional one-step rotation gives U.
It connects lower 1 to upper 0 and has one other edge disjoint from V.

In execution order K = U V U V sends upper 0 to lower 0, lower 0 to
lower 1, and lower 1 to upper 0. The other edges cancel. K T K T exchanges
0 and 1 on both layers. The other positions and final bit are unchanged.
The audit checks the three-cycle and noncommutation explicitly. U moves
positions as well as bits, so treating these gates as commuting XORs
would give the wrong answer.

### A cheaper direct construction and an exact boundary

Let J be A's half-turn. If B moves some opposite pair to a nonopposite
pair, shift by A to carry 1 to one end of that pair, apply B, then shift
the image to 0. This gives g with g(1)=0 and g(5) different from 4.
It also differs from 0 by injectivity. Conjugate T by applying the inverse
of g on the upper layer, then T, then g on that layer. This gives the
same required intersection for U without a child. It works on all 4,992
eligible wirings.

If B commutes with J, both phase readings are unchanged under J, since
the two eight-cycles then share a half-turn. Every allowed step commutes
with J acting on position alone. Their composition must also commute.
The requested adjacent exchange does not. The checker tests all primitive
gates in all 48 cases. A local opposite-pair swap remains possible there.

The argument generalizes to two cycles of length 2m for m at least 2,
with phase modulo m. The direct construction uses the same two-layer
three-cycle. A second cycle commuting with the first half-turn has that
same half-turn because the only fixed-point-free involution commuting
with a single cycle is its half-turn. Thus breaking this one symmetry is
necessary and sufficient for arbitrary permutations under these gates.
Only length eight was computationally tested.

| Family | Derived steps, range and sum | Direct steps, range and sum |
|---|---:|---:|
| Fourth constraint | 12–20, 2,488 | 18–58, 6,976 |
| Nested | 114–146, 17,152 | 18–50, 5,120 |

An XOR, unconditional turn or conditional turn each costs one logical
step. The derived words use respectively 2 and 26 XORs, the direct words
10. These are expanded words, not shortest lengths. The direct construction
is sufficient in both families. There is no general advantage for recursion.
The counts exclude the shared 16–30 calibration moves, offline search,
program storage, fixed clock, addressing and physical gate implementation.

## Follow-up theorem: using the old Wall after crossing it

This corollary was added after the frozen control test. On each of the
160 four-position failures let F(x,y,z) be the fourth entry in the
336-element orbit through (0,1,2,3). Every ordered triple of distinct
positions occurs exactly once. For any old blind transformation h,

    h(F(x,y,z)) = F(h(x),h(y),h(z)).

Obtain h(0), h(1), h(2). Repeatedly complete known triples on both sides.
In all 160 cases this reaches the other five positions. The audit tests
all 336 distinct old actions per wiring, including identity. These are
53,760 exact cases, not independent statistical samples. The compiler
uses F, not the hidden action table. A separate indexed lookup over the
336 old actions matches every prediction.

After the demonstration disappears, the observer must exchange h(6)
and h(7), leaving everything else alone. It selects the program from
the new feedback kit. All 28 candidate exchanges and inverses per wiring
were checked on both layers. The selected program matched the actual
hidden outputs in all cases. No demonstration was taken at 6 or 7.

The teaching interface provides three separately prepared demonstrations
of the same hidden transformation. Each takes two A phase readings, with
a calibrated B excursion of one or two steps between them and the reverse
excursion to restore the output. There are six readings and 6–12 extra
motor turns per test, excluding preparation and the hidden operations.
The first reading leaves an opposite pair. The second separates it. The
completion table contains 336 entries per wiring and requires prior
calibration. This is exact inference within the old action family.

**Three examples are necessary in the worst case.** Every ordered triple
has a unique image for every ordered target triple across the 336 old
actions. Two distinct input images leave six possibilities for a third.
Even for the exchange task this remains ambiguous if either requested
position is unobserved. If both 6 and 7 are queried directly, two examples
suffice for that task. The three-example lower bound concerns recovery of
the whole operation, or an exchange inferred from disjoint inputs.

**Counterexample.** Identity and an outside swap of 5 and 6 agree on
inputs 0,1,2 but require exchanges of 6 with 7 and 5 with 7 respectively.
The checker confirms the learner predicts identity on that transcript.
Once the interface expands, the old constraint is no longer a law for
every possible action. A reusable prediction must retain the scope of
the operations under which it was proved.

OpenCode Go DeepSeek Flash assisted with challenges to the proof.
All successful batches used opencode-go/deepseek-v4.1-flash. One failed
availability check was retried on the same route. The parent verified
the constructions by execution. No neural or hardware result is claimed.
