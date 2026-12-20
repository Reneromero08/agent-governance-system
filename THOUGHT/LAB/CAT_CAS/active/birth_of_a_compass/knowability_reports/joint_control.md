# Two rotations build a local operation

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_joint.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compile a selective operation from two global rotations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation control, no physical hardware claim

Research-Gate: diagnostic finite theorem, exact construction and counterexamples

**4,704 of the 5,040 oriented relative wirings admitted a reusable swap.**
The same command exchanges positions 0 and 1 and fixes the other six,
regardless of the starting position. In those wirings the two agents
can implement any of the 40,320 permutations of the eight positions.
Either motor acting alone has eight possible transformations.

[Protocol](JOINT_TEST.md) and [compiler](joint.py) frozen at 2ccae7154.
[Simulator, replay and negative certificates](check_joint.py). The counts
are for the complete finite family. Reversing B duplicates a capability
case because inverse moves are legal. No extrapolation to larger rings.

## A three-move witness

A moves around 0 1 2 3 4 5 6 7. B moves around 0 3 5 7 1 2 4 6.
The two exchanged sensor records were 03131202 and 00112233.
The compiler returned aaB. Lowercase runs forward and uppercase backward.

| Start | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| A forward | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 0 |
| A forward | 2 | 3 | 4 | 5 | 6 | 7 | 0 | 1 |
| B backward | 1 | 0 | 2 | 3 | 4 | 5 | 6 | 7 |

The two global displacements cancel except on the requested pair.
For any successful word, move backward k steps on A, apply the word,
then move forward k steps. This swaps k and k+1. Adjacent swaps sort
any arrangement, so the kit applies to requests made after compilation.
The checker replays the word and inverse, all seven adjacent swaps and
one newly drawn composite per successful wiring on all eight inputs.
B also verifies the word in its own indexing. The swap words had 3 to 55
letters. Composite replay used at most 1,258. No shortest-word claim.

## What the observers supplied

Unlike [the previous transfer problem](consequences.md) these agents
share a physical carrier. They agree on a home position, turn-taking,
the task and the four-phase sensor law. Each controls one actuator.
The observers are roles in a simulation. We supplied the target and
the constructive algorithm. The simulator keeps the wiring private.
There is no deployment sensor, branching, reset or state-dependent stop.

Let p(j) be A's position for B position j, with p(0)=0. During one
revolution by B, A reads p(j) modulo four. During one by A, B reads
the inverse correspondence modulo four. They exchange the records.
Each record alone fits eight wirings. Combining them identifies 3,264
wirings uniquely. For an unresolved position the possibilities are i
and i+4. Pick an A shift k where the opposite tour's recorded phases
differ for i+k and i+4+k. Turn B by j, then A by k, read B's phase and
unwind. The answer selects the lift and resolves the paired position too.

If no such k exists, the two rotations preserve a common partition
into antipodal pairs. A swap of 0 and 1 alone violates this partition.
The compiler rejects all 48 such cases without pretending to identify p.
For all other cases the replay checks reconstruction against the hidden p.
All runs used 16 to 30 primitive calibration moves including unwinding,
two eight-symbol records and at most two additional phase readings.

**A separate information check.** Group all wirings by identical first
records and inspect whether each group has a unique feasibility verdict.
Each single channel leaves 640 wirings in mixed groups. The combined
record leaves 96. In 160 wirings *both* individual records were ambiguous
but their combination settled the question (48 possible, 112 impossible).
This is an exact information bound for the two tours, not a claim about
all possible solo sensing protocols.

## How the compiler avoids searching strings

Every blind solo command is a power of one cycle. Only identity has
fixed points. Giving either actor unlimited solo moves still cannot
produce the requested swap. Randomization cannot give an exact guarantee.

The joint compiler uses a stabilizer chain. To protect a position c,
find a path v(x) from c to every reachable x. For a move g from x to y,
execute v(x), then g, then the inverse of v(y). The resulting word fixes
c. These loops generate every word fixing c because inserting a path
and its inverse between successive letters cancels along a closed walk.
Inverses are available and the finite permutations have finite order.
Repeat at 7,6,...,2 while retaining the earlier fixed points. If 1 can
now reach 0, the corresponding word is exactly the desired exchange.
If any orbit is short of all remaining positions the group is not the
full permutation group. A single adjacent swap together with A would
generate that group, so refusal is sound.

## The obstruction that survives every possible word

The independent checker closes ordered tuples under the two forward
actions. Their powers include their inverses. An unreachable tuple
refutes universal control, regardless of the compiler or command budget.

| First incomplete tuple orbit | Reachable | Required | Wirings |
|---|---:|---:|---:|
| Pair | 8, 16, 32 or 48 | 56 | 176 |
| Quadruple | 336 | 1,680 | 160 |

In the second family every ordered triple is reachable. A subsequent
audit found exactly one possible fourth for each of the 336 triples
in the orbit of (0,1,2,3). Call this completion F. For each motor g,
the audit checked F(ga,gb,gc) = g F(a,b,c) for all triples, hence for
every composition. Fix those three images and the fourth is forced.
One example is B around 0 1 2 4 7 5 3 6. These 160 failures describe
an orbit property, distinct from the 160 information cases above.

## What this establishes

A central controller owning both motors and the same records can run
the same algorithm. A perfect wiring oracle cannot evade the negative
certificates. Cooperation pools complementary control and information.
No special advantage of two minds over one equally equipped mind follows.
The target, communication protocol and algorithm were human-directed.
No theory of autonomous goal invention, hardware restoration, speedup or
novel group theory follows. OpenCode Go DeepSeek Flash helped challenge
the proof. In particular, transitivity and an arbitrary swap alone would
not suffice. Adjacency on A matters.

The [late-question board result](../../../../_refactor/handoffs/KBQA-20261220215019.md)
motivated checking a fresh request after construction. Here the practical
next question is which extra physical move violates a surviving completion
law, and whether its effect suffices to unlock all positions.
