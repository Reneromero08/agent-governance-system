# When the Compass can choose its own points

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_grain.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering the unit of action and feeding the result back
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic finite synthesis, direct tie and exact obstruction

[Persistent goal](GROWTH_TEST.md) · [Frozen test](GRAIN_TEST.md) 22d91d3ae
· [Learner](grain.py) and [grader](audit_grain.py) 02825198d ·
[All trials](grain_stream.jsonl) · [Independent checks and post-score theory](grain_proof.py)

Run `python3 -B audit_grain.py check` with NumPy here to replay the
ledger byte for byte. Run `python3 -B grain_proof.py` for counts,
full-register replay, lift certificates, the failure witness and the
complete small census. Both passed. No later stage was added to the run.

**The learner recovered the eight pairs I chose by hand last time.**
It also found a different grouping on an old 64-state board. In the
fresh test it completed 19 of 24 boards. Flat search completed one.
Following dependencies directly gave the same partitions and programs
as the learner. No delivered control required a subsequent round of
feedback. The most useful surprise was a four-point obstruction in two
failed boards.

## What it learned

A calibration walk identifies switches that move along unknown independent
binary directions when their quadratic guards fire. Deployment has no
readings. One fixed sequence per direction must give the requested XOR
on every possible start, preserving all other coordinates. Composing
these sequences is sufficient for any XOR request. The length cap applies
per basis program. The fixed-direction learner ran first.

For a remaining direction the Compass starts by distinguishing only
the two values of the desired bit in the recovered basis. In every
one of 128 fresh requests, that view conflated starts where the same
switch fires and stays idle. For each state record its current color
and the successor colors under each switch and the specified goal.
Split on differences until stable. Including the goal makes it well
defined on the result. It adds no physical action to the planner.

After k rounds, two states agree exactly when every sequence of at
most k such operations ends with the same observed bit. The proof
follows by separating the first operation from the remaining sequence.
At stability this gives the coarsest predictive partition for this
choice of operations and bit. Equal colors become one point. The
learner discards operations acting trivially on these points, projects
the paid walk, and runs the [unchanged pattern planner](motifs.md).
I supplied the bit objective, refinement principle, model family,
planner, lift check and feedback rule. The learner chose the partitions,
retained actions, patterns, transports and programs. No masks, pairs,
board families or block boundaries were passed to it.

The old board numbered 12 in Kindling, 49 in Motifs and 28 here
went from 2 to 4 to 6 to 8 colors on two targets, and 2 to 4 to 8 on
the third. Its three new programs cost 70, 84 and 80 pulses. On
Kindling 33, Motifs 51, row 29 here, 64 states became 16 points.
The new programs cost 84, 114 and 116 pulses. Both boards passed
on every original state. These are retrospective results.

## Where it worked and what it cost

Each new board was selected for full reachability only. The generator
rejected 147 disconnected draws. The fresh stream deliberately included
20 modular boards and four unrestricted ones. This tests a mechanism
where separable structure may exist. It gives no population success rate.

| Fresh arm | Complete / 24 | Extra programs / 128 | Extra pulses | Transport expansions |
|---|---:|---:|---:|---:|
| Fixed directions | 0 | 0 | 0 | 0 |
| Flat patterns | 1 | 13 | 40,378 | 963,649 |
| Learned views | 19 | 105 | 48,100 | 554,447 |
| Direct dependencies | 19 | 105 | 48,100 | 554,447 |
| Direct dependencies and prescribed triples | 19 | 104 | 50,324 | 203,488 |
| Erase recipe memory between boards | 19 | 105 | 48,100 | 554,447 |

All 18 additional completions came on modular boards. Nine of ten
independent and nine of ten one-way boards passed. One of four open
boards passed in both live and flat. Thirty of 34 live views were
smaller than the original. The direct method follows every bit that
can affect a retained switch and repeats until closed. It needed 89,183
guard comparisons. The observer used 739,264 successor lookups.
The narrower views required repeated mining with 245,482 products
versus 196,608 flat. The planner charged search caps per view. A
single flat view shared one transport budget. No fresh attempt hit
that global expansion cap. Live logged 111 unsuccessful bounded
transport attempts, flat 222. These are search outcomes only.

The fresh deployment bill for one use of each issued program includes
8,591 fixed pulses across 40 programs. Calibration took 11,201 forward
pulses. Live validation added 56,691 forward pulses, all reversed,
for 135,784 total calibration and validation movements. The heaviest
board used 20,771 of 100,000 forward readings. All-start validation
separately applied 8,401,024 state transitions. Live generated pools
totaling 2,274,003 symbols across views, with 60,173 cached transport
symbols and eight abstract memory entries by the end. Erasing memory
increased fresh local composition tests from 4,095 to 77,625 without
changing the outputs.

Of nine historical misses, live, cold, direct and prescribed each
recovered two. Flat recovered zero. Live used 6,501 calibration reads,
5,544 fixed and 548 new validation pulses, all undone, and 776,227
expansions. Two expansion caps occurred on row 26. All other historical
live transport misses numbered 175. Rows 24–27 and 30–32 remain open.
The entire recorded run took 113.50 seconds wall, 113.44 CPU, peak
420,704 KiB including generation and checks. Combined CPU seconds for
live, flat, direct, prescribed and cold were 22.98, 29.25, 22.66, 14.21
and 23.23 respectively. Replay took 113.18 seconds wall. Timings are
observations on this machine.

Only fresh rows 2 and 15 had both a new live motion and an unmet
request to feed back. Row 15 derived the remaining direction
symbolically after two rounds. The bounded constructor could not
deliver the program. No child qualified for a single-parent deletion
test. The measured chain of necessary **feedback** links is zero.
The existing memory and feedback mechanisms have no demonstrated
coverage benefit here. Stop tuning them on this stream.

## The four-point wall

This analysis came after scoring. On rows 2 and 7 the learner exposed
an eight-point subsystem. A program acts simultaneously on all possible
starts. Color an ordered tuple by the set of tuples reachable from it
under those simultaneous moves. Since moves are reversible this color
is invariant along every program, regardless of length.

All 336 ordered triples of distinct points share a color. Every
assignment to three distinct starts with three distinct destinations
is feasible on this subsystem. The 1,680 ordered quadruples separate
into five colors of 336 each. In row 2, direction 5 asks for

    (0, 1, 2, 3) → (6, 7, 4, 5).

Those quadruples have different colors. Once 0, 1 and 2 go to 6, 7
and 4, point 3 is forced to 3. This forbids the requested program
at any length. The proof checks every original action on the eight
classes, including the ones discarded as identities. It gives a
witness for all six missing directions across those two rows.
Fresh 15, 22 and 23 remain unresolved by this proof.

The complete three-bit family has eight odd truth tables for each
switch on its other two bits, hence 512 labeled systems with a genuine
quadratic term at each switch. Exactly 360 are disconnected. Among the
152 connected ones, 144 generate all 40,320 permutations. The other
eight generate exactly 336 and admit **no nonzero XOR translation**.
They are precisely the cubes missing one edge along each axis with
all six missing-edge endpoints distinct. This classification is by
exhaustive enumeration. It does not extend the cube criterion to
arbitrary dimensions. The tuple obstruction transfers to any larger
system whose actions descend to and preserve that same coloring.

## Prediction can still miss damage

A sufficient lift certificate generalizes beyond switches. Join each
state to its successors under the retained moves and the desired
transformation. If each connected component contains at most one
representative of each color, then a successful abstract word is exact.
Its endpoint and the required endpoint have the same color and lie in
the same component. This check passed on every live view.

A separate 64-state example shows why stability alone is inadequate.
The observer ends at 32 colors. Two active switches have the same
projected effect. Appending them both to a valid 100-pulse word keeps
every projected prediction correct while corrupting 48 starts. Omitting
one redundant switch retains every projected move and restores the
component certificate. I constructed this example and the certificate.
Neither was part of the learner's search.

## Turning an obstruction into a question

For a finite family of permitted programs and a fixed goal, collect
the minimal sets of starts that no single permitted program handles
together. A one-time observation followed by a choice of program
suffices exactly when no observation class contains one of those sets.
Necessity follows by restriction. Conversely each class must have a
working program, since any failing finite class contains a minimal
failure. This also works for bounded words. With unrestricted sensors
the minimum number of outcomes is the chromatic number of this
hypergraph, with a singleton obstruction meaning no solution.

That suggests a next capability test. Can a learner extract conflicting
starts, generate the cheapest realizable question that separates them
and use the answer to construct a verified policy? Sensing changes
the resources of the task. Keep the original open-loop failures and
charge for any new channel, including restoration. No such reading was
used in this run.
