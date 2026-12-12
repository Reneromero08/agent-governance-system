# The Birth of a Distinction

**Can an observer learn a new way to ask a question, then use it to ask a
question it could not afford before?**

In this finite model, yes. The most revealing case came from a failure.
Two programs gave exactly the same reading on every state. Keeping the
shorter one let the observer make a further distinction within its budget.

```text
World 1015       Programs kept                       Classes   Test predictions
Full import      415   0415   300415                     8          84/140
Shorter allowed  415   0415     3415   03415           16         140/140
```

The six-move program `300415` uses the entire allowance. The four-move
`3415` agrees with it on all 32 states and all four starting values of the
borrowed cell. Putting a `0` in front of `3415` exposes the missing relation.
The observer made the replacement using just nine training rows.
It spent 10,471 credits on the repaired run. The original used 262,134
and still had only eight classes.

**What a measurement tells you now and what it lets you build next can
come apart.** That is the measurable question here for Generative Platonism.

## Run it

From `THOUGHT/LAB/`, use Python 3.10 or newer with the standard library.
The demo runs the original three-rotor experiment and the failure above.

```sh
python3 -B CAT_CAS/active/birth_of_a_distinction/run.py --demo
python3 -B -m unittest discover -v -s CAT_CAS/active/birth_of_a_distinction
python3 -B CAT_CAS/active/birth_of_a_distinction/run.py --check
```

The last command reruns both sweeps and requires a byte-for-byte match
with [results.json](results.json). Only `--write` replaces the saved record.
The [original protocol](PROTOCOL.md) and [follow-up design](FOLLOWUP.md)
separate the initial choices from the hypotheses prompted by the failures.

## A sensor that always starts at zero

Each rotor starts at +1 or -1 in units of pi/2. The sensor sees only the
cosine of A, so every preparation begins with the same zero. The observer
can press buttons, sense once, and undo every move. Each probe must give
the same answer starting with any of the four values of the borrowed cell D.

In the pilot, `U` adds D to A, `V` adds B to D and `u` subtracts D from A.
All arithmetic is modulo four. Read programs from left to right.

```text
           first rotor       borrowed cell
start          A                  D
U              A + D              D
V              A + D              D + B
u              A - B              D + B
sense          cos((A - B) * pi/2)          +1 if A = B, -1 otherwise
undo           A                  D
```

The observer found `UVu` by searching 155 candidates. It added that word
to its vocabulary and found `SUVu` in 42 more proposals. `S` swaps B and C.
Now the same experiment measures whether A equals C. Together the two
readings split the eight preparations into **one, then two, then four
classes**. Reversing all signs leaves every stable reading unchanged.
The hidden absolute orientation stays hidden.

After discovery froze, the evaluator used three labeled examples to learn
that B equals C when the two readings multiply to +1. It got **80/80**
on five other states with 16 independent pairs of dirty values each.
These are repeat checks on five states. Some are reflections of training
states. The larger sweeps hold out entire reflection pairs.

- Moving the swap to the end gives 4/8 correct on the full cube.
- Disconnecting the hidden port collapses the learned readings to one class.
- Every single program leaves A in the form `A + kB + lC + mD` modulo four.
  The other registers never depend on A. Checking all 64 coefficient triples
  covers even programs longer than the search limit. The best classifier
  of B=C from one dirty-independent reading gets 4/8.

## Can a discovery help make the next one?

Five rotors give 32 preparations and 16 reflection pairs. Each world has
anonymous button names and two randomized signed routes among four hidden
ports. Search sees one member of each of nine pairs. After search freezes,
the evaluator fits signed products of sensor readings to the ten possible
pairwise equality questions. A solve requires all 16 classes and 140/140
predictions on both members of the seven withheld pairs.

Worlds solved at each budget in the original 24 paired worlds follow.

| Search strategy | 4,096 | 16,384 | **65,536** | 262,144 | Median capped credits |
|---|---:|---:|---:|---:|---:|
| Flat enumeration | 0 | 0 | 0 | 0 | 262,144 |
| Extend random words of matched length | 0 | 0 | 0 | 1 | 262,144 |
| Extend only the first discovery | 0 | 0 | 16 | 24 | 44,409.5 |
| Extend each discovery | 0 | 1 | **24** | 24 | 27,733 |

At the primary budget recursive reuse gained eight solves over first-only
reuse, tied on 16 and lost none. At the largest budget both solved all 24.
In source world 0 the observer built `213 -> 0213 -> 00213 -> 000213`.
The four discoveries separated 2, 4, 5 and 9 training groups respectively.

In the **48 new source worlds** the same primary comparison was 48/48
versus 35/48. Giving first-only search the extra hint to extend only on the
left raised it to 40/48. That stronger competitor used fewer credits on
14 of the 48 worlds. All three solved all 48 at the largest budget.

## What should an observer take to a new world?

Each target has different routes and new examples. Only program text travels.
Both sides pay for the whole source search. Imports also pay to load and
retest the programs. The table reports solves at 65,536 target credits.
Totals use the 262,144 cap per run and include the source work on both sides.

In the first 24 transfers with button meanings preserved, importing the full
library cut the median target cost from 28,156.5 to 10,378.5. Two failures
put its total above starting fresh (1,412,277 versus 1,406,977). Allowing
shorter equivalent probes repaired both cases. That observation motivated
the following test on **48 new source-target pairs**.

| Knowledge carried over | Stable buttons, solved | Total credits | Remapped buttons, solved | Total credits |
|---|---:|---:|---:|---:|
| None | 48/48 | 2,568,981 | 48/48 | 2,551,639 |
| Full library | 44/48 | 2,706,679 | 42/48 | 3,730,971 |
| Full library, accept shorter equivalents | 48/48 | 1,707,481 | 48/48 | 2,548,994 |
| First program only | 48/48 | **1,685,269** | 48/48 | 2,537,967 |

Importing just the first program saved **34.4%** including source learning
when button meanings held. It was cheaper on 48/48 targets. After remapping
it was cheaper on only 1/48, with a slightly higher median target cost
(22,831.5 versus 22,644). The first program captures a reusable interaction.
Later programs also depend on the local routing.

## Evidence and limits

- [World](world.py) supplies a single reading and undoes each program by
  inverse moves. The saved bytes are used only for verification.
  All **3,313,531** trials restored the whole tape by byte comparison and
  SHA-256. The dirty cell changed during 2,645,211 of them.
- [Observer](observer.py) sees public buttons, row and replica indices, and
  scalar readings. [Evaluation](evaluation.py) alone uses truth labels after
  discovery. The choice of questions, available moves, search grammar and
  family of fitted rules are human design choices.
- [Runner](run.py) records the moves, meter, discoveries, source hashes and
  restoration receipt. [Tests](test_distinction.py) include a deliberately
  broken inverse, a forged observation and a tampered receipt.
- The 128 bytes bound retained program and reading data. Credits count
  proposed and stored bytes, expanded moves in both directions, sensor
  calls and restoration checks. Simulator memory, loop control, audit logs
  and post-search scoring are outside that model. Credits measure search
  cost within this family. They do not measure time or physical energy.
- The probe can intervene on the phase registers before projection. The
  [existing symmetry limit](../c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md)
  still applies to the scalar observation. This experiment uses the
  [relational carrier](../../primitives/p01_catalytic_tape/relational_carrier/PHASE3B_L0_L3_REVERIFY.md)
  idea in a small designed world. It establishes neither a complexity
  separation nor a claim about the physical universe or the Ruliad.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: reusable reversible measurements under a bounded observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-world search and transfer

## Next step

Can the observer rediscover which buttons implement a learned interaction
after a remapping, cheaply enough to beat learning from scratch? Give it the
source program and its pattern of responses. Charge for every attempt to
translate it. Keep routes and teaching rows paired with the fresh control.

carrier: catalytic_tape
geometry: signed phase rotors and a single borrowed cell
tape-native loop: translate a probe, sense, invert, verify, reuse or reject
repro: python3 -B run.py --check
hardware dependency: none
