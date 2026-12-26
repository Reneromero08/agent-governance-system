# Teaching a Compass how to build an instrument

**One instruction learned on seven small rings worked on all 496 larger
test devices.** With the same number of probes, a student using the
shared rules and spending its first probe on orientation solved 272.
An independent solver given the algebra also solved all 496.

The evidence supports a narrow claim. A teacher can transmit a useful
search direction across sizes of this circuit. Learning it from a
teacher is optional. In a separate follow-up, the rotational symmetry of
the programs gave the same direction without any training examples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What the student learns to do

The [previous Compass](../instrument_invention/README.md) learned an
alternating sequence. This time it has to choose **when** to read a
hidden ring. A program is a row of marks. At each tick the student
presses read on a mark or a spare button on a blank, then presses advance.

The teacher tested every nonempty even pattern on seven eight-position
rings. From the results it chose one of 96 rules for generating and
searching a list of patterns. Two rules tied. The registered tie-break
selected [instruction 0001101](lesson.json). Start with one mark.
XOR each position with its left neighbor, wrapping around. Repeat.

```text
           ticks 01234567
supplied seed    #.......
      order 1    ##......
            2    #.#.....
            3    ####....
            4    #...#...
            5    ##..##..
            6    #.#.#.#.
            7    ########
```

Try the middle pattern. **If a preparation gives different readings
across repeated trials, move later in the list. If nothing changes,
move earlier.** Stop on a stable reading that splits every old
collision. In a [recorded 32-position example](results.json), orders
16, 8, 4 and 2 left the token unchanged. Order 1 gave the missing bit.
Other devices required each of the other 30 orders.

The learner knows the width, the clocked format and the instruction
language. It sees three anonymous buttons, ten repeatable preparations,
opaque tokens and one aggregate loan check. It calibrates the buttons
afresh. There are no shared preparation indices, names or token codes.
We supplied binary search and designed the hypothesis class knowing
the binary difference law. The teacher learned a choice within it.

## Registered measurements

The [predictions](PROTOCOL.md) were committed locally at 66dd7497.
The [teacher](train.py), [learners](learner.py), [simulator](ring.py)
and lesson were frozen at c1e45abd before the larger devices ran.
The simulation used eight cases per possible response rank, plus
independently sampled uniform nonconstant tables. Some short-period
tables occur more than once. Counts refer to devices.

| Policy | 16 balanced | 32 balanced | 16 uniform | 32 uniform |
|---|---:|---:|---:|---:|
| Taught | 120/120 | 248/248 | 64/64 | 64/64 |
| Same language, no message | 64/120 | 128/248 | 32/64 | 32/64 |
| No message, first probe for direction | 64/120 | 128/248 | 43/64 | 37/64 |
| Flip only the teacher's direction bit | 8/120 | 8/248 | 0/64 | 0/64 |
| Alternation then dense prefixes | 32/120 | 40/248 | 38/64 | 32/64 |
| Independent binomial solver | 120/120 | 248/248 | 64/64 | 64/64 |

The two no-message rows average credit exactly over ties for the most
distinct admissible patterns. The first also averages both orientations.
A method that guessed the correct direction from the outset could tie
the teacher. The active variant paid for its direction probe within
the same limit. No policy selected a false instrument. All abstained
on 31 matched sealed controls. Those controls sometimes changed the
token while keeping opposites together. The simulator recorded 57
distinct cached probes with that partial response across control devices.

| Per device | Mask trials | Logical readings | Button presses with undo |
|---|---:|---:|---:|
| Teacher, each of seven rings | 127 | 10,410 | 325,600 |
| Student, width 16 | 4 | 1,130 | 41,920 |
| Student, width 32 | 5 | 2,570 | 206,720 |

All methods paid for three calibration trials, every initial cursor
on ten rows per probe and padding to the common budget after selection.
Repeated responses can be cached across isolated policies. Teacher
training cost 72,870 readings in addition to recipient costs. There
is no claim of an overall speedup. The [replay](run.py) validates
frozen choices on all 16 states including six unseen ones. Across
training, cached evaluations and verification it checked 3,701,184
program trials and 34,076 sensor phase trials for exact restoration.

## Why a clean measurement exists

The old token reports all pairwise XORs of four data bits. It cannot
distinguish a state from its opposite. Advance adds the source bit s
to the cursor. Read toggles the target t by the current table entry.
Fill flips a separate bit. After one circuit, even counts of read and
fill return the fill bit and the cursor is back at its starting position.

When s is zero, every read sees the same entry and the toggles cancel.
When s is one, the net toggle at starting position r is the XOR of
f(r+i) over marked ticks i. For a stable split it must be one for all r.
The new pair then reads (t XOR s) XOR s = t. Combined with the original
token this distinguishes every state. The program runs backward after
sampling to return the data too. With advance controlled by the XOR of
two data bits, opposite states move identically and cannot be split.

Write S for the one-position shift and D = I + S over binary scalars.
The teacher's update constructs the coefficients of D to successive
powers. Squaring cancels cross terms, so for p a power of two,
D^p = I + S^p = 0. For every nonconstant f there is a unique h from
1 to p-1 where D^h f is constantly one. The last nonzero response must
be constant because its next difference is zero. All earlier responses
are variable and all later ones vanish. The rotation rank is h+1 since
successive differences through h are independent and span the same
space as shifts.

Every even mask has zero constant coefficient when expanded in D
by substituting S = I + D. Its first nonzero order j determines the
only height it can split. Above h all terms vanish. Below h, applying
another h-j differences leaves one, ruling out a constant response.
At j=h all higher terms vanish and the response is one.

A probe therefore settles at most one height with two possible
continuing outcomes. A depth-d decision tree covers at most 2^d-1
heights. The taught search meets this bound at 15 and 31 heights.
This is a worst-case bound for selecting a successfully tested mask
under the specified observations. Other interfaces could change it.

The [independent census](exhaustive.py) uses bit-parallel truth tables
over all starting cursors. At width 16 it checked 2,147,352,578 pairs
of mask and nonconstant response table. The taught rule solved all
65,534 tables. The best single fixed mask solved 32,768. At width 8
it solved all 254. The full width-32 population was not enumerated.

## Three follow-ups after seeing the results

**How much did teaching contribute?** Syntax alone leaves two maximal
generators, with lags one and three. Choosing the first and retaining
only the direction bit reproduces the teacher. An alternative we
designed afterward counts different rotations at the two ends of the
list and moves toward the more symmetric end on variation. The first
pattern has p different rotations and the last has one. This also
reproduces the exact instruction at both test widths. These are
[post hoc comparisons](followup.py), outside the prospective score.

**Where is the cube?** Include the initial mark and join two patterns
when one strictly contains the other with no intermediate pattern.
At order j the marked ticks i are exactly the binary subsets of j.
Indeed each set bit k of j contributes a factor (1 + S^(2^k)).
The earlier [graph decoders](../../geometry/blind_geometry/blind.py) both recovered
the 3-, 4- and 5-cubes at widths 8, 16 and 32. At width 16 the full
diagram has 16 vertices and 32 edges. Removing the supplied single
mark, which is illegal as a measurement, leaves 15 vertices and 28
edges. Both decoders reject that graph as a complete cube. Both
maximal generators already have this structure before teaching.
The geometry comes from the patterns and the chosen inclusion relation.

**Which widths work?** Among even widths, every nonconstant table
admits a stable split by a single mask exactly at powers of two.
For any other even width p = q*r with odd q greater than one, mark
only positions 0 and r in the response table. A split would require
opposite mask values at every pair of positions r apart. Going around
a cycle of odd length makes that impossible. The additional census
counted all nonconstant tables admitting no successful even mask.

| Width | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsolvable | 0 | 0 | 30 | 0 | 510 | 510 | 8,190 | 0 |

## Verification

[Lean](Teaching.lean) checks the cyclic difference threshold, the
single-level property in the difference basis, comparison search,
tree capacity, binary identities and the odd-cycle obstruction.
The mask translation, geometry and experimental scores are mathematical
arguments or computational checks outside the Lean kernel.
[FormalGen](verify.py) checks 12 theorem dependencies, a typed chain,
two evidence receipts and the reproducible numerical witnesses.
Use Python 3.11+, Lean 4.35.0 and managed disk scratch in this directory.

```sh
python3 -B -m unittest -v test_teaching
python3 -B run.py --check
python3 -B followup.py
lean Teaching.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Test transfer when a learner gets only a few random cursor settings
per preparation. A variable outcome can then look stable. Compare the
teacher's procedure with the symmetry rule before seeing the new data.

carrier: catalytic_tape
geometry: cyclic differences and the inclusion graph of binary patterns
tape-native loop: borrow, advance, sense, reverse, restore, verify and choose
repro: python3 -B verify.py
hardware dependency: none
