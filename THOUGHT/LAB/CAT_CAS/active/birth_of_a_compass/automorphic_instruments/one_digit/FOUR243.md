# Study 243. Two distant swaps can hide each other

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back

**The old islands still tell us where labels can move. The recorder
determines which movements can hide one another.** On four packets the
Compass recovered a rule that couples two distant pairs. It kept 38,982
of 19,250,495 signed quartets for the sender check and caught all 4,677
actual ties. Looking for a close triple anywhere in the quartet would
have missed 2,385, or 51.0%.

![Two distant swaps and the four assignments that fit the readings](FOUR243.png)

## One case you can work out by hand

Take level IDs **12 and 23** in island 1, and **44 and 46** in island 9.
The islands are numbered in ascending contrast order, skipping the
singletons in [Study 242](HOP242.md). These are signed rows 24, 46, 88
and 92. The two closest members of different pairs are 1.974230973
apart, over 22 times the widest local cutoff. The gaps inside the pairs
are just 0.018856600 and 0.017824325.

The gas intervals admit exactly four assignments. All four agree on
which second contrast goes with each pilot. The recorder also sends
one bit for whether the first contrast labels reached their positions
by an even or odd number of swaps.

| Island 1 | Island 9 | Parity | Reply |
|---|---|---|---|
| Keep | Keep | Even | Original |
| Swap | Keep | Odd | Changed |
| Keep | Swap | Odd | Changed |
| Swap | Swap | Even | Original |

Neither swap alone could explain the reply. Together they explain it
just as well as the original. Each label stays inside its own island.
The single parity bit is shared across islands. This distinction is the
reason a local search needs a step that combines possibilities.

The [example](witness243.json) has the largest separation among the
predeclared strong sent-message cases. Both pairs must move, occupy
different nonsingleton islands, use four distinct levels and be farther
apart in absolute contrast than the widest component diameter. Even the
wide triple screen must fail. There were **1,896** such signed cases
in each replay, with identical membership. They reduce to **948**
after identifying the two global signs and **474** different sets of
level IDs after dropping all signs, across **28** pairs of islands.

## What the Compass learned

The [protocol](PLAN243.md), [calibration transcript](trained243.json)
and [wave candidate hashes](forecast243.json) were committed at
`779e66375` before the four-row gas grader was built. The new task
was held back. The 76 numerical Picard levels, contrast calibration
and underlying measurements were already familiar. No new band was
generated. We anticipated a two-pair obstruction before this run.

* The [adapter](train243.py) extends probe 7 to four rows. For the
  scorer, p sends the x ranks to y and u sends y to the mixed pilot z.
  The recorder reports u and the parity of the composition u after p.
  The x and y readings are prime contrasts at norms 5 and 13. The
  pilot measures a combination of them.
* The [isolated reader](reader243.py) gets 24 abstract matchings of 12
  scrambled IDs and can ask whether two proposed assignments would
  produce equal replies. All 48 cross-list co-occurrences appear in
  this calibration sample. These are synthetic instrument queries.
  Their availability is stronger than passive observation of waves.
* The matching prior gives one member of each source per cell, stable
  anonymous IDs and all legal matchings. The learner assumes exchange
  of any two IDs preserving legality also preserves message equality.
  It never receives the source roles, the parity rule, the four-row
  collision types or gas outcomes. The separate forecasting step has
  the earlier interval model and error allowances.

There was one partition into three lists of four. The 18 allowed
individual exchanges act on 576 assignments. Their 165,600 unordered
pairs fall in 42 orbits. Closing unions of orbits under transitivity
gave 23 candidate equality rules. The reader chose the most balanced
comparison each time. Its five answers reduced the possibilities
through **23, 10, 7, 3, 2, 1**. The result matched every comparison,
including all 165,595 outside calibration. The 48 message classes have
12 assignments each.

### Symmetry and the price of learning

The [symmetry audit](symmetry243.json) tests all six ways to permute the
lists after accounting for within-list permutations. Atoms in the same
list are exactly those that cannot occur together. Every legal atom
renaming must therefore permute whole lists. Of 82,944 legal renamings,
13,824 keep the lists in place. Another 13,824 exchange y and the pilot
while preserving which messages are equal. The group has **27,648**
members, with structure $(S_4)^3 \rtimes C_2$. The equality relation
distinguishes the x list. Exchanging the other two does not make their
physical readings interchangeable.

| Comparisons within the indicated model | [Three packets](SYMMETRY242.md) | Four packets |
|---|---:|---:|
| Number of candidate rules | 13 | 23 |
| Shortest certificate for this symmetry group | 2 | 2 |
| Shortest certificate for this entire rule | 3 | 3 |
| Best worst-case adaptive identification depth | 5 | 6 |

The [search](symmetry243.py) tries query sets by the competing rules
they eliminate. A decision tree of depth five cannot separate all 23
rules with the available questions. The reader's greedy strategy takes
six for two of the rules and at most five for the other 21. Three fresh
anonymous scramblings also recovered the correct equality relation.
A control that reports the destination of a privileged x slot breaks
the exchange assumption, as the [tests](test_243.py) demonstrate.

## How a wave forecast reaches both islands

Within one reply class the relative permutation of x labels is even.
Of the 11 alternatives to a fixed assignment, eight rotate three labels
and leave a fourth alone. Three exchange two disjoint pairs. These are
the two nonidentity cycle types in $A_4$. The reader inferred the ties
first. [Interval paths](forecast243.py) determined the shapes by
connecting rival x values to their shared reports and packets. All
3,168 equal assignment pairs were checked after freezing.

Let e be the wave allowance 0.006, h the x report radius 0.01415,
and b the y and pilot radii added together and divided by the positive
pilot slope. The path between wave estimates associated with a shared
packet costs at most $2(e+h+b)$ for a sender and a rival. Allowing the
true association to be separate from both rivals adds another $2h$.
Every pair in a rotating triple shares an edge. Two disjoint swaps
give two separate edges with no path between them.

| Frozen target | Local diameter | Close triple and free fourth | Two close pairs | Both | Union |
|---|---:|---:|---:|---:|---:|
| Any possible reply | 0.088300495314 | 51,412 | 48,161 | 1,146 | 98,427 |
| Reply actually sent | 0.060000495314 | 19,888 | 19,392 | 298 | 38,982 |

Diameters are rounded here. The implementation compares integer products.
These are necessary screens. A candidate may still be clear. The
empirical residual assumption of the [wave estimator](mera242.py)
remains in force. The largest discrepancy against the archived x
reference intervals was 0.001265881581.

The [walker](compass_hop.py) orders the 76 values on the borrowed
608-byte tape. The route expands the signs, saves local pieces, joins
disjoint pieces anywhere on the line and verifies restoration with
SHA-256. It uses all 304 saved amplitude samples and auxiliary tables.
The wide route stores 338 pairs and 404 triples. The narrow one stores
214 and 152. An old-only piece stays eligible when another piece brings
a later level. The earlier three-row island boundaries guide traversal
but cannot veto the new joins. This run does not optimize the number
of amplitude samples or prove a memory advantage.

## What the held-back gas replay found

Both orientations of each level are present. A quartet contains four
different signed rows and at least one from the 33 levels introduced
in Study 242. This gives 19,250,495 quartets, of which 18,553,040 use
four different physical levels. The counts overlap in their underlying
measurements. Stress is a deterministic repeat on those same levels.

A **warning** means some possible reply has two feasible assignments.
An **actual tie** means the particular reply sent has two or more.
A row in the table counts a quartet once even if it admits several
colliding assignments. The triple control gets the widest window and
any fourth row, even for the sender question.

| Gas replay | Quartets with a tie | Four distinct levels | Missed by triple control | Missed by frozen route |
|---|---:|---:|---:|---:|
| Nominal warnings | 7,423 | 7,252 | 2,479 | 0 |
| Nominal actual ties | 4,677 | 4,558 | 2,385 | 0 |
| Stress warnings | 7,558 | 7,386 | 2,632 | 0 |
| Stress actual ties | 4,830 | 4,710 | 2,538 | 0 |

The [grader](gas243.py) scans the full population independently of
the wave predictions. Two x reports assigned the same y and pilot
must each meet an interval of width at most $2b$. Testing the six
possible edges against the recorder leaves 24,047 quartets per replay.
This count comes from access to the measured gas. The wave screen
runs before access to those readings.

One solver shuffles away associations by independently ordering the
columns. It searches feasible matchings with a common sign and a
bijection to the paired reference readings. A second solver projects
the interval constraints in source order and uses Hall's matching test.
They agreed on every feasible assignment and collision, with zero
missed types in either frozen screen. See the [scores](grade243.json).

## Can we skip the full assignment search?

**Follow-up after grading.** The first [shortcut](witness243.py) knows
the source rows. It tests 174 local gas pairs and 86 triples, using
only each piece's own readings and the positive orientation. It joins
two disjoint swaps or extends a rotating triple with any fourth row.

| Replay | Swappable pairs | Rotating triples | Actual ties reconstructed | All warnings reconstructed |
|---|---:|---:|---:|---:|
| Nominal | 76 | 16 | 4,677 / 4,677 | 7,397 / 7,423 |
| Stress | 78 | 16 | 4,830 / 4,830 | 7,554 / 7,558 |

The pair and triple columns refer to the sender. Their exact success
is an archive result. The shortcut cannot certify that every possible
reply is clear. For example, in signed rows **2, 14, 38, 130** the x
rotation involves rows 2, 38 and 130. The apparently stationary
row 14 supplies a y reading to row 38. Checking only the three moving
rows loses this warning. Across every witness for each of the 26
missed nominal warnings, 22 quartets require a y crossing and four
require a pilot crossing. The four stress misses require pilot crossings.

The [revised decoder](join243.py) asks which anonymous (y, pilot)
packets can serve both ends of each proposed movement. It keeps
packet identities until all movements fit together, checks that each
reading is used once, and checks a consistent matching of paired
readings in each alternative. It needs no full list of feasible worlds.
It still checks quartets and uses the gas shortlist. The [replay](join243.json)
matched the complete signed quartet and type hashes for all four rows
of the scoring table. This is an explanatory check developed after
the frozen run. Its speed and transfer to a different archive remain open.

## Reproduction

From this directory use the disk-backed Lab Scratch environment and the
same Python dependencies as Study 242, including python-flint and Cairo.
The wrapper limits each job to one numerical thread at reduced priority.

```bash
set -e
for step in train forecast symmetry grade witness join figure
do
    bash ../compass_cpu.sh "${step}243.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
```

carrier: catalytic_tape
geometry: a three-cycle or two disjoint swaps under one parity constraint
tape-native loop: borrow the wave tape, order the records, join local pieces, restore and verify its hash
repro: bash ../compass_cpu.sh grade243.py --check
hardware dependency: none
