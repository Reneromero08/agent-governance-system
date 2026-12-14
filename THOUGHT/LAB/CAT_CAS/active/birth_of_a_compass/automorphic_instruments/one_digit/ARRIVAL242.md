# Four delays remove the 15 extra samples

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh arrival242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 schedule arrivals and certify all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**The Compass can publish the correct island map after every arrival for
94 wave samples on the same 76 levels.** That matches the minimum for
a single final answer. The original spectral order costs 109. An order
that preserves the relative order of 72 levels attains 94. Preserving
73 or more costs at least 95.

![The exact minimum decreases from 109 to 94 with four moves](ARRIVAL242.png)

## The practical difference

Suppose levels 3 and 15 are present when 49 arrives. Level 3 is still
separate. A slight joint change to the two partially read waves could
connect them through 49. Ruling that out can cost four extra samples.
As soon as 50 arrives, the triple (3, 49, 50) connects 3 to the island.
Delaying 3 until just after 50 avoids the temporary question entirely.
The observer still answers at each arrival, including the arrival of 49.

Every answer covers **all levels admitted so far**. These schedules
change which levels are present at each deadline. If the application
requires the original 76 specific spectral prefixes, the minimum
remains 109. If it requires only the first 43 in order, the best total
is **98**. In that case levels 3 and 15 are already present. Whichever
of 49 and 50 arrives first forces the four extra samples. Moving
49, 50, 54 and 56 to the end in that order attains 98.

## Two ways to reach 94

**Live feedback.** Put the unseen IDs on a circle. Starting at ID 19,
walk forward. After each insertion, let s be the size of the component
containing the new arrival. Count the next unseen ID as one and admit
the s-th unseen ID, wrapping around if needed. A singleton takes the
next ID. This rule used 94 samples. The scheduler receives one integer
per step. It sees no unseen wave values, contrast order, gas answers,
witness pairs or group identities.

The choice of rule, start and direction was exploratory on these same
data. Only **one of the 152** starts and directions for this rule attained
94. The median was 104 and the range was 94 to 115. Seven of 2,736
fixed modular walks also attained 94, all with stride 59 modulo 76.
Their median across the full sweep was 105. These controls show that
feedback was unnecessary for reaching the optimum here. They give no
reliable way to choose a winning start on an unknown pool.

**Retrospective schedule.** A move takes one ID out of the spectral
list and inserts it anywhere else. The other IDs keep their relative
order. The table adds one delay per row. The last row gives all four
delays together. Each delayed ID is inserted immediately after its
specified ID. No measurement of a delayed level is allowed until it
is admitted.

| Moves allowed | Additional delay, zero-based IDs | Minimum samples | Extra over the final map |
|---:|---|---:|---:|
| 0 | Spectral order | 109 | 15 |
| 1 | 6 after 62 | 104 | 10 |
| 2 | 54 after 74 | 99 | 5 |
| 3 | 3 after 50 | 95 | 1 |
| 4 | 56 after 67 | 94 | 0 |

Both runs can be executed separately. The cost is the number of scalar
site queries **per execution**. The search for a good rule and the
construction of the certificate used repeated archive replays. They
are excluded from that cost. Neither run constitutes a held-out forecast.

## Why three moves cannot do it

The [final bound](GAP242.md) applies to every ordering. It requires
one observation per level plus 18 additional samples across five
disjoint pairs. Four more pairs, disjoint from those five, can force
extra readings at particular deadlines. The [checker](check_arrival242.py)
reuses the [integer witnesses](gap_witness242.json) to prove when the
extra charges are unavoidable, even if all other arrivals change order.

| All present | All still absent | Pair charged | Extra | Site layouts checked |
|---|---|---|---:|---:|
| 3, 15, 49 | 50 | 3, 15 | 4 | 56 |
| 3, 15, 50 | 49 | 3, 15 | 4 | 56 |
| 6, 31, 49 | 50, 62 | 6, 49 | 5 | 28 |
| 18, 41, 54 | 74, 75 | 41, 54 | 5 | 28 |
| 9, 56, 58 | 67 | 9, 56 | 1 | 16 |

A row applies if any prefix meets its conditions. Charge each pair
once. For each of the **184 event and site-layout checks**, two
admissible inputs agree on every queried value one sample short of
the pair's required cost. One input connects the pair using just the
three present IDs. The other keeps them separate even when every
optional ID is present. Adding levels can only add connections. The
two answers therefore differ for every in-between prefix. Any adaptive
observer receiving identical replies will choose the same arrivals
and give the same answer up to that deadline. To be correct on both
inputs it must spend more on that pair.

The overlapping conditions split into three disjoint sets of 7, 5 and
4 IDs. The checker tries all **5,040 + 120 + 24 = 5,184** local orders.
The seven-ID set costs at least nine extra samples with no moves, four
with one move and zero with two. The other two sets can each remove
their five or one extra samples with one move.

For any global order, delete the fewest IDs needed to leave an increasing
subsequence. The deletions within each set must also leave an increasing
subsequence there. Since the sets are disjoint, the sum of their local
move minima cannot exceed the global move budget. Combining the local
bounds yields the five lower bounds in the table. The measured schedules
meet all five. Avoiding a listed event alone need not make a schedule
optimal. It can create other difficult prefixes.

## Evidence and limits

The [scheduler](arrival242.py) wraps the unchanged [streaming reader](stream242.py).
It seals the orders, returned components and query traces before opening
the reference answers. Across 2,894 replays it compared 219,944 maps
with the signed archived triples, folded to levels. For the five move
budgets, the fixed first 43 and all eight optimal feedback or modular
walks, the checker also rebuilt both the guaranteed and possible
partitions from integer bounds after each arrival. All 1,064 of those
maps agreed with each other and the exact archived projection.

Each final map had the same **10 islands and 13 isolates**. A separate
gas replay on that common output reproduced all 30 warnings, repair
choices and 14 actual ambiguities at 1,356 gas scalars in each of
nominal and stress conditions. Gas validation is for the final map.
The live observer spends no gas queries to choose an arrival.

The model remains the [Study 242 sensor](LAZY242.md) with independently
variable calibrated rows, relative residual at most 0.0016, four signed
sites rounded in units of 0.00001 and the original [wide screen](HOP242.md).
The roles of the 43 earlier and 33 Study 242 levels stay fixed even
when their order changes. These are finite certificates for this
numerical archive. The alternative packets need not be realizable as
different Picard eigenforms. No new bands or independent forms were used.

## Replay

Use the [Study 242 environment](SPATIAL242.md) in this directory.
The first two commands each run just one schedule. The full check
rebuilds the [ledger](arrival242.json) and audits the schedules.

~~~bash
bash ../compass_cpu.sh arrival242.py --feedback 19 1
bash ../compass_cpu.sh arrival242.py --delay 4
bash ../compass_cpu.sh arrival242.py --check
bash ../compass_cpu.sh -m unittest -q test_arrival242 test_gap242 test_lazy242
bash ../compass_cpu.sh figure_arrival242.py --check
~~~

carrier: catalytic_tape
geometry: arrival order of the triples that make partial wave readings ambiguous
tape-native loop: mark available levels on the borrowed role column, extract each answer and restore the bytes
repro: bash ../compass_cpu.sh arrival242.py --check
hardware dependency: none
