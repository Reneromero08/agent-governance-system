# Study 249. Learning the trigger without a list of rules

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm249.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated intervention audit on the same 76 numerical Picard levels
OFF-FRAME: detection and recovery from anonymous one-bit observations

**The Compass can reconstruct an arbitrary on/off trigger table in
12,282 replies at worst, provided one fixed change acts across rows.**
The interesting number is six. Of 62 calibration rows, only the two
thresholds immediately around each of three active settings are needed
to detect a change. We still have to try every one of 2,047 nonempty
spare patterns for a guarantee.

A shortcut confidently named the wrong rule 43 times. For example, it
reported that only pattern 44 activated the change. Pattern 556 did too.
They differ by one button. Asking for the entire table removes the need
to guess a family and keeps the same worst-case diagnosis cost.

![Six boundary checks and the two patterns](SWARM249.png)

## What was tested

We reused the 76 numerical Picard levels in [Study 248](SWARM248.md).
This is a retrospective, finite test of simulated interventions. We know
the archive. No new band or independent physical experiment is involved.

* **Reference.** Replay the 3,158 paid clean replies from [Study 247](REVISION247.md).
  Of 331 early rows, 62 start with a warning. On these rows the observer
  extracts the previously paid eight active settings including the free
  baseline. We charge the reference separately. Only fresh paid endpoints
  count as direct evidence after a possible change.
* **Inputs.** The sorted active addresses 4, 9, 11 are called A, B, C.
  Their bit values are 1, 2, 4. Eleven other buttons select a spare
  pattern H. A row returns one when a warning clears. The shape of
  the clean response is learned from the reference.
* **Assumption.** A single active button a, when pressed alone among
  active buttons, has the effect of a different active setting q if
  g(H) is on. All other requests keep their clean meaning. The same
  a, q, g and address binding apply on every row. Empty spares never
  activate g. Each raw row and mask reply costs one, including each bit
  of a batch. Simultaneous button presses are also counted.
* **Evidence.** Detect a change, name the replacement and trigger, then
  exhibit a measured 1 below a measured 0 in strict mask inclusion on
  each row that actually reverses. These are different objectives.
  Four of the 21 replacements at the full spare pattern changed some
  answers while producing no reversal anywhere on the calibration panel.

The [reader](reader249.py) gets paid replies. The [grader](swarm249.py)
checks the original trace hash, reconstructs all 14-bit requests, bills
each returned bit and verifies every witness against that record. It
also replays the 610 warning rows on the last 33 levels. They use six of
the seven early profiles. The 1,001,000 old late-row reversals are
predicted by the correctly identified laws. These are counts under the
same simulator, with no fresh direct evidence on those late rows.
Nominal and stress profile counts agree. The [score file](swarm249.json)
pins the inputs, restored tape digest, schedules and totals.

## Why six checks suffice, and why five cannot

Sort active settings by how many reference rows clear. Check that
each row goes from 0 to 1 just once and every adjacent boundary occurs.
The resulting order here is empty, A, B, AB, C, AC, BC, ABC. The seven
successive thresholds have 2, 27, 6, 11, 7, 7 and 2 rows. The reader
rejects a broken staircase or missing boundary.

At a fixed H, query each singleton once on the row type whose threshold
is its rank and once just above. For example, at C, one check
clears first at C, the other first at AC. **Any** weaker replacement
changes the first reply. Any stronger one changes the second. The colors
on the chart show all six checks. There are five distinct row types in
these six checks because two checks share a threshold.

For necessity, let each singleton move just one rank up or down and
let that move activate at just one nonempty H. Each of those six
alternatives changes exactly one class of requests, with a particular
singleton, threshold and H. All 6 times 2,047 classes are disjoint.
Until each class has been queried, one alternative has precisely the
clean transcript. Adaptivity cannot skip a class on that path. The
bound assumes zero false alarms and guaranteed detection. A naive
scan of 62 rows and three singletons at every pattern costs 380,742
replies, 31 times the exact minimum for diagnosis.

## Recovering an unknown trigger

The table reader receives no gate dictionary. It tests one direction
over all H at a time. In the first block with a change, **the positions
of the changed replies are exactly the truth table of g**. Nothing
about the number, adjacency or formula of those positions is required.
At one firing pattern it locates q by binary search on the ordered
threshold rows. The last block tests A becoming weaker. There the only
possible q is empty. Every earlier block leaves at least 2,047 unused
queries, easily covering the at most three comparisons for q. Clean or
a gate that never fires has no identifiable replacement.

This proves the 12,282 worst case for diagnosis for any stable,
nonempty activation set among the 2,047 patterns. The proof covers
arbitrary subsets. We did not enumerate the power set. The reader
stores and checks a finite table. It does not derive a short formula
or predict unseen spare patterns.

For a loss, compare bare a to a firing request. For a gain, look for
a firing request that stops firing when one spare is added. If no such
edge exists, the trigger is upward closed. Only adding an active button
could then expose a reversal. The reader checks for a failing active
pair and pays for both endpoints wherever a reversal exists. With
earlier blocks there is room for all repairs. The final block has just
two affected rows, one observed loss, and at most three missing
endpoints. This gives **12,285** for all direct evidence with this
reader. The extra three are an upper bound.

| Challenge | Cases | Result with the table reader |
|---|---:|---|
| Clean | 1 | No alarm |
| One spare, XOR or ordered pair from 248 | 3,696 | All named, 102,399 reversing rows documented |
| Exactly one nonempty pattern | 42,987 | All named, 1,221,816 reversing rows documented |
| Two neighboring nonempty patterns | 236,313 | All named, 6,715,368 reversing rows documented |

The last line runs every one of the 11,253 eligible edges in the
11-dimensional Boolean cube with every one of the 21 replacements.
These are exhaustive simulated combinations on shared data. Independent
scalar tests also check irregular dense and upward-closed tables.

## What the original 1,674-reply budget can buy

Study 248's combined team spends 27 replies and 195 button presses
per row. Here one budget means 62 such rows, 1,674 replies and 12,090
presses. Count stable single-pattern faults across the 21 replacements.
The first two rows below use fixed questions per row. Pooling uses the
clean calibration, reallocates calls across rows and permits follow-ups.

| Policy | Patterns detected per replacement | Detected out of 42,987 | Worst replies |
|---|---:|---:|---:|
| Repeat the same groups | 7 | 147 | 1,674 |
| Vary the groups by row | 13 to 361 | 3,603 | 1,674 |
| Pool, require every reversing row documented | 278 | 5,838 | 1,669 |
| Pool, diagnose and show a first reversal if present | 279 | 5,859 | 1,674 |

The last two lines assume the old gates or one exact activation.
Each still identifies all 3,696 old wirings. Finishing every direct
witness with 279 patterns can require 1,675 replies. A quiet partial
scan leaves every untested exact pattern open. In the first two lines
we count detection of a change anywhere. A given affected row still
sees only seven nonempty patterns.

**Row by row.** Assign the six flexible groups by affine permutations
of eleven spare labels. All 372 groups are different, every row retains
its old separation guarantee, and the press count stays fixed. If d
rows change for a replacement, at most 6d different flexible groups
plus the full pattern can catch it. This construction attains 6d+1
for every replacement. The two hardest rows together expose just
13 patterns. A particular pattern might never be covered.

**Pooled.** Take a window in a seeded circular permutation of the
2,047 patterns. Every rotation of length 278 and 279 was checked.
Each pattern occurs in exactly as many windows as the window length.
Every one of the 176 old gates has a distinct reply word, with at
least 44 activations even on the shortened final scan. One changed
position therefore refutes every old gate. Diagnosis is conditional
on the stated alternatives. With a uniform starting point independent
of a fixed fault, the 279 policy attains 279/2,047 detection probability
for each exact fault. No zero-false-alarm reader at that budget can
guarantee more in the worst case. On any clean path it can cover at
most 1,674 of the 12,282 disjoint one-step changes. Averaging over
paths leaves at least one change with probability at most that ratio.

**Cost of the last witness.** For n tested patterns, the dictionary
reader tests the first five directions in full. At the sixth, A to
empty, it reads n−4 patterns first. An old gate or an exact hit there
leaves room for repair. Otherwise it asks the final four until the
first change. The last mask has two strict subsets already measured,
one per copy of the lowest threshold. The penultimate mask has one.
This ordering suffices for a first raw reversal by 6n calls and both
rows by 6n+1. The scorer verifies the bill including all repairs.

The extra call is necessary for guaranteed identification plus every
raw witness over that window. At 6n the clean path spends exactly one
call on each mandatory class. Consider the last class visited. A
one-step loss or a nonfull one-step gain reverses on at least two
rows. The second changed reply in that class has never been observed.
For a full-pattern gain there might be no reversal, but moving up one
rank or two gives the same transcript on those mandatory classes.
Identification still needs another call.

## Where the shortcuts fail

* In the last block the dictionary shortcut assumes a lone hit rules
  out further hits. On the two-pattern challenge it rejected 236,270
  unfamiliar signatures and silently gave 43 wrong names. Each
  involves a skipped pattern among the last four. The table reader
  asks to the end of the block. Its worst-case diagnosis budget stays
  the same because the clean path already had to do that.
* Break stability by changing just one of rows 256 and 264 at one
  pattern for A to empty. Of 4,094 cases, 2,047 looked exactly clean.
  In the other 2,047 the required second witness failed, forcing
  revision. Sharing across rows is the leverage and the failure point.
  A useful next question is what redundancy can detect this drift
  without reading every duplicate.

## Complementary delegation and replay

Three fresh text-only OpenCode Go sessions used
`opencode-go/deepseek-v4.1-flash` through the delegate skill's
Complementary mode. No helpers, reuse, or route failures.
[Input and answer hashes](delegate249.json) record the worker roles.
No archive scores were supplied to them.

* Detection gave the clean-path covering argument. We specialized it
  to the measured thresholds. After seven common patterns have already
  tested clean on all rows, 2,040 patterns remain, costing exactly
  12,240 additional checks for guaranteed detection under the exact
  trigger assumption.
* Design supplied the affine construction. We verified all 110 affine
  images, all 660 flexible masks and each ordered pair on every row.
* Audit supplied two controls after an isolated anomaly. Add either
  of two distinct missing spares, or, with fewer than two missing,
  remove either of two present spares. Every old trigger active at the
  anomaly survives on at least one control. Two clean controls exclude
  all such old explanations. This checked out on all 123,904 activating
  gate and pattern combinations. We used full mask inclusion for direct
  reversals. The active-only interpretation would miss spare-only losses.

The coordinator built the graded reader, the circular schedules, the
arbitrary table recovery proof, the failure controls and the replay.
Use the Study 247 Python environment with managed disk-backed Scratch.
No model calls are required to reproduce the measurements.

~~~bash
bash ../compass_cpu.sh swarm249.py --check
bash ../compass_cpu.sh figure249.py --check
bash ../compass_cpu.sh -m unittest -q test_249 test_248 test_flash248 test_blind247 test_247 test_246 test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
~~~

carrier: catalytic_tape
geometry: adjacent response thresholds and spare subset inclusion
tape-native loop: replay the early borrowed tape, restore and verify the historical digest
repro: bash ../compass_cpu.sh swarm249.py --check
hardware dependency: none
