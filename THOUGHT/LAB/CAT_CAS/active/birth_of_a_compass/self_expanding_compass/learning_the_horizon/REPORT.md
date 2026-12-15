# Which gaps actually change the answer?

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

The [instrument](identify51.py) in freeze `d684a2cd9` learned which
inputs drive each output by changing groups of inputs together. On
the original reversible four-port instrument it identified **384/384**
routes with **three** input vectors each. The older calibration used
four. A hand-coded binary scheme tied it on every tested interface.
Reader 50 and its neural weights remain unchanged.

## Why this matters for the next purchase

Take a large clock with some unobserved cells. Run its own forecast
twice, first filling all unknowns with minus and then with plus. If
each output copies one input with fixed polarity, the outputs that
change are exactly the unresolved outputs. This works even if we
do not know the wiring. To find which cells to buy, the Compass
then needs to localize those dependencies. It generates splits to
minimize pairs of sources that still look identical. Replies assign
each output to a subgroup and it continues on the occupied groups.
We supplied the model class, cost, splitting procedure and simulator.
The source and polarity maps come from its questions.

We reconstructed all 263 clocks promoted on the [previous bank](../challenging_consensus/REPORT.md).
The Compass made 2,396 synthetic queries and spent 4,553,174 modeled
operations on the diagnostic including folding the evidence.
At promotion, **19,533 of 44,033** gaps could affect the next 128
jobs. The remaining 24,500 were irrelevant *under the selected law*.
204 clocks had such gaps. They could still help falsify the law.
These counts concern cells, not purchases or units of wall time.

| Earlier retrospective repairs | All | New widths | Exposed width |
| --- | ---: | ---: | ---: |
| Every completion gives the same horizon | 4 | 3 | 1 |
| A missed cell can reverse a future sign | 33 | 21 | 12 |

The four newly released horizons all verified, with no changed
purchases, after the same 32-tick audit. Bags 28 and 32 on triple
width, 34 outside and 59 beyond still had 1, 2, 1 and 1 holes.
The clock itself remained incomplete. In the other 33 cases,
the shorter clock happened to be right on this bank. We exhibited
an alternative fitting every measurement and disagreeing in the
requested horizon for each one. The two groups partition the exact
37 earlier repairs by case identity. This was a retrospective
analysis of previously graded data. It leaves the earlier score
unchanged.

## Transfer and limits

| Full calibration of 384 routes | Vectors | Sensor trials | Tape moves |
| --- | ---: | ---: | ---: |
| Original one-minus queries | 1,536 | 24,576 | 245,760 |
| Learned map via split questions | 1,152 | 18,432 | 184,320 |
| Fixed binary code | 1,152 | 18,432 | 184,320 |

The comparison covers a route measurement. It excludes choosing
routes, recovering hidden translations and the common input reading.
The same sensor checked all four initial dirty phases per port,
including disturbance and identical pre/post byte hashes.
Every method predicted all 6,144 route actions. The split procedure
charged 37,248 abstract operations for its inference. Baseline CPU
costs are not equalized. There is no runtime speed claim.

A first vector leaves 24 possible routes. If the next changes m
inputs the responses tell which outputs saw those changes, leaving
m! times (4-m)! possibilities. Every reachable leaf of every ordered
pair has 4, 6 or 24 survivors. An adaptive second question still
leaves zero singleton histories. A balanced pair has 96 transcripts.
The third resolves all 384. This proves optimality in the full
vector query model. A fixed code already achieves the same limit.

All 88 fresh synthetic maps with repeated signed inputs were exact.
Each 16,384-input map took 15 calls, tied with fixed binary and
compared to 16,385 analytic calls for a baseline and individual
flips. Each required 247,680 sign symbols in transit. At this width
the eight split runs cost 5,248,525 modeled inference operations.
An explicit clock formula can bypass discovery entirely. The
transfer is across two interfaces sharing the same structure.

A product of three signs imitated the fourth port through all
chosen probes and a global flip. It failed on 8 of 16 vectors.
A single exception also escaped. A constant passed the original
calibration but failed the global flip. Two simulated completions
have a guarantee only within the stated class. A parity of two
unknown signs can agree at both extremes and differ in between.

## Reproduction

Run `python -B run51.py check` in the Lab Python environment.
It recovers the old EIGEN_BUDDY lineage, replays prediction and
grade in separate processes and checks byte identity of both
restored .holo records. `python -B verify51.py` verifies the [Lean
statements](Critical.lean) through FormalGen, rejects four statement
mutations and checks a separate adaptive decision tree. It covers
19,680 partial clocks, 22,628 adverse rivals, 800 signed maps and
47,904 partial assignments. The Lean theorem concerns fixed signed
maps, not the Python implementation or truth of a clock. The proof,
brute checks, archive loading, grading and full replay are separate
from the modeled cost. The coordinator reviewed and adapted OpenCode
Go DeepSeek Flash implementations of quotient rivals, the fixed
decoder and the two-query control. Testing corrected a proposed fold
that contradicted a fixed sign. No new neural channel was required.

Can a buyer use this map *before* spending its observations, and
keep enough checks to detect when the whole map is wrong?

carrier: catalytic_tape
geometry: exact dependencies within a family of signed coordinate maps
tape-native loop: perturb, read, undo and compare the restored byte streams
repro: python -B run51.py check
hardware dependency: none
