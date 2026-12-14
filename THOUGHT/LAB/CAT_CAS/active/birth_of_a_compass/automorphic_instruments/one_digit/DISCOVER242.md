# Can the Compass learn which message could tie?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**Yes, within a supplied measurement model.** The Compass saw two
assignments that produced the same message in Study 241. It recovered
the entire equality relation for this instrument, then generated three
different upper bounds on the wave spread. The grader supplied the
interpretations after those expressions were saved. Only one of the
three bounds applies to the message that was actually sent.

Take archived rows **28, 32 and 130**. The same readings admit three
assignments. In the recorder's permutation numbering, assignments 2 and
5 produce one message. Assignment 3 produces a different, unique
message. The sender used 3. A buyer asking whether *any* reply could
tie must raise a warning. A decoder who received the sender's reply
can resolve it immediately. There were 18 signed supports with both
kinds of sender among 66 gas candidates in each replay. No rule given
only such a support can tell which kind of reply was sent in every
compatible world.

![Three wave regions and two kinds of constructed counterexample](DISCOVER242.png)

## What the learner received

The three lists contain prime contrasts x and y above norms 5 and 13
and a mixed reading z near y + cx. A link (p,u) sends x to y by p
and y to z by u. Each map permutes three rows. The pilot order means u.
The [instrument](BUY241.md) transmits u and an order parity bit.
The [learner](rivals242.py) has no encoder, numeric radii, thresholds,
spectral rows or access to outcome files.

* The [extractor](teach242.py) took the first two members of the first
  colliding message in the earliest nominal mixed warning, Study 241
  index 4000. It passed only ((0,0),(3,0)). It discarded the message
  label and the sender. Neither signed copy of a later triple was used.
* I supplied independent relabeling of the three lists, applied consistently
  to both alternatives, and the hypothesis that this orbit describes
  the collision relation. Its 36 unordered pairs form 12 groups of three.
  The [model](rival_model242.json) was committed at 6f075547a before
  scoring. The work is retrospective. The investigators knew the problems
  and earlier bounds. This is a test of a particular inference method.
* I also supplied the interval model, the role of a possible true
  assignment and the objective of bounding the largest wave gap. The
  learner can use identity for that role by relabeling. It enumerates
  every way the two rivals can relate to it. No measured sender or
  gas reply enters the wave screen.

The independent [grader](proof_rivals242.py) compared all 630 unordered
pairs to the original encoder, including 594 unequal pairs. All agreed.
Any one of the 36 positive pairs generates the same orbit, including
each of the 28 saved adversarial examples. Without relabeling only the
example itself is known. A single positive example cannot prove
completeness. Dropping the parity bit preserves that example and admits
54 more collisions. In 36 of the resulting 90 cases the graph even
leaves the spread unbounded. Encoder verification matters.

## How the three bounds appeared

A graph edge limits the absolute difference of two values. Each rival
and the reference assignment has its own clean scalar per row. Connect
it to its x report at cost h and its inferred packet (z - y)/c at cost b.
Shared readings give shared nodes. Only the reference connects to the
wave estimates at cost e. Paths add their edge costs. The learner keeps
all incomparable triples of counts of e, h and b, then takes the shortest
path per wave pair and the largest resulting distance. It groups equal
symbolic expressions before assigning any names.

Write D = 2(e+h+b). At h = 0.01415, b = 0.00985024765684... and
e = 0.006 the expressions give the following results. The table counts
*questions* on 471,460 signed triples involving the last 33 of 76 levels.
They are nested. A surviving candidate may still be clear.

| Question | Maximum spread | Spread only | All pairwise constraints |
|---|---:|---:|---:|
| Could the sent message tie? | D = 0.060000495314 | 122 | 122 |
| Could either parity tie at the true pilot order? | D + 2 min(h,b) = 0.079700990627 | 230 | 198 |
| Could any message tie at any pilot order? | D + 2h = 0.088300495314 | 312 | 312 |

At the level of **pairs of rivals**, the three profiles separate
108 same-message cases, 108 other-parity cases with the true u, and
1,080 cases with a different u over all 36 choices of the true link.
Two rivals can both differ from the sender while still having the
sender's message. A classification by membership of the sender in the
pair would fail. The second distance solver eliminates the rival
scalars first. All 7,776 comparisons agreed over six radius settings.
Replacing the reference links with direct wave-to-x bounds e+h left
only the widest profile in this graph.

For the middle case a shared packet and a shared x report give two
different paths. Taking the cheaper path explains the minimum. Two
of the three wave pairs still have to meet D. After sorting the three
estimates, both adjacent gaps must be at most D. This removes 32 more
triples. The [earlier two-gap result](BUY241.md) and the
[integer proof](ParityWindow.lean) already have this geometry for clean
centers in the fixed-order interval model. Adding the two wave errors
gives the necessary bounds here. The contribution of this replay is
recovering the distinction mechanically and testing where it applies.
There is no new Lean proof or optimality claim for the full sensor.

## Three tests with different evidence

1. **Recorded gas.** The [replay](discover242.py) recomputed the original
   gas shortlist, derived the risky senders from each anonymous support,
   then opened the sender. It matched all 66 decisions in each of the nominal
   and stress runs. Of 30 warnings, 14 involved the sent message. That is
   15 and 7 conjugate pairs respectively. The wave screen kept all 14,
   including (30,98,100) and (31,99,101), the two misses of the point
   approximation. It kept 108 other candidates for that question.
2. **Saved adversaries.** All 28 constructed warnings outside the
   sent-message rule fell in the fixed-order region. The replay verified
   the rival polygons and checked the full supports for other ties. None
   tied on the actual message. These are 14 reflected pairs.
3. **Attempt to replace the widest rule.** The [challenge](contrast_cases242.py)
   tried a symmetric scalar construction on the 82 triples between the
   two larger *spread* limits. Four worked, forming two reflected pairs.
   On rows 150, 36 and 38 in contrast order the measured estimates are
   1.879666476, 1.917819464 and 1.961590062. Their spread is **0.081923586**.
   The constructed clean x values move by at most 0.002961793. Swapping
   the outer pilots admits two links with one common message. The actual
   link is unique for its message. This defeats a blanket 0.079701 limit.

The third test fixes the saved wave estimates only. I chose synthetic
clean values, y values and reports subject to the independent scalar
allowances. They need not match the cosine boxes or arise from a real
wave. The test shows what a reader with only those allowances cannot
exclude. It says nothing about the other 78 constructions or a minimum
of 312. The unchanged [Study 242 protocol](SPATIAL_PLAN242.md) still
requires the all-message test. No new spectral positions, measurements
or astronomical observations entered this replay.

## Reproduce

Use the existing Study 242 environment with disk-backed managed Scratch.
[Discovery ledger](discover242.json) and [challenge ledger](contrast_cases242.json)
include exact integer scales and input hashes.

~~~bash
bash ../compass_cpu.sh discover242.py --check
bash ../compass_cpu.sh contrast_cases242.py --check
bash ../compass_cpu.sh figure_discover242.py --check
bash ../compass_cpu.sh -m unittest -q test_discover242 test_mera242 test_242 test_band_audit242
~~~

carrier: catalytic_tape
geometry: common reports and additive bounds on differences of wave estimates
tape-native loop: borrow support bits, mark all rival senders, extract the vulnerable set, restore and verify the original bytes
repro: bash ../compass_cpu.sh discover242.py --check
hardware dependency: none
