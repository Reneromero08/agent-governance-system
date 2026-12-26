# Which missing link is worth buying?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset

The Compass can use a measurement on **the far side of a loop** to
decide where to look between two hits. In one exact example the two
directions around the loop remain equally likely. Every possible
alignment still has positive probability. The useful change is in
the odds of finding a particular position.

This is a finite decision problem. The [previous study](../hidden_order/README.md)
recovered two eleven-cycles from two-tick predictions. They admit
22 ways of taking one-tick steps. This study **supplies a new
instrument** that tests whether any A and B positions are one step
apart, with a 10% chance of flipping the answer. No true link is
given for free. Each extra test or reading costs 0.0001 units in the
primary comparison. The previous eleven readings are sunk.

## Try a pair of hits

Read once around A. Suppose only positions 0 and 1 hit. Call the B
position that lies between those hits in the one-step order J.
Initially J is uniform across all eleven positions. The B names are
arbitrary, so the first one used can be called B0.

**With two purchases** a best plan reads B0, stops on a miss, and
tests A0–B0 on a hit. Buy the ticket only on a yes. The expected net
for this warm record is 0.000475824.

**With three purchases** the unique best opening up to a rotation
of B tests A6–B0. A6 is five A-steps from each hit. The best net
conditional on this record rises to 0.002309422. Forcing the first
test to touch A0 or A1, with full freedom afterward, gets 0.002041946.
The best opening reading gets 0.001818638.

| First answer about A6–B0 | Second purchase | Third purchase | When to buy |
|---|---|---|---|
| No | Read B0 | On a hit test A0–B0, otherwise stop | Yes on the last test |
| Yes | Test A6–B1 | On no read B5, on yes read B6 | Hit on the last reading |

Why test a cold spot? If A6–B0 is **truly** an edge, only J = 5
and J = 6 fit. In both directions A6–B1 separates them. With the
actual noisy answers, the first yes puts probability 2/3 on that pair.
After yes then no, B5 has probability 81/163 of being the midpoint.
After two yeses, B6 has probability 81/107. Direction stays at 1/2
on both paths. The sensor measures a hidden bit, so a hit can change
the ticket decision even though it gives no further evidence about J.

There is a subtle tie. In the free two-question problem A6–B0 is
already an optimal link **if paired with B5 or B6**. Constraining
the reading to B0 hides that option. A third purchase makes A6
strictly preferable and lets a reply choose the reading.
[Every opening and every leaf](stopping.jsonl) are recorded by
initial pattern. The example is the row with `h = 3`.

## What the extra freedom buys

The ticket costs one and pays eleven on a repeat. A reader may decline.
Below are expected net units per opportunity averaged over all 2,048
warm records with their true probabilities, including the many cases
where the reader spends nothing. All three-purchase plans can select
their initial list or strategy after seeing those records.

| Permitted choices | Expected net |
|---|---:|
| No further questions, one question, or only one instrument | 0 |
| Up to two purchases with feedback | 0.000105910 |
| Up to three, list and length chosen in advance | 0.000230705 |
| Up to three, fixed list with optimal early stopping | 0.000291295 |
| Up to three, choose again after each reply | **0.000531552** |

Changing the next question adds 0.000240257 units over matched stopping,
an 82.48% increase on a small base. The difference is strict on 374
warm records in 22 symmetry classes. They carry 24.63% of probability
and are exactly the records requiring a link first at these prices.
A reading first or abstention earns 0.000412162. A link first or
abstention earns 0.000529421.

The optimal reader spends 0.000090451 on average and buys the ticket
2.44% of the time. It makes zero, one, two or three extra purchases
with probabilities 48.62%, 22.45%, 18.77% and 10.15%, respectively.
The required openings are another reading on A (6.43%), a reading on
B (20.31%), a link test (24.63%) and stopping (48.62%). These are
population weights, independent of the displayed example.

## What has to cross from one observer to another?

A sender sees the eleven initial replies and sends one deterministic
message. The receiver then learns the task and must quote the exact
optimal expected net. The two observers share the model and codebook.

| Task menu known in advance | Minimum messages | Fixed-width bits |
|---|---:|---:|
| Known cycle, two free readings at three possible ticket returns | 26 | 5 |
| Unknown interleaving, two caps and six fees at 10% test error | 19 | 5 |
| Either menu, announced after sending | **36** | **6** |

For example, hits at {0,2} and {0,3} have the same known-cycle profile.
With three paid purchases the first calls for rechecking the gap at A1.
The second calls for reading B0. Their net quotes differ at 0.000073479
and 0.000052789. A receiver asked only for a quote can ignore where
the record starts. Executing the action in the original coordinates
requires more information.

The [codebook](messages.json) provides the encoder for all 2,048
records. [The derivation](METHOD.md) explains the lower bound, the
two-query error threshold of 22.8555%, and why one instrument alone
has no value. The [Lean file](Link.lean) checks the lower bounds
over the supplied integer tables, with [FormalGen](proofs.json).
The population model, search and table construction are verified in
Python. No general claim about memory, intelligence or physics follows.

## Evidence and replay

* [Original protocol](PROTOCOL.md) at `6ff98be6`. The [pair values](pair.json),
  [fee sweep](budget.json) and [strategies](trees.jsonl) were frozen
  at `f423d3b4`.
* [Follow-up](STOPPING.md) at `f423d3b4` after seeing the paid trees.
  [Matched stopping](stopping.json) and [boundaries](boundary.json)
  use the same population. The opposite-side example and the joint
  codebook are exploratory.
* The 32 parent charts check compatibility of the graph and action
  labels. All pricing uses a single specified sensor and word law.
  The charts are not 32 independent tests of profitability.

Run here with Python, NumPy and Lean 4.35.0 on PATH. The default check
runs direct Lean and the FormalGen source audit. The optional full
check repeats the FormalGen kernel pass using a writable managed
disk Scratch directory in TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_link.py check
python3 -B run_link.py check --formalgen
```

## Next step

Can a reader with only the two-tick records construct its own test
of relative phase? First specify which additional physical observation
could break the ambiguity. Then charge for every observation and
compare with the supplied noisy link instrument.

carrier: catalytic_tape
geometry: linked eleven-cycles and the family of compatible one-step orders
tape-native loop: borrow, shift by pi, extract paid histories, reverse and verify
repro: python3 -B run_link.py check
hardware dependency: none
