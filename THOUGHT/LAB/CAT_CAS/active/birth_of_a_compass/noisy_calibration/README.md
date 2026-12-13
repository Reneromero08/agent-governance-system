# Knowing when to act and knowing what comes next

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes

**One more observation can settle a decision while leaving the forecast
open. Another reply to the very same question can settle the forecast
while leaving the decision open.** Both replies leave 16 possible
translations, with four exact fits and twelve requiring one error.

In this example the Compass can say exactly which question remains open.
The difference is in *which translations survive*. Their number alone
cannot tell the reader what it knows.

[Protocol](PROTOCOL.md) · [Paired trials](trials.json) ·
[Follow-up search](SEPARATION.md) · [Exact example](separation.json) ·
[Lean statements](Calibration.lean)

## One question, two possible replies

A sender watched ten partial readings and sent the three bytes
`52 fd 02` using the [relative phase rule](../phase_transfer/README.md).
The receiver has its own names for the readings. Its next offer is
symbol 0. Buying means spending its one chance to reveal the hidden
bit now. Waiting keeps that chance for later. The forecast is the
chance assigned **before** the offer to seeing this symbol once and
to seeing it twice consecutively.

Suppose the receiver has made ten extra calibration observations
on separate cards. It still has 52 possible translations. Neither
question is settled. It takes a fresh calibration card labeled 7
and reads **that card** again with a different bit hidden. Consider
two possible returns from the same instrument.

| Reply | Remaining translations | Policy decisions | Forecast of symbol 0 |
|---|---:|---|---|
| 3 | 16 | All 16 wait | Eight predict 7.85%, eight predict 12.92% |
| 11 | 16 | Eight wait, eight buy | All 16 predict 7.85% |

The splits count dictionaries. They do not assign probabilities to
those dictionaries. The true map, task, history, offer, cost and
permitted fault count stay fixed. The two replies each occur with
probability 1/4 under the clean identity map. Other replies are possible.

Here is the reason. With reply 3 the offer can mean two physical
edges. Both interpretations favor waiting. With reply 11 the edge
is known, yet the receiver's goal can mean two different corners
in the sender's coordinates. That difference reverses the action.

| Possible corner and edge | Buy now | Wait | Next symbol | Two in succession |
|---|---:|---:|---:|---:|
| 0 and 0, either reply | 29.68% | 65.92% | 130/1656 | 170/19872 |
| 3 and 3, reply 3 only | 56.73% | 84.27% | 214/1656 | 366/19872 |
| 1 and 0, reply 11 only | 75.56% | 70.38% | 130/1656 | 170/19872 |

Buy and wait give the exact probability of a conclusive answer by
draw 20 under optimal continuation. Every preference is strict.
In the second branch even the probability of **any number of
consecutive repeats of this symbol** is fixed. Its physical meaning
is the same under all 16 maps. More generally, a box can contribute
0, 1 or 2 compatible cards to one symbol. For those three values
the first two positive moments determine every positive moment.
Predictions about other symbols can still vary.

### How the example was found

This is a **post hoc construction**, separate from the scored trial.
From the 240 fresh cases we took the message with most maps at
nontrivial strict release in the action arm, case 191, and gave the
receiver the identity translation. Its original random translation
was different. We enumerated all 1,048,576 subsets of the 20
informative true facts in this chart. We found 3,590 matched pairs
of sets differing in one reply that separate the two questions and
preserve both map counts. Eleven pairs have length 11, the shortest
in this restricted search. These sets overlap. This count gives no
estimate of the probability of encountering the effect.

The donor's history in canonical edge order is
`9 4 2 8 8 9 3 7 3 2`. The ten shared calibration pairs are
`(0,3) (0,4) (3,4) (3,5) (4,8) (4,10) (6,9) (6,11) (7,10) (9,11)`.
Append either `(7,3)` or `(7,11)`. [Independent endpoint
enumeration](test_calibration.py) reproduces the two families directly.

## What a calibration sample can prove

Each box holds four distinct three-bit cards. Draw with replacement,
hide a uniformly chosen bit and show the other two. The two compatible
cards form a cube edge. The target asks whether the box holds the three
neighbors of a marked corner. Keep the uniform 70-box prior, the
[20-draw policy](../frequency_memory/README.md) and its buy-on-ties
rule. The purchase becomes available at transfer in this study.
The original test's 287 protected attempts cover the game. We price
all calibration access separately and assume a clean sender.

The sender samples independent (edge, full card) pairs from fresh
boxes. Its conservative rule waits for all 24 incidences. Over the
240 fresh trials this took 21,548 pairs, **89.78 per trial** on
average, range 47 to 203. The exact mean for uniform draws is
24 times the 24th harmonic number, about 90.62. This stopping rule
can use more data than necessary. Registration uses two trusted
adjacent edge matches. A sees neither the receiver's task nor the
offer, policy or cost when it sends its two or three bytes. The shared
clock and large [codebook](../phase_transfer/book.json) still apply.

The receiver has twelve local symbols. It knows the cube model, the
two matches and the unordered three symbols incident to its target.
We restrict the latter three to be disjoint from the matches. This
side information leaves five possible target corners. Each permits
3! orders for the target symbols and 7! orders for the remaining
free symbols. We retain **5 × 3! × 7! = 151,200** dictionaries.

**Two draws from one box.** Take a fresh common random box for each
pair. Across all 10,080 equally likely events, each ordered pair
occurs 100 times if the symbols coincide, 80 if their edges meet
and 60 if disjoint. All three counts are positive. Finite records
can make one translation more likely. No finite record can exclude
any of them with certainty. When the possible actions disagree,
a zero-error reader must defer with this channel alone.

**Two masks on one card.** Remasking a card exposes a different edge
sharing an endpoint. Each first symbol admits four equiprobable
partners and no disjoint ones. This is a stronger measurement.
Allow at most one arbitrary wrong partner over the whole transcript.
Keep two sets, Z for perfect fits and S for at most one violation.
For a fact with matching dictionaries F, update both simultaneously.

```text
Z' = Z ∩ F
S' = (S ∩ F) ∪ Z
```

A dictionary in Z can spend its exception now. This rule retains
the true map under the assumed bound. Release each answer only
when all members of a nonempty S agree on that answer.

**Failure boundary.** Consider the two repeated `(10,0)` observations
from case 191 in isolation. Initially 40,320 possible maps favor buying.
One such observation leaves every map possible under the fault bound.
Two reduce the family to 30,240, all favoring waiting. If both reports
can be false, map 30240 is a counterexample. Its correct move is to buy,
with success 75.56% versus 70.38% for waiting. Even a small independent
error probability with unrestricted support removes the absolute
finite-sample guarantee.

## How long to act

We matched three strategies on each of 240 new histories. Sixty
histories have each length 4, 10, 16 and 18. Each round presents two
first symbols from fresh calibration cards and pays for one remasking.
Each strategy sees only its chosen partner. We injected a disjoint
partner at one random round among the first eight in each schedule.
The receiver only gets the one-error bound. It continues after first
release for evaluation, up to 48 rounds.

* **First** takes the first opportunity.
* **Geometry** minimizes the sum of squared numbers of compatible
  maps across possible clean replies.
* **Action** minimizes the sum of buy-count times wait-count across
  those replies. It breaks ties with the geometry score and uses that
  score once the move is settled.

These are heuristics for choosing a question. All use the same robust
filter. The scores assume a clean next reply and count the current
maps equally. No optimality claim follows.

All maps already voted to wait in 67 cases. Here are the **173 cases
that began with a disagreement**, including two tied payoffs. Times
are means to first agreement, counting unresolved cases as 49.

| Strategy | Rounds to move | Rounds to forecast | Rounds to full map | Moves by round 20 | Moves before full map |
|---|---:|---:|---:|---:|---:|
| First | 19.09 | 20.62 | 26.50 | 105 | 126 |
| Geometry | 17.96 | 18.12 | 22.42 | 126 | 125 |
| Action | 17.73 | 18.09 | 22.46 | 129 | 128 |

All three settled every move correctly. First missed one forecast
and three full maps by the cap. The two adaptive arms missed none.
In the action arm, 76 moves settled before the forecast, 26 after
it and 71 at the same time. Of the 128 early moves, 40 were buys.
On these same records, trusting every answer gave **32 wrong moves,
67 correct moves and 74 abstentions**.

The gain from targeting the action over geometry alone was small.
The action arm finished earlier 28 times and later 17 times, with
128 ties. It saved 40 rounds in total. Dropping the two payoff ties
leaves means of 17.70 versus 17.96. Against First it saved 236 rounds
over the 173 cases. On the ten older diagnostic cases it took two
rounds more than First in total. This is one seeded comparison.

Across **all 240 fresh cases** the three strategies averaged 13.76,
12.95 and 12.78 rounds to move. The action arm chose 60 buys and 180
waits with zero mismatches. It finished before full registration 195
times, including the 67 immediate waits. This measures faithful
reproduction of one decision. It does not measure an improvement
in the game's final success rate.

### Exact cost of full registration

Four incidence facts follow from the star and the two anchors.
We varied all subsets of the remaining 20 true, distinct facts at
each of five representative maps. Permuting names within the task
and free symbols covers every true map for each fixed corner.
A superset sum counts all dictionaries satisfying a given set of
facts. Removing each constraint in turn and subtracting the perfect
fits counts every one-violation dictionary once.

The [smallest sets](certificates.json) that force a unique map have
**eight** facts on a known clean channel and **twelve** when the
receiver allows one false report. Every corner gives the same two
minima. These are best-case certificates with distinct true facts.
They do not guarantee that any eight or twelve queries will suffice.

## Verification

The replay compiles the old policy, checks all 20 table hashes, tests
15,000 possible action bits against the full-history evaluator and
reproduces 250 messages. The ten diagnostics include the eight earlier
phase histories and both [MEM-02 examples](../../../../_refactor/DECISION_MEMORY.md).
The latter keep identical menus and differ in the next forecast,
5/36 versus 3/20. The paired schedules include 10,823 direct checks
of the filter. Receipts record the before and after hashes of the
borrowed sign bits and the extracted samples.

[FormalGen and Lean 4.35.0](proofs.json) verify 11 statements,
including the filter invariant, soundness under the error bound,
the impossibility of a unanimous answer under disagreement, positivity
for finite records, the recurrence for repeated cards and the matched
example's arithmetic. The verifier builds the eight input rows of the
Lean example from the enumerated maps. Python supplies the enumeration,
policy optimization, simulations and binding of those rows. Lean does
not certify the Python implementation.

From this directory with Python, NumPy and Lean 4.35.0 available,
use the following checks. The separate FormalGen invocation in the
last command needs a writable managed disk-backed TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_calibration.py check
python3 -B run_calibration.py replay --formalgen
```

## Next step

Remove the hard error cap. With a specified noisy channel and a
predeclared risk budget, can an observer stop on a move while the
dictionary remains uncertain? Compare a confidence rule with a
fixed sampling budget. Count confident errors and abstentions, and
stress the assumed noise law.

carrier: catalytic_tape
geometry: the family of incidence maps consistent with a bounded number of false replies
tape-native loop: borrow, disturb by pi shifts, extract, restore and verify the sampled words
repro: python3 -B run_calibration.py check
hardware dependency: none
