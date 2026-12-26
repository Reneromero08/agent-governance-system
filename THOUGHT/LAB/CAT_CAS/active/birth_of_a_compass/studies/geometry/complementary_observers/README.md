# Complementary observers

**Separate observers can synthesize a conclusive probe that neither can
build alone.** Each knows how one button behaves. When they exchange
paired observations, they can predict the effect of pressing B, A, B, B
and observing only the final operation. That settles the question every
time. A single observer with both buttons gets the same result.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

## Two worlds that look identical locally

The [four-port universe](../geometry_of_knowability/README.md) has 384
possible hidden coordinate changes m. The observer sees each button t as
m^-1 t m. For the all-positive input, the question asks whether the first
two translated signs agree. All frames have equal weight. A full reply
is the action on signs. Its confidence is the larger fraction of yes or
no answers among compatible frames.

Both worlds have A = (2,3,-1,4). In world 2, flip the third coordinate
before and after B. The alternative preserves every separate labeled
record up to reordering. Changing m to h m for h = (1,2,-3,4) permutes
the frames and leaves the first two signs intact. A's records stay fixed.

| World | B | Final action BABB | Reply classes | Confidence |
|---|---|---|---:|---:|
| 1 | (2,3,4,-1) | (-2,-1,-3,-4) | 12 | 100% in every class |
| 2 | (2,-3,-4,-1) | (2,-1,-3,4) | 24 | 50% in every class |

In world 1, the final action swaps the first two signs and negates
everything. It sends the translated input to its negative exactly when
the queried signs agree. Negation survives every signed coordinate
change. A receiver can therefore read the answer directly.

In world 2, the final action flips agreement. Applying that action to
the hidden frame preserves the observed final operation and exchanges
the two possible answers. This bijection balances each reply class.

All 384 separate labeled B records agree as multisets, including the
multiplicity of each of the 96 record types. Yet one compound probe goes
from certainty to a tie. No summary insensitive to reordering of each
log can decide this in both worlds. Matching the rows preserves the
relation that the summaries discard.

## Equal measurement budgets

The [design](PROTOCOL.md) identifies the selected example and hypotheses
known before measurement. We chose this pair after examining the atlas.
[The observers](learn.py) receive sign readings, binary answers and
three shared input preparations. The supplied model assumes signed
permutations, exact readings and reversible composition. Each input
port has a unique three-sign signature up to negation. Reading the
outputs identifies the signed action on each anonymous row. Each
observer uses its own port names and polarities.

One message contains the sender's three input vectors once and the
three output vectors for each of 384 corresponding episodes. That is
4,620 bits plus four padding bits, or 578 bytes. Common row order and
preparations are assumed. With either recipient, infer the change of
coordinates from the inputs, compose the two actions on each row, and
group equal final replies to predict confidence from the labels.
The observer enumerates the shortest programs in breadth first order
without receiving the hidden frames, atlas or any mixed outcomes.

| Access | Distinct actions | Confidence vertices | Always certain |
|---|---:|---:|---|
| A and its square | 6 | 2 | No |
| B and its square | 8 | 2 | No |
| Union of those separate options | 13 | 3 | No |
| Team with matched records | 384 | 4 | Yes |
| One observer with both sensors | 384 | 4 | Yes |

The two local sets share the identity. The union row is a mathematical
control allowing arbitrary public mixtures of unmixed choices. The other
rows each spend 43,008 scalar tape trials, including one label read per
frame. Local second slots check the square of each available button.
This holds the number of measurements fixed while varying which actions
can be accessed. The central observer has the same information as the
team and no message cost. The comparison measures access, without
demonstrating a benefit from splitting cognition or a computation speedup.

## Evaluation

| Test | Matched team | Central | Shuffled mean |
|---|---:|---:|---:|
| Exact distributions over 384 actions | 384 | 384 | 16 |
| Outside either local set, out of 371 | 371 | 371 | 5 |
| Absent signed cycle types, out of 254 | 254 | 254 | 5 |
| All 510 binary words of lengths 1 to 8 | 510 | 510 | 39 |
| Mean qualifying coverage | 31.59% | 31.59% | 22.21% |

Each shuffled control permutes B rows within the same answer label.
All 32 shuffles preserve the two individual data sets. Arbitrary shuffles
can violate the world model. A separate test checks all 32 query-preserving
signed changes of pairing, which do give valid worlds. Of those, 28 change
the confidence distribution of BABB. The counterexample uses one of them.

The 254 actions belong to 13 signed cycle types absent even from the
two local sets of powers. Held-out actions share the training episodes.
These are exact predictions about new compositions in a known finite
population. Reversing the direction of communication and changing both
local encodings reproduce all predictions.

On 512 new weighted menus and three thresholds, the team and central
observer reached the best possible coverage. Random choice gave 20.80%.
The question is how often an answer qualifies at the requested confidence,
which differs from accuracy. The [replay](results.json) covers the
original checks plus the later tesseract analysis. Verification executed
each canonical word once on a new input and checked the shortest certain
word on three new preparations per frame. All 24,576 verification trials
and every acquisition trial restored the simulated dirty tape.

## How special is this pair?

The [census](census.py) covers every unordered pair of distinct signed
permutations. A single generator gives at most eight actions and two
of the four confidence vertices, even with unlimited repetitions.

| Reachability criterion | Pairs out of 73,536 |
|---|---:|
| All vertices by pooling separate choices | 0 |
| At least one new vertex through composition | 48,368 |
| All four vertices through composition | 20,736 |
| Every one of the 384 actions | 13,824 |

Knowing how to produce every confidence profile can require fewer actions
than knowing how to produce every transformation. Exactly 6,912 pairs
span the tetrahedron while generating a proper subgroup.

## The sketchbook connection

The four signs give 16 vertices of a [tesseract](https://mathworld.wolfram.com/Tesseract.html).
Its [full symmetry group](https://web.stanford.edu/~lindrew/math233C.pdf#page=17)
has 24 coordinate orders times 16 independent choices of sign. Both the
hidden frames and allowed actions range over this group by design.

Take the [six pair readings](tesseract.py) in order 12, 13, 14, 23, 24, 34.
A global sign reversal changes none of them. Write a, b, c for the first
three products and p for the product of all four signs. Then

    phi(x) = (a, b, c, p c, p b, p a),    p = a b c.

The 16 corners map to eight different vectors. Separate them by p. Each
set of four sums to zero, has squared length 6 and has inner product
-2 for distinct vectors. Its Gram matrix has rank three. Inner products
across sets are zero. Thus the six-dimensional pair space contains two
centered regular tetrahedra in orthogonal three-dimensional subspaces.
Project onto the first three readings and the eight points form an
ordinary cube. The 12 tetrahedron edges become its face diagonals, the
[stella octangula](https://mathworld.wolfram.com/StellaOctangula.html).

The [confidence tetrahedron](../geometry_of_knowability/README.md)
answers a different question. For each action, average the pair readings
over coordinate changes commuting with it. The first coordinate gives
a conditional vote bias. Taking its absolute value, converting to
confidence and counting the three threshold events produces one point.
The public mixtures of those points fill the confidence tetrahedron.
This involves averaging and thresholding, beyond a linear projection.

We verified all 384 curves and all 384 six-by-six posterior second
moments against literal reply partitions. The six pair functions are
orthonormal under the uniform measure on sign states. Their span is
a finite real inner product space. Extending that representation to
survival, beliefs, culture or physics would require measurements and
a shared mapping specific to those domains.

## Verification and limits

[Lean](Complement.lean) proves the record equivalence, certainty decoder,
balance bijection and impossibility for unpaired summaries. It also checks
antipodal identification, the Gram identities and three-coordinate image.
[FormalGen](verify.py) checks theorem dependencies and a typed chain with
two numerical receipts. The enumeration, experiments, interpretation of
the sign model, and tape audits remain numerical checks outside Lean.

Run locally with Python 3.11+, NumPy, Lean 4.35.0 and managed disk scratch.
Only --write replaces the corresponding report or receipts.

```sh
python3 -B -m unittest -v test_complement
python3 -B run.py --check
lean Complement.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Remove the free shared episode order. Count how many paired observations
are needed to identify the confidence curve of a mixed action among all
compatible relative coordinate systems.

carrier: catalytic_tape
geometry: paired response operators and the four-port sign cube
tape-native loop: borrow, disturb, read, invert, verify and test unseen compositions
repro: python3 -B verify.py
hardware dependency: none
