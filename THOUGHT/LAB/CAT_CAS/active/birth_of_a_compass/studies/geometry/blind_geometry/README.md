# Blind geometry

**Two observers reconstructed a four-dimensional cube from anonymous
observations in 32 of 32 paired runs.** Both rejected all 32 matched
non-cubes. Before the intervention each matched pair gave exactly the
same old observations, even along the same walk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A four-step test

Start at ++++. Change sign 1, then 2, then 1, then 2. A second world
changes just one connection between two observed classes. In this world
crossing that connection also reverses all four signs.

| Step | Cube | Matched control | Old readings agree |
|---|---|---|---|
| Start | ++++ | ++++ | Yes |
| 1 | -+++ | +--- | Yes |
| 2 | --++ | ++-- | Yes |
| 3 | +-++ | -+-- | Yes |
| 4 | ++++ | ---- | Yes |

The original sensor only reports pair products. Opposite corners always
give identical readings. At the end one world returns to the origin and
the other reaches its opposite. An extra reversible button G replaces
the first sign by the product of the first two. The first pair after G
reads (x1*x2)*x2 = x1. That single bit separates the two endpoints.
Repeating G restores the state.

[Lean](Blind.lean) verifies this example, the antipodal fibers, invariance
for any finite history-dependent policy over the old sign-equivariant
actions, and the one-bit decoder. The observer can choose the next old
action based on its entire history. Its readings still agree from
opposite starts. Fixing a random seed gives the same argument for each
realization of a randomized policy.

## What the observers actually saw

The [protocol](PROTOCOL.md) was committed locally as e4d9ed9a before
running the observers. Its recorded SHA-256 matches that commit. The
sensor limitation and G were known at design time. We constructed the
candidate operations, allowed binary coordinates as a hypothesis and
specified which interactions represent local movement.

- [The simulator](world.py) assigns one random opaque token to each
  full pair reading. No sign, direction, port count, action law or
  hidden state identifier reaches the [two learners](blind.py).
- Each observer sees 64 anonymous, repeatable preparations and eight
  anonymous buttons. Five preserve the old ambiguity. Two separate half
  the opposite pairs. G separates them all. A maximizes the number of
  distinct before and after pairs. B counts formerly equal sample pairs
  split by the button. They select once and freeze the instrument.
- Each random step then supplies just the old token and the chosen
  button's token for that state. The walk hides the move direction.
  A and B have separate samples, codebooks, button orders and walks.
  The original and control worlds use matched randomness.
- A proposes coordinates by distance to the two ends of an edge.
  B links opposite edges of squares, then looks for cuts when an edge
  class is removed. Each method derives a candidate dimension from its
  cuts. Both require all bit combinations and exact adjacency at Hamming
  distance one before accepting a cube.
- [Scoring](evaluate.py) checks the whole population after fitting.
  Every inferred coordinate must match a real coordinate up to sign
  and permutation. Agreement uses these cuts on corresponding hidden
  states. A graph missing even one edge counts as incomplete.

This is blind recovery under a supplied binary-product hypothesis.
The operation was selected from a menu. The learners did not invent G
from scratch, infer a unique physical ontology or learn the concept
of a cube without an inductive bias. The experiment tests the geometry
of a particular transition rule.

## Results

| Registered test | A | B |
|---|---:|---:|
| Observed all eight original classes | 32/32 | 32/32 |
| Chose G, with no ties | 32/32 | 32/32 |
| Chose G using only distinct after tokens | 3/32 | 5/32 |
| Separated all 16 states | 32/32 | 32/32 |
| Exact four-dimensional recovery by 128 steps | 5/32 | 10/32 |
| Exact recovery by 512 steps | 32/32 | 32/32 |
| Exact recovery at the 2,048-step endpoint | 32/32 | 32/32 |
| Complete non-cube controls correctly rejected at endpoint | 32/32 | 32/32 |
| Three-dimensional cubes at endpoint | 8/8 | 8/8 |
| Five-dimensional cubes at endpoint | 8/8 | 8/8 |

The old four-dimensional graph is the complete bipartite graph K4,4.
Each state has four neighbors. The endpoint test checked the full
16-vertex, 32-edge graph after acquiring the new reading. Both methods
also recovered the same four coordinate cuts in every paired run.
At 128 steps, all complete cubes succeeded. Missing edges account for
the remaining trials. With five dimensions each method recovered 3 of
8 cubes at 512 steps and all 8 at 2,048. A 512-step budget is not a
general guarantee. These are seeded trials in noiseless finite worlds.

## What was transferred

A [teacher](teaching.py) sends four preparation indices in three bytes.
The indices specify two pairs of preparations with the same old token
within each pair, chosen to distinguish its selected action from rivals.
The student tests its own anonymous buttons on those four preparations.
There is no shared token alphabet or button numbering. Shared preparation
order is essential and supplied for free.

| Q4 teaching policy | Mean correct selection credit |
|---|---:|
| Teacher-selected rows | 100.00% |
| Same old classes, rows shuffled within class | 54.32% |
| Two random collision pairs from distinct classes | 48.54% |
| Uniform button | 12.50% |

The student chose G uniquely in all 32 runs. Both row controls integrate
over eligible messages exactly with fractional credit for ties. The teacher
spent 576 logical sensor calls, 64 baseline plus 512 experimental. The
student spent 96, 64 baseline plus 32 experimental. This is a sixfold
reduction in the student's selection budget. The teacher's cost and the
subsequent walk are separate. No total cost reduction is implied for one
teacher-student pair.

## How many worlds have the same old interface?

Each of 16 visible edges can connect its two hidden pairs in either of
two ways. This gives 65,536 labeled tables. Flipping the names of the
two copies at a visible vertex toggles all incident edges. Choose a
spanning tree and remove all seven switch bits along it, uniquely up
to simultaneous reversal. The nine remaining bits give 512 cases
modulo these renamings. Different cases can still be isomorphic as
unlabeled graphs.

[The complete census](census.py) found six cubes, 505 other connected
graphs and one disconnected graph. The two learners and a third
distance-based check agreed on every case. A further independent
common-neighbor count selected exactly the same six cubes. This census
uses full graphs. The sampled non-cubes above are single-edge switches,
each repeated twice, with independent observer seeds.

## Verification and reproduction

The original [paired observations](../complementary_observers/README.md)
explain the sign representation. Here every cached reading is measured
at four dirty phases. A reversible phase operation encodes all pair
products in parallel. The state and meters are uncomputed, checked
byte for byte and included in the before and after hashes. All 120,856
simulated phase trials restored, including validation and control work.
Identical readings can be replayed from cache. Logical budgets charge
all requests.

[Results](results.json) include per-run graph sizes and dimensions,
one detailed trace summary for each dimension, message bytes, control
fractions, census masks, and hashes of all runs. The compact outcome
order is seed, cube A, cube B, then twin A and B when present. Each
observer row lists its selection and the three prefix triples of states,
edges and inferred dimension. A null dimension means abstention.

[FormalGen](verify.py) checks the Lean dependencies, the typed link
between the information limit and the decoder, the numerical witnesses
and both receipts. The learner scores and census are reproducible
numerical results outside the Lean proof.

Use Python 3.11+, Lean 4.35.0 and managed disk scratch from this folder.
Only the respective --write options replace reports or receipts.

```sh
python3 -B -m unittest -v test_blind
python3 -B run.py --check
lean Blind.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Remove the aligned preparation bank. Test whether a teacher can send
a reusable procedure for finding informative pairs on new samples.
Compare against independent active search at equal total cost.

carrier: catalytic_tape
geometry: hidden signs, observed classes and exact graph cuts
tape-native loop: borrow, disturb, sense, uncompute, verify and select the next probe
repro: python3 -B verify.py
hardware dependency: none
