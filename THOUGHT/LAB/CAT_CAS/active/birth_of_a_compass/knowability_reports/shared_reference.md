# How much shared experience does a rule need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_reference.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an executable decision without identifying the entire frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite noiseless observers with shared late symbols, no hardware claim

Research-Gate: diagnostic finite proof and exact counterexamples only

**One chosen correspondence transmitted the rule across a shared cube.
Six different alignments still fit.** All six led to the same message
at every receiver vertex. With a weaker common structure the planner
requested two correspondences. Both cases transferred the same family
of reusable distinctions.

[Protocol](REFERENCE_TEST.md) and [planner](reference.py) frozen at
7bd629cb7 before the [checker](check_reference.py). Run the REPRO command
from this folder. This uses the [previous instrument](invention.md) as
the sender. The eight vertices are relative readings of the four switches,
after identifying complementary corners. They are not the original 16 corners.

## What each observer receives

The sender learns from its 48 labeled cases. It exports the eight-entry
binary message table on its own handles and the six-symbol late decoder.
The receiver has its own scrambled handles, six local probes with changed
order and polarities, and the agreed meaning of the late symbols.
The common structure varies below. A trusted shared event returns the
receiver handle for one sender handle chosen by the planner. Each response
is one of eight names, representable in three bits. A correspondence is
not a single bit. Both parties can derive the same requests from the public
source code and structure. No receiver outcome labels enter synthesis.

The receiver enumerates public structure matches, keeps those compatible
with the events, and refuses if their transferred message tables disagree.
It compiles the common table into a local two-probe program. The bit limit
applies between atomic probes during deployment. It excludes calibration,
the clock, immutable code, probe addressing, correspondence channel and
offline search. The receiver copies a decision rule, not the probe wiring.

| Shared structure | Possible maps | Chosen events | Maps still possible | Events for whole map | Unpaired handle checks |
|---|---:|---:|---:|---:|---:|
| Cube adjacency | 48 | 1 | 6 | 3 | 336 |
| Six unordered sensor cuts, polarity unknown | 192 | 2 | 6 | 4 | 1,152 |
| Hamming distances of six readings | 1,152 | 2 | 36 | 6 | 6,912 |

Each count in the last column is the number of hidden maps times the
number of vertices never paired for that map. All 8,400 checks passed
for every late symbol. Picking a fixed admissible map without any pairing
matched exactly half the unpaired message bits in each family. Withholding
all events caused the planner to abstain. The receiver reproduced 36 of 48
correct decisions on each full population, including paired vertices.
The 8,400 checks are correlated finite cases, not independent test samples.

## The invariant and the lower bound

Let f be the source message and G the symmetries preserving the common
structure. For an event set A, leave only symmetries fixing every point
of A. **Exact transfer is possible iff every remaining symmetry preserves
f.** Any two compatible maps differ by such a symmetry. If it changes f,
they give the same calibration transcript and disagree on an unpaired
vertex. Otherwise any compatible map gives the required code. This is a
condition for copying a specified function, not for equal average reward.

The planner requests a smallest set intersecting the moved points of
every symmetry that changes f. Even an adaptive policy cannot beat this
count here. On any completed path a missed harmful symmetry gives the
same answers at each step and therefore the same next request. This
argument assumes point-image queries only. A richer shared action or
external orientation can change the bound.

The independent verifier checks all 40,320 vertex permutations, then
derives minimal counts another way by taking all unions of the remaining
vertex orbits for every subset of anchors. It agrees with the planner
for all 256 Boolean functions under each contract.

| Contract / minimum events | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Cube | 2 | 50 | 180 | 24 | 0 |
| Cuts | 2 | 34 | 88 | 108 | 24 |
| Distances | 2 | 34 | 88 | 96 | 36 |

## Why these particular references worked

The earlier optimum was majority after orienting three relative bits.
That divides the cube into two radius-one balls. A center fixes its
entire ball because the graph determines distance. Exactly two of eight
single events suffice. The planner picked 101 in the verifier's coordinates.
It had only the anonymous graph and code. The second sufficient center
was 010. Each other single choice leaves an ambiguity.

For the weaker contracts both centers were requested. The six coordinates
are the three bits and their three pair parities. Among distinct vertices,
an odd number of flipped bits changes three readings, while an even number
changes four. Distances reveal the two parity classes up to exchange,
but a center has four candidates for its opposite. The pair of centers
singles out one vertex in each class. The other three in each class form
the rest of the corresponding distance layers.

**Post-test corollary.** In every contract those particular references
leave exactly four orbits, the layers of sizes 1,3,3,1 around the first
center. Each reusable binary code must be constant on each orbit, so
exactly 16 of the 256 codes transfer with no further reference. The
checker verifies all 256 again against those fixed references. This
counts well-defined functions. It does not guarantee a two-probe
implementation of every function. A request to name an individual
axis would reopen the alignment question.

## A false agreement that passes internal checks

Compose the true pairing with inversion of all three relative bits.
This preserves all three public structures. The false responses look
coherent even if every vertex is paired this way. They exchange the
two balls. The receiver flips every decision, falling to 12/48 for
every hidden map with the same number of calls. No observation of
these structures alone can certify the trusted event channel.

This addresses the [alignment warning](../../../../_refactor/handoffs/BOARD-20261214050510.md)
and the distinction between [recovering a signal and identifying its sender](../../../../_refactor/handoffs/KBQA-20261220103301.md).
The test concerns finite symbolic observers. It does not demonstrate
spontaneous grounding between independently trained neural networks.
OpenCode Go DeepSeek Flash assisted with proof challenges and controls.
The parent supplied the search algorithm, common structures and paired
event interface. The program chose the events and reconstructed the
receiver's executable. Offline work includes enumerating compatible
maps and testing anchor subsets. No scaling or timing advantage follows.
