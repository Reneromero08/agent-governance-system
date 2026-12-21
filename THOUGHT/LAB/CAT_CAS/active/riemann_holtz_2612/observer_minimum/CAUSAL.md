# Does light-speed coordination select three dimensions?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B causal.py --verify && python3 -B causal_check.py && python3 -B causal_view.py
Research-Gate: diagnostic causal growth and singlet transport counterexamples

[Move the observation window](causal.html) · [Frozen test](CAUSAL_PLAN.md) · [Ledger](causal.json) · [Preparation costs](PREPARATION.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**No unique three-dimensional geometry emerged.** A limit on how fast
one influence travels leaves open how many independent paths can branch
or rejoin. Giving every direct connection the same price and flight time
makes branching especially cheap. At three possible partners per station
the fastest growth follows a Fibonacci recurrence. With two partners it
is linear. Neither gives a stable cubic law.

There was a striking false positive. On three randomly assigned partners
per station, counting at rounds 4 and 8 gave an apparent dimension of
2.95. Counting at rounds 8 and 16 gave 5.56. The final entangled state
can be identical in both a branching network and a cubic one. Their
contact histories reveal a distinction that state alone loses.

## What a speed limit can mean without a map

We have no preexisting distances in meters. We cannot check a speed in
meters per second without either supplying or measuring a length. Give
a direct light path a flight time τ and define its length to be cτ. An
influence must wait until the next slot to propagate again. Any path
of h sequential contacts takes at least hτ. The slot can be made longer
to include local processing. Doubling the delay doubles the elapsed
time for the same schedule. The numerical value of c changes the units.

This imposes causal order. It supplies no positions, angles, dimension,
embedding, maximum packing density or charge for crossing other links.
In particular, it does **not** verify that the resulting network fits
inside ordinary space at fixed station density. The speed limit applies
to signals and the interactions used to create or read correlations.
There is no message sent through entanglement alone.

We measure the number V(t) of distinct stations one input can influence
after t slots, counting a station once and allowing it to remember.
This is a spatial slice of a causal future. An observer in a homogeneous
three-dimensional medium with finite density and a front filling a ball
of radius proportional to time would see V(t) proportional to t³ away
from microscopic and boundary scales. Test the doubling exponent

    d(t) = log₂ [ V(2t) / V(t) ].

A persistent value near three is evidence for this growth law. Even
perfect cubic growth would not establish Euclidean geometry, isotropy
or a relativistic spacetime. Bottlenecks can also slow growth inside an
already three-dimensional space. This test asks what coordination alone
forces. OFF-FRAME for a complexity crossing.

## A workload that actually needs the connections

Begin with N independent stations, each with four spins. At the source
prepare one logical spin in (|0⟩ ± |1⟩)/√2. Every other logical spin is
zero. On a productive contact use a controlled flip from a reached
station to a fresh one. Equivalently, entangle a fresh zero carrier at
the sender and transmit that carrier to occupy the new station's logical
slot. This distributes a coherent branch. No station receives a separate
copy of the unknown qubit.

Use the local five-gate [quartet encoder of 006](PREPARATION.md) to map
the two labels to orthogonal spin-zero states U and V. The whole state is

    (U^⊗N ± V^⊗N) / √2.

Every tree produces exactly this state. It is invariant under station
permutations. Every proper subset of stations has the same marginal
for the two signs, since tracing a missing station gives ⟨U|V⟩ = 0.
Agreement even holds on every group of fewer than 2N individual spins.
Thus a single final sign read requires a backward causal cone touching
every station. Undo the local encoders, reverse the contacts and read X
at the source. One can return the logical carrier, undo the controlled
flip at its parent and reuse the zero carrier. No two stations can
communicate across an untraversed path.

The upper and lower bounds on **communication rounds** coincide for
this coherent task. The root embeds a logical qubit into the two-branch
code, so choosing the two computational inputs gives distinguishable
outputs at every station. Equivalently, a fixed coherent isometry
carrying both phase signs also carries their superpositions. Each site
must be reachable from the input. For decoding, time-reverse the
backward cone of the final measurement and use the same bound. No
statement of optimality for preparing one preannounced state, arbitrary
many-body primitives, or purchasing a previously shared resource is
needed. The simultaneous all-pairs evolution of 005 is absent. We test
distribution and recovery of 006's correlations directly.

[State-vector replay](causal_check.py) covered both signs, two to four
stations and all four connected partner policies. All 24 preparations
matched the target and spin-zero constraint. The final X mean was ±1.
Omitting any one return contact gave zero in all 48 tests. This is an
ideal unitary calculation with tolerance 1e-9. Large sizes use exact
contact counts and the circuit identity, without allocating their
exponentially large states.

## The optimum without a supplied topology

Disjoint contacts in each slot, at most p distinct partners over the
run, no other adjacency rule. A first arrival gives each fresh site
one parent. Discard contacts that add no sites when bounding reach.
The source can have at most p children. Every other site can have at
most p−1. After its birth, its j-th child must wait at least j slots.
Starting every eligible child as early as possible into a new label
attains all these bounds simultaneously. A repeat or collision cannot
increase the available descendants.

In detail, the maximum nonroot subtree with r slots left obeys

    S(r) = 1 + Σ_{j=1..min(p−1,r)} S(r−j)
    V(r) = 1 + Σ_{j=1..min(p,r)}   S(r−j).

Cap the result at N. The finite supply needs only truncation within
the last round. The tree is an **output** of this rule. It uses N−1
links, the least possible for connectivity. A second calculation
[enumerated all productive histories](causal.py) through eight rounds
up to relabeling by remaining port counts, including every idle choice.

| Allowed partners | Maximum reached by round 8 | Rounds to 64 | To 1,024 | To 16,384 | To 196,608 |
|---|---:|---:|---:|---:|---:|
| 1 | 2 | impossible | impossible | impossible | impossible |
| 2 | 16 | 32 | 512 | 8,192 | 98,304 |
| 3 | 108 | 7 | 13 | 19 | 24 |
| 4 | 192 | 7 | 11 | 16 | 20 |
| Unrestricted | 256 | 6 | 10 | 14 | 18 |

For p = 2, V(t) = 2t for t ≥ 1 before saturation. For p = 3,
S(r) + 1 follows the Fibonacci recurrence and V(t) = 2F_{t+2} − 2
for t ≥ 1, taking F₁ = F₂ = 1. Thus growth is exponential for every
p ≥ 3, bounded above by doubling at each step. In particular d(t)
cannot converge to three in the unsaturated optimum. Three partners
and three spatial axes are different quantities.

## Same number of partners, different causal geometry

To see if this is a privileged-source artifact, freeze three disjoint
sets of links, each a perfect matching. Offer them cyclically. A reached
station sends only to an unreached partner. This rule realizes every
possible first arrival on the given calendar. To undo, offer the used
contacts in reverse order. Calendar and root are known for each run.

In the anonymous arm each matching is drawn uniformly given the previous
ones, rejecting repeated partners. There are no coordinates. Three
draws and eight sampled starting sites per draw were used per size.
Every one of the 72 histories reached all sites. Half and full times
below are medians with observed ranges.

| Stations | Half reached | All reached |
|---:|---:|---:|
| 1,024 | 12 (12–13) | 17 (16–18) |
| 16,384 | 18 (18–18) | 23.5 (23–24) |
| 196,608 | 23 (23–23) | 29 (29–30) |
| 196,608 with cubic calibration | 91 (91–91) | 144 (144–144) |

The calibration deliberately supplies a periodic 32 × 32 × 32 array
of cells. Each cell has six stations in a ring. Two matchings alternate
the ring edges. The third links opposite ports across neighboring cells.
We used one root per port, with cell translations equivalent. The median
volume at each time gives the following slopes, **before** taking any
averages across different time windows.

| Rounds | Anonymous counts | Exponent | Cubic counts | Exponent |
|---|---:|---:|---:|---:|
| 4 → 8 | 14 → 108 | 2.95 | 14 → 80 | 2.51 |
| 8 → 16 | 108 → 5,105 | 5.56 | 80 → 580 | 2.86 |
| 12 → 24 | 752 → 139,468 | 7.53 | 252 → 1,896 | 2.91 |
| 24 → 48 | 139,468 → 196,608 | saturating | 1,896 → 14,736 | 2.96 |
| 32 → 64 | full | saturated | 4,364 → 34,604 | 2.99 |

The finite anonymous samples show scale dependence. The branching
recurrence, not a fit to these samples, establishes exponential growth
for the optimum. All 78 histories also passed an independent replay
scanning every enabled contact. Permuting the labels and doubling the
slot duration preserved arrival order and doubled arrival times for a
root on each of the nine anonymous graphs and the calibration.

### Can every observer be equivalent?

Two analytic controls show what the cost model leaves undecided.

* **Any integer growth dimension d ≥ 2 at three partners.** Replace
  the six-site ring by a 2d-site ring, one outward edge per oriented
  axis. One hop changes the cell index by at most one axis step.
  Conversely, any chosen axis step takes at most d internal hops and
  one outward hop. Each hop waits at most three slots including travel.
  The reachable cells therefore contain and are contained in lattice
  balls of radii proportional to t up to constant delays. Bounding
  those balls between cubes gives order t^d on the infinite array,
  or before wraparound. This construction inserts the desired axes.
  It demonstrates nonuniqueness at the same per-site cost.
* **Exponential growth with no special root.** Fix any horizon R.
  Take the finite set of strings of length at most R on three letters
  with no adjacent repeats, including the empty string. Each letter
  defines a permutation that removes itself from the front when present,
  otherwise prepends itself if there is room, otherwise fixes the
  string. Each is its own inverse. Make one station per element of the
  finite permutation group they generate. In slot A, B or C pair each
  element with its right product by that generator. These are three
  distinct perfect matchings. Left multiplication moves any root to
  any other and preserves all three matchings. Distinct reduced words
  through length R give different permutations, as seen by their
  action on the empty string. Paths that do not immediately retrace an
  edge thus have no collisions through R. Every newly reached station
  sees its two remaining ports in the next two slots. The optimal
  Fibonacci growth is attained from every root for this entire horizon.
  This is an existence proof, with potentially enormous network size.

Symmetry among observers and a finite contact speed are still consistent
with different growth laws.

## Cost ledger and limits

For one coherent phase test the construction uses 4N spin slots,
N−1 forward and N−1 return transmissions, 5N local encoding gates
and 5N inverse gates, one seed rotation and one X measurement.
The ledger counts 12N−1 gates before detection, treating each contact
as one controlled flip. With an explicit final basis rotation plus Z
detection this is 12N gates, eight local layers including the seed and
basis rotation, plus twice the one-way contact rounds. A carrier
implementation can reuse the logical payload slot during transit. A
model with extra channel buffers must provide up to ⌊N/2⌋ concurrent
carriers. With point-to-point propagation the sum of path lengths
traversed during one test is 2(N−1)cτ for flight time τ. The schedule
allows waiting. For local layer time δ and contact processing overhead
η the serial critical path is 8δ + 2t(τ+η), before reset and detection.

At N = 196,608, three-partner construction takes 48 communication
rounds including return. The anonymous network takes a median 58,
the supplied cubic network 288. The latter two each provision 294,912
links and activate 196,607 distinct tree links, leaving 98,305 unused
for the chosen root. The growing tree provisions only the 196,607 it
uses. All three require 786,432 spin initializations and 393,214
transmissions per test. As one explicit control cost, storing the
forward schedule as source, destination and slot requires at most
(N−1)[2⌈log₂ N⌉ + ⌈log₂(t+1)⌉] bits plus headers. Reverse it for
collection. Provisioning, clock distribution and schedule loading are
assumed complete before the phase choice. They have no physical price
specified here. A schedule tailored to the source cannot be presumed
available instantly for an unknown source.

One ideal read suffices for the deterministic sign. To bound a real
implementation, per-gate operator error at most 0.05/(12N) suffices
for sign expectation error at most 0.1 by telescoping, assuming perfect
reset, detection and lossless transport. Additional loss, noise,
repetitions or active storage have to be charged separately. The test
does not estimate laboratory energy, loading delay or noise tolerance
from a device. No large quantum apparatus was simulated.

**Implication.** The coordination limit in 006 bounds how far the
hierarchy can be observed. Light-speed contacts make that bound a
function of causal reach. They supply no reason for independently
expanding paths to meet at the rate needed for cubic growth. The
next discriminating question is whether an independent physical rule
for channel capacity or repeated encounters forces that rate across
scales and observers. Choosing a wiring penalty from a three-dimensional
embedding would already supply the desired conclusion.
