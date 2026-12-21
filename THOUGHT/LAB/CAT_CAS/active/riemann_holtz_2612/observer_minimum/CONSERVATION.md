# Does conservation make paths meet in three dimensions?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B conservation.py --verify && python3 -B conservation_check.py && python3 -B conservation_view.py
Research-Gate: diagnostic exact transport identities and forced collision counterexamples

[Change the network and time](conservation.html) · [Frozen test](CONSERVATION_PLAN.md) · [Ledger](conservation.json) · [Light-speed test](CAUSAL.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**Information conservation constrains intersections. It does not select
three spatial dimensions in this model.** A reversible junction cannot
let two orthogonal inputs overlap in exactly one output channel. Their
contributions must cancel in the inner product across multiple channels.
But branches of one input can separate for as long as desired. Even if
we require almost every path to share an output with another path, the
number of reachable stations can still grow exponentially.

The most useful distinction for the observer is between **where a signal
can go** and **how much of it can be read at one place**. At step 16 in
the largest anonymous three-port panel, histories reached 124,722
stations in total. The coherent signal was as concentrated as a uniform
distribution on about 31 stations by the measure below. Only seven
stations had even a 1% chance of catching it. These are medians.

## What was conserved?

[007](CAUSAL.md) already used reversible gates. It distributed a phase
among many systems. Here a stricter experiment transports just **one**
excitation carrying either value of a binary label or their arbitrary
superposition. It can start entangled with an inaccessible reference.
There is one channel per station port, each able to hold vacuum or one
of two labels. No supply of fresh targets, resets or discarded records
during propagation. The probability at each site is a sum over its ports.

At every station mix the incoming ports by the same unitary matrix.
Exchange channels along matching A, then B, then C, then D if present.
Wait for all exchanges before scattering again. Each port always joins
a distinct partner, with one light-path delay per slot as in 007. Each
step therefore takes p contact delays plus local processing for p ports.
No coordinates, distances or preferred directions are inputs to the
anonymous tests. A fixed speed rescales the duration of a step.

The walk acts identically on both labels. On the single-excitation sector
one step is a product of local orthogonal maps and a permutation. Its
inverse undoes the permutation and transposes the maps. The model has
a finite unitary extension on the entire register. At a junction leave
vacuum and sectors with two or more local excitations unchanged, and
use the stated mixer in its single-excitation sector. The exchanges
swap complete channel registers. This extension preserves excitation
number. We test single-excitation transport only.

For a uniform classical bit the receiver at station i sees either that
bit, with probability q_i, or vacuum. Its information is q_i bits and
its best single-shot success is (1+q_i)/2. The sum of these local
information values is one bit for this erasure model. For an unknown
quantum label the state conditional on arrival carries the label intact.
One detection uses up the excitation. Probabilities are predictions
across preparations, never simultaneous copies of the bit. At threshold
δ at most 1/δ stations can each catch it with probability ≥ δ. Applying
this particular information sum to arbitrary entangled states would be
unjustified.

## A local rule that forces cancellation

Let columns u,v of a unitary describe distinct incoming ports. Then
Σ conjugate(u_j) v_j = 0. A single nonzero summand makes this impossible.
In particular, with three ports, a zero diagonal and splitting into
both other ports would give every pair of columns exactly one shared
output. Even complex phases cannot fix this. We used the reversible
three-port matrix 2J/3 − I, with J all ones, which permits reflection.

Four ports permit splitting into all three other ports with no immediate
return. In A,B,C,D order use this matrix divided by √3,

      0   1   1   1
      1   0   1  −1
      1  −1   0   1
      1   1  −1   0

The integer columns have squared norm three and cross products zero.
For instance, enter at A and take two routes round a square where C
and D commute. CD and DC meet at the same station in different channels.
At the next scatter the two contributions exiting A have amplitudes
−1/√27 and +1/√27. The contributions exiting B are both +1/√27.
The probabilities are **zero and 4/27**. Erasing the relative phase
would give 2/27 at each exit. This example uses the isolated square
in the exact construction below, with no additional short paths.
[Try the two exits](conservation.html).

## Causal reach and the actual signal

V(t) counts distinct stations reached through step t by any allowed
history, including histories whose amplitudes cancel. Count shared
histories at t by asking how many of the 3^t path strings end at a
station, or at a specific port, occupied by at least two strings.
Sharing a station alone need not give interference. The fraction counts
paths equally, without weighting by the resulting quantum probability.

The effective station count P(t) = 1/Σ q_i² is the reciprocal of the
probability of two independent detections landing at the same station.
It need not be an integer. Dephasing after every step replaces matrix
elements by their squared magnitudes in a classical probability update.
That control loses coherence to an unobserved environment.

In the anonymous panels each of three seeds generates a fresh contact
network and root. Every matching is drawn uniformly subject to distinct
partners from earlier matchings. To force intersections, partition the
same number of sites into randomly grouped four-cycles for A,B and
independently for C,D, rejecting repeated partners. Both four-port arms
pay identical link, scattering and storage costs. The supplied cubic
controls reuse the six-station cells of 007 with an opposite internal
partner added for port D. Only those controls have supplied axes.

### The direct intervention

At 196,608 stations, medians of three runs per condition, step 8.

| Four-port network | V(4) | V(8) | Paths sharing a port at 8 | P(8) | P(8) dephased |
|---|---:|---:|---:|---:|---:|
| Anonymous | 121 | 9,607 | 44 / 6,561 | 6,283.28 | 6,361.27 |
| Forced squares | 80 | 2,772 | 5,657 / 6,561 | 522.56 | 958.19 |

The loops reduced reach and concentrated the signal. Even at **86.22%**
shared paths, doubling time multiplied reach by **34.65**. Uniform
cubic growth would give a factor of eight. Only 1.41% of the available
stations had been reached in this forced panel by step 8. Both arms
reached the finite system limit by 16, so later slopes can mislead.

### Does a near-three slope persist?

Each entry is log₂ of the ratio of median V at the two times.

| Network | Stations | 1→2 | 2→4 | 4→8 | 8→16 |
|---|---:|---:|---:|---:|---:|
| Three ports, anonymous | 196,608 | 1.32 | 2.20 | 4.06 | 7.35 |
| Four ports, anonymous | 196,608 | 1.70 | 3.22 | 6.31 | 4.36¹ |
| Four ports, forced squares | 196,608 | 1.58 | 2.74 | 5.11 | 6.15¹ |
| Three ports, supplied cubic | 24,576 | 1.32 | 2.04 | 2.66 | 2.83 |
| Four ports, supplied cubic | 24,576 | 1.46 | 2.27 | 3.03 | 3.09 |

¹ Saturated by step 16. The [ledger](conservation.json) retains all
sizes including 3,072 and 24,576 anonymous cases. The [viewer](conservation.html)
compares like sizes. The cubic control illustrates a supplied geometry.
Even its four-port effective count has a doubling exponent of only 1.26
from 8 to 16. Reach and concentration answer different questions.

## Two exact falsifiers beyond finite fits

**No meetings for one expanding input.** Label a history by its successive
exits. With the four-port mixer no letter can immediately repeat. Start
in A. On anonymous fresh contacts every distinct allowed word reaches a
distinct station. Each step has three choices. There are 3^t occupied
stations at step t, each with probability 3^−t. Hence P(t) = 3^t and
V(t) = (3^(t+1) − 1)/2. The bit is preserved exactly. No local receiver
gets a full copy. The same construction works for any desired finite
horizon with no special root, as described below.

**Intersections almost everywhere.** Impose only A² = B² = C² = D² = 1,
AB = BA and CD = DC. Use reduced strings of alternating blocks from
{A,B,AB} and {C,D,CD}. A step in the current family toggles that letter
in the final block, removing an empty block. A step in the other family
starts a new block. These permutations are involutions and give a square
at every station for each family. No lattice coordinates are used.

Two facts hold simultaneously.

1. Among any three successive exits, choose the first from the family
   opposite the previous exit, the second its commuting partner and
   the third from the other family. There are four such choices out of
   27. Swapping the first two letters gives another allowed path with
   the same final port and station. Apply this to disjoint triples. The
   fraction of paths with no companion is at most (23/27)^⌊t/3⌋.
   It tends to zero.
2. A word that switches families at every step after the first has t
   blocks. No other length-t word can reach that endpoint because every
   step must add a block. Thus at least 3·2^(t−1) stations have a unique
   nonzero amplitude there. This proves exponential growth of occupied
   support even as almost all histories meet. This subset alone carries
   only (2/3)^(t−1) probability. The proof gives no exponential lower
   bound on P for the square family.

For finite, equivalent observers, use the permutation construction
of [007](CAUSAL.md). Keep words of reduced letter length up to R for
the free case. For the square case keep up to R **blocks**. Each family
acts in four-element sets consisting of the shorter prefix and its
three possible appended blocks. At the cutoff leave a missing family
action fixed on the singleton prefix, so its two generators still
commute. Form the finite group of these permutations. Use group elements
as stations and pair stations by multiplying by each generator. Each
matching is fixed-point free on the group, even if the generator fixes
some auxiliary strings. The empty string distinguishes all required
reduced forms through R steps. Multiplication on the opposite side
maps any station to any other while preserving the matchings. Thus
arbitrary finite horizons, exact conservation and observer equivalence
are compatible with both examples.

## Checks, costs and limits

[Main replay](conservation.py) counts paths, amplitudes and dephased
weights with exact integers through step 16. A common amplitude
denominator is 3^t or √(3^t), respectively for three or four ports.
Squared weights never exceed 9^16 in total. Floating point enters the
summary ratios and plots. All 39 runs (27 anonymous including forced
squares, 12 cubic) checked local and global norm at every step, then
recovered the initial channel exactly by inversion. Relabeling one
case per panel preserved the diagnostics.

[Independent check](conservation_check.py) enumerated all histories
through eight steps on three fresh 32-station networks and the abstract
word examples through ten. It verified the full channel map with
complex inputs, a two-state label entangled with a reference, and
the inverse to 1e-12. Discarding the path phase just after step one
kept total detection probability one. When the ideal inverse was
applied, return probability to the source channel fell from one to
11/27 or 1/3 for three or four ports respectively. This checks recovery
of the original channel. The internal label was never measured by that
dephasing operation.

Each run uses pN fixed port registers, pN/2 links, N local scattering
operations and pN/2 pair exchanges per step. Inversion doubles the
steps. The 196,608-station four-port example requires 786,432 registers
and 393,216 links. Sixteen steps and their inverse use 128 contact
slots, 6,291,456 local scatters and 12,582,912 exchanges. These are
logical operations. No claim about the energy or cost of embedding
the links, gate synthesis or physical hardware. A snapshot of the
whole distribution comes from simulation. To detect a signal at one
station with probability q in a single trial by time t, one must choose
the measurement time. At a fixed time, r independent preparations
give probability 1−(1−q)^r of at least one detection. One cannot
measure every branch destructively and then reverse the same run.

**Where the intuition leads.** Conservation constrains how many
independent inputs can use the same outputs and how much signal remains
locally accessible. Neither constraint supplies the scale dependence
of intersections. To get uniform cubic reach one would need the number
of newly reached stations per step to grow roughly like t² on average.
The open question is which independent physical law would enforce that
rate without putting an area or a three-dimensional layout into the
assumptions. OFF-FRAME for a complexity crossing.
