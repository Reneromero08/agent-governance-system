# What does an echo measure?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B echo_dimension.py --verify && python3 -B echo_check.py && python3 -B echo_view.py
Research-Gate: diagnostic blind return tests and exact counterexamples

[Compare the echoes](echo.html) · [Frozen test](ECHO_PLAN.md) · [Ledger](echo_dimension.json) · [Local listener](LISTENING.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**The observer can recover a scaling law from returns alone. A law
that reads as three need not mean three spatial dimensions.** Four
weighted networks with different volume growth give exactly the same
return times, including the probability of never returning. Their
inferred dimension approaches three. The common feature is the total
weight the motion assigns to each distance shell.

At radius 63 the four networks contain **64, 2,731, 149,797 and
8,947,849 stations**, counting the origin. No number of first-return
samples there distinguishes the four laws. This is an analytic
counterexample with an explicit radial bias. It is separate from the
anonymous tests, which use identical unweighted links.

## Blind test

Launch one probe from a station. At every tick it waits with probability
1/2 or takes a uniformly chosen link. This memoryless experiment is a
second instrument alongside [009's coherent walk](LISTENING.md).
Immediate stays count as returns at tick one. Record the first time
the probe comes back, or silence through 512. The decoder gets the
histogram and the number launched. It sees no coordinates, network
size, connectivity, walk paths or calibration label.

Write f(t) for the probability of first return at t and u(t) for the
probability of being back at t if allowed to continue. The walk
restarts statistically on arriving home. Partitioning trajectories by
their first return gives

    u(0) = 1
    u(t) = Σ_{j=1..t} f(j) u(t−j)
    d_s(t) = −2 log₂ [u(2t) / u(t)].

This last quantity is a scale-dependent **spectral dimension**. If
diffusion spreads over a radius proportional to √t and the probability
is comparable over a volume proportional to radius^d, then u(t)
scales as t^(−d/2). Under those additional assumptions the exponent
can indicate d. Different transport or density can change that
interpretation. Substituting f directly for u has no such justification.

The [decoder](echo_dimension.py) was frozen by protocol before scoring.
The rule requires all last three exponents within 0.25 of three. The
same tolerance tests the correct dimension of each calibration. Each
anonymous row below is the median of three separate networks and roots
from 009 at 196,608 stations. These have no assigned spatial embedding.
The calibration generator supplies periodic cells with a 2d-station
ring, its opposite internal matching and external links to adjoining
cells. All three controls have four partners per station. Side lengths
are 32, 24 and 16 for d = 2, 3 and 4.

| Probe environment | 64→128 | 128→256 | 256→512 | Near-three test |
|---|---:|---:|---:|---|
| Anonymous, three ports | 7.731 | 9.474 | 0.834 | 0/3 |
| Anonymous, four ports | 9.208 | 0.333 | <0.001 | 0/3 |
| Anonymous, forced squares | 9.667 | 4.847 | 0.024 | 0/3 |
| Supplied 2D | 2.082 | 2.031 | 2.014 | Miss |
| Supplied 3D | 3.330 | 3.132 | 3.054 | Miss |
| Supplied 4D | 4.638 | 4.382 | 4.143 | Miss |
| Four weighted counterexamples | 2.942 | 2.971 | 2.985 | All pass |

**The calibration limits the negative finding.** Only the 2D control
passed the full test for its own dimension. The 3D and 4D controls
approached their target but missed the early cutoff. We kept the
registered window. The absence of a pass on anonymous networks alone
cannot rule out a hidden three-dimensional geometry. The exact
ambiguities below are the stronger result.

In the finite anonymous panels the late return probability approached
the uniform floor 1/196,608. A flat echo gives exponent zero. This
describes mixing at the available size, not a measured zero-dimensional
space. The forced-square median also looked close to three at 8→16
(2.895), then reached 4.042 in the very next window.

### Cost of a return survey

The noiseless comparison uses numerical probability propagation, with
separate monitored and unmonitored ensembles agreeing through renewal
within 1e-9. We also sampled 64 multinomial histograms of a million
launches each per case, with the no-return bin retained. All 768
synthetic surveys are represented by their slopes in the ledger. Of
576 anonymous surveys none passed for three. Of the supplied controls,
64/64, 1/64 and 0/64 passed for their own dimension, respectively.
One near-three pass under noise does not repair the failed exact-law
calibration.

One such survey costs at most 512 million sequential probe ticks plus
initialization, timing and detection. At step 512 the three-port
anonymous law predicts only about 0.32 first arrivals in that particular
bin per million launches, versus about 10.28 for the cubic control.
Most useful information comes from earlier times. These are simulated
surveys. Local random choices at every tick replace the coherent
scattering rule. This probe consumes randomness, so its cost and law
must be kept distinct from the reversible walk.

## Can the original quantum observer do this?

The 009 return probability sums over multiple coherent channels.
At a station with p ports write F_j for the p by p matrix of first-return
**amplitudes** at step j and M_t for unrestricted return amplitudes.
Split paths at their first visit before squaring.

    M_0 = I,     M_t = Σ_{j=1..t} M_{t−j} F_j.

The recorded first-click probabilities ‖F_j‖²_F/p discard the relative
signs and the returning port relation. Applying the scalar renewal
formula to these probabilities led to maximum absolute errors of
0.17115, 0.00000005649 and 0.005487 in unrestricted return probability
through step 32 on the first large example of each anonymous family,
in table order. Matrix renewal reproduced all three within 1e-9.

**A positive connection to phase.** On the three-port reflection
rule, signed echoes alone suffice to reconstruct the memoryless
return law. Let A embed each station as the equal superposition of
its ports, S exchange partners, and P = A† S A be ordinary random
walk transition. With U = S(2AA† − I), we have U A = S A and
U S A = 2 S A P − A. Hence A† U^j A obeys the Chebyshev recurrence
with initial values I and P. If m_j is its diagonal element at the
observer, the local return for the walk with half its steps waiting is

    u(t) = 4^(−t) Σ_{j=−t..t} binom(2t,t+j) m_|j|.

To verify, on each eigenvalue cos θ the sum is the binomial expansion
of cos^(2t)(θ/2). It equals [(1+cos θ)/2]^t. The numerical transform
matched the independently propagated diffusive law through all 32
steps to 1e-9. The observer needs a local phase reference and separate
coherent trials, or the complex first-return matrices. Return-time
counts alone do not supply these signed amplitudes. We make no such
claim for the four-port mixer.

## Why even a perfect three can be ambiguous

### Equal return times at every horizon, different growth powers

This falsifier allows different link weights and a distinguished
starting point. Construct a tree by growing outward one layer at a
time. A station at radius r has b children if r+1 is a power of two,
otherwise one. Choose b = 1, 2, 4 or 8. For r ≥ 1 the size of shell r
is b^(1+⌊log₂ r⌋). Consequently the count through radius R grows as
R^(1+log₂ b), up to fixed factors.

In every tree give the probe the same radial rule. At radius r it waits
with probability 1/2, steps inward with probability r/[4(r+1)] and
steps outward with probability (r+2)/[4(r+1)], choosing a child
uniformly. Each radial trajectory has exactly the same probability
in all four trees. That includes every first-return event. The radial
coordinates are **built into this counterexample**, never inferred by
the decoder. The rule imposes a bias that we did not derive from
conservation.

The source of the common three can be identified exactly. Give each
shell reversible weight (r+1)² divided equally over its sites.
The flow through each edge is equal in both directions because the
outward shell flow is (r+1)(r+2)/4, also the inward flow of the next
shell. Summing these weights to R gives order R³ even when the site
count grows with a different power. This is a reversible measure,
not a normalized probability on an infinite tree.

Every path from zero back to zero has the weight of a symmetric lazy
walk on a line that avoids −1. The successive ratios of r+1 telescope.
Reflecting the paths that hit −1 subtracts the unrestricted paths
ending at 2 from those ending at zero. Thus

    u(t) = [binom(2t,t) − binom(2t,t+2)] / 4^t
         = Catalan(t+1) / 4^t.

The successive ratio is 1 − 3/(2t+6). Summing its logarithm from
t to 2t−1 gives −(3/2) log 2 + O(1/t), so the inferred dimension tends
to three. [Independent checks](echo_check.py) recovered the first-return
coefficients with integers through 512 and simulated all individual
sites needed for the first 16 steps in every tree. The cubic quantity
here is the total shell weight accumulated with radius. It does not
determine the number of independent spatial directions.

### Equal links and any finite listening deadline

Keep the same four links and local rule as the 3D calibration. Compare
an infinite array of cells with one whose last direction loops after
L cells. Their large-radius volume powers are three and two, respectively.
Each cell has six stations at bounded internal distance, so counting
cells gives those same powers for station counts.

A closed path that differs between the arrays has to wrap around the
short direction. It needs at least L ticks. For any deadline T choose
L > T. Through T every returning path lifts to an identical path with
the same ports, weights, phases and first visit home in the other
array. Even unlimited repetitions at that deadline give identical
statistics. These are constructed controls with a supplied layout.

In finite illustrations of size 11 × 11 × 5 and 11 × 11 × 13 cells,
we checked 24 ticks from station 2. The first difference appeared
at tick 10 in both probes. Each external step reverses the orientation
and the route must end at the original station. The first-return
probability differed by 1.863 × 10⁻⁹ and the largest first-return
amplitude difference was 0.004115. Permuting the short network's
station labels preserved the diffusive records for 512 ticks and the
coherent matrices for 32.

### Equal links and all times, different neighborhoods

An additional analytic check after the plan asks how much a single
observer misses even on a tiny network. Put two hubs O and H and four
points numbered 0 to 3 on the left. On the right put all six unordered
pairs of these points. Connect O to the three pairs containing 0 and
H to the rest. Each pair also connects to its two points. In a second
network keep the hub links and connect each pair to the two points
outside that pair instead. Every station has three links. Assign the
links three matching colors and align the ports at O.

From O, **four** points are two steps away in the first network and
**three** in the second. Yet every return measurement above agrees.
Let Q act as J/2 − I on the four points, with J the four-by-four
all-ones matrix, and as identity elsewhere. Q is orthogonal and takes
each two-point indicator to its complement. Thus the adjacency
matrices satisfy D′ = Q D Q. Q fixes O and all three neighbors, so
all powers of the lazy transition have the same entry at O.

For the coherent reflection walk, label each port by its oriented
edge |x,y⟩. Expand powers of U in products of S and AA†, using
S² = I. Between projections the only nontrivial station factor is
A† S A = D/3. At either end A† applied to |O,y⟩ or its reversal
selects O or y up to normalization. Q fixes both. Terms with no
projection are identity or reversal and also agree. This gives
identical unrestricted matrices for every time and port pair.
Matrix renewal then determines identical first-return matrices
recursively. The [checker](echo_check.py) verifies the conjugation
and both sets of scaled amplitudes with exact integers through tick
64, and compares diffusive laws through 512. This example concerns
local structure. It makes no claim of distinct asymptotic dimensions
for finite graphs.

## What to ask next

Returns describe the interaction of motion with its environment.
Even a complete record at one station can leave different numbers
of places nearby. [Neon's contact comparison](../../../../_refactor/handoffs/NEON-20261221100500.md)
asks which local relations constrain growth. Inferring those relations
from one station is a separate inverse problem.

Keep the goal open. A sharper intervention would let one probe leave
a marker away from home and measure how that changes the echo. Start
with the indistinguishable pair above. Charge for finding, marking and
revisiting the site without a map. Check whether the measured change
predicts an independent count of nearby stations. More time at the
same station alone cannot settle this pair.

OFF-FRAME for a complexity crossing. These experiments do not establish
the physical dimension of the universe or a mechanism selecting three.
