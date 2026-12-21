# What geometry can one listener recover?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B listening.py --verify && python3 -B listening_check.py && python3 -B listening_view.py
Research-Gate: diagnostic local recovery bound and matched detector tests

[Move the deadline](listening.html) · [Frozen test](LISTENING_PLAN.md) · [Ledger](listening.json) · [Transport model](CONSERVATION.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**No stable three-dimensional growth emerged from local recovery.**
The observer did see a very different neighborhood from the set of
possible paths. At one receiver in a 196,608-station network, every
other station could reach it by step 32. Only 189 could deliver a bit
at 95% accuracy with 256 launches. This held at each of the three
anonymous three-port receivers tested at that size.

**The observer can measure an aggregate property of the entire network
by listening for its own return.** For one launch, add the probabilities
that a probe sent from the receiver has still not returned after steps
1 through T. That sum is exactly the total information the listener can
recover from all other possible senders, tested one at a time. No map is
needed for this prediction. The sum grows at most linearly with time,
even on a supplied cubic network.

## The observation

Keep the lossless three- and four-port walks of [008](CONSERVATION.md).
Choose a listener. In each experiment only one other station sends a
fair classical bit. The source makes r independent launches of that bit,
each a single excitation in a uniformly random port. No cloning of a
quantum state is required. All other sites pass the signal along without
decoding or regenerating it. The listener watches all its ports after
every step, removes arriving amplitudes and keeps the first label it
detects. After a silent deadline it guesses. It sees no map, sender ID,
transmission probability or calibration table. It knows the deadline
and trial boundaries. Source identities are available to the scorer.

Let h be the probability of at least one detection by T on one launch.
In r launches the probability of receiving the label is

    q = 1 − (1 − h)^r.

The exact optimal bit accuracy for these local records is (1+q)/2.
The information in the complete record is q bits. Detection identifies
the bit perfectly, and the erasure probability and timing are independent
of the label. Storing all captured amplitudes coherently cannot improve
the decision for this absorbing protocol. The detected sectors of the
two labels are orthogonal and the local vacuum is identical. Tracing
out the undetected excitation removes coherence between these sectors.
Erasing the label gives chance accuracy, even if the arrival time is
known. Active feedback and different scattering laws are outside this
optimality statement.

We counted two volumes. The first counts senders with q ≥ 0.9, hence
accuracy ≥ 95%. The second sums q over **all** other senders, including
weak ones. The latter sums information from alternative experiments.
A single unknown bit never delivers thousands of bits in one run.
Neither measure asks the receiver to identify the sender.

## Results

Medians over the three anonymous receiver trials per condition at
196,608 sites. All 196,607 possible senders had a structural path by
step 32 in these panels. Columns count reliable senders at that deadline.

| Network | 1 launch | 16 launches | 256 launches | 4,096 launches |
|---|---:|---:|---:|---:|
| Three ports | 0 | 9 | 189 | 3,088 |
| Four ports | 0 | 4 | 160 | 1,579 |
| Four ports with forced squares | 0 | 6 | 166 | 3,150 |

Changing the repeated encounters mattered. With 4,096 launches, the
square network supported almost twice as many reliable senders as the
other four-port network. With 256 launches the difference was six.

### Does doubling time multiply the reliable count by eight?

At 256 launches, counts including the two supplied cubic controls.
The controls use six receiver positions. Comparisons are within a row
since a step takes one flight slot per port plus local processing.

| Network | Sites | 1 | 2 | 4 | 8 | 16 | 32 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three ports | 196,608 | 3 | 9 | 45 | 93 | 189 | 189 |
| Four ports | 196,608 | 4 | 16 | 160 | 160 | 160 | 160 |
| Forced squares | 196,608 | 4 | 14 | 92 | 120 | 159 | 166 |
| Three ports, fresh | 24,576 | 3 | 9 | 45 | 93 | 189 | 189 |
| Four ports, fresh | 24,576 | 4 | 16 | 160 | 160 | 160 | 160 |
| Forced squares, fresh | 24,576 | 4 | 14 | 92 | 122 | 165 | 171 |
| Three ports, cubic | 24,576 | 3 | 9 | 40 | 134 | 281 | 444 |
| Four ports, cubic | 24,576 | 4 | 12 | 60 | 116 | 295 | 650 |

Even a cubic layout does not guarantee a cubic **reliable count**.
Conversely, one short window can look cubic without that layout.
In the largest three-port panel, summed information at 256 launches
went from 44.99 bits at step 4 to 366.52 at step 8. The doubling
exponent was 3.03, then 2.17, then 1.45. Reliable counts in those
windows had exponents 1.05, 1.02 and 0. With zero reliable senders
the exponent is undefined. The ledger retains each case and both slopes.

### What does continuous listening buy?

Step 32, 256 launches. The best snapshot gets the most favorable
measurement time separately for each sender. The fixed-port control
retains port zero from 008 and listens throughout. The others randomize
the starting port. Monitoring changes subsequent evolution.

| Network | Final snapshot | Best single time | Full window | Fixed port |
|---|---:|---:|---:|---:|
| Three ports, large | 6 | 93 | 189 | 141 |
| Four ports, large | 0 | 160 | 160 | 120 |
| Squares, large | 0 | 120 | 166 | 152 |
| Three ports, cubic | 6 | 118 | 444 | 468 |
| Four ports, cubic | 0 | 147 | 650 | 662 |

The fixed-port comparison changes which senders are readable. Even
the direction of the change depends on the network. A snapshot misses
brief visits. Adding independent snapshot probabilities would double
count returns and neglect the detector's effect.

## A map-free return identity

Let U be one unitary propagation step, P project onto the p channels
of the receiver, and Q = I − P. Work on path amplitudes alone because
both bit labels propagate identically. The first-arrival operator is

    G_t = P U (Q U)^(t−1).

The missing Q after the final step is intentional. For each sender j,
let P_j project onto its p starting ports. With uniform port choice its
first-hit probability at t is ‖G_t P_j‖²_F / p, the sum of squared
matrix entries divided by p. Summing over all starting sites, including
the listener, gives a_t = ‖G_t‖²_F / p. Its own first-return probability
is f_t = ‖G_t P‖²_F / p.

Unitarity gives a₁ = 1. The recursion G_{t+1} = G_t Q U gives

    a_{t+1} = a_t − f_t.

Subtracting the listener from the possible senders at step t leaves
a_t − f_t = 1 − Σ_{s≤t} f_s. Therefore if τ is the first return time
of a locally launched probe under this same monitoring rule,

    Σ_{j ≠ listener} h_j(T) = Σ_{t=1}^T Pr(τ > t)
                           = E[min(τ − 1, T)].

This holds separately for each receiver, without averaging over sites,
symmetry, or assuming that a probe must eventually return. It predicts
a sum. It cannot reveal how information is distributed among senders.
Use repeated probes to estimate the expectation. A single return is
a sample. For example the largest three-port panel at step 32 yielded
23.813 aggregate bits per set of one-launch tests, versus 31.999 for
the anonymous four-port panel.

### What this rules out

The one-launch increments are nonincreasing survival probabilities
between zero and one. Thus even finite-window doubling cannot multiply
this sum by more than two. With multiple launches q ≤ r h gives

    Σ q_j ≤ rT,
    reliable senders ≤ T / [1 − 0.1^(1/r)].

At 256 launches and step 32 the second bound is 3,573 whole senders.
The 189 observed are well below that ceiling. The bounds hold with
arbitrarily many stations. With a fixed launch port a factor p on the
right suffices. Cubic scaling cannot persist at fixed resources per
message in this model. For a family with reliable count proportional
to T³, the bound would require at least order T² launches or a change
of protocol. This does not say every measured exponent must be ≤ 1
for a threshold count. Many weak senders can cross a threshold at once.

### If the source stays fixed and the possible listeners change

The detectors now belong to different counterfactual experiments. They
must not all be inserted simultaneously. Let x_t be the freely evolved
unit vector and y_t the surviving, unnormalized state with just detector
P present. Starting from the same input, y_t = Q U y_{t−1}. Write
z_t = P U y_{t−1}. Then h = Σ ‖z_t‖² = 1 − ‖y_T‖². Telescoping the
overlap of x_t with y_t gives

    0 ≤ ‖x_T − y_T‖² = 2 Re Σ ⟨P x_t, z_t⟩ − h.

Cauchy–Schwarz gives h ≤ 4 Σ ‖P x_t‖². Summing over alternative sites
bounds the aggregate by 4T, also after averaging launch ports. The same
linear obstruction survives this change of viewpoint. This paragraph
is an analytic bound, separate from the fixed-listener numerical panel.

## Is reliable arrival time a distance?

Take the four-port collision-free family in [008](CONSERVATION.md).
At distance d there are 4·3^(d−1) sites. One uniformly launched
excitation follows the unique route to a given observer with probability
1/[4·3^(d−1)] at step d. There are no later arrivals on the infinite
tree because immediate reversal is forbidden. On finite realizations
this argument holds through any specified collision-free horizon.

With 16 launches a one-link message is correct with probability
99.499%. A direct message across two links is correct with probability
87.573%. Pick successive sites A, B, C. Each neighboring pair passes
the 95% test in one step. A to C fails even by step two. Thus the
minimum deadline for reliable reception violates the triangle inequality.
A relay at B would decode, prepare and transmit a new message. That
consumes extra resources and changes the experiment.

The same family shows why a change of detector can reveal more layers
without fixing a dimension. A shell becomes reliable only once its
per-site probability reaches 1 − 0.1^(1/r). At 256 launches the fourth
shell qualifies but the fifth does not. The first four shells contain
4 + 12 + 36 + 108 = 160 sites, exactly the plateau in both anonymous
four-port panels. The agreement does not prove they are trees.

## Verification and cost

* [Scorer](listening.py) propagated the detector rows backward to get
  every sender's exact-model probabilities numerically. It also tracked
  allowed paths without amplitudes, and separate uninterrupted snapshot
  evolution. The decoder itself receives only local outcomes. There
  were 30 listener cases, 2,285,538 other-source cases and six deadlines.
  These are probability calculations, with no Monte Carlo selection.
* [Independent replay](listening_check.py) launched directly on three
  fresh 32-site networks, checking every source and launch port through
  step 16, relabeling, norm accounting, erased labels and the return
  identity within 1e-9. On the full panel, forward probes starting only
  at each receiver predicted all 180 one-launch aggregates to the
  ledger's six-decimal rounding precision. No full-size hardware runs.
* One serial message costs up to rT propagation steps, prT flight
  slots and rT local arrival checks. At N stations the full schedule
  allows N scatters and pN/2 pair exchanges per step. Initialization,
  random port selection and a fresh excitation are needed per launch.
  The receiver needs only a flag and the bit, plus timing. Full-window
  coherent storage could reserve pT channels per launch. The best
  snapshot is an oracle comparison without a calibration bill.
  For the 189-sender example one message allows 8,192 steps or 24,576
  flight slots. Parallel copies require extra channels. Early clicks
  can end a trial. We assume ideal labels, synchronized trials, no
  false detections, and no other active senders. The quoted accuracy
  is conditional on each source, not a confidence interval for a
  survey of every site.

**Implication for the standing question.** The listener can infer its
total one-launch access from its own return statistics. A spatial
interpretation still requires a principle for composing local observations
into distances. The next falsifier is to allow local relays, charge every
new preparation and delay, and test whether reliable neighborhoods then
give a consistent metric across observers without a supplied layout.
This experiment sets no bound on the number of physical spatial axes.
