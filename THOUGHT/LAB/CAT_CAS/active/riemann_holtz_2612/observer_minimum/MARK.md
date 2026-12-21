# What can one remote marker tell us?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B marked.py --verify && python3 -B marked_check.py && python3 -B marked_view.py
Research-Gate: diagnostic intervention, information and cost

[Try six placements and 19 networks](marked.html) · [Frozen plan](MARK_PLAN.md) · [Raw counts](marked.json) · [Earlier echo test](ECHO.md) · [Goal](GOAL.md)

**A marker makes a new question possible. Do different routes end at
the same place?** The answer separated networks that gave identical
echoes forever. It also separated four different growth powers hidden
behind the same unmarked return exponent of three.

**Three did not emerge as a preferred dimension.** None of 12 networks
made without a spatial layout sustained the signal. Our positive 3D
calibration worked with ideal probabilities. At a million placements
per scale, zero of 64 two-query surveys on it even had enough nonempty
bins to calculate the required slopes. This is a limit on inference,
not a ruling about the dimension of physical space.

## Leave one marker and bring it home

A mobile probe starts at the only recognizable station, home. For t
ticks it waits with probability 1/2, otherwise taking a random link.
On regular networks link choices are uniform. On the weighted trees
we retain [010's exact bias](ECHO.md). The probe drops a single
detectable token at the endpoint and follows its instructions backwards.
If the endpoint is home, the probe retains the token and records that
fact. There are no retries or discarded launches.

The observer sends the same probe on two fresh independent routes of
length t. At the endpoint the probe flips a clean reply bit if it
sees the marker, then retraces to deliver the bit. For a home placement
it uses the home detector. Finally it replays the placement route,
picks up the marker and returns even for the home case. Reading the
marker leaves it in place. A disabled marker gives zero remote replies.

This is an active, retraced echo. Retracing uses memory and the ability
to force a reverse move. It differs from waiting passively for a probe
to diffuse home. The main experiment uses classical walks. It assumes
no entanglement, coherence, address register or coordinates. One
portable object stores a location through its position. There can be
as many distinguishable positions as reachable sites, even though
only one bit is read at a time.

### A complete example in 32 ticks

In [010's two twelve-station networks](ECHO.md), even the unrestricted
and first-return matrices of the coherent reflection walk agree for
all times. Pick any two successive **different** port numbers for
placement. That lands two hops away. Try all six such port sequences
against that single marker. Read left to right in port order 01, 02,
10, 12, 20, 21.

| Placement route | 01 | 02 | 10 | 12 | 20 | 21 |
|---|---:|---:|---:|---:|---:|---:|
| A, number of routes that find the marker | 1 | 3 | 3 | 1 | 1 | 3 |
| B, number of routes that find the marker | 2 | 2 | 2 | 2 | 2 | 2 |

Any column identifies the member of **this pair**. Placement costs
4 travel ticks, six replies cost 24 and retrieval costs 4. This uses
one drop, one pickup, six sensing operations, six reply reads and
resets, a three-bit hit counter and fixed route instructions. A
two-port word fits in four bits. Placement can be deterministic.
Scanning every column costs 192 ticks. Counting each column with weight
1/(number of hits) recovers 4 versus 3 distinct destinations, since
a site reached k ways contributes k copies of 1/k. The second shell
has this meaning here because the networks are bipartite and simple.

Averaging over placements too soon loses the distinction. A single
random query hits with probability 12/36 on both. Two independent
queries to the same marker both hit with probability 30/216 versus
24/216. Redrawing the marker between queries would give 1/9 on both.

**Check with an ordinary freely returning probe.** In a separate
calculation, suppress passage through the marked station only at tick
two. For the lazy walk the lost probability of being home at tick
four is (k/36)². Each two-hop route has probability 1/36 and the
reverse has the same weight. We checked this by inserting a diagonal
mask between the two transition squares. A loses 1 or 9 parts in
1,296. B loses 4. This verifies that the marker can change a natural
echo as well. Those are exact probability differences. Measuring one
would require repeated launches, timing the mask and handling lost
probes. The 32-tick result uses the explicit retracing protocol only.

## What the larger survey measures

Let p(x) be the probability of a t-tick outbound endpoint x. With
independent draws, a placement at x and one or two successful replies
have probabilities p(x)² and p(x)³. Sum over endpoints to get q₂ and
q₃. The remote-only probabilities subtract p(home)² and p(home)³.
The decoder receives only counts grouped by the home flag and both
reply bits. It uses neither network size nor path labels.

For equal-link regular networks the transition P is symmetric. Thus

    q₂(t) = Σ Pᵗ(o,x) Pᵗ(x,o) = P²ᵗ(o,o).

One averaged hit gives exactly the ordinary return probability after
2t. We checked all 75 regular network/time combinations. The equality
can fail with biased links. The second hit gives a third moment of the
distribution and retains sensitivity to how paths concentrate.

If endpoints have comparable probabilities over V sites then q₂ is
of order 1/V and q₃ of order 1/V². For diffusion over a distance of
order √t with V proportional to distance^d, this motivates the slopes

    d₂(t) = −2 log₂(q₂(2t)/q₂(t))
    d₃(t) =   −log₂(q₃(2t)/q₃(t)).

These are effective spreading exponents. A different transport law
can give a different interpretation. The subscript counts coincident
paths. It does not specify spatial dimension. A sustained three
requires **all three** displayed d₃ estimates within 0.25 of three.
The [ledger](marked.json) also retains the earlier 32→64 interval.
There was no choice of a favorable interval after the run.

| Case | 64→128 | 128→256 | 256→512 | Near three |
|---|---:|---:|---:|---:|
| Anonymous, three ports | 10.432 | 2.481 | <0.001 | 0/4 |
| Anonymous, four ports | 1.177 | <0.001 | <0.001 | 0/4 |
| Anonymous, forced squares | 7.974 | 0.049 | <0.001 | 0/4 |
| Supplied 2D | 2.043 | 2.019 | 2.009 | No |
| Supplied 3D | 3.187 | 3.073 | 3.034 | Yes |
| Supplied 4D | 4.537 | 4.197 | 4.073 | No |
| Weighted tree, growth power 1 | 0.994 | 0.997 | 0.999 | No |
| Weighted tree, growth power 2 | 2.064 | 2.027 | 2.042 | No |
| Weighted tree, growth power 3 | 3.159 | 3.104 | 3.111 | Yes |
| Weighted tree, growth power 4 | 4.093 | 4.134 | 4.147 | No |

Anonymous rows give medians over the three previous networks and one
fresh network per family. All four individual cases were scored. All
196,608 stations were reachable by tick 32 in each, as independently
checked by breadth-first search. Late probabilities approach uniformity
and the slopes flatten. The controls supplied periodic cells in two,
three or four dimensions only to the simulator. The 4D calibration
**failed** the frozen test for its own dimension. Excluding home hits
left the classifications unchanged, including that failure.

The 3D control also passes using q₂, which on this panel is simply
the earlier unmarked walk observed out to **1,024 ticks**. Its slopes
are 3.132, 3.054 and 3.024. The earlier unmarked test ended at 512.
The improved calibration alone offers no evidence for a marker advantage.

### Why the four weighted trees separate

At distance r the tree has N(r) sites, with N(0)=1 and
N(r)=b^(1+⌊log₂ r⌋) otherwise, for b = 1, 2, 4, 8. Site volume through
radius R grows as R^d with d = 1+log₂ b. All have the same probability
m(r) of ending in shell r because each uses the same radial transition.
The motion divides that probability equally among the sites. Hence

    q₂ = Σ m(r)² / N(r)
    q₃ = Σ m(r)³ / N(r)²
    direct return at 2t = Σ m(r)² / (r+1)².

The last line follows from detailed balance with total shell weight
(r+1)². Both marker statistics expose the hidden multiplicities.
Already one reply suffices in the ideal weighted examples. The bias,
radial structure and growth powers are supplied to these falsifiers.

We checked the radial computation against individual sites through
tick eight and independently at all eight scales using reflection of
the lazy line walk as in 010. With out-of-range binomial terms zero,

    m(r) = (r+1) [C(2t,t+r) − C(2t,t+r+2)] / 4^t.

The bracket divided by 4^t equals C(2t,t+r)/4^t times
(r+1)(4t+2)/[(t+r+1)(t+r+2)]. Thus at radii of order √t,
m(r) is of order 1/√t. More explicitly the central binomial
probability is of order t^(−1/2), and moving out r multiplies it by
the product of (t−i+1)/(t+i) for i from 1 to r. That product is
bounded by exp(−r²/(2t)) and bounded below by a positive constant
for r between √t and 2√t at large t. Since N(r) is comparable to
(r+1)^(d−1), summing m(r)³/N(r)² gives order t^(−d) for d=1..4.
The upper bound sums (r+1)^(8−2d) times a Gaussian and t^(−9/2).
The matching lower bound uses just that band of radii.

A power bound allows oscillations. Comparing 1,024 to 4,096 ticks,
which doubles the diffusion radius across one branching scale, gives
0.9997, 2.0143, 3.0424 and 4.1286 respectively. None of this derives
a particular growth power from the rule of marking.

## What the observer pays

The following accounting assumes a serial mobile probe, noiseless local
ports, a reliable home detector, an initially available marker and
fixed-duration steps. Local operations are listed separately from
travel. No physical energy, time per logic gate or hardware speed is
inferred from these units.

| Per placement | One query | Two queries |
|---|---:|---:|
| Generate and retrace placement | 2t | 2t |
| Fresh query trips, including returns | 2t | 4t |
| Replay placement, retrieve, return | 2t | 2t |
| Total travel slots including waits | 6t | 8t |
| Expected actual link traversals | 3t | 4t |
| Fresh random choices of step | 2t | 3t |
| Endpoint tests including placement home check | 2 | 3 |
| Reply preparations, reads and resets, each | 1 | 2 |
| Drop and pickup operations on a remote trial | 2 | 2 |

Every trial starts from home and ends there with the marker recovered.
There is one launch and one home check per round trip, three or four
per trial. There are two turnarounds at the placement site and one
per query. Include one home-flag write, read and reset per placement,
a conditional token operation at both placement visits, and one
histogram increment. The marker must remain readable across 4t or
6t slots between drop and pickup, plus local work. The token and
its detector are real extra capabilities. If implemented by a flag
at every site instead, that would provision one initially clear flag
per site. No dirty-memory saving is claimed.

* Regular routes use the same port number in reverse. Retain t symbols
  for placement plus t for the current query. With a wait symbol,
  three ports need 4t bits total and four ports 6t, at most 3,072 bits
  at t=512. The two-query procedure writes 3t symbols, reads 5t for
  reverse and replay, and can clear each slot after last use, 3t
  logical clears. One query writes 2t and reads 4t. Charge an index
  update per travel slot. This includes outbound search. The observer
  has no remote address and uses no separate localization pass.
* One fair bit decides waiting. A move chooses one of four ports in
  two bits or one of three by rejection of the fourth code. Expected
  cost per fresh step is 2 or 7/3 fair bits respectively. At 512 ticks
  this is 3,072 or 3,584 expected bits per two-query trial. On trees,
  store both forward and reverse local port codes for every step,
  up to 16t bits live for degree at most nine. A site with c children
  can implement the weighted transition with a uniform integer below
  4(r+1)c. Allocate half the codes to waits, rc to the parent and
  r+2 to each child. At t ≤ 512 each attempt takes at most 14 bits,
  fewer than two attempts on average, with no finite worst-case
  rejection bound. This presupposes the local bias and port machinery.
* For a streaming survey, eight 20-bit counters hold all three-bit
  outcomes for a million placements at one scale. Use a 20-bit trial
  counter, a 10-bit route index through 512, a three-bit scale index,
  three outcome bits and finite controller state. Counters can be
  exported then cleared, 800 bits of histogram output for five scales.
  With the stated bit order (home, first, second) sum cells 2,3,6,7
  for the first hit and 3,7 for double hits, numbering from zero.
  This costs four additions per scale. Compute four ratios and four
  base-two logarithms per statistic plus the order-two scale factor.
  Compare the three required slopes with both bounds. Missing counts
  stay unresolved. The ledger uses double precision for inference.
  Random generator internals, physical signal loss, clock calibration
  and gate-level costs depend on the device and are outside this model.

A direct unrestricted return at 2t needs 2t slots with a disposable
walker, or 4t to retrace and recover it with the same route storage on
regular graphs. It makes 2t random choices and one endpoint measurement.
It needs no token. That is the simpler measurement for q₂ there.

### Sampling dominates the bill

Each full two-query survey consumes five million placements and
7,936,000,000 travel slots. A one-query survey costs 5,952,000,000.
The 19 × 64 two-query surveys represent 9,650,176,000,000 slots.
These were sampled from the exact-law multinomial model numerically.
We did not physically execute trillions of moves.

| Case at t = 512 | Placements for one remote hit | Placements for one remote double hit |
|---|---:|---:|
| Anonymous, near uniform | 588,987 | ≈115,799,738,400 |
| Supplied 2D | 3,216 | 2,582,250 |
| Supplied 3D | 40,669 | 356,741,739 |
| Supplied 4D | 383,670 | 28,068,178,577 |
| Weighted tree 1 | 112 | 3,758 |
| Weighted tree 2 | 3,240 | 2,815,174 |
| Weighted tree 3 | 75,038 | 1,035,163,038 |
| Weighted tree 4 | 1,272,114 | 97,546,329,782 |

Each entry gives a **95% chance of at least one event**. For event
probability p the required count is ceil(log(0.05)/log(1−p)). This
is a detection threshold only. For the supplied 3D case, the double
hit already costs 1,461,214,162,944 travel slots at that threshold.
The anonymous cost is about 474 trillion. Estimating a probability
from n independent trials has relative standard deviation
√[(1−p)/(np)]. Even 10% relative standard deviation needs about
100 expected hits at a rare bin, before comparing multiple scales.

| Calibration or tree | Surveys with all required double-hit bins | Double-hit passes for own d | First-query passes for own d |
|---|---:|---:|---:|
| Supplied 2D | 41/64 | 1/64 | 63/64 |
| Supplied 3D | 0/64 | 0/64 | 17/64 |
| Supplied 4D | 0/64 | 0/64 | 2/64 |
| Tree 1 | 64/64 | 64/64 | 64/64 |
| Tree 2 | 37/64 | 0/64 | 59/64 |
| Tree 3 | 0/64 | 0/64 | 7/64 |
| Tree 4 | 0/64 | 0/64 | 0/64 |

All 768 anonymous two-query surveys were unresolved. First-query
figures use the first reply in those same surveys. Both statistics
include home outcomes here. Only one double hit occurred at t=512
across all 64 million 3D calibration placements there.

## Independent checks and the limit of any finite excursion

[Generation](marked.py) used sparse diffusion, a separate reach search
and radial propagation. [Verification](marked_check.py) independently
summed port permutations, checked reflected-walk probabilities, and
ran 4,800 routed trials on the 15 regular networks, with two deliberate
controls per 64 paths at each scale. One replay consumed 7,618,560
travel slots and 3,779,408 link traversals. We repeated those routes
on a relabeling and with remote sensing disabled. No marker remained.
The ideal-law ledger reproduced byte for byte. On this host the
generation replay took 14.25 seconds and 123,356 KiB peak resident
memory. The independent checks took 19.00 seconds and 116,256 KiB.
Those are simulator costs, separate from observer access.

A finite experiment still has an exact ambiguity. Compare the 010
array with three infinite directions to the same array with the third
direction wrapped after L cells. Choose L greater than twice the
maximum outward route length. Within that radius, paths cannot end
at two distinct copies of the same station. Port instructions, home
comparisons and every marker equality therefore agree, even for
adaptive choices and arbitrarily many repetitions at that radius.
The two large-scale volume powers are three and two. The same argument
applies with any fixed total travel budget by choosing L larger still.

**Keep the goal open.** The useful new observable is equality of
endpoints. The failed strategy is waiting for two rare coincidences
on blindly resampled long routes. A next test could use a fixed marker
and deliberately vary small segments of its route. Require a prediction
of unseen route coincidences or neighborhood growth before interpreting
any dimension. Charge the route memory and compare against unmarked
returns. OFF-FRAME for a complexity crossing.
