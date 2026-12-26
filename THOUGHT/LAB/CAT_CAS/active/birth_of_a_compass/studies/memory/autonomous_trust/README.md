# Can a reader learn when a message helps?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability

**A reader learned to change how much it relied on a message without
seeing correct answers.** In this simulated clock the adaptive rule
beat a fixed half weight in all 16 pairs of streams. Whether the team
benefited from paying for the sender depended on how often the right
message arrived.

[Plan](PROTOCOL.md) · [Registered comparison](LEARNING.md) · [Pair results](pairs.jsonl) ·
[Full scores](scores.json) · [Memory and proofs](HANDOFF.md)

## What the reader saw

Each event gave 32 readers the same underlying shape in private
coordinate systems. One reader spent 288 trials and broadcast seven
bits describing the shape. Each recipient spent 32 trials. Its only
feedback about the line was how well its own readings agreed with the
packet. The reader knew the calibrated sensor and possible shapes.
It received no correct answer, clock position or switch flag.

In each of 16 pairs, the two independent streams exchanged their
messages for either the middle or the two outer thirds of 96 events.
This preserved the packet histogram even at each time within each pair.
The sender chose the correct class 2,545 times in 3,072 events. After
routing, 1,277 of 1,536 intact messages and 21 of 1,536 swapped messages
were correct. Only the scorer saw those counts.

Before an event the reader averaged its weights over 21 possible
strengths of the link. That mean set the prior weight on the message.
The local evidence then conditioned the forecast once. After issuing
the forecast the reader updated all 21 weights, sharing 1/32 of the
mass uniformly so a change of regime could still be learned. This
weight measures predictive usefulness. A miss by the sender can have
structure that the two-component model does not represent.

![Mean trust rises after reconnection and falls after a swap](switches.svg)

After an unannounced reconnection the mean prior rose from 0.220
to 0.761 across the 32 events. After a swap it fell from 0.771 to
0.238. The update using only two readings stayed between 0.496 and
0.504. All three forecasts still used the same 32 local readings.

## What the team gained

Recovery is the reduction in squared prediction error summed over
the team and 1,254 held-out interventions, divided by the reduction
available with the true law. A harmful change scored worse than
keeping the healthy law for that reader and event. The last column
counts stream pairs where online earned more gain than that row.

| Rule | All | Intact | Swapped | Harmful / 98,304 | Online wins / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online | **55.77%** | 65.12% | 46.46% | 5,529 | — |
| Fixed half | 54.35% | 63.78% | 44.95% | 5,740 | 16 |
| No redistribution | 54.35% | 63.51% | 45.23% | 5,856 | 16 |
| Update from two readings | 54.34% | 63.78% | 44.95% | 5,749 | 16 |
| Always trust | 44.01% | 67.78% | 20.34% | 16,484 | 16 |
| Ignore packet, keep sender budget | 49.28% | 49.18% | 49.39% | 4,599 | 16 |
| Previously fitted constant step | 49.45% | 56.81% | 42.12% | 2,643 | 16 |
| Previously fitted adaptive step | 51.13% | 60.21% | 42.09% | 3,065 | 16 |
| Equal local sampling, no message | 54.82% | 54.76% | 54.87% | 3,006 | 8 |

No rule abstained or tied the healthy law. The primary comparison
against half gained **1.427 percentage points** of recovery. It won
2,300 events, lost 740 and tied 32. Harm fell by 211 decisions overall,
with 382 fewer on swapped lines and 171 more on intact lines. Relative
to the uniform word model, predictive log score was +0.24459 bits
per recipient block versus +0.18632 for half. The paired difference
was +0.05827 bits with standard error 0.00230.

**The cost of a sender remains an open decision.** With two intact
thirds online won all eight pairs, recovering 58.69% against 54.65%
for equal local sampling. With one intact third it lost all eight,
52.87% against 54.98%. Online also made 2,523 more harmful changes
than equal sampling overall. Within the intact events, it beat equal
in every pair. Within swapped events, it lost in every pair. The two
schedules also differ in order, so their totals do not establish a
universal break-even frequency.

## Could a reader measure the improvement without the answers?

Yes, in aggregate on this cohort. For two scalar predictions u and v
and a target y, the difference of squared losses is
`(2y − u − v)(v − u)`. The quadratic term in y cancels. A calibrated
measurement of the target along the forecast difference therefore
suffices. [The independent replay](audit_trust.py) uses eight withheld
readings per recipient and the held-out Gram matrix. The sender's
gain difference is zero, and the divisor still includes all 32 readers.

| Online minus half | Mean gain per decision | Standard error |
| --- | ---: | ---: |
| [Withheld readings](observable.json) | 1.65933 × 10⁻⁶ | 8.71444 × 10⁻⁸ |
| [Simulator](scores.json) | 1.66748 × 10⁻⁶ | 6.26827 × 10⁻⁸ |

The two means differ by 0.49% of the simulator value. The mean
rounding bias bound is 5.69 × 10⁻¹³. This is one comparison on one
cohort. It gives no guarantee on a single event. Standard errors
describe the variation of 16 pair means. Conditional pair averages
weight pairs equally, while recovery fractions pool events. The
eight reserved readings never set the online weights.

Each allocation spent 1,280 sensor trials per event, hence 3,932,160
trials of 132 bits. The message rule also spent 21,504 broadcast bits.
The paths share 955,908,096 earlier calibration bits. The diagnostic
used another 761,856 trials relative to the concentrated policy, already
present in the equal allocation. The union used 619,610,112 one-byte
tape entries. The old fitted steps reuse prior training. Online added
no supervised fitting.

## What the population calculation establishes

A word stays fixed within each event, with fresh sensor noise and
wiring. Its orientation is uniform within its class. With the calibrated
affine sensor of rank 12, the law of h replies determines and is
determined by the moments of the word through degree h. Apply a left
inverse to each factor of the joint probability tensor to see this.

| Replies per event | Distinct pure laws | Rank for mixtures |
| --- | ---: | ---: |
| 0 or 1 | 1 | 1 |
| 2 or 3 | 71 | 5 |
| 4 or 5 | 71 | 31 |
| 6 or 7 | 71 | 71 |

[The calculation](moments.py) proves lower bounds by modular rank of
the Gram matrix of class moments. Rational kernel vectors annihilate
the directly enumerated monomials and give the matching upper bounds.
Odd moments vanish by sign symmetry. At every deficient order every
class coordinate varies along some zero-sum kernel vector, so two
mixtures can disagree on the accuracy of any chosen packet.

For example, class 1 and an equal mixture of classes 0 and 6 agree
through three replies. Four suffice to test perfect accuracy against
any mixture. Each class has a unique five-lag autocorrelation vector C.
The expected squared distance to the claimed C is a fourth-degree
statistic and vanishes exactly for that class. But uniform mixtures on
{12,17,18,53,55} and {5,30,36,44,46} still agree through five replies.
Packet 12 is correct 20% of the time under one and never under the other.

These are statements about entire probability laws. Six samples in
one event cannot tell a reader the sender's error rate. Redrawing
orientation independently for every reply erases even the pair signal
because each class has zero mean and the conditional law is affine.

## What a new representation must preserve

[The handoff study](HANDOFF.md) tests a separate, retrospective
question. Can another reader take over after a projection? The
[hybrid .holo specimen](trust.holo) carries the distribution, and the
reader emits its mean only when needed. The full record preserved
every subsequent prior in 4,960 continuations. A reconstruction from
the same mean immediately lost information needed for the next update.
Two exact examples and a limit on what a finite replay can establish
are in the [continuation certificate](Continuation.lean).

## Evidence and reproduction

The plan is in `b614d1d9`, the population results and comparison
in `7e69c63e`, the [decision digests](decisions.jsonl) and [lock](lock.json)
in `d291936d`, and the independent reconstruction helper in `543fcfd6`.
The no-label estimate was written and hashed before pricing. Its Git
commit `fe0a7a6a` also contains the scores. The earlier forecast lock
provides the independent pre-scoring Git record. Handoffs and the
twenty-projection challenge were designed after scoring.

Use Python with NumPy and SymPy, Lean 4.35.0 on PATH and the Lab's
FormalGen. Use a managed disk Scratch directory in TMPDIR for the
second compiler pass. Run from this directory with one BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python3 -B run_study.py check --full --formalgen
python3 -B plot_trust.py
```

The full run regenerates the blind decisions and independently
reconstructs them in physical coordinates before checking estimates,
prices, memory, Lean, FormalGen and tests. Without `--full` the
independent reconstruction still runs. Without `--formalgen` direct
Lean and the static audit still run. The older `run_trust.py check`
only checks the blind stage. The plot command compares the figure
with the measured curves.

## Next step

Test whether past evidence can guide the next allocation before the
next message arrives. Charge the decision, including any side channel.
Keep an equal local baseline, the online rule and a fixed allocation
with matched costs. Score both gain and harmful changes. Separately,
require a proposed memory to pass the [continuation tests](HANDOFF.md)
before attributing a new distinction to it.

carrier: catalytic_tape
geometry: rotation classes of balanced patterns and the laws of repeated observations
tape-native loop: borrow, apply XOR phase changes, read, reverse, verify, update
repro: python3 -B run_study.py check
hardware dependency: none
