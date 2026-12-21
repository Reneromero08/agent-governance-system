# Prism | A costly intermediate experiment enabled a cheaper one

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_prism.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of multi-outcome measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software meters with explicit prices, no hardware claim

Research-Gate: diagnostic registered stop on two of three external margins

[Goal](GROWTH_TEST.md) · [Frozen protocol](PRISM_TEST.md) 64208a847 ·
[Student](prism.py) and [grader](audit_prism.py) 809afa4db ·
[Ledger](prism_stream.jsonl) · [Pairs](prism_pairs.json) ·
[Proof checks](prism_proof.py) · [Gate](../../../../_research/gates/compass-counterfactual/005.result.json)

**Stop local tuning.** One discovery sequence ran without intervention
in each of three separately billed streams. All 144 maps were exact.
The learner used its earlier experiments to generate later ones. Its
advantage over direct balanced questions on pairs and quartets fell
short of the registered threshold. A hand-coded copy with the same
planner reproduced every deployment trace and avoided the lesson.

## What changed the interpretation

[Neon](../../../../_refactor/handoffs/NEON-20261221073300.md) suggested
pricing each read and amortizing discovery across many maps. That changes
the ranking of ordinary pair checks and [Orbit](orbit.md). I derived a
stronger comparison. In insertion order, one representative per known
group makes the next name compatible with at most one representative.
A single subset test can ask whether it matches any of them. Going
further, repeating representatives at different times makes **which
subset** matched visible in a single reading.

The learner replayed the earlier pair lesson. It tried one extra copy
of a representative after a clock tick. On two calibration fixtures
it subtracted the independent reading from the matched reading. A
new difference made the placement eligible to generate another one.
At each step the first child tried worked. The resulting masks, counts
and bins were learned or selected by the program. I supplied the
one-match invariant, clock lengths, insertion operation, fixtures,
combination rule, promotion criterion and uniform-cost planner. My
ordering of the slots put a good sequence first. There was no hard
search among alternatives in the acquired path.

For example, at 17 possibilities the controller put nine in the
zero group, five in the next and three in the last. With two clock
ticks, place the five once and the three twice. The independent
height is five. The same experiment returns five, seven or nine
depending on the true group. This one reading changes what the
controller can ask next. Any fresh group must use the zero outcome.

## The invariant and its limits

Project the experiment onto the lane containing clock button x. At
most one participating representative y can share it. All other lanes
contribute independently, so a single measured difference transfers
to any bin arrangement. With an even number L of x pulses and k copies
of y, independent height is k modulo two. The reduced matched word
alternates. It has at most k+1 copies of x. Subtracting independent
height and respecting parity gives a nonnegative even contrast at most
2k. Putting y just after the first k ticks attains 2k. The word is
(xy) repeated k times followed by L−k copies of x. The terminal x
survives exactly when k is odd. Thus k copies are necessary and
sufficient for that contrast in this language. This argument assumes
distinct independent lanes, integer height and clean probes. A name
that can match several representatives invalidates the decoder.

An independent way to compute the same contrast treats x and y as
reflections of a line, x(t) = −t and y(t) = 2−t. For zero-based pulse
positions j occupied by y let A be the sum of (−1)^j. Composing with
the rightmost operation first gives translation 2A at even length
and reflection 2A−t at odd length. Alternating normal forms therefore
have length |2A−p| for parity p. Subtract p for the contrast. The
checker compares this formula with literal cancellation on all 340
masks across the four clocks and counts every nested maximum path.

## A step that looked expendable

With the four-tick clock there are two complete ways to grow maximum
contrast one slot at a time. Both require ticks 1, 2 and 3 together
at depth three. No other depth-three mask yields contrast six there.
The full mask yields eight. Banning that intermediate while requiring
a novel response at each extension cuts both paths. A longer clock
or direct construction can bypass this specific mask.

Allowing three copies instead of two cost 910 extra units across the
48 pair maps. Allowing the fourth saved 2,606 against three. These
comparisons retain the same learning bill and replan from scratch.
A decision to stop whenever the immediate bill increases would have
missed the cheaper descendant on this stream.

| Maximum copies | Pairs | Quartets | Irregular |
|---|---:|---:|---:|
| 1 | 615,032 | 485,492 | 943,632 |
| 2 | 486,370 | 368,790 | 751,628 |
| 3 | 487,280 | 362,640 | 746,682 |
| 4 through 8 | 484,674 | 357,896 | 740,220 |

Each change from one through four altered every map's trace.
The fourth saved cost on 38, 43 and 42 maps respectively. Later
changes never affected a deployment. Three successive aggregate
reductions occurred on quartets and irregular, only one starting
from the first mask on pairs. These are controlled changes to
available depth within a supplied language. They do not establish
three independently invented learning mechanisms. The learner
promoted on distinction alone. It did not predict the temporary loss.

## Complete comparison

Each stream contains 48 independently drawn maps, 64 names in pairs,
64 in quartets or 96 randomly assigned to 32 possible groups. A read
costs 32 by assumption. All forward and restore pulses cost one each.

| Priced total | Pairs | Quartets | Irregular |
|---|---:|---:|---:|
| Learned | 484,674 | 357,896 | 740,220 |
| Pair insertion | 1,867,776 | 963,072 | 2,372,416 |
| Direct count halving | 674,216 | 526,962 | 1,036,480 |
| Optimal uniform binary | 607,834 | 478,294 | 936,434 |
| Balanced multiway | 486,530 | 359,468 | 746,352 |
| Analytic copy of full planner | 477,476 | 350,698 | 733,022 |
| Saving over best simple control | 1,856 | 1,572 | 6,132 |
| Minimum required on each | 3,072 | 3,072 | 3,072 |

| Pulses at free readout / number of reads | Pairs | Quartets | Irregular |
|---|---:|---:|---:|
| Learned | 220898 / 8243 | 150408 / 6484 | 338844 / 12543 |
| Pair insertion | 294912 / 49152 | 152064 / 25344 | 374592 / 62432 |
| Halving | 397672 / 8642 | 262546 / 8263 | 592896 / 13862 |
| Binary | 167162 / 13771 | 114198 / 11378 | 259442 / 21156 |
| Balanced | 224770 / 8180 | 165228 / 6070 | 346160 / 12506 |
| Analytic copy | 219364 / 8066 | 148874 / 6307 | 337310 / 12366 |

The full planner minimizes expected priced cost under equal leaf
weights and this clock vocabulary. It enumerates nonincreasing bin
sizes because exchanging a smaller cheap bin and a larger expensive
one cannot increase cost. A bin holding the new-group option can be
chosen as the largest under this prior. Real frequencies differ.
The direct copy is an upper bound on credit for discovery. It ties
on physical deployment and costs 7,198 less per stream at every
registered size. No change of tariff can make the same purchased
lesson cheaper than receiving its outcome for free.

The original 137 calls and 774 pulses plus 40 bench calls and 760
pulses are charged in each learned run. Live routing visits totaled
1,537,648, 1,044,218 and 2,363,270 respectively. Deployment uses
seven route steps per pulse for all arms. The live planner checked
30,780, 1,074 and 30,780 partitions, processing 206,407, 5,655 and
206,407 terms. At most 32 nontrivial plan entries persisted. Every
deployment reading had its reverse checked and was independently
reduced by projected lane in reverse order. Hidden label renaming
changed zero traces. The ledger contains counts, replies, plan tables,
inputs and complete action-trace digests for every arm and ablation.

Replay with Python 3.14.4 in this directory.

    python3 -B audit_prism.py check
    python3 -B prism_proof.py

Full replay including controls, verifier and accounting took 9.94 s
wall, 9.74 s checker CPU and 28,560 KiB peak RSS. No timing or hardware
claim. The Go DeepSeek Flash dispatcher stopped before launch because
it could not attribute managed Scratch to this automated turn. I
designed and ran this study locally.

The open question is whether the learner can estimate which discoveries
give access to useful descendants when it cannot afford to keep all
of them. Handing it another slot order would leave that question open.
