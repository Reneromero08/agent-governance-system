# Two points, one readout

<!--
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, information retained by a fixed-width readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded mathematical example only. No B5 tuning or performance claim.
-->

[Bits as dimensions](BITS_AS_DIMENSIONS.md) distinguishes a coordinate
change from a lossy observation. Here we test prediction at a fixed horizon.

The [critical-line experiment](../../riemann_holtz_2612/PHASE_BALANCE.md)
asks what happens when two states agree at **every** observed height.
A wider measurement can recover the distinction even then.

[Two measurement thresholds](../../riemann_holtz_2612/PHASE_BALANCE.md#how-close-does-the-observation-have-to-get) give a continuous example. Two distinct positive values become identical when a sensor retains only their signs.

[Observer geometry](../../riemann_holtz_2612/OBSERVER_GEOMETRY.md) extends this criterion to bounded error. It tests whether the observation still answers a different question.

On the three-torus, angles wrap modulo 360°. For each coordinate, report
1 on [0°,180°) and 0 on [180°,360°). Read the three bits in A,B,C order.
Each pair of adjacent labels shares two possible crossings along the
changed coordinate. The simple cube graph merges these into one edge.

Keep A and B at 270°. Advance C clockwise at 10° per second for both
points. P starts at C = 200°, Q at C = 300°. Their circular separation
stays 100°. Only their labels separate.

| Time (s) | P angle C | Q angle C | P word | Q word |
|---:|---:|---:|:---:|:---:|
| 0 | 200° | 300° | 000 | 000 |
| 6 | 260° | 0° | 000 | 001 |
| 10 | 300° | 40° | 000 | 001 |
| 16 | 0° | 100° | 001 | 001 |
| 18 | 20° | 120° | 001 | 001 |

At ten seconds a deterministic predictor given only 000, the rule and
the horizon must return the same answer for both. It fails on at least
one. For an equal mixture of these two starts, the best success rate
is 1/2. One extra flag indicating whether C starts at or above 260°
suffices for this pair. Exact real-valued storage is unnecessary.

## When do the bits suffice?

Write h for the sensor and F for evolution over a fixed interval.
A function g with h(F(x)) = g(h(x)) exists exactly when all points
with the same initial label have the same future label. Necessity follows
by substitution. For sufficiency, choose any representative of each
nonempty region. Its future label defines g independently of that choice.

For a fixed translation on a circle, half-turns and full turns permute
the two halves. Any other offset places a future threshold strictly
inside an initial half, splitting that half into two future labels.
Apply this argument independently to each coordinate. For our rule,
18 seconds flips C for every start and 36 seconds preserves it.
Agreement at 18 seconds is a control, not evidence that the ten-second
prediction was possible. Neither outcome establishes a computational
advantage, chaos, or a universal model of physical memory.

Run `python3 -B torus_readout_test.py` here. The test checks the pair,
all integer-degree offsets against all integer-degree starting angles,
and all eight possible initial words under the half-turn control.
The continuous statement follows from the boundary argument above.
