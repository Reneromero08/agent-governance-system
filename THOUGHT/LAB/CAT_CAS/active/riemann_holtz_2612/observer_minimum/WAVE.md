# A message appears at the peak of a wave

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B wave_constants.py && python3 -B wave.py --verify && python3 -B wave_audit.py
Research-Gate: diagnostic autonomous dynamics and stopped timing trial 013

[Move the cube](wave_cube.html) · [Frozen plan](WAVE_PLAN.md) · [Guest](wave.c) · [Timing ledger](WAVE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/013.result.json)

**A fixed motion did the decoding.** After initialization no computed
bit told the wave where to go. The largest final amplitude identified
the best matching pattern on all 18,432 original QEMU inputs. Direct
methods took less time in every paired comparison. This is a digital
simulation of an engineered dynamical system. The choice of couplings,
input encoding, time and detector are all parts of the algorithm.

## Start with the eight-site cube

Choose All zeros and advance one tick. The first four sites carry
positive amplitudes and the last four are zero. Choose Alternating
(first bit one) and these two groups switch. With zero classed as
positive, both give the same eight signs. Yet after the same remaining
motion the first message peaks at vertex 0 with sign bit 0 and the
second at vertex 1 with sign bit 1. An observer restricted to those
first signs cannot predict both answers. The [cube](wave_cube.html)
lets you change any input. Its continuous mode compares the simultaneous
flow to the fixed tick endpoint. All 256 eight-site words were checked
against direct decoding in JavaScript. This illustration is separate
from guest timings.

This extends [two points with one readout](../../c_wall_2_multitape/catalytic_2026/TORUS_READOUT.md).
Here the future separation answers a question about an external message.
An early sign reading by itself is harmless. Replacing the state with
that reading discards information. Other representations may retain it.

## The question and the geometry

For an N-bit received word, choose the closest of 2N patterns. Pattern
(k,b) at position j is the parity of the common set bits of k and j,
flipped if b is one. Minimize Hamming distance. Prefer the smallest
k on ties, then b=0. Return k+Nb. This is exact nearest-pattern
decoding. At high noise the original sender and the nearest pattern
need not coincide.

Take N=2^m vertices. Initialize amplitude x[j] to +1 for zero and −1
for one. In each tick rotate every adjacent pair (a,b) to
((a+b)/√2, (b−a)/√2). Route their two outputs to j and j+N/2
for pair number j. This is one fixed map. No branch, threshold or tap
depending on an amplitude steers the evolution. After m ticks choose
the first site with maximum absolute amplitude. Read b from its sign,
inverting the sign bit at vertices of odd parity. The detector scans
all N sites and is timed. It does not search the input for a pattern.

### Why the peak gives the answer

Routing moves the least significant axis to the most significant place.
After m ticks the coordinate order has returned and each axis has been
rotated once. The rotations on different axes commute. With J(a,b)=(b,−a)
and J_r acting across the edges in dimension r, the simultaneous law is

    dx/dt = G x,     G = sum_r J_r.
    exp((π/4) G) = product_r (I + J_r)/√2.

Here J_r²=−I. The one-axis rotation has rows (1,1) and (−1,1),
both divided by √2. Multiplying their entries across axes gives

    x_final[k] = (−1)^popcount(k) / √N
                 × sum_j (−1)^popcount(k AND j) x_initial[j].

The sum is N minus twice the distance to pattern (k,0). Its negative
is the score of (k,1). This proves the rule for every input and every
power of two in exact arithmetic. It also identifies the direct
shortcut, a Walsh transform with a fixed row sign. The wave and the
continuous flow agree at the observation time. Their intermediate
paths differ. The flow is linear. Selecting a peak is nonlinear.

The guest implements exact scaled ticks, not floating-point integration.
At tick t it stores the numerator with the common factor 2^(−t/2)
implicit. The numerator magnitude is at most 2^t and the sum of squares
is N×2^t. Signed bytes suffice through N=64. Larger sizes would need
a new precision and storage budget. The continuous model is a mathematical
description. QEMU still executes binary instructions.

## What failed when we changed the motion?

Every row covers 3,072 inputs across six boots. The two error columns
compare to the exact nearest decision, including ties. The final column
compares to the planted message when one exists.

| Sites and input | No coupling, wrong | Only signs between ticks, wrong | Tied nearest | Sender recovered |
|---|---:|---:|---:|---:|
| 32 uniform | 2,925 | 2,970 | 1,625 | — |
| 32 with 4 flips | 2,983 | 3,025 | 0 | 3,072 |
| 32 with 8 flips | 3,003 | 3,030 | 246 | 2,950 |
| 64 uniform | 3,014 | 3,036 | 1,345 | — |
| 64 with 8 flips | 3,018 | 3,042 | 0 | 3,072 |
| 64 with 16 flips | 3,024 | 3,042 | 0 | 3,072 |

Routing without mixing lost 17,967 decisions. Clipping after each
nonterminal tick to ±1, with zero mapped to +1, lost 18,145. This
falsifies that particular early encoding. A different digital encoding
can implement the same computation, as the direct controls demonstrate.
All six methods passed the complemented-input test with unchanged
location and inverted b. Guest trace checks of both motion variants
matched every coefficient and energy at each required check. All input,
tape and stack guards passed. At the quarter-distance boundary there
were 122 sender mismatches, all in the 32-site tied cases. The tested
64-site sample had no such ties. No universal correction guarantee is
inferred from that sample.

## Full cost in QEMU

Each ratio divides the faster fixed motion by the fastest of four
direct implementations within a matched boot. Lower is better. Spread
is the largest absolute deviation from the median over six boots. The
last column adds the separately timed integrity check and reselects
both methods per boot.

| Sites | Input | Motion / direct ± spread | With checks |
|---|---|---:|---:|
| 32 | Uniform | 2.068 ± 0.116 | 1.130 |
| 32 | Light | 1.974 ± 0.076 | 1.108 |
| 32 | Boundary | 1.949 ± 0.146 | 1.105 |
| 64 | Uniform | 1.826 ± 0.256 | 1.160 |
| 64 | Light | 2.046 ± 0.043 | 1.187 |
| 64 | Boundary | 2.060 ± 0.048 | 1.186 |

Direct arithmetic population counting led 24 comparisons and the
table-assisted transform led 12. Alternatives included byte-table
Hamming counts and in-place transform arithmetic. The geometric arms
use compact and eightfold unrolled loops. The [ledger](WAVE_TABLES.md)
reports all methods and raw ratios. Time did not improve even though
the dynamics avoid explicit comparisons against every pattern. Stop
local tuning. No claim about the speed of physical oscillators,
continuous substrates or a catalytic advantage follows.

- Frozen at 0ee98268b. GCC 15.2.0 and QEMU 10.2.1, freestanding i386
  guest. Six reduced-priority headless boots 13141–13146 used 2.296
  cumulative host seconds including verification and logging, excluding
  builds. Each boot ran 512 fresh cases per cell with rotated order,
  reversed on alternating boots. Jobs start with one or two packed words.
- All methods had 224 stack bytes and 32 general-register bytes. Maximum
  compiled stack including dispatch was 184 bytes for motion and 116
  for direct. Motion uses two 64-byte buffers. Zero dirty bits used.
  The whole page-rounded read-only guest used 20,480 of 61,568 bytes.
  The 17,036-byte writable segment includes the harness, oracle and
  stack. The 4,096-byte guarded region was never method scratch.
- [Universal constants](wave_constants.py) occupy 4,864 bytes. Generating
  the expansion requires 2,048 signs. The 256 small transforms use
  16,384 signed summands. Pattern masks use 4,096 parity entries and
  the population table 256 counts. They are fixed at build time, with
  no case-specific setup or calibration. All lookups are timed.
- Guest TSC counts include workspace clearing, dispatch, reading,
  expansion, routing, precision, detection, tie logic, output and return.
  The common verification compares the answer, input, neighboring
  stack guards and full guarded tape. This dominates these small jobs.
  Generating test inputs and truth, instrumented replays, interventions,
  complemented cases, serial output, host builds and boot are outside
  both job metrics. No conversion to physical clock cycles is claimed.

## Independent checks

[Guest replay](wave.py) rebuilds the expected decisions using packed
distances, verifies source hashes, resource bounds and [logs](wave_boots.json),
and reproduces [scores](wave_costs.json). [Independent audit](wave_audit.py)
replays the same fixtures by propagating amplitudes from their source
sites. It tests all 65,536 sixteen-site words against every signed
coefficient and finds 59,882 sign-only errors. It applies the Taylor
series of the simultaneous generator through degree 64 to every basis
vector at 8, 16, 32 and 64 sites. Maximum absolute entry discrepancy
was 1.67×10⁻¹⁶. This numerical check supplements the exact factorization.
The audit recomputes timing ratios and verifies [gate inputs](wave_pairs.json).
