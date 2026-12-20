# The geometry of the observer

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B observer_geometry.py --verify
Research-Gate: diagnostic exact finite information bounds and transfer controls

[Move the observer](observer.html) · [Test](observer_geometry.py) · [Exact counts](observer_geometry.json) · [Original phase experiment](PHASE_BALANCE.md)

**A measurement can answer “did anything happen?” perfectly and still leave
“what happened?” undecidable.** With eight hidden modes and bounded error
of ±¼, four midpoint readings detect every split. They leave 520 pairs of
worlds indistinguishable. Moving each probe left by 1/16 resolves all 256
worlds with four readings. Keeping only the signs of the underlying matrices
erases the entire distinction again.

In the interactive first pair, leave error at ¼. Compare Midpoint with Move
by 1/16, then switch from measured value to sign. This changes one layer
at a time. The display uses two modes of the first family, with six fixed.

## What the observer knows

The observer knows the eight lengths L = 10,…,17, the instrument response
and the error bound. A second family uses 11,…,18 with the same relative
placements and recalculated thresholds. Each hidden xᵢ is 0 or 1. Take the
product of eight factors from the [earlier pair](PHASE_BALANCE.md),

    Hᵢ(s) = 2 cosh((s−1/2)Lᵢ) + 2 + xᵢ.

This is a synthetic model with prescribed real log lengths. No prime
assumption or particular L-function is required. We ask either for OR(x)
or for the entire eight-bit x. There is no prior on x. The observer
must answer correctly for every allowed error, including correlated or
repeated errors. One query obtains one scalar at one chosen separation d.
No direct input label or uncharged reference reading is supplied. The
reference is computed from the known model.

### Layer 1 · Representation

The polynomial in z=exp((1/2−s)L) has roots −1 twice or (−3±√5)/2.
They have the same arguments. Even the entire list of heights with
multiplicity, (2k+1)π/L twice per mode, is identical in all 256 worlds.
A decoder of heights alone must return the same answer in every world.
Further processing or repeating that observation cannot repair this loss.

The distance to the line is zero or acosh(3/2)/L. With access to the
original state, retaining one split flag per labelled mode suffices for
identity. Eight bits are necessary since there are 256 possible answers.
If only the alarm matters, one flag suffices after inspecting the source.
These are storage bounds. They do not give a procedure for recovering
a radius from heights. In particular the next experiment starts again
from the full object, never from the heights-only representation.

### Layer 2 · Measurement

Use two triangular hats at separation d with zero modulation. Write g(t)
for their autocorrelation at absolute offset t. It is 1/3−2t²+2t³ up to
1/2, then 2(1−t)³/3 to 1, then zero. Throughout the allowed scan
L₀ ≤ d ≤ L₇, higher harmonics lie beyond reach. The diagonal of the
two-by-two matrix is B=2ΣLᵢ/3. Its off-diagonal is
−Σ(2+xᵢ)Lᵢ g(|d−Lᵢ|) by additivity of the logarithmic derivative.
The smaller eigenvalue is B plus this nonpositive entry.

Subtract the measured minimum from its calculated unsplit value. The
instrument returns

    y(d) = Σ xᵢ Lᵢ g(|d−Lᵢ|) + e,     |e| ≤ ε.

Only two adjacent modes can contribute. The [code](observer_geometry.py)
checks the matrix entries independently by summing 16,386 zero terms per
factor at the reference placements to absolute tolerance 10⁻⁶. That check
is numerical. The recovery and collision calculations use exact fractions.

At d=7 every weight vanishes. Eight repetitions leave all 32,640 unordered
pairs tied. As a simple alternative, centering once per mode gives eight
isolated signals of size Lᵢ/3. For pair (10,11), the midpoint gives levels
0, 10/12, 11/12, 21/12. A change of location moves the two middle values
by just 1/12, which ±¼ errors can erase. Detection still works because
the smallest positive level exceeds ½.

At d=10+7/16 the two weights are 7250/6144 and 3773/6144. The smallest
gap between the four levels is 1159/2048 ≈ .566, just above 2ε=.5.
Pairing consecutive modes gives four such readings. The same placement
works across the second family. The initial family loses its guarantee
at ε=1159/4096 exactly, since touching closed intervals are ambiguous.

### Layer 3 · Interpretation

Even when the four real measurements separate every state, the four
unadjusted eigenvalue signs are always positive. This is a property of
the common diagonal. A calibrated test can instead compare the residual
with half the smaller weight. One bit per pair then detects any split.
It merges the three nonzero pair states. For identity, threshold each
reading at the three midpoints of its four levels and retain two bits.
The zero-error and ±¼ tests both recover all eight bits. Once the original
signs alone have been stored, a new observation or richer record is needed.

This is the same sufficiency question as [the torus clock](../c_wall_2_multitape/catalytic_2026/TORUS_READOUT.md).
A representation is adequate for a question exactly when states sharing an
observation agree on its answer. With noise, compare the sets of possible
observations. Pairwise overlap need not be transitive.

## Exact worst-case cost

Both families give this table. Each cell counts scalar queries required
for **detection / full identity**. Grid size is the allowed positioning
increment. Direct inspection uses eight queries for either task in the
worst case. Below, calibrated decisions are allowed.

| Bounded additive error | 1/4 grid | 1/8 grid | 1/16 grid |
|---|---:|---:|---:|
| 0 | 4 / 4 | 4 / 4 | 4 / 4 |
| ±1/4 | 4 / 8 | 4 / 6 | 4 / 4 |
| ±3/4 | 8 / 8 | 8 / 8 | 8 / 8 |

**Upper bound.** For detection use four midpoints or eight centers. For
identity take consecutive pairs. A midpoint, 3/8 or 7/16 is eligible on
its grid if every consecutive gap exceeds 2ε. Otherwise read each mode
directly. On the eighth grid at ±¼ the first two pairs need separate
centers and the last two use 3/8. For each schedule we check the interval
boxes for all 256 states, including all 32,640 pair comparisons.

**Lower bound, including adaptive placements.** Fix the unsplit state for
detection and the alternating state for identity. For each legal query the
test supplies one permitted answer on this state. For detection it returns
+ε. For identity it hides a weak coordinate when possible by centering its
two responses, or hides which adjacent mode split when their responses
overlap. Otherwise it returns the true value. Each answer excludes exactly
those alternatives farther than ε from it. Every successful decision tree
must exclude every relevant alternative along this particular path.
The test solves that finite set-cover problem exactly by branching on the
first uncovered alternative and removing dominated sets. Repeats exclude
nothing extra along this path. The resulting bound matches every explicit
schedule above. This proves worst-case minimality for these grids and
errors. It says nothing about average queries under a prior.

## Where the cost went

At ε=¼, for the first family:

| Cost | Direct centers | Paired at 7/16 |
|---|---:|---:|
| Scalar samples | 8 | 4 |
| Distinct cut values for dedicated per-reading decoding | 8 | 12 |
| Bits to record the decoded identity | 8 | 8 |
| Bits per sample with a uniform floor converter on [−1,7) | 1 | 7 |
| Raw bits with that converter | 8 | 28 |
| States losing their guarantee with a +1/64 placement drift | 0 | 202 |
| States losing their guarantee with a −1/64 placement drift | 0 | 202 |

The converter experiment applies equal bins to the residual after reference
subtraction. The paired converter needs six bits per sample on the shifted
family. These costs depend on scale and bin alignment. Dedicated comparators
can avoid retaining a high-resolution sample. They need known thresholds
and accurate placement. The 1/16 grid has 113 possible positions versus
29 on the quarter grid, or seven versus five bits for an arbitrary address.
A fixed schedule can encode one shared offset instead of sending addresses
for every query. Threshold counts describe calibration, not a hardware
minimum. Reference subtraction and known lengths also have to be implemented.

For drift we retain nominal reference and thresholds and move all probes
together, including the direct centers. A state loses its guarantee if
**some** allowed error changes the decoded answer. These are not empirical
error rates. The shifted family's paired losses are 148 at +1/64 and 175 at
−1/64. Direct centers retain all guarantees in both families.

**Decision for the Lab.** Use direct centers when precision or calibration
is expensive. Consider paired readings when acquisition dominates and
position can be held accurately. Record the observable before thresholding
whenever future questions may differ. No throughput, energy, dirty-space or
QEMU claim follows from this information bound.

Run `python3 -B observer_geometry.py --verify` here with NumPy. The
[receipt](observer_geometry.json) records both families, interval
collisions, measurement counts, quantization and drift. The script uses
generated inputs and does not require the private chat.

[QEMU follow-up with a noisy calibration reference](observer_qemu/README.md)
tests whether the four-reading schedule reduces full reconstruction time.
The registered timing requirement failed in all four regimes.
