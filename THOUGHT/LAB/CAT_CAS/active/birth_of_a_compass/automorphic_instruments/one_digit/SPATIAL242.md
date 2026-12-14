# When the wave warns the Compass

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements

**Four signed samples high in the cusp caught all 30 warnings in
480 flags.** Their most useful feature was the strength of one
specific mode. With amplitude removed, the spatial pattern at height
one caught none, even with a larger warning budget.

The [protocol](SPATIAL_PLAN242.md) required both predictions to work
on each panel that had positives. **Neither passed in full.** On the
all-new triples the unsigned control also found both positives and
spent six fewer flags. The signed amplitude rule passed on mixed
triples. The smaller [single-site reading](grade242.json) also caught
all 30 in 516 flags, a secondary comparison.

## What counted as a warning?

Consider three numerical Picard lifts. Each contributes two contrasts
x and y between conjugate prime weights. The x and y lists arrive
separately, along with a mixed reading from probe 7. One recorder
sends the parity of the x ordering, the other sends the full y
ordering relative to the pilot. Can two different links fit the
same message? If any possible message has this problem we count
one warning. The [reader](screen242.py) also checks whether the
actual message had the problem. No second probe was used.

| Panel | Triples | Warnings | Actual ties | Signed shape at 1, 1% | Signed amplitude at r/14, 0.1% | Unsigned amplitude at r/14, 0.1% |
|---|---:|---:|---:|---:|---:|---:|
| All new | 45,760 | 2 | 0 | 0 in 460 | 2 in 54 | 2 in 48 |
| Mixed | 425,700 | 28 | 14 | 0 in 4,274 | 28 in 426 | 26 in 456 |

Entries give true warnings found in the indicated number of flags.
Each rule has its own cutoff. All ties at that cutoff count. In
aggregate 450 of 480 signed flags were false alarms. The primary
amplitude test required 90% recall and fewer flags per hit than the
unsigned control, separately on each panel. Shape required 50%
recall and better recall than the unsigned control. The latter
also found zero at height 1. Dividing out the gain and normalizing
the four values at r/14 reduced recall to zero at the 0.1% budget.
The spectral baseline found zero at both budgets. The 9.49 ppm
stress left the same warning and actual tie IDs as the nominal
10 ppm run. The two panels test the 66 new lifts alone and mixed
with the earlier 86. The 30 warnings represent 15 conjugate pairs
with reused waves. They supply much less than 30 independent trials.

## What was the high sample measuring?

The [simulator](sample242.py) supplies four signed spatial values.
It needs a common sign convention, and the amplitude arm assumes
Hecke normalization using the translated modes in [230](PICARD230.md).
The scoring rule sees neither the translation coefficients nor
the reference contrasts. The gain itself carries information about x.
The height and scale controls use the spectral parameter r.

We reconstructed each of the 76 numerical waves at both resolutions
and [separated the (2,1) odd mode](modes242.py) at the four sites.
The squared norm of each mode divided by the sum over all such
norms is a component share. Cross terms can interfere. We therefore
also report the relative norm of the actual four-vector left after
subtracting that mode. The table uses the median share over waves
and the worst residual. A residual above 100% is possible.

| Height | Median lowest-mode share | Worst relative residual | Signed hits at 0.1% |
|---|---:|---:|---:|
| 1 | 3.50% | 117.57% | 0/30 |
| r/24 | 11.47% | 117.04% | 0/30 |
| r/20 | 21.56% | 102.62% | 0/30 |
| r/17 | 99.78% | 102.55% | 0/30 |
| r/14 | >99.999999% | 0.160% | 30/30 |

The typical share at r/17 was already large, yet some waves were
poorly approximated. At r/14 the lowest mode alone recovered all
30 under the same budget rule, while the remaining modes caught
zero in 10,506 flags after quantization ties. At the original signed
cutoff the lowest-mode substitution changed 10 flags on the new
panel and none on the mixed panel. These are [diagnostics](audit242.json).
The result supports indirect sensitivity to the prime above 5.
Reading four values here has no demonstrated cost advantage over
two direct angular x readings. No guarantee follows for unseen waves.

## Why signs matter

The score is the second smallest of three squared distances. It is
the first threshold at which the three points connect. On a line
it uses the larger adjacent gap. Taking absolute Gram entries
minimizes each pair distance over relative signs. On a spanning tree
one can choose the sign of each child to satisfy its edge. Thus the
unsigned threshold asks whether *some* sign assignment connects the
three. It can flag orientations which are widely separated in the
actual signed samples. For three edges with a unique sign on each,
a consistent triangle gives one connecting orientation modulo global
flip, an inconsistent one gives three. A tree alone gives one.

At the same numerical cutoff as signed amplitude, unsigned distance
flagged 332 and 1,984 triples respectively, still catching all 30.
The fixed-budget experiment instead recalibrates the cutoffs. They
answer different questions. The algebraic result concerns signs of
sample vectors, with no implication that a particular physical lift
exists for every assignment.

## Evidence and replay

1. `e7e8d45d3` froze the [33 positions](levels242.json) and protocol.
   `219f7e20f` committed [31 rankings per panel](forecast242.json)
   before new gas readings. `8c927e7a6` saved the [gas](gas242.json)
   before grading. The [pause note](PAUSE242.md) documents that checkpoint.
2. The [even reference](companion242.json) uses independent cosine
   inversion at cutoff 29, grid 30, precision 224 bits. All 33 levels
   survived. The checks depend on the [239 assumptions](TRANSFER239.md).
   We ran the unmodified per-seed calculation in three isolated,
   single-threaded processes and collected results in seed order.
   The standalone script below runs the same computation sequentially.
3. [The screen](screen242.json) compared exact polygon and interval
   tests on all 66 surviving triples. All rows contained their
   reference boxes. The [grade](grade242.json) lists both endpoints
   of every positive rank and all cutoffs. [Direct vector differences](audit242.py)
   and sorted scores reproduced the signed, projective and spectral
   rankings, warning sets and counts including stress.
4. [SpatialSigns.lean](SpatialSigns.lean) and [FormalGen](verify242.json)
   checked eight theorems and 40 arithmetic comparisons. Floating-point
   reconstruction, the transfer to gas readings, and the exhaustive
   panel checks are computational. These are simulated measurements
   in a near-singularity model. No physical black hole was measured.

Use the [241 environment](BUY241.md). Replay the saved candidates
without a spectral search, from this directory with managed disk Scratch.

~~~bash
set -e
for part in sample forecast gas companion screen grade modes audit verify
do
    bash ../compass_cpu.sh "${part}242.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_242
~~~

carrier: catalytic_tape
geometry: signed and unsigned Gram distances on four spatial samples
tape-native loop: regenerate packets, warnings and outcomes and check source hashes
repro: bash ../compass_cpu.sh verify242.py --check
hardware dependency: none
