# Can a few spatial values anticipate a gas collision?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements

### Freeze before sampling any new spatial packets or gas readings

The [spectral search](levels242.py) found 33 numerical G candidates in
[45,51) and recovered the last two [previous candidates](levels241.json)
in the overlap. Keep all 33, in order, two conjugate lifts each. This
grid may miss levels. The [previous six warnings](BUY241.md) are
development data only. Enumerate 45,760 all-new triples and 425,700
mixed triples using the preceding 86 lifts and the 66 new ones. Use
zero-based lexicographic order within each panel as in 241. Do not
treat conjugates and reused levels as independent trials.

The previous wave forecast recovered individual prime contrasts.
Here the observer gets just four signed spatial values per lift, at
one height per arm. It never receives the angular outputs, reference
coefficients, Fourier transforms, seed positions in the catalogue or
explicit orientation flags as features. The spectral baseline sees
only r. The sampling apparatus can set its height and gain using r.
Compute the scores from value vectors alone, in integer arithmetic.
The acquisition model presumes a shared phase convention. The raw
amplitude arms also presume Hecke normalization. These assumptions
are resources. A pure G mode with arbitrary sign supplies no such
relative orientation.

### Instruments and predictions

Use the reflection-odd part of a lift. The simulator solves the
odd problem, with the first odd coefficient set to one, on grids
26 and 62 (cutoff and grid respectively). Check against 23 and 56.
For calibrated amplitude, the producer must restore the Hecke scale
A by the [230 identity](PICARD230.md). Use translated modes (10,5)
and (3,4) from folded samples. This calibration uses prime structure
and carries information about x. Do not expose A or the mode table
to the observer. The unit-vector control can be made directly from
the odd mode without A. The gas synthesis uses its own extension,
and the same underlying spectral seeds. Hold back the independent
cosine calculation until after forecasts.

Use the four points (115,343), (197,421), (51,237), (267,379)
in thousandths, and heights 1, r/24, r/20, r/17, r/14. Compare:

* Calibrated samples in the scaled Bessel convention of 230,
  divided by r^(2/3) and rounded to a grid of 0.00001.
* Unit vectors made before applying A and rounded to the same grid.
* The first calibrated point alone, rounded to 0.001.
* Distances in spectral parameter alone.

For a vector v, compare the signed squared distances with the
projective distances obtained by taking the absolute value of each
Gram entry. Score a triple by the second smallest of its three
squared distances. This is the smallest threshold connecting all
three, and on a line it is the square of the larger adjacent gap.
Warn on the lowest 0.1 percent of scores in each panel, rounding
up and keeping all ties. Also report the 1 percent budget, full
score digests and exact ranks of actual purchases. A wide tie is a
real cost. Never break it by row index. Treat a panel without
positives as inconclusive for recall.

The primary test of mixed wave geometry is the signed unit-vector
score at height 1. Predict it catches at least half the measured
requests at the 1 percent budget and beats its unsigned control on
recall. The separate amplitude prediction is that four calibrated
samples at r/14 catch at least 90 percent at 0.1 percent with fewer
warnings per hit than their unsigned control. Require these on each
panel with positives at nominal error. Expect a loss when the gain
is removed at this height. The other arms are diagnostics. Compare
the observed height trend to the share of the lowest odd mode in
the four samples after sealing the predictions. A nearly pure
lowest mode counts as an indirect prime measurement. It cannot
establish an advantage from mixed spatial geometry.

### Evaluation

Commit all packet and prediction files before generating new
angular data. Use [241](BUY_PLAN241.md) with the same base, probe
7, 10 ppm allowance and separate deterministic stress. Shuffle
using this protocol digest and panel plus index. The event is a
possible parity collision, even if the actual message resolves.
Measure each gas row and validate every reference against it. Use
the necessary measured x span bound from [241](ParityWindow.lean)
to skip provably negative triples. Cross-check with a separate
packet compatibility test. Run the complete shuffled decoder on
every survivor. Score actual ties separately. Keep failures and
report any failed calibration. No gas follow-up enters the target.

carrier: catalytic_tape
geometry: signed Gram matrices of odd spatial samples, shuffled angular histories
tape-native loop: recompute each packet and score from the frozen inputs and verify hashes
repro: bash ../compass_cpu.sh forecast242.py --check
hardware dependency: none
