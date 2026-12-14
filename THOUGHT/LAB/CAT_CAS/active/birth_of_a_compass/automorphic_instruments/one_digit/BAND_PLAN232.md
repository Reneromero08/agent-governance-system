# Can a bounded angular range recover a conjugate pair?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

In the [height model](HEIGHT231.md) let $N(T)$ be the smallest maximum
absolute angular index needed to guarantee all three ordered weights
to .03 when the observer may use *any* exact $|t|\le T$. Only multiples
of four are available. We count the largest index, separately from
the number of readings. Keep real part six, independent real weights
in $[-2,2]$, an unknown common gain, and individual magnitude errors
$|Y-Z|\le 10^{-5}Z$.

### Model results selected before the panel

A linear program suggested [the filters and opposing worlds](search232.json).
The search targeted jumps in the maximum usable integer. These are
selected examples. The chosen heights, the prime cutoffs and the
filters are exploratory. In particular, increasing the square cutoff
for the tail improved an initially inconclusive bound without changing
the reader. [Ball arithmetic](bound232.json) checked both sides of
each comparison on the nonlinear model before sampling.

Each first column is a height **budget**. In each row the upper
instrument measures at exactly the left endpoint. Through the right
endpoint two worlds agree within the noise for all indices up to the
preceding multiple of four, except in the final row where a gap remains.

| Height budget | Lower bound on $N$ | Upper bound on $N$ | Readings in construction |
|---|---:|---:|---:|
| .030300 to .030800 | 72 | 72 | 33 |
| .029000 to .029500 | 92 | 92 | 30 |
| .028300 to .028500 | 112 | 112 | 34 |
| .027700 to .027800 | 132 | 132 | 40 |
| .027200 to .027300 | 152 | 152 | 43 |
| .026930 to .026950 | 200 | 200 | 52 |
| .026750 to .026800 | 220 | 220 | 50 |
| .026445 to .026448 | 396 | 396 | 68 |
| .026000 | 896 | 1372 | 110 |

For the split pair, one signed row has zero sum within each parity of
$m=n/4$. Reflection of its coefficients gives the second row. Start at
zero and subtract nonlinear contributions beyond the first harmonic
for both target factors, recomputing the estimates and clipping to
$[-2,2]$ twelve times. For $1+i$ remove the two fitted factors and
invert a half difference between opposite parities. The [reader](blind232.py)
receives a single ordered log transcript. The [bound](bound232.py)
includes the entire product and uses no input labels.

### Prospective checks

1. Commit this document, the two-sided bounds, observer and producer.
   Seed powers 388 through 576 by fours with the adding commit hash,
   using [the previous parameter mapping](lattice229.py) and adding
   384 to each angular power. Measure 48 fresh products by summing
   over Gaussian integers without local factorization. Require a
   $3\cdot10^{-7}$ log enclosure for every reading including its
   lattice tail. Reuse the earlier [six numerical Picard modes](PICARD230.md)
   at these new settings in both orientations. Those spectra are known
   and their even labels conditional. Separate the views and panels.
2. Use the left endpoints for the 72, 92, 396 and 1372 designs.
   Test clean readings and division by $1+e$ with
   $e=\pm9.5\cdot10^{-6}\operatorname{sign}q_m$ for each of the
   two signed rows, separately. The fresh log enclosure leaves room
   within 10 ppm. Add a negative control with clean readings presented
   in reverse order, keeping the original labels for scoring.
3. Seal [the generated logs](panel232.py) and predictions before
   extracting the fresh local labels. The public seed makes this
   separation procedural. Compute the labels directly by angular
   character evaluation. Score by the farthest endpoint of each
   reference interval. If the nearest endpoint distance to the
   interval exceeds .03, count a miss. Keep any straddling interval
   open. Count one hit per coordinate requiring all five calibrated
   trials to pass. Score the reversed control separately, including
   the score against exchanged labels. Audit arithmetic independently.
4. Predict all 144 fresh targets and 18 in each Picard view at every
   design, including both perturbation directions. Check each error
   against the tighter coordinate bound plus $10^{-12}$ output
   rounding. A Picard failure alone calls for checking the numerical
   and branch assumptions. Reversal should exchange the two clean
   split estimates and miss at least one original split target on
   each panel. No prediction on the number missed.
5. Use Lean and FormalGen for algebra and extracted inequalities.
   Treat the infinite product, calculus and numerical routines as
   external arguments. No claim of a minimum *count* of measurements,
   continuous phase access, or actual physical observation.

carrier: catalytic_tape
geometry: minimal maximum angular index at a bounded height in a full Gaussian product
tape-native loop: fix two-world reports, register angular filters, seal predictions, check the ordered weights
repro: bash ../compass_cpu.sh bound232.py --check
hardware dependency: none
