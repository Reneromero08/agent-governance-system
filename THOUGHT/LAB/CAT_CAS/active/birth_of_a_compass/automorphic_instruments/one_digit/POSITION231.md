# What clock drift costs, and how four angular channels avoid it

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

**With a shared clock error of ±0.1%, the old four positions kept
1 of 144 fresh targets, Neon's seven kept 85, and both new four-channel
designs kept all 144.** Each weight had to stay within .03 for both
signs of drift. At each design's own smaller or larger registered
tolerances, all targets passed, including the magnitude perturbations.

![Calibration tolerance and the equal-drift comparison on new lattice sums](POSITION231.png)

The original four readings [trade height for query count](CLOCKS230.md).
The new four spend angular bandwidth. At one height, changing angular
index leaves every inert prime constant. Within each selected pair,
even the strongest factor at $1+i$ is constant. This lets the observer
subtract its entire contribution when estimating the split pair.
A shared clock drift preserves that cancellation. Independent position
errors can spoil it.

### Which instrument to use

At fixed $\Re s=6$, use one unknown gain shared across all readings
and independent real local weights in $[-2,2]$. For the four new
readings take the same imaginary position $t=1$ and one of these
ordered lists of angular indices.

* **Compact** uses $(-168,-40,-76,52)$. The registered test covers
  1,000 ppm shared drift or 300 ppm per reading.
* **Wide** uses $(56,184,-340,-212)$. The registered test covers
  4,000 ppm shared drift or 1,000 ppm per reading.

Both require accurate angular labels and relative gain calibration.
If the instrument only provides $n=12$, Neon's seven positions give
the most generous drift bound of the five earlier schedules.
If separate arbitrary gains can float per angular channel, any one
positive magnitude in each channel can be rescaled to match a
different world. Those four readings would then lose their guarantee.

The angular index is the integer in the Gaussian $L_n(s)$ of
[De Clerck, Hartnoll and Yang, equations 87–93](https://arxiv.org/pdf/2507.08788#page=21).
We read a chosen Hecke branch in the convergent half-plane.
The [Wheeler–DeWitt wave along the critical axis](https://arxiv.org/pdf/2507.08788#page=18)
is a different observable. No astronomical signal enters this test.

### Frozen evidence

* **e70fb225** fixed the [test](POSITION_PLAN231.md), [bounds](drift231.json),
  [collision witnesses](alias231.json), [producer](panel231.py)
  and [observer](blind231.py) before the fresh panel. We screened
  equal-parity pairs of indices $n=4m$ over symmetric integer ranges
  up to $|m|=128$. We ranked pairs by estimated leakage from omitted
  primes relative to target contrast, then combined pairs of opposite
  parity. The final choices use $|m|\le42$ and $|m|\le85$. This
  search used approximate model costs and makes no minimality claim.
* **09434a60** sealed [the ordered magnitudes](panel231.json) and
  [forecasts](blind231.json) before grading. The 48 products use
  new angular powers 196 through 384 in steps of four. Their seed is
  the registration commit hash. A reproducible procedural separation
  leaves the seed public. The generator sums over Gaussian integers
  through square radius 48 without factoring them. For each of the
  two character sums the remaining absolute tail is bounded by
  $1/(2\cdot48^4)$. The log enclosure is within $3\cdot10^{-7}$
  of the stored reading, leaving room for the 9.5 ppm perturbation.
* The [grade](grade231.json) evaluates the local coefficients directly.
  Six previously tested [Picard modes](PICARD230.md) supply a transfer
  check at new angular indices. We use both views of each mode and
  the earlier conditional even-sector intervals. The angular sums
  use a disk through radius 68. The previous ideal tail bound
  is uniform in the angular index since a twist has modulus one.
  The numerical odd reconstruction remains a separate assumption.

Each observer gets its own specified readings. The combined generator
evaluated 117 positions per product or branch to form all conditions.
The four-reading estimator starts over for every transcript. The
pattern of offsets and the gain are hidden from the fit.

| Design | Clean peak | Shared ppm | Shared peak | Separate ppm | Separate peak |
|---|---:|---:|---:|---:|---:|
| Long four | .014202 | .25 | .015783 | .10 | .015689 |
| Neon seven | .006623 | 40 | .016525 | 25 | .014941 |
| Compact | .013086 | 1,000 | .015500 | 300 | .015087 |
| Wide | .010419 | 4,000 | .016547 | 1,000 | .015067 |

Peaks above are rounded upward over the 48 new products. For each
nonzero registered offset we applied the two opposing 9.5 ppm
magnitude patterns along the $2+i$ inverse row. We covered all 16
endpoint patterns of independent timing error for each four-reading
rule and two for the seven-reading comparison. The bound below
covers the whole box, including intermediate errors.

All 144 fresh coordinates and all 18 coordinates of each Picard view
passed in each registered condition. No score was undecided and no
observed coordinate exceeded its bound. There were 23,040 numerical
estimates across repeated arms of these 54 examples. Repeated views
and perturbations contribute no additional independent states.

| Common ±1,000 ppm, clean magnitudes | Fresh hits | Picard primary | Conjugate | Fresh worst error |
|---|---:|---:|---:|---:|
| Long four | 1/144 | 0/18 | 0/18 | 3.998617 |
| Neon seven | 85/144 | 13/18 | 12/18 | .266896 |
| Compact | 144/144 | 18/18 | 18/18 | .014217 |
| Wide | 144/144 | 18/18 | 18/18 | .010574 |

The long four and Neon seven are outside their guarantees in this
last table. Neon's outcome here was exploratory. We predicted at
least one long-four miss, and full recovery on both angular designs.

### Position error in the projected observation

The requested positions are $t_j$ and the actual positions
$t_j(1+e_j)$. A single common error means $e_j=e$. For separate
errors each $|e_j|\le\eta$, with arbitrary correlations.
Positive reports obey $|Y-Z|\le10^{-5}Z$ where $Y$ is the true
magnitude, so the log error is at most $1/99999$.

For a prime $p$ write $w=\log|p|$, $r=|p|^{-6}$,
$z_j=e^{-in_j\arg p}|p|^{-6-it_j}$ and $D_j=1-xz_j+z_j^2$.
Fit the constant and fundamental real columns as in
[the original estimator](ANGULAR229.md). The weight rows $L$
annihilate the constant. The nominal fractional derivative of
$-\log|D_j|$ is

$$ v_j(x)=t_j w\,\Im\!\left[\frac{z_j(x-2z_j)}{D_j}\right]. $$

For each fitted prime bound $\sup_x|\sum_j L_{ij}v_j(x)|$ for
shared drift, or $\sup_x\sum_j|L_{ij}v_j(x)|$ for independent
errors. Sum the bounds over fitted primes. The [interval program](drift231.py)
uses 256 subintervals per coefficient. In the four-channel rules,
the gain column and the $1+i$ column span all vectors constant
on the first pair and on the second pair. The columns have values
$1$ and $\pm\cos(\log\sqrt2)/8$. Therefore the split rows eliminate
both the nonlinear $1+i$ residual derivative and its common timing
derivative exactly. This justifies the zeros used in those rows.

For omitted primes in the square through 64, apply the same
projection rule to the fundamental derivative $t_j w\Im z_j$
with coefficient bound two. Higher powers and the entire far
tail are already paid for at the actual heights using
[the uniform bounds](CLOCKS230.md). Denote the resulting sum of
linear timing costs by $D_i$. For a fitted prime the half second
derivative in height is at most $w^2r/(1-r)^2$ in absolute value,
by the two unit-root log expansions. For an omitted fundamental
it is at most $w^2r$. Multiply their sum by
$\sum_j |L_{ij}|t_j^2$ to obtain $C_i$.

Starting with all weight errors bounded by two, apply 16 rounds of

$$ e^{(k+1)}=\min(4\mathbf1,\ b+\eta D+\eta^2 C+E e^{(k)}). $$

Here $b$ is the nominal budget for magnitude noise, omitted fundamentals
and the higher and far terms. $E$ bounds the projected nonlinear correction
in 128 weight bins. The timing discrepancy is relative to the true
weights at the nominal sites and is charged once per update. Rounding
is outward at each step. The two parts of the clock model are
alternatives. Simultaneous independent and shared errors require
a joint budget.

| Design | Maximum nominal height | Shared ppm | Separate ppm |
|---|---:|---:|---:|
| Long four | 2390.84 | .294 | .129 |
| Five | 403.37 | 1.931 | 1.378 |
| Six | 68.10 | 7.125 | 3.163 |
| Neon seven | 74.50 | 46.036 | 29.842 |
| Eight | 74.44 | 7.190 | 4.459 |
| Compact | 1 | 1487.720 | 336.995 |
| Wide | 1 | 4288.134 | 1014.824 |

These are **sufficient** tolerances, the largest integer part per
billion passing this bound. One further part per billion loses
the certificate. The actual estimator can still succeed.

### What fails for every decoder of the old four reports

The [collision check](alias231.py) gives pairs of explicit products
and common reports. Each world gets its own unknown common gain.
For the full examples the other weights through square radius 24
use opposite signs of magnitude two. They vanish outside that square.
In the second control all other weights are zero and their quadratic
factors remain present. We checked each report with 192-bit balls
through square radius 64. Since every remaining weight is zero, the
far log tail is at most $1/[5\cdot64^{10}(1-65^{-12})]$ by summing
$2m$ terms per shell.

| Error model | Position error | Gap in $b$ | Largest report error, rounded up |
|---|---:|---:|---:|
| Shared, varying other weights | 1.5 ppm | .060808118716 | 9.940051 ppm |
| Separate, varying other weights | .65 ppm | .061502162622 | 9.940050 ppm |
| Shared, other weights zero | 5 ppm | .07047784 | .000252 ppm |
| Separate, other weights zero | 2 ppm | .07118247 | .000330 ppm |

The first pair uses opposite shared position errors. Its triples
are $(-1.93,1.93,1.93)$ and
$(-1.932968301232,1.910775533802,1.990808118716)$.
The log gains are zero and .009945894319. The exact same four
[log reports](alias231.json) satisfy the 10 ppm tolerance in both
worlds. A single estimate cannot cover a gap greater than .06.
Thus the optimal robust tolerance of the **fixed old four positions**
lies between .294 and 1.5 ppm for shared drift and between .129
and .65 ppm for separate errors. These witnesses exploit the free
product class. They need not be spectra of actual cusp forms.

### Replay

From this directory use the [Lab numerical environment](REPLAY224.md)
and managed disk Scratch, running sequentially.

~~~sh
for job in drift231 alias231 panel231 blind231 grade231 height231 replay231 verify231 figure231
do
    bash ../compass_cpu.sh "$job.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_231 test_230 test_229
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

[Real ball replay](replay231.json) agreed with all stored estimates
within $8.24\cdot10^{-13}$. [Tests](test_231.py) check every fresh
transcript against a direct product, parity cancellation, the original
shared wave readings and the explicit counterexamples. [FormalGen and
Lean](verify231.json) verify [11 algebraic results](PositionLaw.lean)
and 245 comparisons. Data extraction, calculus, spectral assumptions,
ball computations and the numerical solvers remain external.

The [height interval](HEIGHT231.md) asks what happens when angular
indices are unrestricted. The practical frontier is a joint bound on
height, the largest usable angular index and the relative calibration
between channels.

carrier: catalytic_tape
geometry: shared drift and independent position deviations, with angular indices grouped by parity
tape-native loop: lock sensitivity budgets, shift the unknown positions, fit single transcripts, compare with independent labels
repro: bash ../compass_cpu.sh verify231.py --check
hardware dependency: none
