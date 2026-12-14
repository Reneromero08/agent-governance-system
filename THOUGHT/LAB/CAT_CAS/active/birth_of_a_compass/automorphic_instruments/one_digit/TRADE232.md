# Four, six or eight angular readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sparse232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

**Eight readings at height .05 work through index 632.** At height
.10 a six-reading construction reaches 2,904 while an eight-reading
one needs only 200. These are upper bounds from a model search.
The [eight exact intervals](BAND232.md) allow more readings.

This is an exploratory follow-up to Neon's proposal after the registered
test. Keep the full Gaussian product, the three ordered weights, real
part six, exact positions, unknown shared gain and 10 ppm magnitude
noise. In the table each number is the smallest peak absolute index
confirmed among the designs selected by this search. A dash means
that the search did not certify an example.

| Single height | 4 readings | 6 readings | 8 readings |
|---:|---:|---:|---:|
| 1 | 200 | 32 | 32 |
| .5 | — | 512 | 32 |
| .2 | — | 696 | 40 |
| .1 | — | 2,904 | 200 |
| .05 | — | — | 632 |
| .0303, .029, .026445, .026 | — | — | — |

An earlier [four-reading design](POSITION231.md) already achieves
168 at height 1. That concrete miss illustrates the limits of the
search. The 2,904 and 200 entries differ by a factor of 14.52.
One cannot infer a 14.52-fold improvement in the unknown optima.

### How the extra readings help

Write $m=n/4$. At six and eight readings take $m=0,3$ and two
or three pairs $\pm m_j$ with even $m_j$. These are the three
smallest certified schedules at the low-height end of the table,
expressed in the **actual angular index** $n$.

| Height | Count | Angular indices | Uniform error at most | Worst observed error |
|---:|---:|---|---:|---:|
| .10 | 6 | $0,12,\pm2112,\pm2904$ | .026371 | .017839 |
| .10 | 8 | $0,12,\pm16,\pm168,\pm200$ | .024912 | .018566 |
| .05 | 8 | $0,12,\pm472,\pm552,\pm632$ | .029127 | .023746 |

For two opposite angles the half difference of the first harmonics
of a conjugate pair is proportional to
$(x_p-x_{\bar p})r_p\sin(t\log|p|)\sin(4m_j\arg p)$.
The mean minus the zero-angle value is proportional to
$(x_p+x_{\bar p})r_p\cos(t\log|p|)(\cos(4m_j\arg p)-1)$.
Each extra pair therefore supplies one further equation for the sum
and one for the difference. With two pairs we cancel both fundamental
columns of $3\pm2i$. With three pairs we also cancel both for $4\pm i$.
The lone odd site is available to read $1+i$ after correcting the
two target factors. Nonlinear harmonics and distant primes still cost
part of the error budget.

The [screen](sparse232.py) enumerates the even pairs through
$m_j=1024$ for six readings and the even triples through $256$ for
eight. It ranks the supports using fundamental leakage through square
radius 13, noise and a second harmonic penalty. The four-reading
screen considers a different family with two sites per parity. For
each equal-parity spacing it retains up to three contrasts per parity
ranked by leakage relative to target signal, then pairs the best 144
or fewer in each class. Its angular scan extends to $|m|=1024$.

For each trial limit in the code we take the lowest approximate cost,
enclose candidates below .03 plus the overall best, and deduplicate.
The [65 enclosures](sparse232.json) come from a separate calculation.
We invert the matrix with two parity constants and $k-2$ prime columns
in ball arithmetic, keep the two target rows, round coefficients in
units of $10^{-12}$ and rebalance each parity exactly. The same
[projected error calculation](BAND232.md#a-reader-that-works-on-the-full-product)
applies per row, now taking the maximum cost and maximum derivative
sum across the two rows. For this check $H=64$, fitted harmonics go
through degree six, nuisance harmonics through degree two for real part
at most ten and degree one otherwise. Remaining powers and the entire
outer tail are bounded geometrically. The ramified contrast uses an
even and an odd reading selected by the nuisance bound.

[The numerical follow-up](apply232.json) uses the same 48 character
products and both views of six known Picard modes at the selected
sites. All ten selected schedules succeeded on 144/144 fresh-panel
coordinates and 18/18 per Picard view under clean and both signed
perturbations of each row. The worst error across all schedules was
.023746 rounded up. The [implementation](apply232.py) uses floating
arithmetic here. This comparison was made after those labels were
known. The registered blind experiment is reported separately.

### Where the scaling argument is open

The [previous calculation](height231.json) gives a rigorous obstruction
at .025885 and an existence argument at .025912. Their difference is
a bracket width. The critical height has yet to be pinned down.
At .025912 the previous lower slope for the split response gives
$.03m-1/99999\approx1.33365\cdot10^{-10}$ in log units, about
.000133 ppm before paying for the finite phase approximation. This
is the slack of a particular conservative proof.

Counting the nuisance factors large enough to consume that slack
does not establish how many independent phase targets are necessary.
A signed projection may remove their joint contribution. Even in
simultaneous approximation, the choice of target and quantitative
control of near relations matter. See [Bugeaud and Laurent on
inhomogeneous approximation](https://arxiv.org/abs/math/0406065).
A recurrence or existence bound alone cannot force a lower bound
on the first successful index. Neither a uniform inverse-error
rate in one angle nor a stretched-exponential lower bound for
four readings has been proved for this experiment. Lattice reduction
could generate more candidates. Minimality would still require a
matching obstruction.

The paper's [angular character, equation 89](https://arxiv.org/pdf/2507.08788#page=21)
makes $n$ a natural coordinate to charge for. We have not established
a physical energy price, an analytic-conductor optimum, or the
availability of these measurements on an actual near-singularity wave.
The [clock experiment](POSITION231.md) compared certified tolerances
of .294 and 4,288.134 ppm for shared fractional position errors.
Its ratio of about 14,585 concerns those two designs and their
bounds. Inert factors cancel exactly when height is common.
Independent height errors need a separate allowance.

### Next discriminating test

At .05 ask whether six readings can match the eight-reading
construction through index 632. A certified six-site design would
suffice for a positive answer. For a negative answer, a failure of
the heuristic screen would be inadequate. The lower argument would
need to hide two products along every allowed decision path, or
explicitly restrict the claim to a named family of instruments.

Run the [full replay](BAND232.md#verification-and-replay) for the
selected designs, enclosures, numerical cross-checks and proof receipt.

carrier: catalytic_tape
geometry: joint choice of angular resolution and measurement count at one shared height
tape-native loop: select angular sites on the model, bound leakage, replay the known panels with both noise directions
repro: bash ../compass_cpu.sh sparse232.py --check
hardware dependency: none
