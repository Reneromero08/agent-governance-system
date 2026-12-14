# What does sharing one unknown coefficient buy the observer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh trials224.py project --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [main protocol](TRANSFER224.md) remains unchanged. This is
a supplemental analysis of previously calculated, sealed local
equations. I know the four lists matched 34 states and that
the catalogue coverage gate failed. I have seen the trial counts,
including acceptance and rival rejection on all 34 centers and
both strict endpoints at 43 on 30. Direct integration is underway.
I have not read the direct answers or the local reference grades.
The comparisons below are conditional on those five local equations.
They do not test an independently acquired panel.

## One weight or five error allowances

Write $x,y,z$ for the weights at 37, 41 and 43. At a supplied
location let $r_i=a_i+b_i x+c_i y$ and impose $|r_i+d_i z|<e$
with $e=1/200000$. The coefficients are the exact rationals of
the stored floating-point rows. All weights remain in $[-2,2]$.

Giving each row its own $z_i$ imposes five constraints
$|r_i|<e+2|d_i|$. Sharing one $z$ adds at most ten constraints.
For a pair with $D=|d_i|+|d_j|>0$ the extra condition is

$$|d_j r_i-d_i r_j|<eD.$$

A zero coefficient imposes a direct condition on its row.
Otherwise each row defines an open interval for $z$. A single
row must intersect the closed design range, and every two open
intervals must intersect. This is sufficient for a finite list.
We will check the reduction at the center and both rivals by a
second route, keeping strict feasibility separate from width of
the closure. A fixed value of $z=0$ is the original pair model.

## Test and predictions

Use just the frozen [trial record](t224_trials.json) to make the
forecast. Do not open graded files. At the supplied center and
both rivals .0001 away, compare the strict fit decisions for
independent errors, a shared weight, and the zero restriction.
At each accepted center compare the projected intervals for
$y$. Preserve all failures. Compare the computed shared interval
and acceptances to the sealed three-dimensional forecast.
For a strict center the closure determines both extrema.

I predict at least one strictly wider range at 41 under independent
errors. I also predict that independent errors will keep both
rivals excluded and width at most .06 on **fewer** admissions
than the shared model. Equality fails that prediction. Separately
I expect a case where the .06 decision is unchanged but the
independent model permits a pair $(x,y)$ that no single $z$ can
complete. Produce a strictly feasible witness if this happens.
Check the same claims on the 30 centers with full freedom at 43.
Report those results separately without a new prediction.

For the exact shared range at 41, keep the five single-row
constraints and find a smallest set of pair constraints preserving
both endpoints. A supporting bound of a planar polygon needs at
most two active inequalities. Therefore a menu of at most four
extra constraints should suffice per accepted center. Obtain the
full lower and upper optima from all the constraints, list every
single constraint and pair attaining them and enumerate all 1024
subsets of the ten pair constraints. Compute a common menu for
all the admitted centers. This is a compression of a solved
projection, with no claim of prospective sensor savings. It need
not preserve the polygon, all strict boundary points, the rivals
or the fitted weight at 43.

After the standard decisions, grade coverage against the same
two reference tuples. A pair admitted by the independent model
need only have separate completions, one per row. Check the
actual reference triple separately. Report all three meanings
of coverage. Commit the forecasts before opening these grades.
The reproduction command checks the underlying sealed local trials.

carrier: catalytic_tape
geometry: project away one nuisance weight while preserving the common value across equations
tape-native loop: borrow the sealed trial rows, restore the input, project and compare with independent bounds
repro: bash ../compass_cpu.sh trials224.py project --check
hardware dependency: none
