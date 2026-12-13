# Can the Compass predict how far a fixed set of reflection equations will reach?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Freeze before the calculation

The [earlier comparison](REACH212.md) reached 113 and missed
some estimates at 127 and 131. This is a follow-up on the same
35 states in $212\le r<214$. Its new targets are the six unscored
weights at 137, 139, 149, 151, 157 and 163. Freeze the forecasts
in Git before generating their references. Record all failures.

Use only the eleven rounded weights through 31 and their existing
46-pair initialization. Keep the first 35 reflection pairs and
redistribute the last 26, rounding $21+(d-21)j/25$ to the nearest
integer, $0\le j\le25$. The heights are $\exp(\pm u)$ with
$u=\log(2\pi\,53/r)+\mathrm{offset}/100$. These are internal
evaluations of the modular equation. Charge the initialization
separately. A single fit costs 61 pairs, a comparison of multiple
designs uses their union and multiple fits.

Track the label of the last mode turning at the lower height.
Setting $2\pi p\exp(-u)=r$ gives $T=53\exp(d/100)$.
The primary design uses $d=92$, 192 modes, three updates,
the previous numerical floor and unit penalties from 109 up.
Compare 152 and 224 modes there, and remove the penalty through
131 on a separate 192-mode fit. Compare the five endpoints
75, 84, 92, 100, 108 with the same 224 modes and original
penalties. Include the old uneven 75 design at 152 modes as a
reproduction check. Use one common starting point for every fit.

## Claims to score

* The primary fit passes .001 through 113 and .03 at 127 and
  131 for every state. The respaced 75 control still misses at
  131 for at least one state. I expect the 192 and 224 fits at
  92 to agree within .001 through 131.
* I expect the primary fit to pass .03 at 137 and 139, miss at
  least one case at each of 149 and 151, and miss at least one
  case among 157 and 163.
* Among the five 224-mode designs predict success at .03 for
  every state at every tested prime $109\le p\le T$. Use the
  first design with $T\ge p$ as a fixed placement rule and
  abstain if none exists. Count both missed opportunities and
  overconfident calls. Report the largest uninterrupted passing
  prime from 37, so an isolated success cannot hide earlier losses.
* Test a second rule at the same cutoff. At each fit take the
  row of the column-scaled least squares inverse, undone to
  parameter units, for each target. Sum the absolute responses
  to one floor per equation, a half-cell per public weight and
  two units per penalized weight. Include the absolute final
  linear correction. Call success if the result is at most .03.
  I expect fewer wrong calls on the six new targets across the
  five designs than with $p\le T$. The box and the linearization
  are assumptions. This is a forecast of error, never a certificate
  for the nonlinear or infinite problem.

Score each coefficient against every available comparison at
.001, .03 and .10. Check signs. Use the previous references
through 131. Above 131 use a 232-mode modular solve at heights
.202 and .244 and two sine projections of the two 47-term
references on different grids. Require full rank, residual at
most $10^{-6}$, through-47 error at most $10^{-5}$ and spread
at most $10^{-6}$. Count a faulty state as a failure. Report
rank loss, nonlocal spectral steps of $10^{-6}$ or more, and
departures from the input cells. Exclude invalid fits from
successes. Keep such failures visible.

Also compare direct Euler products through 113, 131, 139, 151
and 163 where available to both existing sets of seven normalized
gas readings at $10^{-5}$ relative error. Compare with products
using the central reference weights at each cutoff. I expect even
the endpoint at 163 (all 38 primes through 163) to miss at
least one state with central weights. This tests truncation on the
convergent side. The prior wave and fourth-zero scores stay frozen.

carrier: catalytic_tape
geometry: turning height and error propagation at a fixed number of equations
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh shift212.py --check
hardware dependency: none
