# Can three rejected fits predict a better center?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jump216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [registered continuation](TRANSFER216.md) emitted 32 of
34 forecasts. It exhausted both lists on packets 12 and 26.
I inspected the search logs, including the first and last
defects on the long edge-only paths. Both packets have paths
moving in opposite directions. The best terminal defect in
each case is on a path moving to smaller spectral parameter.
This diagnostic is designed after that observation. The
comparison waves for the primary experiment are in progress.
I have not inspected either missing packet's state identity,
reference parameter, weights or zeros to choose this rule.

### One more call per remaining abstention

* For each unresolved packet collect all exhausted paths from
  the first edge continuation and the two queues. Require all
  nine fits on a path to have only an edge alarm. Select the
  path with the smallest final defect, breaking ties in order
  of execution. Use its last three positions and defects.
* Put the last point at step zero and the two previous ones
  at steps $-1,-2$. Call the ordered losses $a,b,c$. Require
  $a>b>c$, $D=a-2b+c>0$ and three same-direction steps of
  magnitude .01 within $10^{-7}$. The interpolating parabola
  has vertex $h=(b-c)/D-1/2$. Require $0<h\le8$. Extrapolate
  $h$ times the final displacement. Require center in $[8,218]$.
  Otherwise abstain. Use no catalogue or band floor.
* Try **one** ordinary local fit at this new center. Keep
  every rank, Hecke and edge alarm, and reject any exit from
  the search domain. Compute the usual dense and sparse
  forecasts, policy and receipts on every acceptance. Record
  them before looking up either missing packet's references.
  Include every trial in the bill. No change to any prior
  score, even if both packets are recovered.
* I predict two interior fits. Each center will be within
  .01 of its reference parameter. Each new forecast will win
  the reciprocal triple check at .03 on the augmented panel,
  resolve its count, match the independent fourth within
  .001 on both meshes, pass the dense gas test and stay
  within .03 through 157. I predict no loss of a previously
  successful assignment. Report both gas decisions too.
  The augmented panel shares reference data with the main
  experiment. This is a small follow-up, with no new band.

A parabola is a local model. Its center need not be near the
true minimizer. The alarms and the held-out checks can reject
the proposal. Neither opposite directions nor small defect
certifies that a unique state lies between two trials.

carrier: catalytic_tape
geometry: local curvature of a truncated search
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh jump216.py --check
hardware dependency: none
