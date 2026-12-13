# Does the reference instrument have its own blind spot?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [original test](DIAGNOSE204.md) failed the reference criterion
on all 32 states. The grids disagreed by 1.77e-6 to 7.83e-5.
Both favored the difference forecast 27 to 23 at .10 on the 30
original outputs. Keep those results and failures. This is a
separate numerical audit on known states. All forecasts remain
locked.

For the [turning coordinate](HEIGHT202.md) $2\pi\,67\,y/r$ the
old minimum heights .575 and .590 lie well above 1. Compare
the old and new column norms at 67 before normalizing the
collocation systems. Count a gain only if the smaller new
norm exceeds the larger old norm for that state.

* Repeat the simultaneous solve using the first parameter at
  heights (.465,.535), 104 terms, 244 samples per height, shift
  .29, contour 1.534 at density 256. Use the second parameter at
  (.48,.55), 100 terms, 232 samples, shift .77, contour 1.539
  at density 272. Keep rank, residual and through-47 gates
  unchanged. Require agreement with both original extra grids at
  53, 59 and 61 within 1e-6.
* Check the value independently of the joint solve. Use 320
  samples at .492 with shift .43. At each point evaluate the
  modular pullback using the second catalogue through 47.
  Project onto the raw sine at frequency 67 and divide by its
  raw Bessel response. Use contour 1.528 at density 288.
  The discrete projection can alias higher modes and shares
  the catalogue and quadrature family. It is a numerical check.
* Require all three estimates to agree pairwise within 1e-6
  on all 32 states. Score both unchanged forecasts on each,
  reporting the primary 30 and the two replacements separately.
  Recheck the signed response diagnosis on the 14 disagreements.
  Predict 27 vs 23 at .10 with lower mean squared error for
  differences on all three. These are replication expectations
  formed after grading. No change to the original success criteria.

carrier: catalytic_tape
geometry: test the reference on both sides of the Bessel turning point
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B verify67.py --check
hardware dependency: none
