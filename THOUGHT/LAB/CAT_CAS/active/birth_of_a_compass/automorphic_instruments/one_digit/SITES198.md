# Where should an observer measure?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sites198.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A retrospective experiment on [the same panel](TRANSFER198.md).
The parameter and weight scores for the original five methods are
known. The plain eleven-input reader passed .0001 on 12 of 33.
Projecting out 37 at spacing .02 raised this to 33. The independent
integrals are still being computed. Keep every primary outcome intact.

Hold the plain global estimate fixed as the starting point. Change
**only local spacing** across .005, .010, .015, .020, .025, .030,
.035 and .040. Use the same nine sites, full ±230 window, .01
shift limit and both ordinary and projected fits. Check that .020
recovers both original fits exactly. No new waves, reranking or
root scores. Compare the fitted parameters and raw inferred weight
37 against the second grid. Charge the fit work separately.

## Predict sensitivity without looking at the answers

Use the project estimate at .020 for one linearization for every
spacing. The two columns are derivatives of the unnormalized
reflection residual in parameter and in weight 37. Difference the
first at ±.00001 and use the exact affine response for 37. Compute
input derivatives at ±.000001, keeping the estimated 37 fixed.
Use a unit column for each of 41, 43, 47 with the other unmeasured
weights zero. The same 512-term series applies. All input
measurements remain six-place.

Given the matrix of columns $M$ and a matrix $E$ of disturbances,
predict joint estimation error from the two rows of $M^+E$.
Scale input rounding directions by $5\cdot10^{-7}/\sqrt{3}$ and
the three omitted weights by one. Take the Euclidean row norms
as separate sensitivity scores. This is a design heuristic under
uncorrelated disturbances. It supplies no guarantee of independence,
completeness of the error model or accuracy outside a local neighborhood.

Choose the spacing with minimum predicted error separately for
each task, breaking ties by smaller spacing. Retain the spacing with
largest raw 37 column as a visibility control. Freeze these decisions
and the actual fits before computing their new scores. The .020
anchor and trial fits cost computation. No savings are claimed.

## Predictions on this known panel

* The ordinary parameter error has smaller median at .010 than .020.
  The projected weight error has larger median at .010 than .020.
* The widest span gives the largest raw 37 response for at least
  90% of packets, yet misses at least one parameter or weight
  threshold after projection.
* Relative to using maximum response, the two separate sensitivity
  choices reduce their respective median absolute errors. Report
  how often they select different spacings, compare with .020 and
  with the best fixed spacing in hindsight, and retain every miss.

This is a mechanism check. Any resulting policy needs a new
band for a prospective transfer.

carrier: catalytic_tape
geometry: separate the visibility of a missing prime from the sensitivity to adjacent missing modes
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B sites198.py score --check
hardware dependency: none
