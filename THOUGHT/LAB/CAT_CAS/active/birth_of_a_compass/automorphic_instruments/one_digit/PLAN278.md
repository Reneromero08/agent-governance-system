# Study 278. Can a fourth power distinguish two branches?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify278.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
Research-Gate: diagnostic falsification with one sealed fourth coordinate per old level, no tuning

All 76 existing spectral seeds with radius 1e-7 in spectral parameter. No search. One fixed inversion per level, one single-threaded process per shard, at most three concurrent, 3600 seconds per shard. Stop after this panel. These levels are spent. There is no external performance or deployment claim.

* Treat the four Gaussian indices (2,1), (4,3), (11,2), (24,7) as separate unknown real even Fourier coefficients. Never impose a recurrence on the fit. The target radius is 25. Use nuisance modes beyond it to bound truncation. Sample the angular grid at height floor(9r)/1000, radius M = ceil((pi r/2 + 36)/(2 pi h)), grid M+1, with an additional grid of 16 at .674. Invert once, using unit normalization, a divisor envelope and the archived even reference assumptions. Carry the spectral window, tail and witness residual. No odd data or product estimates in the fit. Predict the fourth coordinate from the first three before testing it. Challenge the reference against the old norm-five boxes.
* Evaluate the equal-branch square residual and the least possible squared norm of a monic quadratic via the centered moment matrix. Divide by variance squared where variance is strictly positive. A positive lower bound on the latter residual rules out any two points. Negative upper bounds violate positivity. Interval overlap with zero is inconclusive for exact branch count. Require an explicit feasible two-point witness in the marginal boxes for compatibility. Separately test equal masses. Check rank-one consequences for the 5,13,17 block, using the same inversion, without assuming them. No claim beyond measured coordinates.
* Compare against Study 277's three-point rival scaled to the same mean and variance. Its standardized excess over the equal two-point fourth moment is 5/4. An upper bound below 5/4 excludes that particular rival. Test synthetic unequal pairs and a nearly invisible third atom. Shift fourth coordinates by one level as a sham. Keep failed and unresolved rows. No extra data selection or local tuning.

Carrier: catalytic_tape
Geometry: affine-invariant squared distance of a quadratic from the linear span
Tape-native loop: center and restore the integer moment words before checking the stored digest
Repro: bash ../compass_cpu.sh verify278.py --check
Hardware dependency: none
