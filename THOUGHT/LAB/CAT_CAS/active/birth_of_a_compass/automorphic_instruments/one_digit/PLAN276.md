# Study 276. Can the instrument discover its own calibration?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights

## Scope and success test

Retain exactly the 76 profiles in [Study 275](STUDY275.md). Use the 52 lower sample addresses for the conjugate norm-13 pair at its two physical heights. The eight settings used 16 of these. Use all 2,850 distinct equal sums against every single as a design catalogue. No new level, independent population or new height. The motivating gain example and all archive results are already known to the investigator. Pass no example, height assignment, correct symmetry, reference, rank or solution to the structural learner.

Assume entropy is the boundary. First ask which joint changes in signal and instrument are unobservable, then search for the cheapest control that destroys such an equivalence. A remaining common scale should stay invisible. Keep a failed design and its concrete obstruction if complete separation is impossible.

## Instrument

* Each of the two input paths has its own arbitrary positive gain, constant for that trial. Neither is bounded. A normal signed sample has absolute error at most 0.000002 before amplification. No saturation. A measurement uses four logs in two orientations, two logs per comparison with independent ordinary errors up to 0.012. The ports exchange after amplification. Unknown differential log bias may vary across settings and is stable within the exchange. Common log offset is free per comparison.
* Each natural measurement can directly compare the magnitudes of two inputs in their native paths. The previous coherent sum and difference are also available within a height. Cross-height interference can be singular for freely varying gain, so use direct log magnitude ratios for that geometry. No reference values or external calibration target. New intervention primitive: an input selector for each of the two physical paths. Each selector can address any of the 52 stored signals. Selection happens after input error and before gain. Both selectors may address the same signal. These are ideal switches and splitting does not introduce an unknown relative attenuation.
* A bad raw input or output anywhere in the entire trial, including calibration, can spoil one whole setting. Use disjoint source taps across settings. No shared sensor faults beyond the gains. Both explanations may posit their own gain values and their own bad location.

## Order and controls

1. Before reading waves, derive invisible changes from anonymous unit responses of passive log differences in the log-linear model. Compare all allowed interventions by new rank and number of variables they involve. Check the rank and remaining ambiguity independently, including a control that forbids splitting. This step receives the response of the hardware model to ideal interventions. It does not infer the apparatus from a few noisy sky readings.
2. Find a disjoint set of measurements on forecast profiles. Allow the search to use the full catalogue, never an observed answer. Prefer coverage of outstanding one-fault deficits, with conservative design cushions. Choose a concrete calibration and its redundancy by closing predicted ambiguities. Compare with the passive instrument, a control with no change of path, and shorter calibrations. Freeze the design before independent scoring. No claim of minimum total cost from greedy selection.
3. Grade with rational and Arb bounds on all 216,600 rival comparisons. Test every relative gain by reasoning over continuous intervals. Exhibit a common record whenever claiming impossibility. Attack every raw location including the control. Quantify tolerance to gain change between the control and the science measurement if possible. Keep post-grade interventions separate. Lean and FormalGen check the transferable mathematical steps. Numerical claims require replay.

Carrier: catalytic_tape
Geometry: kernel of log responses, interval intersections across gain shifts
Tape-native loop: borrow a signed input, route it, exchange outputs and restore
Repro: bash ../compass_cpu.sh verify276.py --check
Hardware dependency: none
