# Study 281. Can a bad reading imitate a second direction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify281.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish two reachable directions from a shared coefficient fault
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves mixture evidence on known coefficient intervals
Research-Gate: diagnostic mixture pilot on spent intervals and exact theory controls, no optimization claim

One fixed pass. Reuse Study 280 coefficients, no inversion or new bands. Enumerate all 2,850 distinct pairs. Report the 66 pairs within IDs 0–11 separately. Equal sums mean equal weights after unit normalization, in coefficient space with the radial profiles removed. No claim that a sum at two spectral parameters is one eigenwave. No new physical data, training split or fresh holdout.

Read the common 3 by 9 rectangle from the three prime differences on the first nine shared open-octant modes, through squared length 36. Count every distinct raw coefficient once, unit included. One raw reading can be replaced arbitrarily on each side of a comparison, at potentially different positions. Otherwise allow absolute error 0.0001 on every raw reading, in addition to the stored intervals. This synthetic stress level is a design choice. The rival single has any rank-at-most-one rectangle. Its identity is unknown.

Prediction. For an equal mixture a single minor may be fooled by a bad coefficient. The collection should exclude a single faulty source when no two raw slots together touch all robustly nonzero minors. Also test the three-prime square alone, perfect readout, and the continuous mixing ranges [1/4,3/4], [1/10,9/10], [1/100,99/100] with the same error budget. Use quadratic Bernstein bounds, retain failures, no tuning. Test the exact wedge condition from pure anchors separately. Compare with access to a stored single catalogue for equal weights. This is a calibration study, not a claim of cheaper sensing.

Try to break the test with single records, a damaged reused slot, an invisible second direction and coherent instrument leakage. Zero false multiple flags on the in-scope singles is mandatory. A rank certificate only rejects the single model. Count undecided cases separately. Stop at one panel, one reduced-priority CPU worker and at most 20 minutes per pass.

Carrier: catalytic_tape
Geometry: exterior products and the raw coordinates shared by their witnesses
Tape-native loop: borrow coefficient slots, inject adversarial readings, extract evidence and verify exact restoration
Repro: bash ../compass_cpu.sh verify281.py --check
Hardware dependency: none
