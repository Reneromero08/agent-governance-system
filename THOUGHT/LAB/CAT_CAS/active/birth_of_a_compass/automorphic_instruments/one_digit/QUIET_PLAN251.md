# Study 251 follow-up. Price interference before choosing the angle

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rerender251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 select a wave projection before observing its prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: compare fixed measurement designs on a known population

The [initial protocol](PLAN251.md) got 70 calls right in each arm, missed
two and abstained on four. In particular, the primary clean run reported
a narrow radius on levels 26 and 48 while missing by more than .03. The
moment leakage reserve failed on six first-pass packets. A weak true
split contrast can amplify other prime pairs after normalization. The
observed first-pass failures include conspicuous responses near norm
ratios 13/5 and 17/5. This motivates a new experiment on the same archive.
The causes of the individual failures have not been identified.

Before producing any new angles, expand the angular menu to multiples
of four through 128. At sigma 4 require a leading sine at least .5 in
absolute value and projected 9.5 ppm log noise of at most .003 and .03
on the first and second moments. Minimize the sum of absolute sine
responses to all other split primes in the disk, weighted relative to
the leading sine by the squared norm ratio (5/p)^2. This proxy omits
prime powers, cross terms and unknown coefficients. The code selects
64 with price .09431 against .24378 at 24. The angle and thresholds
are informed by the first results. No independent population claim.

Primary new test at n = 64, sigma 4, 768 times. Use the same moment
projection, .0005 reserve and .03 decision on three weights, including
abstentions. Report clean and both signed 9.5 ppm stresses and raw
unconditional outputs separately. Compare with n = 24 at fixed sigma
and count. Also use sigma 5 at both angles. Repeat with every midpoint
inserted for 1,535 samples over the same interval as a sampling control.
Recheck old readings exactly. Keep the original two failures visible.
The rerenderer hashes the old grade for provenance. Its reader receives
only centered magnitudes and instrument settings. Record packet hashes
and seal all new predictions before scoring. No updates to old results.

carrier: catalytic_tape
geometry: competing Gaussian prime directions and radial frequency overlap
tape-native loop: borrow both grids, perturb the gain, predict, undo and check their digests
repro: bash ../compass_cpu.sh rerender251.py --check
hardware dependency: none
