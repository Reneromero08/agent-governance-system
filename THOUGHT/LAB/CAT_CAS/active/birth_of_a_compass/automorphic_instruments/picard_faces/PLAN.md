# Can the spatial projection see the predicted phase faces?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the predicted four Picard phase faces by spatial projection
OFF-FRAME: one occupied odd window and joint branch, full spatial chart, modular translation and scalar Mellin return

Research-Gate: diagnostic independent path at two fixed sets of sites. No optimization. Stop and report any inconclusive measurements or failed controls. No change to the pending blind_period commit.

Use the [predicted intervals](../blind_period/window.json) and [zero point checks](../blind_period/points.json). The two centers and all sampling coordinates are already fixed. Acquire all 16 sites per center for the intact first joint branch and both single Gaussian deletions at each of 5, 13, 17 and 29. Use the translated spatial jets of [the earlier projection](../picard_translates/METHOD.md) extended to 29. No local Euler factor or predicted value may generate the readings. Their shared chart, orientation, unit normalization, spatial inversion, Hecke calibration of the branch and error bounds remain assumptions. No simultaneous masks in this check.

Divide each masked angular integral by its conjugate to form the critical reflected ratio. Use both opposite faces per prime. Require every usable phase box to overlap its predicted face and report separately whether it excludes every competing signature, including no deletion and double deletion. Compare opposite faces and the three inactive directions. A usable face requires all eight denominator disks separated from zero. Count unresolved results explicitly. Do not pool across offsets to call a failed site a success. No partial credit for multiplying the predicted local polynomials together.

Carrier: software_orbit
Geometry: critical phase ratios on prime translation faces
Tape-native loop: translate the spatial chart, integrate the censored signal, compare both frozen cubes
Repro: bash replay.sh
Hardware dependency: none
