# Study 266. Rotate the failed omission challenges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh turn266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[First omissions](drop266.json) / [Earlier angular rescue](CROSS266.md)

## Test the three exceptions before inferring redundancy

The 3 pi / 256 witnesses leave three open on the common
zero path. At time 7513 the shifted pair already forces
a fixed visit. At 14 and 36 neither pair did. First use
the same recipe on every sixteenth angle index from 0
through 240, plus 1 through 8 and 255. For each of the three
deletions select the proposal with greatest *linear norm*
before evaluating true logs and both roots. Recheck the
zero path and its independently shifted control. Predict
at least one more necessary site on the common path.
Predict that a diagonal or imaginary line explains a
previously missed obstruction.

For any remaining fixed-list exceptions test the actual
reader proof from PIN266 with extra angles 5,64,192,2,
then add the normals at 3,16,48,80,96,112,144,160,176,208,240
in one packet, retaining both amplitude lines. If two
single deletions pass, test their joint removal too.
Any passes require independent decoding before use. Keep
all losses. A lower or upper result only applies within the
92-site list. No new bands, levels or data.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh turn266.py --check
hardware dependency: none
