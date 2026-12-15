# Test the reserve at the end of the registered refit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Refit design](REFIT264.md) / [Sealed result](refit264.json)

## Go below the computational stop

At 120 sites the registered second arm passed and still had
a reserve. This is a new search, distinct from the original
early prefix forecast. Continue on that subset from the exact
sealed weights, keeping the directions and price formula fixed.
Keep two arms. The first uses the same 8,2,8,1,1 usage as
before and removes one site at a time. The second evaluates
the six lowest usage candidates each time under 32,1,32,1,1
and takes the smallest certified upper price, breaking ties by
lower deleted index. The two nearly horizontal strips constrain
the limiting vertex much more than the amplitude strips.
In both arms stop at three consecutive failures or 48 sites.
Never replace a failed certificate with a claim of necessity.
Predict at most 110 sites sufficient for the same .000062025793
diameter and that the six-way choice improves on the first
path. Retain each trial and the shortest successful design.
Use the best qualifying schedule for subsequent controls.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh thin264.py --check
hardware dependency: none
