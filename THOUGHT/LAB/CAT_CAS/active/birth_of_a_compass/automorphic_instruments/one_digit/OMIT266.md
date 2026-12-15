# Study 266. Test all one-site omissions on the selected schedule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh drop266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Fixed reader](pick266.json) / [Initial five challenges](direct266.json)

## Is every visit necessary within the selected time list?

Freeze the selected 92 indices and the actual model of PIN266.
For each single omission, maximize the half-difference along
3 pi / 256, the winning angle on all five earlier challenges.
Scale by .999991 and round at 1e-12 as before. Freeze all
directions before any raw log comparison or root test.

Test two pairs per omission. First use the *same* rounded
zero-perturbation log column with added log gain one for every
omission. Place the half-difference symmetrically about zero.
Next permit the shared shift from PIN266 selected separately
for each omission. Use as ticks the rounded log of the shifted
middle wave with added log gain one. Test both signs with
opposing residual gains in each case. Keep every miss. No
reader answers or old clean column in the search.

The first case forces an adaptive observer limited to these
92 times to visit every index whose omission fails on this one
transcript. The second forces a fixed schedule to keep each
such index even if the transcripts differ. Either result
requires both direct root enclosures and actual common
integer measurements. Failures persist for every subset.
Predict all 92 indices are mandatory for a fixed sublist
and at least 80 for the adaptive observer on this path.
Compare with the earlier 91-site witnesses where applicable.
These claims concern the diameter only, on this dictionary.
No assumption that other schedules contain these indices.
Same 76 numerical levels and no additional bands.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh drop266.py --check
hardware dependency: none
