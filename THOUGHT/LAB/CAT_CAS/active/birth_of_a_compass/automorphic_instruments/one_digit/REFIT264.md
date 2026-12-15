# Test whether late times matter when the whole schedule is refitted

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh refit264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[First attempt](pool264.json) / [Target and schedule assumptions](PLAN264.md)

## The first miss

All chronological prefixes and every proposed shared schedule
inside the initial 128 times failed to certify the target.
Even 128 consecutive samples cost 72.874596 millionths.
The field beats_prefix in pool264.json defaults to true when
there is no passing prefix and the incumbent costs under 309.
That comparison is vacuous here. Treat the registered comparison
as failed. The score flag is preserved. Also retain the failed
simplex proposal and the fallback without relaxing any certificate.

## One change

Reuse the entire old 308-site support as the initial pool, instead
of restricting it to the first 128. Keep the directions, dual
price, nonlinear bound, task and noise fixed. Remove two low-use
times at once while above 220 sites. For fewer sites remove one.
Compare two deterministic rankings, one treating the five
objectives equally, the other charging the two nearly parallel
limiting strips (1 and 7) first. In the second ranking multiply
their normalized usage by 8. Multiply the remaining midpoint
strip by 2. Keep amplitude costs fully verified.

Refit and recheck the five rows after each removal, retaining
both passes and failures. Stop an arm after four consecutive
failures or 120 remaining sites. This is a computational cap,
not a lower bound. Predict a qualifying support of at most
220 sites and at least one drop of a later sensor. Pick by
minimum count, then verified ceiling and lexicographic times.
Preserve any vacuous comparison from the first attempt.
Freeze any further search separately.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh refit264.py --check
hardware dependency: none
