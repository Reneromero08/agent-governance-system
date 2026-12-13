# Which of the four inferred weights does this wave actually need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rebuild222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [six reconstructions](t222_rebuild.json) have been scored.
Refitting eleven weights did not fix the misses. Including
the four estimated weights at 37, 41, 43 and 47 fixed both
the fourth-zero and gas checks on all admissions. This
contradicted my [initial explanation](REBUILD222.md).

Keeping the updated location and refitted first eleven, test
**all sixteen subsets** of the four inferred weights. Set
an omitted weight to zero. In the 47-term wave none of the
four primes has a multiple other than itself in range.
Use exactly the [same checks](rebuild222.py). Require the
empty and complete subsets to reproduce their previous
results. Verify both meshes, assignments and root counts for
every case. Report the smallest subsets with all 36 wave
successes. Retain all cell and fit failures separately.

I predict including 37 alone suffices and no set omitting it
suffices. Test whether adding 41 changes peak errors even
if it changes no grade. This is a test of the **final wave
synthesis**. All weights can still affect the upstream joint
fit. No sparse guide, decision, location, admission or
primary score changes. This experiment is retrospective.

carrier: catalytic_tape
geometry: exhaust all subsets of the inferred weights through 47 at one fixed upstream fit
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh rebuild222.py --check
hardware dependency: none
