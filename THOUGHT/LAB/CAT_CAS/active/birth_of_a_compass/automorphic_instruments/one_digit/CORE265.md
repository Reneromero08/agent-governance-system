# Replace the hitting search by a proof of empty intersections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh core265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Whole visits](WHOLE265.md) / [First search](whole265.json)

## A proof that forgets the search

Write H(R) for a requirement to hit a nonempty set R.
A leaf bearing R forces one visit and has support R.
An internal node bears a set R and some children each
forcing d visits. If the intersection of R with all the
children's **supports** is empty, the parent forces d+1.
Its support is the union of R and the children's supports.

Indeed a successful schedule has a hit i in R. For some
child i is outside the union of every set it uses. That
child requires d visits different from i. This argument
works even if the children's supports overlap. Every mask
belongs to the same baseline path. Count distinct sites
only. Deduplicate equal subproofs. In the checker recompute
every support from scratch, verify decreasing depths and
the exact empty intersections. No search order, optimal
solver status, or stored claim about support can prove a hit.

Attempt this independent proof for the active bank at depth
seven. Use the smallest remaining mask and any ordering of
its times. A child found after picking i immediately covers
**all** candidate hits outside its support. Limit search
to 200,000 distinct nonterminal states. Keep any returned
shorter list and verify it against all original masks.
Recheck the upper lists of all three banks. Predict seven
survives the independent proof and at least one fourth of
the active bank can be left out of that proof.

Separately take the first seven-hit list sealed in 06e106835.
Challenge it with the prior maximum displacement rule and
the smallest-mask candidate of PLAN265's six energy
directions. Grade the proposals only after sealing. Predict
both attacks defeat it and the compact attack leaves at
least 1000 more times in common. Neither attack measures
task success on any other list.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh core265.py --check
hardware dependency: none
