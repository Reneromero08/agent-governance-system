# Compress the last proof step with an exact common intersection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh meet265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[First adaptive proof attempt](live265.json) / [Independent check](confirm265.json)

## Resolve the last two demands by intersection

LIVE265 reached 240,000 nonterminal calls after 14 successful
requests, without resolving depth eight. All 14 new pairs passed
both checks. Keep the first trial and reuse these 577 masks.

Fix the same target and six proposal directions. At remaining
demand two, intersect the still unpaid masks. Empty intersection
gives a complete depth-two proof. A surviving time would hit
every unpaid mask. Require a new opposing pair protecting that
time along with the path so far. Use the resulting mask in the
intersection and keep it for future branches. No full branch
at depth one. Sort the unpaid constraints by size and original
index, and use the same branching rule at higher depths.

Bound each fresh depth at 240,000 internal calls above demand
two, 240,000 distinct proof nodes and 192 more pair requests.
Stop on the first refusal or after depth nine. Save all requests,
proof indices and stop reasons. Use the same support proof
checker with no dependence on the branch strategy, and require
every inserted pair to pass the same two numerical checks after
the proposal is sealed. No change to waves, data or instrument.
Forecast that compression alone will resolve eight, with at
most 100 additional pairs. No forecast for nine.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh meet265.py --check
hardware dependency: none
