# Check whether proof search or witness diversity limited the floor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reuse264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Conditional proof](cover264.json) / [Proposal bank](tree264.json)

## Can the failed branches force another reading?

The depth-six tree ran out of budget after 384 explored nodes.
There are 243 proposed pairs in the log, with only 39 used
in the depth-five proof. A proposal from any branch that
passes the integer and analytic checks is a global constraint
on the same baseline path. Reuse it wherever applicable.

Recompute the 243 exact integer exception sets, using the
tighter .99999 safety threshold of WALL264. Drop every pair
without an interval separation beyond the target. Also include
the three disjoint sets already verified by WALL264. Keep the
prefix control separate. Count distinct sets. Each constraint
is just that the reader must visit at least one listed site.
A hit could be unnecessary for separating a particular pair
if other data are available outside the protocol. Within this
protocol it is necessary but may be insufficient.

Decide whether five sites can simultaneously hit all these
sets. Start from the smallest unhit set and branch on the
different collections of still-active sets a single site
can hit. Drop duplicate or dominated choices by inclusion.
Memoize failed states. Save any hitting list and recheck it
independently against every set. If there is no such list,
repeat for six, then seven and eight, stopping at the first
positive result. Stop after 100,000 distinct nonterminal
states in any trial and retain the incomplete result. A
negative result must also pass a second enumeration using
the raw columns, with only exact duplicate removal and
memoization allowed. Cap the latter at 200,000 states. Use
only complete proofs to raise the bound. Predict five hits
will still suffice for this particular witness bank. That
would rule out chasing a stronger lower bound by recombining
these same verified constraints alone. This prediction
concerns the set system, not successful waveform recovery.
Keep the prior lower bound of five if undecided.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh reuse264.py --check
hardware dependency: none
