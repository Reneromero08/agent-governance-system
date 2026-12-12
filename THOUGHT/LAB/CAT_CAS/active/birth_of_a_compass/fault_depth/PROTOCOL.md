# How many replies does one bad observer cost?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays

This calibration resolves the last disputed bit in the
[composition audit](../composition_audit/README.md) at `06d1b2e6`.
The previous guarantee used at most eleven replies. Preserve the
[one-fault model](../composition_audit/OUTLIERS.md) and the same
93 registrations. The primary's two alternatives differ by 32
modulo 64. All auxiliary observers have private operands and unknown
post-training permutations. Their common offset is A+d, where A is
0 or 32 locally and d is an integer from -15 to 15. A single faulty
observer can return an arbitrary bit. Use each observer at most once
per run. Charge all queries, including the one that returns a wrong
answer. The controller sees only the binary messages. Local pulse work,
calibration and request routing are separate costs.

## Target

Find a deterministic strategy minimizing **worst-case returned bits**.
Retain every hypothesis with a consistent history and every hypothesis
that needs exactly one wrong answer. Stop only when all survivors have
the same A. A peer with calibration t may be asked for any binary
function of the depth of divisibility of A+d-t by two, clipped at six.
Realize these functions from paid comparisons with the registered
orientation. No numerical shifts or effects are supplied at deployment.
Try nine replies first, then ten, and preserve the prior fallback.
A search timeout or a failure of a heuristic gives no impossibility
claim.

## Independent obstruction

Build simultaneous physical worlds in which every honest transcript
at a peer is constant on each depth class. Each question can separate
the two alternatives of at most one discrepancy. For each discrepancy
with both alternatives still viable, charge h+2 if neither has needed
an error, 2 if exactly one has needed one, and 1 if both have, with
h replies remaining. Bound the total from the child states. At the
first two levels also use the fact that all discrepancies of opposite
parity to a peer's pivot can be kept indistinguishable there. Try to
exclude depth eight even with unlimited copies. Check the proof in
Lean and exhaust the possible first splits independently of the
constructor. Report any gap honestly.

## Verification

Check the emitted strategy against all 62 hidden settings with no
failure and with a flipped response at each of the 93 physical
copies. Also enumerate all reachable transcripts from the root with
at most one arbitrary inversion and compare survivors independently.
Recover the old anonymous registrations from the borrowed tape. Replay
every clean path and each reachable single fault in the pulse model,
including an actual offset change that realizes each targeted
inversion whenever possible. Use independent permutations and operands
at seeds 2381000 and 2381001. Report message depths and local pulse
charges separately. Repeat the 576 disputed primary cases across every
allowed d, using exact primary evidence and the full set of feasible
single-fault paths for that setting. Count stress cases separately
from paid pulse trials. Include out-of-scope controls for two faults.

carrier: catalytic_tape
geometry: adaptive binary questions about cyclic measurements under one error
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B experiment.py --check
hardware dependency: none
