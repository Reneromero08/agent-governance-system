# A false global solution on the blind packets

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [original protocol](TRANSFER200.md) stands, including **no
restart**. Its initial placement call stopped on the rank check in
`sites198.sensitivity` before producing choices. The [unchanged
global fits](t200_anchors.json) were replayed in both orders with
[rank logging](anchor200.py). Packet index 7 (zero-based) had
numerical rank one at all eight settings, a global estimate near
15.76775, local estimate near 15.75792 and inferred weight near
$2.67\cdot10^{13}$. No state labels or reference values have been
consulted. Its ordinary least-squares sensitivity is undefined.

## Scoring the original readers

Keep the raw Anchor and Fixed estimates at all spacings, including
the extreme ones. Give every reader requiring the missing sensitivities
an abstention on that packet, including Hull and the two extra prime
predictions. Count abstentions as failures in all coverage and pass
counts. Never fill their root lists. Compare precision, wins and
losses on the common defined packets and also show every available
estimate. With missing estimates a full-panel accuracy comparison
of continuous losses cannot be declared successful. Report each
defined-packet result separately. Do not infer costs from success.

## Separate follow-up before any grading

Use the prime's classical necessary bound $37 w^2\le38^2$. It
flags packet 7. A reflection-loss threshold of $10^{-6}$ also
flags packet 21. Use **only** the Hecke bound or deficient rank
to trigger one new sweep. No band floor, spectrum labels, waves
or external answers. Use the previous [inner search](TRANSFER198.md)
with global spacing .010, all the same search endpoints and
the same .020 joint local anchor. Accept the retry only if it has
full rank everywhere and satisfies the same prime bound. Otherwise
abstain. Charge both sweeps and both anchors on a retry.

Call the resulting additional reader Guard. Use the unchanged
Adaptive site choices on all unaffected packets and the same
rule at the new anchor on an accepted retry. Repeat the predicted
weights 41 and 43 separately on that packet. Match Guard afresh
on the full panel, commit its pairings alongside the original
ones before isolating fourths and apply the same scoring. Predict
a valid retry that gets the identity, fourth, seven gas ratios,
parameter and 37 right and preserves the original successes.
Also check the 256-bit integration at every retry. This tests a
response to an observed failure. Generalization needs another band.

carrier: catalytic_tape
geometry: distinguish a local loss of rank from a mistake in the global search
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score200.py --check
hardware dependency: none
