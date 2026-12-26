# How long can a changed detector stay unnoticed?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stream.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums

This calibration resolves two separate decisions. The [last run](certified.json)
verified the logical answer. Many instruments that were unnecessary on
that case were still stale. Can an observer keep using the verified
answer while putting a hard deadline on unnoticed persistent faults?

## Design before the stream test

Rebuild the twelve sources with fresh seeds 1381000 + 1000*i starting
at i=0. Run 384 successive decisions per source, alternating an ordinary
uniform displacement and a random exponent profile. Use separate offsets
10 and 11. Every policy sees paired clean and changing streams.
At decisions 1, 49, 97 and so on, swap the anchors of six random live
trays with one other command in each. Use a random sample of 48 distinct
handles per device and uniform alternatives from the same stream at
offset 12. No tray changes twice. These changes persist. A successful
repair replaces a local anchor for subsequent tasks. Never disclose a
change point or an evaluation answer. Start with the original anchors
checked at tick 0.

Use the [Joint controller](witness.py) for the logical decision. After
its checks, allow at most four **additional reference tests** per tick.
Charge every search pulse separately. Test the following rules.

* None does no extra work.
* Random draws four from the remaining handles, using offset 13.
* Fixed tests handles whose zero-based index equals tick minus one
  modulo 24, skipping any already checked.
* Oldest tests the four least recently checked remaining handles.
* Deadline sets each due date to last successful check plus 24.
  For each horizon, count the checks due by that horizon minus the
  maximum number that can fit **after** this tick through the horizon.
  Buy the largest positive deficit now, earliest deadlines first.
  All ties use handle order.

The primary test asks whether Deadline repairs all persistent changes
within 24 decisions inclusive, never exceeds four extra checks, keeps
all logical rows correct and pays fewer extra checks than Oldest.
Compare costs to Fixed as well, with no assumption Deadline beats it.
Report checks, repair searches, total pulses, detection delays and
undetected changes. Evaluate every completed rolling window. Keep
the zero-fault control. In a separate counterexample alter a skipped
command for a single tick and then revert it. Test whether the paid
history can certify that no such alteration occurred.

carrier: catalytic_tape
geometry: nested and composite predicates in anonymous panels
tape-native loop: borrow, disturb, extract, restore, predict, challenge, repair, replay
repro: python3 -B stream.py --check
hardware dependency: none
