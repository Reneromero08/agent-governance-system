# Can earlier pulse purchases pay for calibration?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reuse.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This test resolves a cost question after `b69f7d1a`. Repeat the
successful arm on the same twelve sources, identical command libraries,
anonymous wiring, flips and row shuffle. This is an implementation
comparison, with no additional independent samples.

* Replay a calibration word from discovery if that exact anchored word
  was already bought. Buy every other word at full price.
* Also try periodically extending the purchased cycle. Require a hit on
  the initial anchor, a miss on each interior length and a hit on the
  last length. Use only these purchased replies in the central table.
  This arm depends on stationarity and the additive law of the apparatus.

Reproduce every row of the original calibration exactly, compare both
deployment plans, their purchased indices and every predicted bit,
and audit all local rules. Keep the original evaluator charges separate.
Give the cost relative to scanning the entire live panel at deployment
once the common anchor search has been paid. Report how often the
two-shift workload would have to be repeated for setup to pay back
on this mix, assuming stable conditions. Test a changed tray after
calibration to show which guarantees a cached model cannot give.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B reuse.py --check
hardware dependency: none
