# Can the Compass trust a reading after a command changes?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums

This calibration resolves a decision. Freeze before running the test.
The [previous counterexample](../blind_refinement/REUSE.md) changed one
skipped detector while preserving every paid observation. It is impossible
to guarantee the literal current output of every old command this way.
Keep that failure visible. Here also score a different scientific target,
the entire row the instruments should measure after restoring calibration.

## Interface and pricing

Reuse the twelve simulated primitive sums from [pulse discovery](../blind_refinement/PULSES.md).
Reproduce the historical wiring and both historical displacements. Then
independently permute every tray and every column and flip the bits using
the same setup procedure with seeds 1174000 + 1000*i for source i from
zero. On each fresh device, run 32 random integer displacements uniform
on one period and 32 independent random exponent profiles, with replacement,
using seed offsets 10 and 11. Do not give the policy shifts, widths,
primes, costs by width, labels, faults, the generating family of a
particular case, or an evaluator score.

The model remains the frozen anonymous Boolean program. A local observer
can reset a detector to the original unshifted preparation and test its
stored single-command hit, called its anchor. It can also fire the same
command on a fresh copy of a task. If the anchor fails the reference,
search the remaining commands in the original order for a new hit.
Charge **one pulse** for each reference, search attempt or task reading.
Cache exact replies only within one decision, invalidate the changed
reading after repair, and count the search and any repeat purchases.
Discovery and checks by the evaluator have their own ledgers.
Commands are permutations of a complete tray. The preparation, pulse
law and readout polarity remain fixed throughout a decision. The positive
test allows at most one tray to have changed since discovery.

## Policies

* Frozen. Use the original adaptive buyer unchanged.
* Guard. Test the reference of every sensor the buyer requests before
  using its answer, repairing locally if necessary.
* Cover. First buy the ordinary adaptive plan. Consider every alternative
  output consistent with the learned dependencies and differing on
  exactly one purchase. Enumerate assignments by connected components
  of the retained implications. Check that paid answers determine every
  component. For each alternative either recheck the disputed anchor on
  the reference or query an unused detector whose prediction differs.
  Choose a minimum number of additional single readings covering all
  alternatives on the provisional row. Prefer reference tests on ties.
  If a discrepancy appears, locate the stale command by reference checks,
  repair, and rerun the original buyer. A failure to find one calls for
  the guarded policy. Charge every operation and replay each decision
  from paid answers alone.

The minimality question applies to the two kinds of added checks after
the original definite purchases on a clean path. It excludes redesigning
the first purchases, pooling future tasks or introducing new instruments.
One new task observation can challenge several explanations at once.
A passing reference certifies the old anchor on every displacement.

## Matched tests

On all 24 historical deployments run clean and exhaust each live
detector as the single changed tray. Swap its anchor with the first
other command that changes the current answer. Run the same policies
on each fresh displacement both clean and with one independent uniform
live tray and uniform other command, using a separate random stream
at seed offset 12. Every case starts with the original calibration.
Score against the logical target and also count faults the policies
did not notice. Include full-panel scanning prices. Report exact,
incorrect and withheld rows, repairs and pulse costs.

The primary question is whether Cover always returns the correct
logical row on the one-fault tests, while spending less in total on
clean cases than Guard. Report alarm costs separately. As a stress
test outside the assumption, exhaust pairs of simultaneous answer
changes on the first historical deployment and retain a witness of
failure if one exists. No general claim about sensor reliability or
changing preparations follows from the simulation.

carrier: catalytic_tape
geometry: nested and composite predicates in anonymous panels
tape-native loop: borrow, disturb, extract, restore, predict, challenge, repair, replay
repro: python3 -B experiment.py --check
hardware dependency: none
