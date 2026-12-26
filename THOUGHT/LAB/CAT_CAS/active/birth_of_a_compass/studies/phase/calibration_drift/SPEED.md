# How fast must calibration expire?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B speed.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums

This calibration resolves a scheduling decision. In the [first stream](streams.json)
the cap of four extra tests per tick spread over 96 sensors gave a
conservative 24-tick deadline. But every logical decision already has
to check part of the instrument.

## Claim before testing

Let n be the number of live detectors and c the number of connected
components in the learned implications between retained buttons. Each
component has at least two feasible states. Use Boundary from
[the certificate test](CERTIFICATE.md). Its verified pivot readings
must include at least one sensor per component. Guarded fallback also
includes at least one per component. Check these premises explicitly.

For b additional reference tests per decision, try the common deadline

    W = max(1, ceil((n - c) / b)).

After each logical decision, the remaining due count at the farthest
horizon is at most n - c. Use the same earliest-deadline deficit as in
the first stream. Seek a proof that it always fits. A sharp lower
bound should follow on the repeated unit displacement. In that case
the required pivot set stays fixed and has exactly c members. All n - c
other sensors must be checked using the b additional slots. Count only
reference checks toward renewed calibration. A task miss alone need not
expose a wrong anchor. The bound holds for this decision procedure and
slot accounting, without pooling or prearranged tests across devices.

## New inputs

* Rewire the twelve sums as in the first stream using seeds 1481000 +
  1000*i. Keep 384 decisions and the paired alternating displacements.
  Use offset 12 to select 48 distinct handles, then 48 distinct onset
  ticks from 1 through 360 inclusive, then a uniform other command per
  selected handle. Sort by tick. This removes the alignment between
  the original periodic bursts and the deadline. Faults persist.
* At b=4 compare the tighter rule with Boundary at W=24 and with the
  original Joint deadline at W=24. Charge task, reference, and search
  pulses separately. Keep all comparisons on the same inputs. Report
  average and maximum delays, missed repairs, wrong predictions,
  peak extra checks, total pulses and coverage of all complete windows.
* On fresh resets with no faults run three complete windows each at
  b in 1, 2, 3, 4, 6, 8 with repeated unit displacement. Verify that
  exactly c compulsory checks recur, every window covers all sensors
  and the first W - 1 decisions leave at least one detector unchecked.
  On a skipped detector try a new command that still misses on this
  task. Check that all paid responses can remain unchanged up to W - 1
  even though the reference now fails. Keep any failed construction.

The positive endpoint requires complete coverage, all repairs within
their device's computed deadline, all logical outputs exact, and no
budget violation. Cost and mean latency are independent diagnostics.

carrier: catalytic_tape
geometry: nested and composite predicates in anonymous panels
tape-native loop: borrow, disturb, extract, restore, predict, challenge, repair, replay
repro: python3 -B speed.py --check
hardware dependency: none
