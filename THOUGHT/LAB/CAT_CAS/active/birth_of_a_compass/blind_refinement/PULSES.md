# Can the local observer find a usable step?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pulse_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration resolves a decision about which command to repeat.
Freeze after the unit sweep at `4208fa56`. Remove the unit advance
from calibration. Each local observer sees a tray of anonymous commands,
a reset to its starting preparation and a binary detector after a word
of commands. No special step, total button, inverse or identity is marked.
The local observer can count the commands. The central learner never
sees the trays, local costs, labels, shifts or numerical widths.

Use the same twelve primitive sums and two historical shifts per sum
as [the paired transfer](PROTOCOL.md), with all widths 2 through 97.
For each source index i starting at zero, use seed 982000 + 100*i for
fresh anonymous wiring and seed +1 for independent command permutations
within that source. Keep one tray per width stable across resets and
both deployment shifts. This tests a single local detector on two
preparations. The older paired test used two independently wired
observers. They have different interfaces and costs.

Search for a single pulse that hits on a reset. Only a complete miss
over the tray can remove a button. For each live detector, repeat a
candidate command after this anchor until it first hits again. Use
the first candidate whose return takes as many repetitions as there
are commands. Abort the panel if a live detector has no such candidate.
As a control take the first command blindly at each live detector.
In a separate broken tray of eight commands on 1 + 2 = 3, use
effects 0,2,4,6 twice in order. The anchor exists but the search
should refuse certification.

Drive the frozen stopping rule with fresh anchor-and-repeat pulse
words for every row. Shuffle the collected calibration rows with
seed +2 before fitting. Score the adaptive plan by applying just the
anchor to each purchased shifted preparation. Only then measure
withheld bits independently and compare to the simulator and all-shifts
rule audit. Replay local searches and deployment. Keep discovery,
calibration, deployment and withheld audits separately charged,
including repeated prefixes of words. Require exact basis, relationship
and local rule recovery on all twelve sources and 24 exact predictions
with fewer deployment reads than the full live panels. Retain any
failures or abstentions. Test the period argument separately.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B pulse_test.py --check
hardware dependency: none
