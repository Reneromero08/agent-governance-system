# When should the lag predictor withhold a recommendation?

FRAME: bridge
CONSTRUCTION INPUTS: Reader 41, independently randomized calibration histories, risk budget
VERIFICATION INPUTS: new null controls, regular schedules, hidden changes and discounted Q8
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices

This follow-up was motivated by Reader 41's near-zero abstention.
Keep the earlier readers, results and training receipts unchanged.
I set a 10% activity target on independent fair orientations. Fit the
lowest integer threshold meeting that target on 96 separate 96-job
calibration streams starting at seed 4120000 with stride ten. If
no lag clears the threshold, keep the current method. An active
recommendation counts even if it agrees with the current method.
The learned threshold is a separate .holo control file. This is
empirical calibration. There is no theoretical false alarm guarantee.

Freeze the cutoff before testing 96 new 96-job bags starting at
4130000 with stride ten, base sizes 7 through 11. Compare independent
fair orientations, persistent and alternating orientations, blocks
of 3, 5, 7 and 9, and a sequence alternating persistent and alternating
segments every 16 jobs. Use random starting sides. Test the same
base jobs in each case. A useful selective response requires activity
at most 15% on fresh independent sides, at least 50% in aggregate
over the six stationary patterned schedules and lower aggregate
metered work on those schedules than the cheaper fixed orientation.
Check all decisions against live calls and report individual costs
against Reader 40, Reader 41, the fixed methods, the join trigger and
Neon's newer Wave 27C Q8 controller. Give 95% paired bootstrap intervals
for the new activity rates using 2,000 resamples of entire bags at seed
4130999. Report what abstention costs on patterns and after changes.

Also run Wave 27C unchanged on the original Reader 40 switching
suite for a retrospective comparison. Earlier choices and criteria
remain fixed. The new comparison is separate.

carrier: catalytic_tape
geometry: empirical strength of lag agreements under loss of temporal structure
tape-native loop: recover the frozen policy, change only the acceptance threshold and restore
repro: python -B run.py check
hardware dependency: none
