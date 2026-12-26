# Does the timing advantage survive matched waiting time?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe

Follow-up after the [main scores](planning.json) and [audit](audit.json).
The best one-probe schedule chose its timing from the first eleven
observations, gaining 6.92 times as much as the best fixed delay but
waiting 6.85 times as long on average with the shortest tie rule.
The feedback pair took 14.44 ticks compared with 13.53 for the planned
pair. The primary comparison priced probes and reported time separately.

## Comparisons

Keep the words, access, calibration histories, prior, loss, and reply
law unchanged. Recompute exact optimal policies for **every hard
deadline**. Count ticks forward after position 20. For a single probe
allow deadlines 1 through 22. For a pair allow deadlines 2 through 44,
with each interval still limited to 22 ticks. Enforce the same deadline
on every reply branch. Compare values at each limit, report any ties,
and count where feedback strictly improves on planning a pair after
the eleven initial readings. Within each deadline measure how often
all optimal first probes must revisit the observed orbit.

The second control matches the **entire distribution of the actual
waits** without conveying any information from the current history.
Draw an independent case, including every reply it needs, run the
policy on that case and use the resulting single wait or pair of
waits on the actual case. The terminal decoder sees the actual case
and knows the selected schedule. Compute the exact average by weighting
each fixed schedule by its policy frequency. Report the three
comparisons for planned one, planned two and feedback.

Both checks are subsequent analysis of the original population.
Neither estimates a hardware cost or makes the waits free in real
applications. Retain the original means, including adverse results.

## Next step

carrier: catalytic_tape
geometry: cyclic high sets and the positions reachable at a chosen cadence
tape-native loop: borrow, disturb by pi shifts, extract paid histories, uncompute and verify
repro: python3 -B run_cadence.py check
hardware dependency: none
