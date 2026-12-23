# Regenerate only the requested part of an evolved row

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: streamed_projection
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single requests are diagnostic. The full return uses the unmodified harness.
REPRO: python3 -B -W error projection_check.py --verify && python3 -B -W error projection_audit.py
Research-Gate: diagnostic theory, one construction, no tuning. Hardware dependency: none.

The [coverage card](../../../../_refactor/handoffs/KBQA-20261223204425.md)
asks for a test without a response array. The graph search for regeneration
led to [cold replay](REGEN_RESULT.md), which keeps a growing chain of heads.
Replace the array by one running inverse transform coefficient. Stream the
actual evolved row at each point, with earlier digits themselves regenerated
on request. No additional borrowed bits. Compare fixed order and no tape.

1. Use a power-of-two root cycle large enough for the blocks, an input-steered
   expanding interval and one shared cursor. Prove restoration for arbitrary
   entry values by induction. Reject on a single wrong block, head or returned
   cursor. Break coverage and undo separately. Test whether a prefix suffices
   even given the terminal head on the reachable width-eight rows.
2. Exhaust widths four at depth four and eight at depths one and two over
   all inputs and cursors, both schedules. Count all source reads, updates,
   active frames, field operations and dirty bits. Compare one forward scan
   and backward reconstruction from the original source. Feedback must
   strictly reduce worst-case work or space to earn credit.
3. For the stock balanced grid, project the first row directly into sweep
   two, then finish in place. Check fresh inputs at all widths, including
   extreme cursors. Check the fully recursive formula separately. Require
   exact full output and o(w) total live bits at T=w^2 to advance Wall 2.
   Initial count predicts w pending field registers at depth w and 20,480
   input reads at the width-128 handoff. Stop after this single test even
   if an isolated request succeeds. No extrapolated runtimes.
