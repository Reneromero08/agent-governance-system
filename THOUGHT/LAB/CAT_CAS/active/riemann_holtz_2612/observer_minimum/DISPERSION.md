# Generating coverage from a stream and a borrowed point

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: endogenous_point_coverage
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: late comparison is a diagnostic only.
REPRO: python3 -B -W error dispersion_check.py --verify && python3 -B -W error dispersion_audit.py
Research-Gate: diagnostic theory only. One frozen construction and no tuning.

The graph returned [KBQA-20261223203523](../../../../_refactor/handoffs/KBQA-20261223203523.md).
Its [cut bound](BORROWED_POINT_RESULT.md) already covers input-dependent
selection of a single point. Change the information flow. Use residues
of the actual stream at the current borrowed point to determine the next
unvisited coordinate. Allow and charge repeated passes. No fresh coins,
no extra dirty bits. Test separately whether this can replace storing a frontier.

1. Start at d. Extend the occupied cyclic interval on the left for an odd
   residue and right otherwise. Return the cursor by its net displacement.
   Keep the previous k and prime choices. For n base-2^k digits, conjecture
   all distinct inputs separate in at most n tests. The initial counting
   check found p^(n-1) < 2^w <= p^n on each core width. Test minimality.
2. Check all 256 x 256 ordered width-eight pairs on eight starting tapes.
   Reject on any wrong answer, early repetition, or restoration failure.
   Compare with sequential points, a frozen point, a shortened walk,
   broken restoration, direct comparison and the minority certificate.
   Require strictly fewer worst-case probes than fixed order for a feedback
   advantage. Also test the previous uniform bound at fixed tapes.
3. Feed the same points into full interpolation, then run the unrestricted
   balanced S5 oracle sizes including nonlinear transitions and final head.
   Check every width-eight input and seed, then fresh larger cases. Compare
   peak charged space and source reads with direct simulation. Stop at one
   candidate if linear width survives. Separate probe costs from workspace.
   No benchmark, hardware dependency or claim about other C-Wall 2 methods.
