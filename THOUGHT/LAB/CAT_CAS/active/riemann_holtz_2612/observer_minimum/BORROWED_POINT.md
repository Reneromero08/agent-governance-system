# Can an arbitrary starting tape pay for the randomness of a comparison?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: delayed equality is a diagnostic, full output uses the unmodified harness.
REPRO: python3 -B -W error borrowed_point_check.py --verify
Research-Gate: diagnostic theory, fixed controls, no optimization or hardware claim

Plan fixed before the census. The search tree and [previous action](ACTION_RESULT.md)
charge borrowed state. [Retirement](RETIRE_RESULT.md) restricts repeated reads.
Here a single late question permits adaptive rereads. Wave 65A on the
[board](../../../../_refactor/handoffs/NEON-20261223193130.md) used a distribution of
starting tapes and numerical restoration. Here both answer and restoration must
be exact for every input and tape. The selector's distribution may change only cost.

1. Borrow k bits as a field point. Store the low residue in the same k bits,
   compare with the later stream, restore and check the prefix exactly on a match.
   Vary the initial tape, remove the exact check, and compare to holding the last
   k bits directly. Try to refute any universal seed guarantee. The math screen
   already finds digits (0,1,d) and (0,2,0) colliding at d for all 3-bit d.
2. Exhaust 256 x 256 x 8 cases at width eight, k=3, modulus 11.
   Include equal pairs and fixed tapes. Check against actual full S5 endpoints.
   Keep independent wider cases at the five core widths. Reject on any wrong answer,
   restoration failure, or failure to detect the deliberately omitted fallback.
   For the comparison measure late source reads separately from all other work.
3. Require a full answer under the fixed S5 oracle, including changed tape and head.
   Charge both kinds of space, arithmetic, and rereads. A power saving in total
   space is required for the Wall. Stop on linear width. One candidate, no search.
   Replays and proof checks only. Hardware dependency: none.
