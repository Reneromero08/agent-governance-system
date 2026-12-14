# Buying evidence after the first certificate

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

With the [same 816 scheduled trials](LAST_READING.md), allowing
two errors at the moment the original policy stopped left all
816 open. Giving the model four more distinct questions brought
back **598 correct answers with zero wrong**. A different rule
protected more prefixes against every possible continuation.

[The protocol](AFTER_PLAN.md) was committed at 7b38f1e13 before the
test. We supplied the expanded budget of two discrepancies, the
choice to continue and the four-question cap. For ranking alone
the learned policy groups worlds that can still spend an error.
The direct control uses the difference in the number of remaining
legal schedules after a matching or mismatching answer. All three
strategies keep the exact three-state family for decisions. This
diagnostic made no weight change.

## On the recorded devices

Each strategy replayed 9,269 prefix readings on the same raw
switch banks with matching hidden state and scheduled inversions.
If a scheduled error had not occurred before the stop, it could
occur on a follow-up. Each arm stopped at the first safe answer
or exhausted four extra questions. The fixed order is one random
permutation per size.

| Strategy | Correct after 1 | After 2 | After 3 | After 4 | Open | Extra readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 12 | 43 | 78 | 137 | 679 | 3,131 |
| Learned | 178 | 370 | 547 | 598 | 218 | 2,169 |
| Direct conflict | 176 | 357 | 487 | 511 | 305 | 2,244 |

Of the 48 clean, 720 one-scheduled-error and 48 two-error runs,
the learned score recovered 36, 538 and 24 respectively. The direct
control recovered 1, 487 and 23. Fixed recovered 1, 132 and 4.
All claims were correct. These are correlated replays on 48 banks.
The aggregate depends on the distribution of schedules.

## What the measurements guarantee

For each of 576 distinct histories we also considered every
compatible nonempty support, sensor and future reply within the
two-error budget. A success requires correct identification for
all remaining small targets under every possible continuation.
Larger worlds can force a refusal. Every history had a possible
small target.

| Strategy | Guaranteed after 1 | After 2 | After 3 | After 4 |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0 | 0 | 6 | 14 |
| Learned | 0 | 144 | 254 | 382 |
| Direct conflict | 0 | 144 | 267 | 388 |

The [forecasts](tails.holo) used 4,687 decision nodes and 380,751
distinct prediction splits for the learned rule and 4,735 nodes and
359,119 splits for its competitor. The [independent verifier](check_tails.py)
reconstructed the compatible worlds literally at each root, followed
every possible branch and checked every claim. The [metered replay](tail_score.holo)
recreated all prefixes and restored the borrowed register. Run
`python -B forecast_tail.py check` and `python -B check_tails.py check`.

The strategies cover 376 histories in common, with six additional
ones for the learner and twelve for direct conflict. After scoring,
choosing direct conflict only on those twelve would have covered
394 histories and recovered 598 actual trials at a cost of four
additional readings over the learned rule. This retrospective
choice motivates a fresh test.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
