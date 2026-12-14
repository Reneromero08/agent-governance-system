# Which follow-up is better depends on how much it can spend

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

Neon's Wave 13 [rival sampler](../../neon_compass_aids/knowability_bridge/compass_reader23_extra_question_upgrade.py)
at 2d413bf09 chooses questions from candidate masks suggested by
up to eight still-plausible worlds, singletons, complements and a
random sample. It still requires the complete two-error check before
answering. It independently confirmed the earlier joint obstruction.
Its reported 628/816 result uses six extra readings with no further
errors. Our 598/816 allowed four and carried pending errors forward.

The [matched replay](match_extra.py) runs both on the same 816 stopped
traces. The actual sizes in the packet and generator are **9, 10, 11**.
The original card cited 9, 13, 19. Of 720 single-fault schedules, 189
had not reached their assigned flip when the reader stopped. The
clean-tail convention drops those scheduled faults. Carrying them
forward applies a pending flip if the longer run gets that far.
These are two different experimental conditions.

## Correct out of 816

| Policy | Follow-up errors | +1 | +2 | +3 | +4 | +5 | +6 | Readings to +4 | Readings to +6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reader 23 score | Clean | 178 | 368 | 560 | 600 | 608 | 614 | 2,158 | 2,582 |
| Neon | Clean | 101 | 258 | 498 | 570 | 618 | 628 | 2,407 | 2,851 |
| Reader 23 score | Carry | 178 | 370 | 547 | 598 | 610 | 616 | 2,169 | 2,593 |
| Neon | Carry | 101 | 254 | 466 | 555 | 612 | 629 | 2,443 | 2,908 |
| Neon with prefix seed | Clean | 101 | 258 | 498 | 570 | 618 | 628 | 2,407 | 2,851 |
| Neon with prefix seed | Carry | 101 | 254 | 465 | 555 | 613 | 631 | 2,444 | 2,908 |

Every unissued answer was a refusal. No wrong claims. Readings
are additional to the same original 9,269 for each arm. These are
paired observations of the same switch banks. They do not establish
generalization to independent device laws.

The original Neon method seeds its proposal sampler by row number.
The separate control uses only the hash of the observed starting
prefix. This removes dependence on where a trial fell in the file.
Both versions give the same qualitative crossover. The full
bitset of possible worlds and the rival solver agree on every
decision in the [receipt](matched23.holo). Each run recreated the
same raw device, reissued the prefix, charged the actual new bits
and restored its tape. Replay with `python -B match_extra.py check`.

At four extra questions with pending faults carried forward, the
learned score recovered 56 cases the indexed sampler missed and
missed 13 it recovered. At six, those numbers were nine and 22.
A larger cap buys more coverage from the sampler, but it took
315 additional readings in aggregate at six. There is a real choice
between coverage and measurement cost. The two methods also differ
in computation. We have not established which minimizes total cost.

The budgets in the table truncate trajectories already running
toward six. No optimization was rerun against each horizon. The two
scores were developed separately, and this comparison is retrospective.
The next test should require the learner to forecast the value of a
different continuation from the current ambiguity and the remaining
budget. It should learn the rule from new simulations without using
these outcomes as training examples.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
