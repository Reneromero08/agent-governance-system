# Can the same question budget cover all targets?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

**Yes on the five tested sizes, with an extra search procedure.**
[Reader 23](INQUIRY.md) left one five-name target and ten eight-name
targets without a uniform guarantee. The [new planner](simulate_earlier_question.py)
repaired those failures without seeing any stored histories or a
description of the three-world obstruction.

I supplied a backward search. It rolls the reader forward on every
legal reply. For a failed branch it returns to the nearest ancestor
where trying another question and resuming the unchanged policy
on **both** replies solves the entire remaining task. It tests masks
in numerical order. With one question left it can reject a subtree
requiring three distinct outputs. The search itself uses no paid
observations. Its computations have a real cost.

The [planner](revisit.holo) changed question seven once at five names
(mask 2 to 4) and question six in two different histories at eight
names (136 to 16 and 14 to 7). Those changes occur before the
impossible prefixes. The identical method also corrected three
branches of the direct conflict control at five names. No other
changes were needed. This was a post-score diagnostic at five, seven
and eight, followed by the first complete nine- and ten-name sweeps.
The [plan](REVISIT_PLAN.md) dates to 227b04930.

| Names | Allowance | Guaranteed by both | Trials per policy | Readings, learned plus search | Readings, direct plus search |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 10 | 30/30 | 682 | 5,512 | 5,492 |
| 7 | 12 | 56/56 | 3,302 | 26,759 | 26,804 |
| 8 | 13 | 72/72 | 7,140 | 55,172 | 55,009 |
| 9 | 14 | 90/90 | 15,330 | 116,244 | 115,486 |
| 10 | 15 | 110/110 | 32,736 | 236,275 | 241,065 |

A target is a nonempty support of size at most two paired with its
sensor, including both copies of every singleton. Every larger support
is also tested. The meter replays no fault and every fault time,
including unused positions. Both policies got all 5,176 target trials
right with zero false claims on any of 59,190 trials per policy.
The [audit](revisited.holo) saves each open path as consecutive
2 times mask plus response. The full feasible family follows by
replaying that path from the inherited model.

The learned arm used 439,962 readings against 443,856. Its planner
scored 3,448,739 original prefix-question combinations, tried 8,838
alternate choices and scanned 7,863,792 further combinations. The
direct control used 3,243,799, 161 and 2,025 respectively. The small
measurement advantage does not establish a total resource advantage.
The analytic control solves the hardest missed eight-name case without
any additional search.

Replay `python -B run_revisit.py check` followed by
`python -B verify_revisit.py check`. The simulated plan is frozen
before the separate meter, explicit finite-world audit, and
restoration checks. There is no further weight promotion. This is
evidence for the value of planning before an irreversible observation.
The procedure that decides to search backward remains supplied.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
