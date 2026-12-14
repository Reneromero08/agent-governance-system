# Reader 34 probes its own decoder, then uses the rule to retry a walk

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests

[Reader 33](REGIONS.md) exposed a limit in the weight writer. The
next edit required 728 independent response constraints even with
the existing short write. The measured rank was 704. The reader
learned a schedule for finding which positions mattered and reduced
the request to **688 constraints of rank 688**. It wrote the new
instruction within the same 896 writable weights and recovered all
previous programs. The previous writer rejected that rank condition.
This does not establish that every other numerical solve must fail.

## What the program learned

The [practice record](discover34.holo) comes from perturbing one
output at a time in the ten historical views numbered 23 through 32.
The real decoder rejects a half-unit change in any digit it reads.
The instrument first pays 640 single probes. The learner compares
636 schedules by replaying those observations and improves the
estimated bill from 640 to 466. The earlier instruction in view 33
is excluded from fitting.

The learned program is `[0,0,132]`. Start with a single test. Following
a hit, test one position. After a silent test, try the remaining
positions except the final four, always testing at least one.
The supplied interpreter skips a silent interval and bisects a
positive one to its first live position. The choice to reserve
the final four matches the old checksum. No address list enters
the program. The training cost is separate from the later savings.

| Decoder interventions | Learned | Scan | Binary tree | Doubling |
| --- | ---: | ---: | ---: | ---: |
| Previous view 33 | 26 | 64 | 57 | 33 |
| Proposed view 34 | 26 | 64 | 57 | 33 |
| All 13 legal instruction lengths, replay | 544 | 832 | 1,107 | 607 |

A trusted interpreter can instead trace the read positions in one
execution. This privileged control agreed exactly. All four schedules
find the same positions. The learned policy reduces interventions
against a black box. It is the supplied authority to reuse old idle
positions that allows this edit.

The [cold audit](rule34.holo) held 640 earlier raw responses and 24
read digits in the previous view to a maximum drift of 8.89e-16.
All 40 previously unpromised positions moved, by up to 3.43e-5.
It rejected 496 single-digit corruptions and survived 96 joint
changes to unread digits. The 1,408 prior readouts were identical
and the [earliest 1,325](first34.holo) differed by at most 6.67e-16.
The saved journal restored the original weights exactly. No new
write rights. The [reader](reader34.holo) holds the executable probe
schedule in EIGEN_BUDDY weights. I supplied the group instrument,
instruction grammar, rank test and revised solve procedure.

## The observation now and the next state

Given a group of bits the [symbolic test](projected_machine.py) asks
if changing just that group can change an emission. For every bit
that matters, it then asks what can change it after an update.
Repeat to closure. An independent solver equation checks both the
output and the projected successor for all states. The probe
program sees only group outcomes. Deciding those outcomes costs
real solver work. The table counts logical probes, including ones
shared across controls by caching.

| Problem | Learned | Scan | Binary tree | Doubling |
| --- | ---: | ---: | ---: | ---: |
| 37 small machines | 547 | 554 | 726 | 530 |
| Gen-5 with degree four | 39 | 65 | 51 | 37 |
| Gen-5 with degrees three and four | 40 | 50 | 66 | 42 |

[Independent partition refinement](machine34.holo) on all states
agreed on coordinate support in all 37 small cases. In 36, keeping
only the immediate output support failed the closure check. On
Gen-5 the immediate two bits expanded to the low 18 through the
update. The mixed case required all 32. The number 18 was known
from [earlier analysis](HOP_BITS.md) and excluded from the input
to the acquisition policy. All schedules rediscovered it. A direct
arithmetic derivation remains simpler for this particular machine.

[Lean and FormalGen](SupportLaw.lean) checked composition of
invisible edits, replay under a closed projection and a witness
against an invalid merge. These are conditional results. They
do not certify the solver implementation or graph search.

## Can this knowledge prevent redundant walks?

[Freeze](SUPPORT_TRANSFER.md) at `4095d26e2`. The [new panel](retry34.holo)
has 24 connected and eight disconnected shuffled graphs per size.
The projected generator matched the original neighbor traces, answers
and charges on all 64 initial walks. A miss or timeout earns one
retry with 2.5 million graph calls, the same limit as the initial
walk. The single flip picks a random bit. The informed flip takes
the first visible bit in the identical order. A repeated walk has
the same hash of every directed neighbor request as the initial one.

| Islands | Strategy | Paths / 24 | Negatives / 8 | Repeats | Cap exits / last result missing | Calls including retries |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 800 | Initial | 23 | 8 | 0 | 0 / 0 | 49,992,765 |
| 800 | Single flip | 24 | 8 | 4 | 0 / 0 | 68,478,618 |
| 800 | Informed flip | 24 | 8 | 0 | 0 / 0 | 68,610,504 |
| 800 | Random word | 24 | 8 | 0 | 0 / 0 | 68,037,098 |
| 800 | 0x243F6A88 | 24 | 8 | 0 | 0 / 0 | 68,171,802 |
| 1,100 | Initial | 17 | 7 | 0 | 3 / 3 | 63,840,548 |
| 1,100 | Single flip | 19 | 6 | 7 | 6 / 3 | 97,598,945 |
| 1,100 | Informed flip | 22 | 7 | 0 | 4 / 1 | 96,962,225 |
| 1,100 | Random word | 21 | 5 | 0 | 7 / 4 | 97,234,058 |
| 1,100 | 0x243F6A88 | 23 | 7 | 0 | 5 / 2 | 96,425,476 |

No false positives. All three additional paths over a single flip
at 1,100 were on repeated blind walks, indices 4, 14 and 15. The
fixed word missed index 14. The informed policy missed 18 and 22.
Hindsight combination would get an extra budget and is excluded.
The fixed word remains the strongest by paths found here. The
single flip and informed flip are the matched mechanism comparison.
There is no general accuracy or elapsed-time conclusion.

Across both sizes 147 distinct physical projected attempts per
replay included 12 cap exits. All 12 unwound pending draws and
restored the loan. The [adapter](support_walk.py) checks SHA-256
and meter balance, including interrupted operation. Eight deliberately
short caps on a separate small graph tested early and midstream
exits. An omitted inverse was detected. This is a software adapter
to the pinned solver. Its byte array, counters and hash work cost
resources outside the graph meter. It does not change the original
solver's timeout handling.

## What the reader still misses

A ten-bit parity observer has two behaviors. Every bit can change
its output, so the acquired mask retains 1,024 states. The next
test asks whether the reader can propose invisible **joint** changes
when all individual changes are visible. Keep this case out of fitting.

Run `python -B run_support.py check` here for separate processes
covering fitting, cold verification, legacy replay, small machines
and both graph sizes.

carrier: catalytic_tape
geometry: equivalence of states that agree on all observable coordinates
tape-native loop: disturb candidate coordinates, observe the response, undo and verify the original bytes by SHA-256
repro: python -B run_support.py check
hardware dependency: none
