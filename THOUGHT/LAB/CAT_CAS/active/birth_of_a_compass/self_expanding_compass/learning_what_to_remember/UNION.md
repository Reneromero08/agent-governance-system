# Testing a generator before committing to its questions

Reader 31 earned **207 guarantees on 480 fresh switch banks**.
All three pairs of generators reached 206. One case required the
narrow search, one required the wider search, and one required the
support generator among these three. The improvement is small and
costly. It preserves every parent guarantee, gains five over the
parent on 1,056 fresh devices and answers one more actual device.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game

## What changed

A guarantee is counted only when a singleton or pair is still possible
and the device can be identified for **every** such hidden set and
every remaining allowed pattern of flips. Larger sets can lead to a
refusal. An actual answer requires a single possible set of any size.
Four additional binary readings are allowed. The two scores can move
independently.

The [plan](UNION_PLAN.md) built on Neon's 207-case retrospective
union and the three named misses. All known cases stayed outside the
fit. The [learner](fit_union.py) rejected 237 of the 243 supplied
five-instruction programs on abstract success patterns. Six always
selected a guaranteed procedure whenever one was available. On 72
fresh virtual openings it chose **0, 0, 2, 2, 1**. This scored 68
guarantees in development.

1. Try to disprove the parent. If no counterexample exists, use it.
2. Otherwise try to disprove the support generator. If it passes, use it.
3. Otherwise use the wider search. There is no need to inspect it to
   preserve the union. All three may still fail.

The [interpreter](combine_queries.py) skips inspection for solved
openings, those with no small target and those exceeding the learned
capacity. A failed inspection returns a sequence of hypothetical
readings leading to overload. No future device reading, truth or
grade enters selection. After the last small set disappears all
methods use reader 30's disagreement procedure. Wave 16 supplies
proposals only. Its overlap heuristic for higher sensor codes has
no authority over family updates or verification.

## Paired results

Code, reader and [trial conditions](UNION_TRIAL.md) froze at
`6ce6af481`. Numbers in the first five result columns are guarantees.
A is reader 30, B doubles the beam width to six, C uses the pinned
support proposal. The last three columns compare A with reader 31.

| Panel | A | B | C | Best pair | All | Actual answers | Paid follow-ups | Added proposal calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Archived 480](past31.holo) | 204 | 206 | 203 | 208 | 208 | 322 to 322 | 1523 to 1521 | 1860 |
| [Fresh 480](raw31.holo) | 203 | 205 | 204 | 206 | 207 | 318 to 319 | 1544 to 1542 | 1815 |
| [Four laws 384](score31.holo) | 159 | 160 | 160 | 160 | 160 | 294 to 294 | 584 to 584 | 278 |
| [Wide 192](wide31.holo) | 75 | 75 | 75 | 75 | 75 | 107 to 107 | 535 to 535 | 327 |

The archive reproduced 207 for A or C. Width six alone added seed
95198010 to that union. A or B also gave 208. On this archive there
were two newly answered devices and two lost answers against A.
B answered 324. On the new 480, seeds 101431074, 101430088 and
101432040 were exclusive to A, B and C respectively. B matched the
319 actual answers with four fewer follow-ups. On the new four-law
panel C answered 295 with one more reading. Sample differences
are finite paired outcomes, with no population significance claimed.

Of 480, 480, 184 and 118 target-bearing roots, capacity alone
ruled out 182, 188, 22 and 43 respectively. The three searches
together still missed 90, 85, 2 and 0 of the remaining roots.
These residual failures are open questions. Passing the initial
capacity test does not prove a solution exists.

## Cost, verification and limits

On the fresh two-law panel the rule made zero, one and two inspections
on 188, 203 and 89 devices. The previews called the generators 1,815
times versus 15,303 for three full forecast trees. They added 69,494
partial scores and 18,382 completed scores to 79,417 and 10,729 in
paid play. A alone used 69,910 and 8,578. These are work counts,
not comparable CPU instructions. The conditional sampler also
used 40,416 machine cells during play against 42,912 for A.
The paid openings cost 5,231 readings and used the inherited dense
method. Four-law openings use the structured inverse. No follow-up
scans the entire mask bank. The wide trial spent 119,031 partial
and 1,456 completed preview scores without changing any decision.
The full first evaluation, including all controls and grades, used
134 CPU seconds and a peak of 532,620 KiB on this host.

For each live target with r flips and k questions left, there are
at most V(k,r) possible answer strings for one policy, the number
of subsets of at most r positions. This count adds over the two
children. A single inspection can visit at most k times the summed
target volume in internal calls. For two allowed errors V is at
most 1 + k + k(k-1)/2. The [Lean proof](UnionRule.lean) covers the
selection identity and the call bound under the positive additive
volume hypothesis. It does not certify the Python interpreter or
the price of generating one proposal.

[FormalGen checks](rule31.holo) include a statement mutation,
literal checks of the training histories, bit corruption and exact
weight rollback. The [updated reader](reader31.holo) changed 896
authorized parameters, retaining the earlier 1,408 and 512 responses
within tolerance and [1,325 older responses](first31.holo).
The [fit receipt](discover31.holo) preserves all rejected programs.
The [trial](union_trial.py) grades after action, checking each
inspected witness against fresh literal simulations, raw paths and
restoration. Wide roots with a common outcome by the shortcut only
replay the parent and chosen policy. All other roots receive all
three full forecasts. No incorrect claim or restoration failure.

**Engineering boundary.** The supplied strategies, proof search,
branches, objective and training machinery are human-designed.
The learned part is which program to retain in EIGEN_BUDDY.
This is a bounded improvement in choosing experiments. The learner
still pays again for questions it already constructed in a successful
preview. The next test is whether its own survivor invariant can free
space in the paid record to carry those questions forward.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_union.py check
hardware dependency: none
