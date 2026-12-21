# A proof can discover its own missing states

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_gap.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, filling missing proof cells by generating rivals and new detectors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation columns of unknown size

Research-Gate: diagnostic failed external cost target and exact structural tests

**The sharp positive count is attainable during discovery, even without
a proposed world or a state count.** On 144 fresh worlds the learner
used exactly 7,902 positive readings and constructed detectors for 663
new states. The ordering learned across worlds did not earn its cost
claim. Stop local tuning.

The path stress reached **13 separately acquired, dependent distinctions**.
The earlier solver reached the same depth on that path. On the random
worlds the highest possible depth was one. The choice of environment
explains this difference. A separate cyclic control shows how a single
discovery can look like thirteen when counting nested tests.

[Goal](GROWTH_TEST.md) · [Prior lower bound](twins.md) ·
[Protocol](GAP_TEST.md) 7c6c08015 · [Learner](gap.py) 919034f5c ·
[Raw stream](gap_stream.jsonl) · [Paired scores](gap_pairs.json) ·
[Gate](../../../../_research/gates/compass-counterfactual/003.result.json)

Run `python3 -B audit_gap.py check` and `python3 -B gap_ceiling.py`.
The first reconstructs every observation digest and decision ledger,
including deletion reruns. The second uses a reverse graph on state pairs
to check the depth ceilings independently of the partition refinement in
[gap_checks.py](gap_checks.py).

## From missing evidence to a new instrument

There are s distinct stock states. We activate each stock equality lamp.
The hidden product F applies a permutation to the left input at fixed
right input. All states considered are reachable by ground recipes.
Each detector recognizes exactly one known state via a sequence of
right multiplications followed by a stock lamp.

Pick a missing entry F(x,y). The partially filled column is injective.
A possible target i has no incoming edge yet in that column. Assign
the entry to i and complete all columns by matching unused rows to unused
targets. In a rival version flip the hidden sheet only at this one
entry as in [the twin construction](twins.md). Both are consistent with
the earlier readings. Applying the detector of i to F(x,y) separates
them. The learner represents these hypotheses implicitly by the open
cell and first target. The grader builds the extensions and checks
every prior reading on both. No table simulation enters planning.

Why are old observations safe? The committed edges suffice to evaluate
the old path samples and each detector on its own named sample.
On a different named state the detector must fail by injectivity, even
if unknown cells occur inside that negative computation. This invariant
also holds on a second sheet. Every previously named sample reaches
sheet zero along committed edges. The new question alone takes the
flipped edge and then follows the old detector on sheet one.

If every available endpoint fails, keep applying the same column to
the last sample. A finite permutation must eventually return to the
starting point. No state before the first known return can repeat,
since that would force an earlier return to the starting point.
An already assigned incoming edge cannot lead from an unknown state,
by injectivity. Hence testing the available targets suffices. If t
unfamiliar intermediates precede a match at z, the detector of z
prefixed by one more multiplication recognizes its predecessor.
Repeat backwards to install all t detectors. The learner needs no
supplied bound on t. It uses one positive to prove t+1 edges.
Each previous negative remains forced by the new path and the earlier
detectors, completing the induction.

Each batch fills at least one new cell. When all cells are filled, the
named set contains the stocks and is closed, so it is the reachable
set. Starting with s names and no edges, the invariant is

$$\text{proved cells} - \text{new names} = \text{positive readings}.$$

Thus n reachable states require exactly n²-n+s positives by this
algorithm, meeting the lower bound. This is a theorem for unlimited
finite recipes. A cap can stop discovery. It gives no minimum on
negative readings, arithmetic, references or physical operations.

The same counting proof extends to a finite collection of primitives
of positive arities d, each permuting its first operand with all other
operands fixed. The positive count becomes the sum of n^d over
primitives minus n-s. Choose unassigned cells across all primitives,
walk one fixed permutation until return and propagate the detector
backwards. For the lower bound put one independent sheet bit in each
nondefining cell, propagating only the first operand's sheet.
Only the single binary case was implemented here.

## How many walls were actually available?

For an arbitrary pair, the minimum separating depth is the distance
to a disagreement on any available stock lamp, allowing any reachable
partner in either argument position at each step. Start with s singleton
classes and, if n>s, one remaining class. Refine using all left and
right contexts one operation at a time. A stable partition never
splits again. Every strict round adds at least one class. Hence the
ceiling on any finite minimum depth is **max(0,n-s-1)**. We also
computed the actual maximum over pairs in every case.

| World | Actual ceiling | Live nested depth | Separate returns in chain | Earlier prepay depth |
|---|---:|---:|---:|---:|
| 143 fresh worlds | 1 | 1 | 1 | unscored |
| 1 fresh world | 0 | 0 | 0 | unscored |
| Path 5 | 2 | 2 | 2 | 2 |
| Path 8 | 5 | 5 | 5 | 5 |
| Path 12 | 9 | 9 | 9 | 9 |
| Path 16 | 13 | 13 | 13 | 13 |
| Cycle 16 | 13 | 13 | 1 | capped |
| Identity controls | 0 | 0 | 0 | 0 |

The constructed path uses two stock columns that swap alternate
adjacent edges. Every nonstock column is identity. A pair at distances
k and k+1 from a can move at most one step closer per left application.
Using those two nonstocks on the right produces the same value.
Following the shortest path to a distinguishes the pair in k steps.
This exhibits the ceiling at every tested size. On path 16 every
intermediate parent was removed up to complement in a separate run.
The learner tried its other available cells, stayed open and lost the
child's distinction in each of the twelve reruns. The depth score is
relative to this algorithm. It rejects a whole candidate batch if a
required detector is banned. In particular, cycle 16 packed 13 nested
levels into **one** return. That is why separate returns matter.
The older prepay method capped on cycles 12 and 16 under the same limits.
On path 16 live used 257 reads and 10,566 operations, the older method
2,074 and 86,852. These are designed examples outside the cost gate.

## What transferred and what failed

One memory persisted across the interleaved fresh stream. We supplied
the proof rule, stock lamps, five Boolean features, 32 subsets, scoring
and tie breaking. The learner chose its current partition from past
errors and tried eligible targets by predicted chance per unit cost.
Every completed return gave labels for the alternatives too. It chose
mask 29 in 7,523 of 7,902 batches, ignoring whether the target was the
right operand. This is a selection frequency under a mixed stream.
The proof works even if every ordering prediction is wrong. The learner
did not derive the proof rule or modify its own algorithm.

| 48 worlds each | Live | Shortest | Self then predecessor | Deferred | Prepay | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Uniform 6 | 72071 | 71611 | 72077 | 129809 | 96730 | 129809 |
| Two swaps 8 | 92652 | 99042 | 92674 | 288804 | 183943 | 364962 |
| Matching 9 | 116984 | 124142 | 116984 | 329668 | 217490 | 329668 |

Against the best rival in each row the live savings were -460, 22 and
0 total, all below the required 480. The direct benefit of the proof
procedure survives removal of learning. Stock renaming changed no
normalized transcript. Of 7,902 first guesses, 4,554 held. In 597
batches the learner needed new states. It learned two together in 54
batches and three in six batches.

Live spent 17,513 reads including 9,611 negatives, 116,738 operations
including reversal, 288 additional references and 151,764 query bytes.
The total bill was 281,707 units. No simulated products. It retained
at most 460 numeric counters and made 1,018,656 binary score updates.
Host arithmetic, storage and independent grading are outside the tariff.
Complete replay with controls and checks took 9.16 s elapsed, 9.12 CPU s,
22,560 KiB process peak RSS. This is not a runtime comparison.

## Audit trail

Two grader interruptions occurred in this one trial. Before row one,
the partial-map checker incorrectly assumed negative tests traversed
only proved cells. It now replays both full extensions as described
above. After 152 rows, the legacy comparison hit its cap on a stress
cycle. Its receipt had assumed success. Both capped stress cases now
retain costs and no depth. The first 152 lines remained byte identical
(SHA-256 736baf3fb9ab1bbf4d9f288c2371087c9cc0f50df83a8cd310801dc2f6cfe1c9).
The learner, holdouts, controls, thresholds and scoring never changed.
Check with `git diff 919034f5c -- gap.py` here. The board was checked,
including Neon's Wave 42 witness escalation. The supplied-stock result
assumes known lamp correspondence. It cannot resolve unknown or drifting
correspondence. OpenCode Go lacked managed Scratch and stopped before
dispatch. Implementation and verification were local.
