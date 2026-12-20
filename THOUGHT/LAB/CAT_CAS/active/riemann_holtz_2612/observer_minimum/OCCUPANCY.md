# When a whole block of questions has one answer

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B occupancy.py --verify
Research-Gate: diagnostic stopped comparison with five failed regimes

[Persistent goal](GOAL.md) · [Frozen protocol](OCCUPANCY_PLAN.md) · [Raw panels](occupancy_runs.jsonl) · [Scores](occupancy_pairs.json) · [Gate](../../../../_research/gates/observer-minimum/002.result.json)

**Stop local tuning.** Collapsing blocks that always answer yes reduced
CPU time in 56 of 63 paired blocks. Only four of nine regimes cleared the
registered uncertainty margin. The three dense rows did so consistently
across scales. The three clustered rows all missed. This is a conditional
observation on the measured workloads. The general prediction failed.

## Derive the state from the question

On an n-slot ring with at least one hand, report whether the W consecutive
slots starting at p include a hand. Any future p is legal. Hands stay fixed
and duplicates are allowed. The complete Boolean answer map is sufficient.
Two unequal maps have a one-query distinguishing witness. Hence the reachable
maps are exactly the minimum states when the input cannot be reread.

Each hand at x covers the starts x−W+1 through x inclusive. A run of L ones
between zeros must have L≥W. It needs exactly ceil(L/W) hands. The length
bound gives necessity. Place intervals end to end and shift the last one
back to end at the last covered slot, overlapping if necessary. A constant
one map needs ceil(n/W) hands. Duplicate hands fill any remaining budget.
These facts characterize reachability also for smaller populations.

For N≥2 ceil(n/W), as in all registered rows, every nonempty map satisfying
the run condition fits. Indeed the ceiling overhead is at most one per run
and there are at most n/W runs. With j runs and j gaps, mark a first run,
choose its start and distribute n−j(W+1) spare positions among the 2j
lengths. Every map was marked j ways. Including the all-one map gives

    states = 1 + Σ[j=1..floor(n/(W+1))] (n/j) binom(n−j(W−1)−1, 2j−1).

The minimum fixed-width bit count is ceil(log₂ states). [Independent
counting](occupancy_states.py) compares this with reachable sets obtained
by repeated unions on all 136 combinations through n=16. For n=2³² the
estimated log₂ counts at 256, 4096 and 16384 blocks are 9861.71, 127534.97
and 450483.09. These large numbers are floating estimates. The formula is
exact. The implementation uses a canonical state with redundant storage.

### Why one interval suffices

For n=BW, a start p in aligned block i sees a suffix of i and a prefix of
i+1. Let l be the last hand in i or the position before the block if empty.
Let h be the first hand in the next block minus W, capped at the final
position in i when the next block is empty. Lift the successor at the wrap
by one circumference. Exactly the starts l < p ≤ h give empty windows.
Whenever l≥h replace the entire pair with one shared always-yes marker.
Otherwise the two cuts are determined uniquely by the empty interval.
Thus equal future maps have identical canonical tables. One index read
selects a marker or two comparisons. No hand is inspected after ingestion.

A direct prepared pair already uses one index read. The candidate saves
endpoint work only when a marker is hit. Across measured panels approximately
98% of blocks collapsed at density six, 59% at density two and 44% for
clustered inputs. The candidate still reads every hand on construction.
The direct endpoint and canonical methods both take O(N+B+T) time for T
queries. There is no observed change of complexity class.

## End-to-end results

Each seed/row has 1,048,576 queries split across 64, 4 or 1 panels.
Each time column is median process CPU milliseconds over seven seeds.
The percentage is the median saving against the fastest of the first
three methods **within each seed**. The margin is the maximum absolute
deviation in percentage points. Require saving minus margin ≥5 points.

| Blocks | Panel | Sorted | Arrays | Pairs | Canonical | Saving | Margin | Met |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| 256 | Light | 148.7 | 73.4 | 71.7 | 69.0 | 3.78% | 0.68 | No |
| 256 | Dense | 174.4 | 66.1 | 69.3 | 55.2 | 16.54% | 1.06 | Yes |
| 256 | Clustered | 158.0 | 77.4 | 74.4 | 75.7 | −1.79% | 1.71 | No |
| 4096 | Light | 222.4 | 85.3 | 87.6 | 79.3 | 8.57% | 5.97 | No |
| 4096 | Dense | 275.1 | 76.5 | 83.1 | 60.0 | 21.53% | 13.06 | Yes |
| 4096 | Clustered | 257.2 | 92.9 | 90.6 | 87.7 | 3.50% | 3.51 | No |
| 16384 | Light | 282.2 | 96.1 | 97.9 | 83.7 | 12.89% | 1.84 | Yes |
| 16384 | Dense | 343.2 | 86.5 | 93.2 | 62.1 | 27.84% | 2.80 | Yes |
| 16384 | Clustered | 319.7 | 102.5 | 101.9 | 95.0 | 5.15% | 2.32 | No |

Against prepared pairs alone, median time ratios in table order were
0.962, 0.797, 1.018, 0.890, 0.723, 0.960, 0.853, 0.658 and 0.934.
Arrays were the strongest direct alternative on every dense seed.
The gate summary prints at most four reasons. The fifth miss is the
16384 clustered row. Use the full scores to audit the decision.

### Cost and limits

Host CPython 3.14.4. These are host measurements only. A managed scratch
allocation could not identify this automatic turn. The test used in-process
Python with bytecode disabled, no guest launch and no temporary build.
Time includes setup, wrap handling, control, answer allocation and stores,
and dropping the index. All arms use identical immutable tuples and return
one byte per answer. Generation, disposal of answers, independent verification
and separate memory passes are outside timing. No dirty bits, calibration,
state restoration or precomputed answers. Coordinates are exact unsigned
32-bit positions. Python integer temporaries allow a 33rd bit at wrap.
The tables below count actual Python objects rather than packed words.

| 16384 blocks | Resident arrays / pairs / canonical (bytes) | Peak traced arrays / pairs / canonical (bytes) |
|---|---:|---:|
| Light | 1,283,632 / 2,201,016 / 967,920 | 2,136,163 / 3,053,619 / 1,986,131 |
| Dense | 1,283,632 / 2,201,016 / 172,904 | 2,068,003 / 2,876,147 / 1,421,907 |
| Clustered | 1,283,632 / 2,201,016 / 1,238,664 | 2,214,339 / 3,131,731 / 2,270,611 |

One diagnostic panel per row. Resident size counts reachable objects once,
including referenced input integers. Peak counts new traced allocations
during a full job, including output but excluding pre-existing inputs.
These are different measures. The clustered canonical peak exceeds arrays.
All nine panels and the sorted comparator appear in the raw log under
`bytes`. The result depends on input density, Python representation,
query volume and machine. No inference about arbitrary clock tasks or
guest performance follows.

## Replay

Run from this directory with Python and NumPy.

- `python3 -B occupancy_states.py` checks the state count.
- `python3 -B occupancy.py --verify` checks 262,935 small panels with
  widths, regenerates all 1,449 registered panels and rotations, replays
  the signed endpoint sweep and verifies both receipts. For scores alone
  use `--score`. The measurement mode refuses to replace this trial.
- `python3 -B occupancy_audit.py` independently regenerates each answer
  hash via modular successor distances and recomputes every margin.

Every measured implementation agreed with the sweep on 66,060,288 queries.
Rotating both inputs and starts produced zero changes. Returning yes on
every query would have made 9,906,295 mistakes. Even the dense 256-block
row had at least 2,093 empty answers per seed. Keep the direct control and
the proof. Do not select only dense panels for a repeat of this mechanism.
