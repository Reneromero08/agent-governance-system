# Fixed order clears the 8,500-instruction interval

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B tight.py --verify && python3 -B tight_bound.py && python3 -B tight_audit.py
Research-Gate: diagnostic trial 024 · feasibility established · stop local tuning

[Previous comparison](JOINT.md) · [Frozen protocol](TIGHT_PLAN.md) · [Full timing ledger](TIGHT_TABLES.md) · [Pair schedules](tight_lanes.py)

**Yes.** The direct method kept every site at a fixed address. Its
previous loop missed by 109 instructions. Compiling the known pair
addresses into the guest saved 665 instructions on the longest interval.
It now has 556 instructions to spare there and 908 on the longest reply.

| 64-site SSE2 layout | Peak interval | Peak reply | Both pass | Total ticks per stream | With inverse |
|---|---:|---:|---|---:|---:|
| Original fixed | 8,609 | 4,092 | No | 124,878 | 145,920 |
| Original rotating | 8,210 | 4,230 | Yes | 123,837 | 146,276 |
| Compiled fixed | 7,944 | 4,092 | Yes | 134,070 | 154,516 |
| Compiled rotating | 7,608 | 4,230 | Yes | 135,681 | 157,099 |

The first two numbers count guest instructions. Totals are elapsed guest
ticks. One late interval or reply eliminates a method. All peaks include
stress, changed futures and streams without a question. Total cost uses
the four original hidden laws equally. The ledger also reports each law.

## What closed the gap

The six pairings repeat every stage. Their addresses depend on which
layer is running, never on the input or the observer. The original
guest looked up row addresses or incremented pointers inside four
iterations. The new generator writes four sets of loads, arithmetic
and stores with literal addresses into each layer's code. Both layouts
get the same treatment. The direct method keeps its original lane
gathers, the rotating method keeps its interleaving, and the two
readers are unchanged. No solver can see the next observation.

The ordinary paired update routine grew from 1,254 to 8,957 bytes.
Page-rounded read-only images grew from 45,056 to 53,248 bytes, within
61,568. Kernel peak stayed at 252 of 256 clean bytes, including 136
for the field, 64 for four vector registers, 32 for general registers
and 20 for the stack switch and return. **Zero dirty bits.** The
harness has its own reference, instrumentation and dispatcher stack.
The cost of dispatch is included, as in [023](JOINT.md).

## Check independent of sampled arrivals

The [ordinary path audit](tight_bound.py) counts the captured guest
instructions without the meter. Allow the long origin adjustment at
every stage, even the first. The interval cannot exceed the sum of
all advances. Add tick zero (three instructions) and finish (one).
The reader visits eight masks and takes at most 16 set-bit iterations
per mask. The audit checks the peak against each stream's masks.

| Layout | Six layer costs with the long adjustment | Seven stages plus endpoints | Point / minimum / sum maxima |
|---|---|---:|---|
| Original fixed | 239, 181, 181, 226, 208, 202 | 8,663 | 65 / 4,092 / 2,830 |
| Original rotating | 245, 187, 187, 187, 187, 187 | 8,264 | 78 / 4,230 / 2,968 |
| Compiled fixed | 214, 158, 160, 218, 200, 192 | 7,998 | 65 / 4,092 / 2,830 |
| Compiled rotating | 226, 170, 172, 174, 176, 176 | 7,662 | 78 / 4,230 / 2,968 |

The measured longest intervals are 54 instructions below these bounds.
Both compiled methods fit even the conservative estimate. This reasoning
applies to the captured code and seven-stage horizon. Elapsed time can
vary with translation and scheduling. There is no wall-clock guarantee.

## Which would I run?

For this mix at 8,500 / 5,000, the **original rotating loop** had
the lowest elapsed total and the smaller image. It took a paired median
8.0% less time than compiled fixed over six seeds, and 5.8% less with
inverse recovery included. That comparison changes both layout and code
size. With both schedules compiled, rotation used 1.5% more time than
fixed in the paired median. It saved 336 peak advance instructions
and spent 138 more on the peak reply.

Sparse always ran first after boot. The original rotating loop took
25.1% less time than compiled fixed there. Across the other three
primary laws together the difference fell to 1.1%. The latter is a
diagnostic sensitivity check. Cold execution and the sparse workload
cannot be separated from this run. The original totals keep every job.
Reported percentages are medians of paired ratios. Table totals are
medians of each method's means and need not give the same ratios.

## Reproducibility and limits

- [Plan](../../../../_research/gates/observer-minimum/024.plan.json)
  committed at 9c9d6c554. Six fresh seeds 25751–25756, two families,
  two opposite timing orders for every job and one counted boot per
  family and seed. All 36 reduced-priority headless QEMU 10.2.1 boots
  passed. GCC 15.2.0. The [runner](tight_guest.py) recorded 21.30
  host seconds for builds and checks and 40.42 for launch through exit.
  All 36 ELF hashes and the 24 ordinary timing builds' measured
  instruction paths were rechecked before scratch release.
- Each method saw the same 3,360 primary streams including 52 empty
  ones, 41,122 primary requests and 69,363 changed-future requests per
  pass. All 39,947 post-zero primary answers changed on the stale layer.
  The guest checked all 128 scores at every tick, shared cut states,
  final scores, guards and inverse recovery. Zero correctness faults.
- Each interval sums solver advance work since the last reply, including
  initial silence and terminal catch-up. Reply work starts at question
  availability and ends on return. Elapsed total also charges enabling
  SSE2, setup, conversions, silent polling, delivery, publication,
  output checks, finish and terminal integrity scan. Inverse is timed
  separately and shown added. Build, boot, instrumentation, logging,
  oracle, extra diagnostic inspections and control reruns are separate.
- [Replay](tight.py) checks [raw captures](tight_boots.json) and
  [costs](tight_costs.json). The [second audit](tight_audit.py)
  independently recovers the two orders, peaks and gate ratios.
  The [speed gate](../../../../_research/gates/observer-minimum/024.result.json)
  stopped local tuning. Its numeric trial limit was one, while I listed
  both the original and compiled rotating arms in the [evidence](tight_pairs.json).
  The written protocol specified both and all 36 boots. The warning is
  preserved. Independently, rotation missed the 5% time margin in four
  of five laws. The absolute instruction checks stand on their own.
