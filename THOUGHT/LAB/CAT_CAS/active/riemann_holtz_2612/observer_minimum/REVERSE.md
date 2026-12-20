# What does restoration buy in reverse playback?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reverse.py --verify && python3 -B reverse_audit.py
Research-Gate: diagnostic functional result and stopped timing trial 011

[Protocol](REVERSE_PLAN.md) · [Guest](reverse.c) · [All timings](REVERSE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/011.result.json)

**Restoration recovered old samples for less time than rebuilding blocks
from checkpoints. A direct decoder could do the same inverse in a register
and was quicker on every comparison.** Stop local tuning.

## What the return actually computes

Take an image scanline stored as byte differences. A consumer reading
right to left needs each reconstructed intensity and a smoothed version
that depends on the previous playback output. The source stays read-only.
No output serves as workspace. Starting at zero, accumulate differences
modulo 256. With the endpoint as the initial filter value, emit each
sample x and floor((3y + x + 2)/4), which becomes the next y.

A sample at position i can depend on all i preceding differences including
the one at i. If no derived state survives, change any uninspected byte
to change the sample without changing the observed inputs. Independently
rebuilding each prefix of a 4,096-sample row would therefore read 8,390,656
bytes. This is a counterfactual for separate queries, never the timed
baseline. A checkpointed forward decoder needs only 8,192 source bytes
and 128 bytes of arrays.

Start with arbitrary d. Save d in a charged register and place d + x[n]
on the tape. During playback the tape holds z = d + x[i] modulo 256.
Decode x[i] by subtracting d. Undo the most recent difference and the
very same subtraction gives z = d + x[i-1]. For instance, with d = 100
and changes 7, 5, 9, the tape travels 121, 112, 107, 100. It supplies
21, 12, 7 in order. The final step is solely the obligation to return d.
The endpoint comes from a real forward sum. No forward history is stored.

The tape method reads 8,192 source bytes on a long job including the
endpoint pass. The per-sample version also does 4,098 tape loads and
4,097 stores, counting the initial snapshot, disturbance and filter
initialization. The blocked version uses 514 loads and 513 stores with
eight inverse steps between writes. The direct inverse reads 8,191 source
bytes and needs no tape. Counts are logical bytes, not cache transactions.
Every method writes the same 8,192 output bytes.

## Which steps matter?

Across 1,536 fixtures, omitting one nonzero interior subtraction in the
per-sample implementation changed both the next raw sample and the tape
return in every job. Omitting only the final subtraction preserved all
outputs and left 1,423 wrong returns. The other 113 first increments
were zero. In seven jobs even the initial endpoint displacement was zero.
The subsequent path still had nonzero changes. Complementing the borrowed
byte and neighboring guard produced zero errors across all arms.

## Six headless QEMU boots

Each ratio divides the faster borrowed method by the indicated comparator
within a boot, then takes the median. Lower is better. Spread is the
largest absolute deviation from the median, not a confidence interval.
The last column includes the independent guest integrity check on both
sides and reselects the fastest methods with those costs included.

| Samples | Changes | Tape / checkpoint | Tape / best direct ± spread | Tape / best direct with checks |
|---:|---|---:|---:|---:|
| 1,024 | Uniform | 0.744 | 1.452 ± 0.347 | 1.126 |
| 1,024 | Local | 0.796 | 1.760 ± 0.104 | 1.215 |
| 4,096 | Uniform | 0.805 | 1.848 ± 0.084 | 1.301 |
| 4,096 | Local | 0.801 | 1.833 ± 0.024 | 1.289 |

Per-sample restoration won over both blocked writes and checkpoints in
all 24 timing pairs. Direct packed summation with unrolled reverse
subtraction led 21 pairs. Its scalar reverse loop led three. Even the
first cell, where cold translation and order can matter, lost every
pair. Including verification, restoration still beat checkpoints 24 times
and the best direct method zero times. No cell met the 5% decision rule.

## Costs and replay

- Frozen at ec956cd26. QEMU 10.2.1, GCC 15.2.0, i386 scalar guest.
  Six boots at reduced CPU and I/O priority used 1.266 host seconds
  combined including guest checks and serial output. Guest TSC timings
  include stack clearing, switching, endpoint summation, decoding,
  smoothing, output, any restoration, and return. No calibration.
- Each arm has a 224-byte stack allotment plus 32 general register bytes.
  Maximum stack bounds including dispatch are 168 for checkpoints,
  44 for the other direct arms and 52 for borrowed methods. Eight dirty
  bits total for restoration. Direct uses zero. The shared executable
  uses 20,480 page-rounded read-only bytes under 61,568. Its 45,440-byte
  writable segment includes harness, stacks, input, outputs and oracle.
  The other 4,095 guarded tape bytes are inaccessible to the method by
  construction and checked after each job. No claim of memory isolation.
- Each boot used 64 jobs per cell and alternated order. Uniform differences
  cover the byte range. Local ones use the generator modulo seven minus
  three. All 3,932,160 outputs per arm were checked against a forward
  decoder and again on complemented runs. Check timing includes output,
  input, full guarded region and stack guards. Fixture preparation, oracle
  construction, sentinel filling, separate interventions, complementary
  runs, logging, boot and offline replay are outside both job metrics.
- [Replay](reverse.py) verifies source hashes, forward signatures and the
  [raw logs](reverse_boots.json). [Independent audit](reverse_audit.py)
  replays signatures in reverse, checks the byte identity on all 256 cubed
  triples and recomputes paired ratios from raw ticks. See [costs](reverse_costs.json)
  and [gate input](reverse_pairs.json). The verifier has separate memory
  that is never used as kernel scratch. QEMU results apply to these builds.

## A test before spending more compute

Substitute x = z - d throughout the recurrence. Here the new state is
one byte, the old d disappears, and the transition is just subtraction.
Any fixed offset with the same cheap cancellation has this direct
counterexample when one clean byte fits. Restoration can genuinely
supply the missing history while conferring no exclusive way to get it.
For a successor, first exhibit a point where eliminating the offset
exceeds the equal clean budget or forces extra accesses even after the
direct method adopts the same inverse. No general lower bound follows.
