# Can a single clean bit save an entire input pass?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff.py --verify && python3 -B cliff_audit.py
OFF_MOONSHOT: constructed checkpoint between two user-mode processes
Research-Gate: diagnostic negative result for observer-minimum/032, stop local tuning

**Yes for capacity. Direct execution gets the same saving.** Thirty-two
of 64 jobs revisited every input word when the checkpoint was one bit
short. None did once the state fit. Repaying the loan moved that threshold
from 64 to 63 clean bits. Direct execution already fit in 63 bits and
used 672 fewer instructions over all 64 jobs.

[Preregistration](CLIFF_PLAN.md) · [Decision](../../../../_research/gates/observer-minimum/032.result.json)
· [Reread proof](CLIFF_BOUND.md) · [Summary](cliff_summary.json) · [Pairs](cliff_pairs.json)
· [Raw](cliff_runs.json) · [Independent audit](cliff_audit.json)
· [Board](../../../../_refactor/handoffs/KBQA-20261226101005.md)

## The clean bit is at a restart

The [previous QCH experiment](SETTLE.md) saved a local distinction while
both implementations still had the same live working set. This new
experiment deliberately puts the distinction at a storage limit. It
changes the workload. It does not establish a limit for that QCH program.

A first QEMU process reduces N read-only words, emits a write-only count
and exits. A second process has to emit the whole updated field and
return the original loan. Only a C-bit clean code and one arbitrary loan
bit z survive. A fresh question arrives after exit. The immutable source
can be opened again. Both programs may choose any of the same checkpoint
widths, fold schedules and input access methods.

The accumulator s starts at zero. Each word either XORs into s or adds
modulo 2^64 followed by rotation left 17. The sign bit g of s determines
whether to complement the low 63 bits to get field F. The two answers
are popcount(F) and F XOR q for a late 63-bit q. Every possible untouched
word could still change the first answer. Every F gives a different
second answer for fixed q. Neither stage can discard the task.

The loan starts at d. Toggle it to z = d XOR g. The guest uses its two
controls to complement the low field by z XOR d. In early settlement it
actually restores and reads d before using it. Direct execution cancels
the two controls and uses g. With deferred restoration, z alone cannot
reveal d. At fixed z the restart needs either (F,g) or (F,d), one bit
wider than F.

## What the bit cost in QEMU

Each cell gives total guest instructions and the number of jobs revisiting
all N words, out of 64. Every arm can use an escape code if short. It keeps
every representable target below the last code, using that last code to
request a replay. The last row is a deliberately unconditional control.

| Calculation | 62 clean bits | 63 clean bits | 64 clean bits |
|---|---:|---:|---:|
| Direct | 615,424 / 32 | 427,072 / 0 | 427,072 / 0 |
| Repay early | 616,112 / 32 | 427,744 / 0 | 427,744 / 0 |
| Keep orientation g | 720,528 / 48 | 624,776 / 32 | 428,352 / 0 |
| Keep original d | 720,440 / 48 | 624,632 / 32 | 428,096 / 0 |
| Change debt to low bit of F | 616,528 / 32 | 428,160 / 0 | 428,160 / 0 |
| Always recompute | 802,112 / 64 | 802,112 / 64 | 802,112 / 64 |

At 63 bits early settlement saved 196,888 instructions (31.52%) against
storing the original loan. It saved 532,480 input bytes. Direct did both
with zero loan writes. Its own jump from 62 to 63 removed 188,352
instructions (30.61%). At 64 it gained nothing further.

| Fold and words | Direct | Early | Store d | Early / direct elapsed |
|---|---:|---:|---:|---:|
| XOR 64 | 5,296 | 5,472 | 7,024 | 1.0036 |
| XOR 4,096 | 166,672 | 166,848 | 249,336 | 1.0005 |
| Add and rotate 64 | 6,544 | 6,704 | 8,696 | 1.0118 |
| Add and rotate 4,096 | 248,560 | 248,720 | 359,576 | 1.0048 |

These are 63-bit results, 16 jobs per row. Select one implementation
per arm and row by total instructions, independently pick one for time
by median total, and take the median of the three paired time ratios.
The instruction winners for direct and early used explicit unrolling.
Early paid 11 extra instructions per XOR job and 10 per add-and-rotate
job. Both used exactly 4,608 instructions after restart in aggregate.
All of the difference was before the cut.

The median aggregate elapsed times across three rotated rounds were
696.35 ms for direct, 697.69 ms for early and 704.75 ms for storing d.
Even the 62 to 63 direct transition went from 701.38 to 696.35 ms
including both launches. These small time differences give no reliable
elapsed advantage. The registered test required 5% on both measures
against direct in **every** row. All four failed on instructions alone.
The [gate](../../../../_research/gates/observer-minimum/032.plan.json)
also specified zero direct rereads at 63 as a falsifier. Stop here.

## Which missing bits are expensive?

1. **A bit spread across the entire source.** The [bound](CLIFF_BOUND.md)
   shows that, for these reductions on independent uniform words, one bit
   short forces any exact algorithm to touch every word again on at least
   half the inputs. The escape code reaches the minimum expected number
   of distinct words revisited. This includes adaptive rereading. It does
   not imply that all bytes or all original arithmetic must be replayed.
   Keeping F and recomputing just g used 599,040 extra bytes and 1,118,432
   instructions total. For XOR it loaded only each word's high byte.
2. **A bit available in one place.** Use the high bit of word zero for the
   loan instead. The same extra bit is needed to avoid all rereads. One
   byte per restart now suffices. The guest also reads that byte when
   creating the debt. That is 128 additional bytes over 64 jobs and
   436,256 instructions total.
3. **A debt the retained answer specifies.** Change the loan to
   d XOR lowbit(F) while g is live. The next process restores d from
   the stored field with zero rereads and no extra label. This is the
   [FormalGen safe forgetting criterion](../../../../FORMALGEN/OBLIGATIONS.md)
   in executable form. An outstanding loan becomes expensive when its
   inverse depends on information the rest of the computation can forget.

## Cost and audit

* [Static guest](cliff.c), GCC 15.2 at O3 for x86-64-v2, QEMU 10.2.1
  Linux user mode, CPU max. Each job includes both process entries,
  source open and mapping when needed, fold, packing, both answer writes,
  restoration and both exits. The [broker](cliff_run.py) traces from
  entry to exit with one instruction per translation block and chaining
  disabled. An 18-instruction check calibrates the [meter](settle_meter.c).
  Counts include syscall instructions. Kernel internals, translation,
  host IPC and scheduling enter untraced time. These are guest instruction
  counts, not CPU cycles or a measurement of physical disk traffic.
* Requests are 24 bytes and replies 10 bytes per process, 68 bytes per
  job or 4,352 bytes per 64 jobs. Fixed padding is checked. Only the code
  and one canonical loan bit are forwarded. No population or diagnostic
  goes into the second request. The broker checks both outputs against a
  precomputed oracle within elapsed time. The number of transported bytes
  stays constant. Only the permitted information changes.
* The source costs 512 or 32,768 bytes per job. The 32 guests range from
  575 to 864 text bytes, 612 to 901 read-only section bytes and 9,192
  bytes per full ELF file. Even charging the complete file plus largest
  source gives 41,960 bytes under 61,568. No lookup tables or hidden
  writable source. Source bytes read are counted from executed scalar
  and SIMD load widths, checked against the per-path oracle.
* Active guest clean charge is 392 bytes for integer registers, flags
  and XMM registers, 40 for static packets including padding, and 16 to 40
  for stack including return addresses. The best direct and early guests
  each charge 472 bytes under the same 1,024-byte ceiling. One low loan
  bit is mutable. Direct passes it through unchanged. The host verifier,
  OS and emulator have separate memory. **This is a logical persistence
  limit, not a reduction in physical process RAM.**
* At 63 bits direct and early each read 1,064,960 source bytes in 99,840
  loads, executed 512 syscalls, and issued 0 and 128 loan stores
  respectively. The snapshot read 1,597,440 bytes, with 150,272 loads,
  576 syscalls and 128 loan stores. The [summary](cliff_summary.json)
  includes branch, stack and memory counts. The [raw file](cliff_runs.json)
  retains both schedules, per-phase counts, actual output bytes and
  timings, with 32 input hashes and binary hashes.
* Freeze `3304914c0` preceded measurement. One panel, four strata, eight
  stratified sources per stratum and both loan values. First attempt
  passed the edge controls and stopped at an objdump operand parsing
  error on a vector load before scoring or timing. Corrected that host
  parser and resumed the same plan. All 32 binary hashes matched the
  interrupted attempt. No changed guests or extra tuning.
* The completed run took 122.89 s including 0.37 s for meter setup,
  2.59 s in guest builds, 9.71 s checking 800 boundary pairs and 128
  rejected malformed messages, 0.045 s preparing 532,480 fixture bytes
  and expected answers, 25.36 s tracing 2,560 pairs and 84.70 s for
  three uninstrumented repetitions. The rest includes binary inspection
  and harness work. The initial interrupted run is outside this total.
  A fresh 37.22 s replay matched all 32 binaries, all 5,120 phase
  counts and every output. No timing reselection on replay.
* The [independent audit](cliff_audit.py) took 1.28 s. It regenerated
  the inputs, reduced them independently, checked every loan and both
  answers, and recomputed the winners. It exhaustively tested 65,536
  binary encoders for each of two tiny reductions. Both required at
  least 24 word probes over 16 cases and two probes in the worst case.
  Three Lean-checked miniature cuts required 2, 3 and 2 bits for
  settled, independent and retargeted debt. See the [scope of the proof](CLIFF_BOUND.md).

## Reproduce

From this directory with Python 3.14 and the Lab's FormalGen toolchain,
use the commands in REPRO. For a fresh deterministic run, supply a pinned
x86-64 QEMU user executable and two new child paths in managed disk-backed
build and fixture areas. The runner creates the children and uses reduced
CPU and I/O priority. The replay leaves the original timing evidence intact.

```sh
python3 -B cliff.py --replay --qemu "$QEMU_X86_64" \
    --work "$BUILD/new" --fixtures "$FIXTURES/new"
```

The graph and [board lead](../../../../_refactor/handoffs/KBQA-20261226100158.md)
connected this to [checkpoint proposals](../../../../_refactor/handoffs/KBQA-20261226003838.md)
and [selective rereading](REREAD_RESULT.md). No initialized reversible
scratch crosses this boundary. This study neither proves a speedup on
the original QCH task nor breaks a general C-Wall 2 workspace bound.
