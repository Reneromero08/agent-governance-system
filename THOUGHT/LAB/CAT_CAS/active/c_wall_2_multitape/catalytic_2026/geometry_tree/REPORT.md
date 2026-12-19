# Compact B5 in recursive TreeEval

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule
Date: 2026-12-16

**About 91% of the matched flat speedup survived at depth 10.** On the
dense case the compact tree was 74.94x as fast as the previous grouped
polynomial implementation and 77.93x as fast as the original recursive
guest. Complete QEMU launches running 64 trees were 18.17x as fast as the
grouped baseline. One live 17-coordinate tape slice serves the whole tree.

## How much carried through

For each tree the control replays its exact internal AND inputs in postorder.
It uses the same starting tape, gate, fresh output word per parent, and one
conversion pair. The flat loop reads precomputed inputs and accumulates
outputs. Recursion visits both children and computes each input and parent
on the fly. No flat replay data is needed by the standalone tree.

| Tree | Active parents | Flat gain | Recursive gain | Retained | Versus original tree |
|---|---:|---:|---:|---:|---:|
| Original all ones, depth 3 | 4/7 | 75.35x | 69.04x | 91.1% | 71.24x |
| Original mixed, depth 3 | 1/7 | 95.22x | 82.24x | 90.5% | 83.22x |
| Active root, depth 6 | 1/63 | 111.79x | 93.42x | 83.5% | 94.22x |
| Random, depth 10 | 0/1,023 | 114.84x | 109.30x | 90.9% | 100.17x |
| Dense, depth 10 | 512/1,023 | 89.03x | 74.94x | 91.3% | 77.93x |

Flat and recursive gains divide grouped ANF time by compact time. Retention
is recursive gain divided by flat gain **within each matched trial**. Reported
medians are taken independently, so dividing table entries need not reproduce
the retention column. The last column uses the unchanged original recursion
with top-bit-per-word tape. The [prior 63.88x](../geometry_17/REPORT.md)
measured an all-active chain. Its branch and feedback patterns differ.

The original all-ones tree returns 6 and the mixed tree returns 16,200.
Every parent starts with a fresh output cell whose high bit is zero. Two
all-ones children produce 1, so no internal result can be all ones. Only
bottom-level calls can set the AND17 output. Higher nodes can still trigger
the matrix work when the top twelve bits of both children are one. The
depth-6 control puts 0x1ffe0 at the first leaf of each half and zero elsewhere.
It activates exactly the root and returns 32. The dense tree sets two of
every eight leaves to all ones and gives the rest random low bits and twelve
high ones. Checking the root alone can miss a lost bit in a child.

## State accounting and integration

[tree.c](tree.c) builds the recursive entry declared in [tree.h](tree.h).
The generator pins the guest and extracts its two recursive calls, parent
formula and counter. It substitutes the gate and address and adds a diagnostic
hook for separate checked builds. The gate uses the existing compact
[step17](../geometry_17/kernel.c) implementation. Both children finish before
their parent invokes it. No frame holds a partially evaluated gate while
recursing. Each parent returns the same grouped register value it borrowed.

The default kernel-compact.o takes exactly 17 live words. With grouped=0
it permutes the original 17 top bits into the first word once on entry and
reverses the permutation once on exit. The conversion touches 34 physical
positions within those words and preserves the displaced payload in place.
With grouped=1 the whole traversal touches only the 17 grouped positions.
The benchmark uses the original level-one window at offset 32. The grouped
fixture conversion for the native control is outside its timer.

For callers that must retain every original address, kernel-legacy.o uses
the original height-based windows and only their top bits, with no transpose.
Its speedups over the unchanged guest were 18.77x and 35.36x for the original
fixtures, 49.57x for the forced root, 49.71x for random and 21.14x for dense.
This variant expects the original 1,024-word tape base. A further control
converts each per-level slice at each node. On dense trees it took 1.85x
the time of the single shared compact slice.

| Standalone object | Code bytes | Read-only bytes | Writable globals |
|---|---:|---:|---:|
| kernel-grouped.o | 1,051 | 66,884 | 0 |
| kernel-compact.o | 1,035 | 61,568 | 0 |
| kernel-legacy.o | 1,135 | 61,568 | 0 |

These are .text, .rodata and .data plus .bss from the objects. Input leaves,
ordinary recursive stack, clean output and count, and separate test-only
reference data are outside the borrowed tape budget. There is no claim of
constant stack use or a reduction in the clean-space complexity of TreeEval.

## Dependence on starting state

The compact evaluator enumerates subsets of the high eight register bits.
For an unshifted read with w ones, this requires 2^w coefficient reads.
Consequently a workload median is a poor predictor of worst-case latency.
Within each of three additional QEMU boots, the same random depth-10 tree
with all gates inactive was run with only those eight starting bits varied.

| Ones | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recursive gain | 314.1x | 254.0x | 201.9x | 148.1x | 97.9x | 56.4x | 31.0x | 16.3x | 8.5x |

These are medians of nine paired trials per weight. This is a stress sweep,
not a guaranteed lower bound. The five main boot medians on dense trees
ranged from 51.02x to 104.51x against grouped ANF. The matching duplicate
compact arm differed by about 4% at the dense median. Treat small differences
cautiously. The [raw summary](results.json) gives each boot separately.

## Timing and verification

- Boots 1-5 used five randomized paired passes after warmup on varying tape
  seeds. Each timing covers 32 depth-3 trees, four depth-6 trees or one
  depth-10 tree. One pass uses the original tape seed. The table reports
  medians of boot medians. No overhead subtraction or pass exclusions.
  Guest LFENCE/RDTSC readings reflect QEMU scheduling and translation.
- Separate checked traversals tested 445,830 internal nodes against an
  independent bottom-up oracle, including children, operand, output phase
  word, parent, position and restored slice. Timed runs checked aggregate
  roots, six-read counters and whole tape after the timer. The host rebuilt
  all postorder signatures and tape SHA-256 values. Boots 6-8 performed the
  controlled weight sweep.
- [Boot 9](boot-9.txt) instrumented the native compact implementation on a
  dense depth-10 tree. All 6,138 readout addresses and 10,240 live updates
  agreed with the matrix, shift and inverse references. The only allowed
  update mask was inside the low 17 bits of word zero of the shared slice.
  Each update checked the other words, and the full tape digest matched.
- Boots 12-20 timed complete QEMU processes from launch to serial receipt
  and exit. Three launches per implementation rotated order. Each evaluated
  64 depth-10 trees, alternating random and dense, with identical new tape
  data and leaves for each implementation. All 64 roots, 392,832 readouts
  and final digest agreed per launch. Every tree had a before/after tape
  digest check. Median wall times were 2.93325 s original, 2.85832 s grouped
  and 0.15733 s compact. Compilation is excluded.
- [Environment](environment.json) records hashes, process times and the fixed
  Lab QEMU 10.2.1 serial-only profile. The null slot takes a built ELF.
  The replay used GCC 15.2 at -O2 on logical CPU 7 at reduced CPU and I/O
  priority. Rebuilding matched all 18 loaded guest images, the generated
  includes and the three standalone objects. Eight altered records were
  rejected. Source and experiment results are local. No installed kernel
  or permanent VM configuration was changed.

## Replay

From here with repository Python, verify saved records offline, build the
standalone objects, or repeat the QEMU experiment. The last two commands
require a managed disk scratch payload. CPU selection is optional.

```sh
python -B -W error run.py --verify
python -B -W error run.py --build-only --scratch "$AGS_LAB_SCRATCH"
nice -n 5 python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

The delegate dispatcher ran opencode-go/deepseek-v4.1-flash for text review.
All helper_count values were zero. Exploration worker_ref values were
5c98a7a6ac334740a2de, 8cfc8ffdfc375ad95638 and d1ec27ff724717b619e7.
Work used 8a9ef8d8b9d822f2f80b, f47c688a563d41d1077e and 15a371fb6d091d929d39.
Fresh review used 60309f3244a0c75076a2, 9b0988244d1d6330375f and
446c2f5dad9bf1a79107. The coordinator ran all QEMU tests. The pinned source
settled two questions from review. The output cell resets at every parent,
and a single outer transpose requires no nested conversion or extra loan.

## Next step

Compare the compact evaluator with a version that caps the cost of dense
registers. Match the high-bit weight distribution and retain the same tape
and read-only byte budgets.

carrier: catalytic_tape
geometry: one shared 17-coordinate phase slice in recursive postorder
tape-native loop: evaluate children, mix, read and restore each parent
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none


<!-- Board review · 2026-12-19 -->
Research-Gate: diagnostic depth ten comparison for the recorded input distributions only
