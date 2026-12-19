# Fixed-work B5 readouts in recursive TreeEval

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
Date: 2026-12-16

**The exponential cost of dense dirty registers disappeared in this QEMU
test.** Across all 90 combinations of high and low starting weights, the
slowest cell median was within 4.8% of the fastest on inactive trees and
5.7% on dense trees. The fixed kernel won all 180 comparisons of cell
medians, including the sparse end. It uses the same 17 dirty coordinates.

## Results on seven fresh pairs

Each span is the largest median divided by the smallest. The upper eight
bits have nine possible weights, the lower nine have ten, and the full
register has eighteen. Every grid cell contributes 21 timed trees per arm.
The final column uses matched ratios, computed before aggregation.

| Workload | Kernel | High span | Low span | Total weight span | Grid span | Ticks/parent | Paired gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Inactive | Previous compact | 37.086 | 1.018 | 37.428 | 38.122 | 1585.2 | 1x |
| Inactive | Fixed | 1.008 | 1.009 | 1.016 | 1.048 | 464.9 | 3.39x |
| Dense | Previous compact | 11.964 | 1.040 | 11.908 | 12.288 | 2376.7 | 1x |
| Dense | Fixed | 1.005 | 1.009 | 1.012 | 1.057 | 752.1 | 3.13x |

For each seed and workload, take the median of 270 old/new elapsed tick
ratios, pairing the same tree, register, tape and pass. Then take the
median across seeds. The seven gains ranged from 3.32x to 3.45x inactive
and 2.84x to 3.21x dense. Each weight pair counts equally here. A workload
with a different weight distribution can see a different gain.

| High ones | Inactive old | Inactive fixed | Dense old | Dense fixed |
|---:|---:|---:|---:|---:|
| 0 | 489 | 465 | 1287 | 751 |
| 1 | 595 | 465 | 1419 | 752 |
| 2 | 751 | 465 | 1577 | 754 |
| 3 | 1032 | 464 | 1862 | 752 |
| 4 | 1585 | 464 | 2367 | 754 |
| 5 | 2677 | 465 | 3290 | 754 |
| 6 | 4965 | 465 | 5182 | 751 |
| 7 | 9407 | 467 | 8668 | 753 |
| 8 | 18120 | 465 | 15403 | 750 |

These are median guest ticks per parent, pooled over low weights. At
weight eight the ratios of medians reached 38.94x inactive and 20.53x
dense. At zero they were 1.05x and 1.71x. Median launch-to-exit time for
the mixed benchmark fell from 2.08628 to 0.52440 seconds, including setup,
warmups, checking and serial output.

## Why the work stays fixed

The old evaluator visits 2^w submasks for w ones in the high eight bits.
Write each squarefree term as H_a L_b on the 8+9 split. If a uses at
most two bits, group by a and evaluate the remaining polynomial on L.
Otherwise b uses at most two bits because the total degree is at most
five. Group those terms by b and evaluate the other factor on H.
The first rule takes priority so every term appears exactly once.

This gives at most 37 + 46 = 83 products over GF(2). The number is an
upper bound. The first 32 indicators per side are shared by the six
slots. A third word packs the remaining 5 and 14 in disjoint positions.
[degree.h](degree.h) uses six word loads, three ANDs, two XORs and parity
per readout. The tables store evaluated functions. The generated step
unrolls the five visits. The six conditional jumps seen in its x86 object
test the tree operand's active condition. There is no register submask loop.

A pilot used seeds 1 through 5. With a loop and default data placement,
the fixed evaluator still showed 1.237x and 1.166x low-weight spans.
Aligning the low table to 4096 bytes with the loop retained reduced these
to 1.008x and 1.003x on the same seeds. The final unrolled build uses
fresh seeds 6 through 12. The association with layout is empirical.
The data do not establish a particular cache or translation mechanism.

## Space and execution checks

| Standalone section in bytes | Previous compact | Fixed |
|---|---:|---:|
| .rodata | 61568 | 46976 |
| .text | 1035 | 1963 |
| .data and .bss | 0 | 0 |

The 46,976 bytes comprise 3,072 shared, 24,576 low, 12,288 high, 6,400
matrix and 640 shift bytes. This leaves 14,592 bytes of static data
headroom. In the timed fixed image the low table starts at 0x101000.
Code and read-only load segments total 50,959 bytes. Counting the gap
and rounding to full 4 KiB pages gives 53,248 bytes. The largest fixed
image, including the separate audit, occupies 61,440 bytes by that rule.
The old control uses the entire 61,568-byte data allowance before code.

The pinned [recursive kernel](../geometry_tree/tree.c) visits both
children before reusing the same 17-word slice at every parent. The
usual boundary permutation exchanges the 17 MSBs with the packed positions
and reverses on exit. Only the low 17 positions of the first word serve as
the grouped register. No extra dirty bits or mutable evaluator tables are
allocated. Recursion still uses a normal clean stack and input leaves.

- [Truth firmware](truth.c) streamed all 6 x 131,072 bits. Host-side
  Boolean enumeration of each original monomial agreed exactly.
- The [instrumented traversal](final-1.txt) checked all 1,023 parent gates,
  6,138 readout addresses and 10,240 updates on a dense tree. For each
  active gate it checked five forward, inverse, shift and restore cycles
  against the original matrices and shifts, the other slice bits at each
  update, restoration between gates and a final whole-tape digest.
- [Timed firmware](bench.c) uses two full depth-10 fixtures per seed with
  1,024 leaves each. Inactive means zero active parents and dense means
  512. Every parent still performs six readouts. Each arm used a separate
  image, alternating first arm across pairs. Each boot shuffled 180 cases
  once for warmup and three times for timing, varying positions within
  each weight. Every timed tree also had an identical untimed traversal.
  The timer covers recursion, table reads, updates, restoration and both
  boundary conversions. It excludes setup and the 1,024-word comparison
  after each traversal. All 7,560 final timed roots matched independent
  level reduction. All samples were retained.

These measurements cover two workload families on QEMU 10.2.1 with GCC
15.2.0 and CPU affinity 7. Addresses depend on register values, and shifted
reads can differ from the starting weight. Fixed work does not guarantee
identical elapsed time. The spans describe these trials without a preset
equivalence margin. Tree activity, code placement and host timing still
matter. Timing all register patterns, other depths and hardware remains open.

## Replay

Run from this directory using the Lab Python environment. The first command
checks saved data offline. The second also rebuilds every load image, checks
page bounds and the exhaustive reference, and tests six truth flips and
five altered timing fields in memory. The third produces `tree-fixed.o`
with the existing [tree ABI](../geometry_tree/tree.h). The last runs the
freestanding, reduced-priority QEMU experiment in managed disk scratch.

```sh
python -B -W error run.py --verify
python -B -W error run.py --rebuild-check --scratch "$AGS_LAB_SCRATCH"
python -B -W error run.py --build-only --scratch "$AGS_LAB_SCRATCH"
python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

[Environment](environment.json) records the 31 saved boots, load hashes,
objects and serial hashes. [Results](results.json) includes pilot and
final measurements. Grid index is ten times the high weight plus low weight.
Results SHA-256 is `4cbf3c525f63e3e3c40957e89c63ea74ed31d7c711e50e4160ad14fbe2714f81`.

## Review

The delegate dispatcher used `opencode-go/deepseek-v4.1-flash` for design,
directed work and independent review. Each worker had helper_count 0.

| Stage | worker_ref |
|---|---|
| Explore | 77d8ebb2866ac504651e, 02ed505e87eb63edb2f0, cbc668af6d2c242563e8 |
| Work | 73bdc4b23cc717616990, d23730b1e9743b362dbb, b7f5df6d01d2e037b9ac |
| Review | 13ede5b2ef1ea2d9c457, a107d83960bb93664f51, 1e619845051c1a5623b6 |

The coordinating agent implemented the split and ran all builds and QEMU
checks. Review prompted the page-rounded bound, corruption tests and
separate timing qualifications. Local experimental variant, uncommitted
at handoff. No installed kernel or prior experiment changed.

## Next step

Test whether alignment still matters across different link addresses and
tree depths. Use fresh paired seeds and define the acceptable spread first.

carrier: catalytic_tape
geometry: one 17-bit loan split into eight high and nine low coordinates
tape-native loop: share a slice in postorder, read six slots and restore
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none


<!-- Board review · 2026-12-19 -->
Research-Gate: diagnostic fixed work on two QEMU workloads, data-dependent addresses remain
