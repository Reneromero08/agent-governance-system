# Phase layout wins at fixed dirty width

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-width execution under changes of basis
BRANCH_STATUS: OPEN
OFF_MOONSHOT: host calibration of finite binary linear shifts with Boolean readouts
Date: 2026-12-16

[Bits as dimensions and the hypercube table](../BITS_AS_DIMENSIONS.md)

Research-Gate: diagnostic historical host timings at fixed register width

The experiment code and measurement files linked below are local to the Lab checkout.

**Keep the phase bits together if the caller can use that layout.** The same
polynomials and shift order ran between 1.55x and 2.16x as fast on the active
cases with no extra borrowed bits. These are native host timings. The guest
and the VM configuration are unchanged.

| Dirty bits | Readouts | Original ns | Grouped ns | Paired speedup (95% interval) | With two conversions, separate trial |
|---|---:|---:|---:|---:|---:|
| 10 | 5 | 61.43 | 28.30 | 2.162x (2.146-2.190) | 1.412x (59.32 -> 42.13 ns) |
| 11 | 5 | 96.93 | 57.32 | 1.692x (1.686-1.709) | 1.224x (94.66 -> 77.55 ns) |
| 17 active | 6 | 1396.30 | 903.53 | 1.546x (1.520-1.561) | 1.486x (1387.54 -> 941.03 ns) |
| 17 inactive | 6 | 787.23 | 763.18 | 1.032x (1.020-1.041) | unmeasured |

On uniform 17-bit inputs only 1 in 4096 calls is active. The active number
would overstate typical gains for that workload. The duplicate controls for
the original layout gave paired medians within 0.5% of unity. Reported ratios
are medians of paired ratios and can differ from ratios of marginal medians.

## What a coordinate change alone bought

The earlier proof-search mask 3 slowed all three active cases with speed
ratios of 0.955, 0.968 and 0.986. The term-minimizing basis gave 0.999x and
1.009x at 10 and 11 bits. The 17-bit search retained the original basis.
Cutting flips was easier than cutting time.

| Bits | Star flips | Direct | Shortest | Shortest after basis change | ANF shortest vs star | Table shortest after basis change vs table star |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 352 | 256 | 204 | 198 | 1.020x | 1.070x |
| 11 | 448 | 352 | 300 | 254 | 1.042x | 1.038x |
| 17 | 1472 | 1168 | 1010 | 776 | 1.010x | 1.016x |

Flips count shift writes over all active low inputs, excluding the common
matrix pairs, output and boundary conversions. The ANF column holds the
basis fixed. Its 17-bit interval spans unity. With the same table evaluator,
changing the basis on top of shortest tours gave 0.959x, 1.012x and 1.015x.
Charging both boundary shears for each step brought the combined route and
basis ratios versus table star to 1.043x, 0.848x and 0.917x.

**Read-only space buys a separate speedup.** The 17-bit table and optimized
route took 442.81 ns on active inputs, 3.150x versus the original guest body.
The same table evaluator with the original star already gave 3.089x. On the
inactive path the table star gave 25.67x. Both change the evaluation method.
Counting either as a geometry-only gain would be misleading.

The reference generation took 8.64 s, all plans together 1.52 s and the main
build 2.57 s. The 17-bit basis search for the route took 0.45 s alone.
The grouped layout needs no basis search. Setup is excluded from call times.

## What changed

A dirty register has s independent unknown bits. The test keeps s cells of
32 bits each, s active binary degrees of freedom, the same low-input width
and the same five or six readouts. It does not claim a reduction in host
registers, stack, code bytes or execution time on a VM.

1. **Basis.** For an invertible binary map T, transform each shift to
   T A_j and each readout to f_j composed with the inverse of T. Over every
   input r the output XOR is independent of r. Thus a new implementation can
   accept arbitrary r directly and restore r. Its individual readouts then
   correspond to the old ones on inverse(T) r. Suffix `_io` charges entry
   and inverse exit shears, matching the original readouts by slot. Each shear
   uses two indices below s. The historical mask 3 adds bit 8 to bits 0 and 1.
   The ANF search greedily reduces total squarefree monomials with seeded
   perturbations, using 16 starts for 10 and 11 bits and two for 17 bits.
   It found 94 -> 90, 802 -> 792 and 16,506 -> 16,506. The last has no
   distinct terms arm. No global optimality is claimed.
2. **Route.** The star returns to the origin after each readout. The direct
   tour connects each address to the next in slot order and closes once.
   Short enumerates every visiting order for each low input and chooses the
   shortest closed tour by Hamming distance. Geom also hillclimbs a common
   basis by steepest single shear. Each move is a reversible MSB flip.
   Readout XOR permits reordering. All five 17-bit active forward/inverse
   matrix pairs remain, applied together at the visited points in the routed
   code. The visits and intermediate tape histories can differ.
3. **Layout.** In the original, bit i lives at the top of cell i. In the
   grouped layout the s phase bits occupy positions 0 through s-1 of the
   first word. The displaced bits occupy the original top positions. This is
   an invertible permutation of the same 32s bits. Only s positions participate
   during native computation. Both use the same extracted guest body, including
   the original polynomial lists, shifts, active matrix pairs and inverses.
   Only the two phase access helpers change. Each layout begins with identically
   copied data in its own format. The separate adapter trial includes both
   in-place permutations around one call. That codec touches additional
   physical positions in the same words. It is outside the strict s-position
   comparison and uses no additional borrowed cell.

## How to read the data

`base` and `plane` use the polynomial guest in the two physical layouts.
`mask3` and `terms` keep the original layout. The `walk_*` group uses the
same polynomial lists and one interpreter for all three routes. Unprefixed
`star`, `direct`, `short`, `geom`, `gstar` use that route format with packed
read-only truth tables of 640, 1,280 and 98,304 bytes per basis respectively.
`gstar` keeps the original star route in the basis selected for short tours.
One readout in the table version is a bit lookup. A route has one byte per
flip or nonzero-slot visit plus a length per input, stored with fixed padding
in the benchmark. Neither table is extra dirty workspace. The 17-bit ANF
uses 66,024 bytes of mask data. The tables grow exponentially with width.

The 10-bit case uses Ten.lean with the 11-bit body resized to 10. The
11-bit case uses the active B4* computation. Both target AND4. The 17-bit
case is B5*** with all 12 upper bits set for the active arm, targeting AND5
on the low bits. Otherwise all six readouts use unshifted r, producing zero.
The high and low input bits are separate from the dirty register.
These are individual arithmetic kernels, excluding recursive workloads,
transport, boot, VM instruction translation and digesting.

## Verification and timing

The pinned guest C source supplies the arithmetic between the phase helpers
and the recursive tree. The pinned solver template regenerates the two guest
ANFs. An independent subset transform builds the reference truth tables.
For every register and slot, the transformed truth value at T r equals the
original at r. The inverse returns r. Every shift and route is checked by
input, including closure and exactly one visit per slot. Omitting f0 breaks
240, 960 and 64,736 full-input states respectively. Mismatching coordinates
on f0 disagrees on 128, 544 and 32,544 register values.

The native preflight compares the expected output word, guard words and every
cell against the original over 16,384, 32,768 and 4,194,304 active pairs per
distinct arm. The inactive preflight visits every inactive input and every
register once or more in paired samples. This is not their Cartesian product.
Arbitrary lower bits and output words are seeded samples. The timed paths
also verify all results after every pass, outside the timer.

The recorded run used GCC 15.2 with -O3 -march=native on logical CPU 7 of
a Ryzen 9 5900X. Two warmups precede 31 passes with random arm order and
identical shuffled cases per arm. The smaller widths cover every active pair
in every pass. At 17 bits each pass covers every register and samples one
balanced low input per register in the active arm. The inactive pass covers
all 131,040 inactive inputs plus 32 repeats. Only the active arm bears
the matrix work. Time uses a steady clock around the full batch. No passes
were trimmed. Two development runs overlapped on CPU 2 and are excluded.
Other host work and frequency variation are possible.

[Results](results.json) give median nanoseconds, interquartile ranges, the
actual shear lists and offline setup times. Each vs_ field gives the median
paired control time divided by variant time and the lower and upper bounds
of a 95% percentile interval from 4,000 pass resamples. The intervals describe
this run only. Adjacent passes may correlate and many comparisons were made.
[Main samples](samples.txt) and [adapter samples](adapter.txt) contain width,
inactive flag, pass, arm, calls and elapsed nanoseconds in execution order.
The adapter is compiled separately. Compare it with its own control.

## Replay

From this directory, with an allocated disk-backed Lab scratch payload and
the repository Python, run the following. Omit the CPU argument if CPU 7 is
unavailable. Every build and generated timing file goes into a fresh child
directory of the supplied payload.

```sh
nice -n 8 python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

The local dispatcher used opencode-go/deepseek-v4.1-flash for text-only
design, implementation advice and independent review. Every helper_count was
zero. Exploration worker_ref values were 2c9e1f304b7866410dde,
38ef8e067c65f63c5197 and 49691240f86d6c6bca61. Work used 8300335d863dc58f03b5,
2ffde48aa4d3651e7325 and 68081b02fde910e55b8e. Review used 603151d25daacd6774ef,
93cef2b999218586e709 and ff7d48ce6bfee2bcfd77. The coordinator implemented
and ran all tests. Two suggestions needed correction. A common basis needs
conversion for matched per-slot traces only. In the inactive branch the
upper test controls shifts even when the low bits are incomplete.

## Next step

Measure a sequence of calls with phase bits kept together across operations.
Compare total latency including layout boundaries on the intended QEMU path
before changing the guest interface.

carrier: catalytic_tape
geometry: the same s binary phase bits in two layouts, plus basis and route controls
tape-native loop: shift live phase bits, read, close the route and verify all words
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none
