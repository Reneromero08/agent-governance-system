# Spending the remaining B5 table budget

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, faster fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
Date: 2026-12-16

**The winning fixed evaluator ran 1.285x as fast on inactive trees and
1.412x as fast on dense trees.** It uses 17 dirty bits and 56,064 bytes
of read-only data. The extra direct lookup contributed about 8% over the
same optimized design without it. The rest of the improvement came from
the smaller factorizations and changes to the update path.

## Fresh QEMU comparison

Each row uses the same 12 seeds and recursive inputs. Ticks are median
guest ticks per parent. The final column includes the entire launch,
setup, warmups, serial output, result checks and exit.

| Build | Data bytes | Inactive | Dense | Median seconds per boot |
|---|---:|---:|---:|---:|
| Previous fixed (base) | 46,976 | 465.5 | 746.1 | 0.50004 |
| Three factorizations (three6) | 45,824 | 386.2 | 571.8 | 0.44879 |
| Same with 10,240 bytes of unused padding (pad) | 56,064 | 386.3 | 573.8 | 0.44583 |
| Three factorizations and direct slot 5 (three5) | 56,064 | 360.6 | 529.1 | 0.44477 |

| Winner compared with | Inactive paired gain | Dense paired gain |
|---|---:|---:|
| Previous fixed | 1.2846x | 1.4122x |
| No direct slot | 1.0806x | 1.0837x |
| Equal-size padded control | 1.0796x | 1.0861x |

The winner beat each control on all 12 seed medians and all 90 density
cell medians in each workload. Against previous fixed, seed gains ranged
from 1.245x to 1.387x inactive and 1.353x to 1.515x dense. The ratio of
median launch times was 1.124x. The additional table made little difference
to complete launch times relative to the padded control.

| Starting register grouping | Inactive max/min | Dense max/min |
|---|---:|---:|
| High eight bits by weight | 1.0048 | 1.0043 |
| Low nine bits by weight | 1.0066 | 1.0039 |
| Total weight | 1.0136 | 1.0070 |
| All 90 weight pairs | 1.0348 | 1.0270 |

The previous fixed build had grid spans of 1.0289 and 1.0167 on the same
inputs. The winner traded a small increase in measured spread for lower
times in every cell. The readout work is independent of register weight.
Table addresses still vary with the register, and elapsed time can vary.

## How the bytes were used

Each readout is a Boolean matrix with one row per high part and one
column per low part. [The generator](run.py) eliminates rows over GF(2).
For each row it stores the coordinates in a basis. For each column it
stores that column of the basis. Their dot product recovers the bit.

| Slot | High + low bits | Representation | Bytes |
|---|---|---|---:|
| 0 and 4 | 8 + 9 | Previous three word pairs including shared indicators | 15,360 |
| 1 | 8 + 9 | Rank 52, two pairs | 6,144 |
| 2 | 9 + 8 | Rank 63, two pairs | 6,144 |
| 3 | 10 + 7 | Rank 63, two pairs | 9,216 |
| 5 | 17 | Packed direct truth table | 16,384 |
| Four remaining matrix transforms | 6 + 6 + 5 | Three loads per transform | 2,560 |
| Two remaining shifts | 5 | One load per shift | 256 |
| **Total** | | | **56,064** |

Slot 5 replaces 6,144 bytes, so its net cost is 16,384 - 6,144 = 10,240
bytes. Starting from 46,976 bytes, the first six matrix transforms save
3,840 bytes, three simple shifts save 384, and slot 3 costs 3,072 more.
The combined increase is **9,088 of 14,592 bytes**, leaving 5,504 bytes
under the static data cap. The build has 1,611 bytes of code and zero
writable globals. Its linked timed image has 59,695 bytes in read-only
load segments including code. Rounding the full span through alignment
gaps to occupied 4 KiB pages gives 61,440 bytes. That stricter count
leaves only 128 bytes before the next page would exceed the budget.

[The step](step.h) reads all six slots and takes parity once. Each active
visit applies a forward transform, its inverse, a shift, the readout and
the return shift. The first three pairs are identity, a swap of two
five-bit fields, and opposite rotations of the low 15 bits. Every update
still writes the volatile tape word, preserving its upper bits. The pinned
[recursive tree](../geometry_tree/tree.c) borrows the same packed register
at every parent after both children return. The boundary permutation
exchanges existing positions in the same 17 words. Ordinary stack, input
leaves and harness memory are separate from the loan.

## Selection and checks

1. Three exploratory rounds used 108 QEMU launches on seeds 13 through 21.
   They compared branch splitting, wider matrix tables, all six choices of
   direct slot, rank factors, and simple shifts. The final round's lowest
   median for both workloads was three5. Its settings were fixed before
   running validation.
2. Twelve new seeds (22 through 33) each ran all four arms in a balanced
   order. Each used the pinned [benchmark](../geometry_fixed/bench.c) and
   two full depth-10 trees. The inactive tree has zero active parents and
   the dense one has 512 of 1,023. Each boot warmed the grid once and
   measured three shuffled passes with a matching untimed traversal before
   every timing. The timer includes both boundary permutations and all
   recursive work. Every traversal checks 6,138 readouts and compares
   all 1,024 tape words on return. All 25,920 measured validation roots
   matched independent level reduction. No samples were removed.
3. Each seed gain is the median of 270 matched control/winner ratios for
   that workload. Reported gains are the medians across seeds. Each grid
   cell contributes 36 timings per arm. Before validation, the required
   paired gains were above 1.05x versus base and above 1x versus each
   other control. The permitted spans were 1.05 for high, low and total
   weight medians and 1.10 across cells. Both workloads passed.
4. Four separate boots covered exhaustive truth streams and instrumented
   traversals for three5 and three6. All 786,432 bits per build matched
   direct enumeration of the six original polynomials. Each observer
   checked 6,138 addresses and 10,240 ordered updates, the unchanged
   surrounding bits and final tape SHA-256. The truth and observer builds
   omit optional page alignment and the observer uses size optimization.
   The winning observer's read-only load was 61,346 bytes.
5. [One further boot](sweep.c) linked the winning timed object unchanged.
   For each of 131,072 starting registers it ran one inactive and two
   active single-parent cases, checking the return and the full slice
   each time. All 393,216 passed. Rebuilding compares all 1,611 linked
   kernel bytes and 56,064 constant bytes to each of the twelve winning
   timing images. The timed step disassembly has 20 active tape stores.
   Intermediate write checks come from the separate observer.

These are calibration results on this QEMU 10.2.1 and GCC 15.2.0 build
on CPU 7. Boot order was balanced. The experiments do not isolate all
code layout effects, measure cold-cache latency or imply a general gain
from catalytic restoration. The sweep covers every register with selected
operands. Other operand distributions and recursion depths remain open.

## Reproduction

Run in this directory with the Lab Python environment. The first command
validates saved logs. The second regenerates the polynomial reference and
rebuilds all 161 guest images offline. The third emits the winning
`tree-fixed.o` with the [existing ABI](../geometry_tree/tree.h). The last
reruns the complete reduced-priority QEMU experiment in managed disk scratch.

```sh
python -B -W error run.py --verify
python -B -W error run.py --rebuild-check --scratch "$AGS_LAB_SCRATCH"
python -B -W error run.py --build-only --scratch "$AGS_LAB_SCRATCH"
python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

[Results](results.json) include the individual gains and grid medians
at index 10 times high weight plus low weight. [Environment](environment.json)
records the profile, order, compiler and digests. Serial logs are retained
for [pilot](pilot.txt), [refinement](refine.txt), [tuning](tune.txt) and
[validation](held.txt). Results SHA-256 is
`701c8f301c288ed87b743623d0e5d33a6eb425968f04295f4350604bb80c6dc0`.

## Review

The delegate dispatcher used `opencode-go/deepseek-v4.1-flash` throughout.
Each worker had helper_count 0.

| Stage | worker_ref |
|---|---|
| Explore | 73ce56184b7e62fbe3d0, 2f177c9f53895ffbc913, ba8ba8c3fbbf6ad1f7d5 |
| Work | 5c025aab11f048b4722b, 2b9798336e3e317c1f8f, d2403cf81a6424560c69 |
| Review | 767e85f1feab1acc972a, 33b26a8d21fdccc88001, 94646308613c22d30b28 |

The coordinating agent implemented and ran the checks. The initial worker
sketch omitted two writes per visit and reused a rotation for its inverse.
The implementation follows all four updates and the checked matrix rows.
Review prompted explicit replacement accounting and linked byte comparison.
The earlier pilot's table expression is preserved for binary replay.
This is a local, uncommitted experimental sibling of the previous fixed build.

## Next step

Measure whether rank splitting still wins for other tree depths and input
distributions using the same byte cap and fresh pairs.

carrier: catalytic_tape
geometry: one 17-bit loan with independent coordinate splits per readout
tape-native loop: evaluate children, borrow, transform, read, restore and verify
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none


<!-- Board review · 2026-12-19 -->
Research-Gate: diagnostic warm recursive timings only, not whole-launch performance
