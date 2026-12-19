# The 17-bit guest spends most of its time evaluating six polynomials

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs
Date: 2026-12-16

**The earlier layout optimization left 16,506 monomial tests per call.**
The smaller kernels have 94 and 802 terms. The 17-bit guest still scans
all six lists even when the upper input bits disable all shifts. It also
performs ten binary matrix transforms on the active path. Packing phase
bits saves tape work, but neither of those arithmetic loops gets smaller.

In this QEMU experiment, substituting exact readout tables alone brought
active time down from 145,728 to 3,693 median guest ticks per operation.
That is a 97.5% reduction in elapsed ticks under this substitution, not a
profiler estimate of individual instruction costs. Replacing only matrix
arithmetic was slower. Once readouts were cheap, matrix work mattered.

## Two choices with the same 17 dirty bits

Ratios below use the previous grouped ANF kernel timed in the same boot
and include both layout conversions around 256 dependent operations.

| Standalone plan | Active | Half active | Inactive | Read-only bytes | Code bytes |
|---|---:|---:|---:|---:|---:|
| 0 Prior grouped | 1.00x | 1.00x | 1.00x | 66,884 | 880 |
| 1 Compact | 63.88x | 76.93x | 102.18x | 61,568 | 864 |
| 2 Direct | 292.28x | 433.19x | 965.02x | 129,664 | 1,232 |

The case with half of the calls active alternates branches. Only one in 4096
uniform 17-bit inputs is active. Inactive calls still compute all six reads.
The active compact ratios ranged from 58.86x to 76.81x over the five
confirmation boot medians. The direct range was 289.84x to 295.39x.
The compact cost varies with the number of set bits in the dirty state.

**Independent host clock.** Nine further launches timed the entire QEMU
process, from startup through serial receipt and exit. Each ran the same
65,536 active operations on 256 varying tape slices and input chains. The
median of three launches per standalone object was 3.2559 s for the prior,
0.1429 s for compact and 0.1154 s for direct. The corresponding ratios are
22.78x and 28.21x. They include startup, test preparation and checking.
They exclude compilation. They corroborate a large gain under emulation
without relying on guest timestamps. They are specific to this batch size.

**Recommendation.** Use compact when the existing data budget matters and
direct when another 62,780 read-only bytes are affordable. These are
experimental guest objects. No installed kernel or VM was changed.

## What the hillclimb changed

| Candidate on active inputs | Paired speed vs prior | Median guest ticks per call |
|---|---:|---:|
| Prior grouped | 1.00x | 145,728 |
| Matrix tables alone | 0.88x | 166,037 |
| Direct readouts alone | 39.48x | 3,693 |
| Readouts and 6+6+5 matrix tables | 122.52x | 1,189 |
| Also tabulate input shifts | 218.95x | 667 |
| Use 9+8 matrix tables | 234.57x | 622 |
| Also unroll the five visits | 292.28x | 497 |

The same unrolling with the smaller matrix tables regressed to 196.09x.
The compact search tried 7, 8 and 9 low coordinates with the smaller
matrix tables, giving 37.57x, 52.48x and 63.88x. Unrolling the last gave
59.98x. The search is finite and does not establish a global optimum.
The new gains change evaluation as well as layout. The previous
[geometry-only experiment](../geometry_sequence/REPORT.md) remains separate.

### Why compact works

Write the register as high and low coordinates (H,L). Each ANF monomial
tests that its high mask h is contained in H and its low mask is contained
in L. Group terms by h. For each slot j, evaluate the polynomial of low
terms for that h into a small bit table g. Then

```
f_j(H,L) = XOR over h subset of H of g[j,h](L)
```

The all-zero high mask participates. Identical low polynomials share a
table across all slots. For nine low coordinates there are 804 distinct
64-byte tables and 1,536 two-byte indices. This uses 54,528 bytes.
The 6+6+5 matrix tables add 6,400 bytes, and the shifts add 640.
The direct version uses six independent full tables of 16,384 bytes,
30,720 bytes for ten 9+8 matrix tables and the same 640 bytes of shifts.

Each linear map XORs contributions from disjoint input chunks. Every
forward and inverse acts separately on volatile tape at each active
visit. The original phase shift is applied and undone. Each readout
still depends on its actual live register. The tables hold no answers
indexed by the caller's AND input. No memoization across calls is used.

### Storage and interface

[kernel.c](kernel.c) exports b5_chain with a pointer to 17 live words,
a disjoint vector of 17-bit inputs, length, output accumulator and layout
flag. Pass zero for the original word layout. A nonzero flag requires
the grouped layout already on entry. The output high bit feeds the next
input. The same words are returned unchanged.

- The live register always has 17 active binary coordinates. The codec
  trades the 17 top bits with 17 low positions in the first word, moving
  existing payload in place. It touches 34 physical positions across the
  boundary. It borrows no new state. The native grouped control touches
  only the 17 grouped positions and gave 295.48x versus native prior.
- A separate original-layout control keeps the top bits at their original
  addresses throughout. Accelerating the six reads, matrices and shifts
  there gave 16.53x against the original ungrouped kernel on active calls.
- All three standalone objects have zero .data and .bss bytes. The table
  reports measured .rodata and .text, excluding unwind and object metadata.
  Ordinary stack, clean CPU registers and caller input remain. The benchmark
  image contains all alternatives. The separate verifier owns its own
  reference array. Neither represents the footprint of a single kernel.

## Verification

The fixed Lab profile ran freestanding x86 Multiboot in QEMU 10.2.1,
GCC 15.2 -m32 -O2 on host CPU 7, reduced CPU and I/O priority. The
[environment](environment.json) records source hashes, object sizes,
serial hashes, guest hashes, loaded segment digests and complete process
times. The null kernel slot in the recorded profile receives the built ELF.

- [Boot 0](boot-0.txt) independently transformed the ANF coefficients in
  the guest. It compared all four representations at all 786,432
  slot/register pairs. Both matrix decompositions agreed with direct
  parity and both inverse orders over 1,310,720 matrix/register pairs.
  All 160 shifts agreed. Deliberately changing address bit zero disagreed
  in 372,912 cases. The inherited one-hot and missing-restore controls ran.
- Boots 1-3 screened candidates. Boots 4-8 confirmed the selected compact
  and direct choices on new seeds, retaining all controls. Each boot included
  one warmup and seven measured passes in shuffled case and arm order.
  Each timing covered 256 dependent operations. The matching untimed replay
  checked every output prefix and the whole borrowed slice. The timed
  run checked the final word and restored tape outside the interval. All
  884,736 checked prefixes across the eight boots passed. Coverage of full
  chains is sampled. Intermediate transformations were verified individually.
- Speedups are medians of five boot medians of within-pass time ratios.
  No measured pass was removed. [Results](results.json) include per-boot
  values, pooled interquartile ranges and separate screening results.
  Guest ticks use LFENCE/RDTSC under emulation. They are sensitive to
  translation, cache state and scheduling. Empty timer medians were 37
  ticks and the smallest timed batch was 36,519. Active duplicate controls
  gave ratios near 1.001 for both the prior and the direct path.
- Boots 12-20 used the host clock with a rotated order of the three objects.
  All nine returned the same chain checksum. Every boot restored the 4 KiB
  tape to SHA-256
  `f622d4a276979d3a44d20350dfd199f8dbbba38c0d560ffd7ce16b490be05891`.
  A fresh build reproduced all three standalone objects, generated headers
  and all 18 loaded guest images. The ELF string table can vary with the
  assembler's temporary filename. The loaded digest covers the entry point,
  load headers and their file bytes. The verifier rejected seven altered
  records in additional checks.

Each PAIR row contains case (2 active, 3 mixed, 4 inactive), pass, tape
offset, initial and final accumulator, reference checksum, then arm index
and ticks in execution order. ARMS in [run.py](run.py) defines the indices.
The host reconstructs all inputs, arm order, reference signatures and tape
digest. Whole-process times are recorded at execution and summarized from
the saved metadata.

## Replay

Use repository Python from this directory. The first command checks the
saved evidence offline. The second emits three standalone objects under
managed scratch. The third repeats the QEMU runs. CPU selection is optional.

```sh
python -B -W error run.py --verify
python -B -W error run.py --build-only --scratch "$AGS_LAB_SCRATCH"
nice -n 5 python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

The delegate dispatcher ran opencode-go/deepseek-v4.1-flash for text review.
All helper_count values were zero. Exploration worker_ref values were
a906039b8e119b015b51, e6ca05d187e1ddafee89 and bdfbbb6b0627c9a3988f.
Work used ff3d0470f11fbc3f1a0b, ef028d37f3e653ef61c4 and b8bb0c53086017c55ae9.
Review used c4719a68e33006450875, f06e79074b08df4beab3 and 5d8265977e38ef872570.
The coordinator alone ran QEMU. Corrections included testing monomials
by containment, reserving parity for linear maps, and accounting for all
ten matrices, every slot and the actual compiled table sizes.

## Next step

Measure these objects inside the intended recursive caller, including
its instruction and table working set, before choosing a deployment plan.

carrier: catalytic_tape
geometry: 17 live phase coordinates with fixed readout representations
tape-native loop: mix, invert, shift, evaluate the live register and restore
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none


<!-- Board review · 2026-12-19 -->
Research-Gate: diagnostic QEMU timings for these table sizes and readout implementations only
