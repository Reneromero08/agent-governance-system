# Keeping phase bits together across a chain in QEMU

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, chained fixed-width phase operations under QEMU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite AND kernels and two reversible tape layouts
Date: 2026-12-16

[Bits as dimensions and the hypercube table](../BITS_AS_DIMENSIONS.md)

Research-Gate: diagnostic historical QEMU layout comparison within the same kernel

The experiment code and measurement files linked below are local to the Lab checkout.

**Keep the grouped layout across calls for the 10- and 11-bit kernels.**
At 256 calls, a single conversion pair made the sequence 2.45x and 1.30x
as fast as the original layout. Against grouping on every call the ratios
were 1.36x and 1.07x. The 17-bit active path improved over the original,
but the additional benefit from sharing conversions was close to noise.

## Measured ratios

Each row uses the same 256 dependent operations. The length specifies how
often a sequence boundary occurs. Values above one favor the grouped version.

| Dirty bits and branch | 1 | 8 | 64 | 256 | Range of five boot medians at 256 |
|---|---:|---:|---:|---:|---:|
| 10 | 1.632 | 2.285 | 2.425 | 2.450 | 2.337-2.511 |
| 11 | 1.176 | 1.272 | 1.284 | 1.295 | 1.266-1.302 |
| 17 active | 1.076 | 1.072 | 1.087 | 1.065 | 1.061-1.092 |
| 17 half active | 1.048 | 1.051 | 1.046 | 1.041 | 1.027-1.063 |
| 17 inactive | 1.005 | 1.019 | 1.031 | 1.020 | 1.013-1.035 |

Above, the numerator is the original Q32 implementation. The denominator
includes grouping and ungrouping once per sequence. The breakdown below
holds the length at 256. Each comparison uses matched timings.

| Case | Original / already grouped | Original / group each call | Each / once | Original / duplicate |
|---|---:|---:|---:|---:|
| 10 | 2.456 | 1.809 | 1.359 | 1.001 |
| 11 | 1.301 | 1.202 | 1.071 | 1.001 |
| 17 active | 1.083 | 1.072 | 1.011 | 1.005 |
| 17 half active | 1.034 | 1.043 | 1.006 | 1.001 |
| 17 inactive | 1.017 | 1.005 | 1.009 | 0.994 |

The once and each paths have different loop placement even at length one.
For 10 bits, once / each timing at that length differs by about 10% despite
equal numbers of conversions. These measurements include control flow and
translation effects. They cannot isolate the price of one transposition.
The extra advantage of once over each at 17 active bits ranged from 0.9995x
to 1.031x. Treat small changes cautiously. Under uniform 17-bit inputs
only one in 4096 activates the full shift and matrix path. The half-active
case deliberately alternates branches. It is not a deployment average.

## Implementation and dirty-state accounting

[sequence.h](sequence.h) supplies the guest operation loop. It accepts a
slice of s volatile words, width 10, 11 or 17, a vector of inputs, length
and the existing output accumulator. Each input's low bit is XORed with the
preceding output bit. The same accumulator continues across boundaries.
All arms use the original shifts and polynomial lists, including all five
matrix/inverse pairs on 17-bit active inputs. Ten uses the Ten.lean witness
with the four-input routine resized to ten. No per-state readout table was
added. [run.py](run.py) extracts the pinned guest functions and regenerates
their data from the [host calibration](../geometry_speed/run.py).

- CELLS and DUPLICATE use the top bit of each of s words.
- NATIVE takes an already grouped slice. Only the low s bits of the existing
  first word participate. The harness arranges and decodes that fixture
  outside the timer. This is the strict s-physical-position comparison.
- ONCE swaps bit i of word zero with the top bit of word i at entry and
  swaps back at exit. EACH does that around every operation. Both conversions
  count toward elapsed time. The s pairs are disjoint even at width 17.
  The displaced payload stays in the same words. Neither mode borrows
  another bit or word for storage. The codec touches 2s physical positions
  during conversion. Use NATIVE if even temporary movement of the original
  low-bit metadata is disallowed and the caller can supply the new layout.

The single live slice always occupies the same s words of the 4 KiB tape.
The harness has ordinary clean variables, input data, reference answers,
stack and measurement buffers. These are separate from the borrowed state.
No bound on total CPU registers or clean workspace follows.

## Evidence and checks

Five fresh freestanding boots of QEMU 10.2.1 used the pinned Lab serial-only
Multiboot test profile, GCC 15.2, -m32 -O2, reduced CPU and I/O priority,
and host CPU 7. The test image separates its writable and executable load
segments. The installed guest and permanent VM configuration are unchanged.

One warmup and seven measured passes per boot shuffle workload, length and
arm order. Each timing surrounds 256 operations using LFENCE/RDTSC in the
guest, excluding setup, checking and serial output. These are relative
guest timer readings under emulation. Scheduling and translation affect them.
The median empty timer interval in a separate boot was 37 ticks versus a
smallest timed batch of 374,699. The first empty sample was 14,541 ticks.
No time was subtracted and no measured pass was dropped.

Each reported speedup is the median across five within-boot medians of
paired ratios. [Results](results.json) also give pooled interquartile ranges,
all boot medians and a sensitivity check discarding the first measured pass.
This last check gives 2.449x, 1.293x and 1.076x on the three active paths at
length 256. A separate one-pass development pilot is excluded.

- 896,000 timed calls completed. The final output word, whole slice and
  original 1,024-word tape were checked after each timed batch.
- Each timed batch had an untimed checked replay immediately before it.
  Including warmups, 1,024,000 prefixes matched the expected output and
  every word in the borrowed slice. Timed calls themselves have no prefix
  instrumentation. Coverage is sampled, not exhaustive.
- Every width passed all 32s one-hot permutation and inverse tests. Skipping
  the last active shift restoration caused both direct comparison and SHA-256
  to fail. The guest undid that test shift before proceeding.
- [Control firmware](control.c) injected two cancelling output errors in a
  real 256-operation chain. The final answer and tape matched, while 128
  intermediate outputs disagreed as expected.
- The host regenerated the inputs, feedback, expected prefix signatures,
  order and tape digest independently. The guest signature covers the reference
  path. Correctness of the live path is checked by direct comparison.
  All boots returned the original tape SHA-256
  `f622d4a276979d3a44d20350dfd199f8dbbba38c0d560ffd7ce16b490be05891`.

[Environment](environment.json) records the exact profile, source and build
digests and serial hashes. The null kernel placeholder is filled with the
generated ELF path. Boot 0 is the timer and cancellation control. Boots 1
through 5 are the unmodified timing logs. Each PAIR line records case index,
pass, length, offset, initial and final accumulator, reference signature and
five pairs of arm index and elapsed ticks in execution order. Case and arm
indices start at zero in the order given by CASES and NAMES in run.py.

## Replay

Use repository Python from this folder. The first command verifies the saved
logs without starting QEMU. The second builds the freestanding test in a
fresh child of managed disk scratch and repeats the six boots. Omit the CPU
selection if CPU 7 is unavailable. Timing ratios will vary.

```sh
python -B -W error run.py --verify
nice -n 5 python -B -W error run.py --scratch "$AGS_LAB_SCRATCH" --cpu 7
```

The delegate dispatcher ran opencode-go/deepseek-v4.1-flash for text-only
review. Every helper_count was zero. Exploration worker_ref values were
ca4446cdc6fb3c3c910f, d388ee0e79cb9e341310 and 2fbe763c8fee1379eea5.
Work used c2c0b536ad13af0e182b, 495641edc7600832948d and 87953e4b95ed121480ab.
Fresh review used f756c5a4b31d56275de4, bbbfa48fe7a8009690ea and
e0b4e702492b1c681ff7. Review corrected an assumption that every swap took
place in one word and prompted the separate timer and live cancellation
controls. The coordinator alone built and ran the guest.

## Next step

Measure sequences drawn from the actual caller's input distribution before
adopting a default layout for the 17-bit path.

carrier: catalytic_tape
geometry: s binary phases in s words with reversible boundary transpositions
tape-native loop: shift, evaluate, restore each step, then restore the external layout
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none
