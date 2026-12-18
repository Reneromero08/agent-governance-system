# Recursive B5 against direct evaluation

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
Date: 2026-12-16

[Bits as dimensions and the hypercube table](../BITS_AS_DIMENSIONS.md)

Research-Gate: diagnostic historical direct comparison that stopped B5 tuning

The experiment code and measurement files linked below are local to the Lab checkout.

**STOP_LOCAL_TUNING.** On both cohorts the direct recursive program won
every timing block at each depth in both families. Its compiled recursive
frame is also smaller. Per-slot geometry helps within B5. It did not deliver
an advantage over direct computation on this workload.

## Decision rule for this lane

Use [run.py](run.py) as the entry point for subsequent recursive B5 comparisons.
It checks [the workload](contract.py) and [the controls](admission.py), then
requires all four QEMU intervention boots to pass before timing. Replay checks
the same conditions. A missing stratum, dead level, altered receipt or failed
restoration invalidates the comparison. All validation seeds are retained.

An internal improvement requires at least 1.05x median speed in every stratum
and wins in at least six of eight blocks each. The external decision separately
compares each catalytic arm with direct recursion. A consistent direct win and
no smaller recursive frame yields STOP_LOCAL_TUNING. A faster arm or smaller
frame triggers review of the tradeoff. Neither earns an automatic research
claim. Do not spend another round on local table layout after a stop. Reopen
with a specific prediction about external speed or space, fresh inputs and
the same direct control. This rule operates inside this experiment. Older
standalone benchmarks remain runnable as historical calibrations.

[Regression tests](test_gate.py) reproduce the retired fixture's 22 surviving
roots out of 24, reject corrupted clamps and traces, and show that even a
synthetic 100x internal win cannot overturn a direct loss. They also construct
one witness for the necessity of each of the 17 predicate bits in each family.

## What the two cohorts measured

Values are median guest ticks per internal node in the confirmation cohort
(seeds 97 through 128). The last two columns are medians of paired block
ratios. The first cohort used seeds 65 through 96.

| Family | Depth | Direct | Uniform | Split | Table | Uniform / split | Table / direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cover | 6 | 141.0 | 610.7 | 572.3 | 517.6 | 1.068 | 3.671 |
| Cover | 9 | 140.7 | 601.0 | 558.9 | 508.6 | 1.072 | 3.601 |
| Cover | 11 | 140.6 | 602.5 | 560.9 | 511.2 | 1.073 | 3.614 |
| Runs | 6 | 134.3 | 645.7 | 605.6 | 555.6 | 1.063 | 4.114 |
| Runs | 9 | 134.0 | 631.0 | 591.3 | 542.0 | 1.067 | 4.042 |
| Runs | 11 | 133.8 | 635.3 | 594.7 | 546.2 | 1.064 | 4.072 |

The first cohort gave 1.079-1.096x for split versus uniform and 3.606-4.088x
for direct versus table. Across both, the 96 paired block medians ranged
from 1.049 to 1.124 and 3.421 to 4.676 respectively. All favored the same
arm within each comparison. Median whole-launch times for direct and table
were 0.17548 and 0.233805 seconds in the first cohort, 0.177727 and
0.235764 seconds in the second. Launch time includes warmups, serial I/O
and validation.

| Timed kernel | Data bytes | Code bytes | Recursive frame bytes | Dirty bits |
|---|---:|---:|---:|---:|
| Direct inline predicate | 0 | 289 | 48 | 0 |
| Uniform 8+9 factors | 42,752 | 1,921 | 64 | 17 |
| Per-slot factors | 45,824 | 1,745 | 64 | 17 |
| Per-slot and direct slot 5 | 56,064 | 1,697 | 64 | 17 |

The split uses rank 52, 63 and 63 factors on slots 1, 2 and 3. The cost is
3,072 extra bytes over uniform. The final arm replaces one factored slot
with a packed truth table for another 10,240 bytes. The largest read-only
guest span including code and page padding is 61,440 bytes. GCC stack usage
and disassembly show 48 or 64 bytes per recursive descent (528 or 704 across
11 descents). These are frame costs, not complete peak clean memory. Wrappers,
step temporaries, input arrays and the common guest harness are additional.
The direct arm has no dependency on the dirty tape or readout tables.
Every timed arm has zero writable kernel globals. Catalytic kernels include
both boundary transpositions and share one 17-bit register over the traversal.

## New workload and causal evidence

Let R(x,k) rotate a 17-bit word left by k, and M = 131071. At every parent,
a and b are the left and right outputs. Uniformity here refers to the
coordinate split. The inputs are deterministic xorshift draws masked to
17 bits with no planted hits. Both families use the same leaves per seed
and height. Each [parent](tree.c) computes one of these arguments.

- Cover uses a OR b OR R(a,5) OR R(b,9).
- Runs sets z = a XOR R(b,11) and ORs z with its rotations by 1, 2 and 3.

Direct tests whether the argument equals M. B5 computes that same bit using
six phase readouts. The parent XORs R(a XOR ((a << 5) AND M),3), R(b,7)
and the constant 0x12d6b when the gate is true. Everything except this
predicate's contribution is linear over GF(2). Suppressing the predicate
removes the only nonlinear part. No input projection, padding or synthetic
timing floor is applied to the direct comparison.

Two exploratory designs were discarded before performance measurement.
Plain unequal rotations lost more than 2% of flips on the development
trees. A common rotation could retain only a single parity of the gate
bits at each level. The final left shear breaks that symmetry. The original
admission criteria require both gate values at each level, changes on at
least 4/32 trees for each clamp, 98% single-flip visibility per level, some
change to a later gate at every nonroot level, at least five distinct root
effects on average for levels of 16 or more nodes and 75% sensitivity to
whole-tree suppression.

The first run passed. Review added an independent bit-coordinate calculation,
negative controls, and strict per-tree checks of whole-tree suppression and
zero versus one at every level. Both cohorts pass those stronger checks.
The second ran them before timing on disjoint seeds. A lint correction
removed caching from the host check. The original receipt retains its
collected host digest. Both replay against the same guest source hashes.

- QEMU intervention builds forced every gate on one level to zero and then
  one. All 3,328 tree-level comparisons differed. Suppressing every gate
  changed all 384 roots. The observers also checked each B5 bit against the
  direct predicate, register restoration at each return, and a postorder
  checksum against host reduction. Each observer compared all 1,024 tape
  words after each traversal.
- Host intervention flipped every gate separately and recomputed its path.
  335,484 of 335,488 flips changed the root. Four cancellations occurred
  in the second cohort, all at depth 11 in the lowest two levels. 326,709
  flips also changed an ancestor's nonlinear decision. These counts come
  from the independent host evaluation. The guest ran the level interventions.
- Each cohort has four intervention boots plus 32 timing boots. For each
  block of four seeds, the four arms run in balanced order. There are
  three register patterns (zero, full and drawn), a warmup per pattern,
  and three timed batches of 32, 4 or 1 traversals at depths 6, 9 or 11.
  The timer uses fenced guest RDTSC. Root sums and full tape comparison
  follow each batch. Ratios pair the same seed, height, family, pattern
  and repeat within a block. No outliers are trimmed.

These fixtures are designed tests of a full-width Boolean predicate. A
cheap inline comparison is a strong conventional implementation here. The
results are specific to these inputs, x86 QEMU 10.2.1, GCC 15.2.0 and CPU 7.
They do not decide whether other recursive functions benefit from catalysis
or improve the clean-stack scaling in the unrestricted Wall 2 harness.

## Replay

[Original results](results.json) and [confirmation](cohort1/results.json)
include all level counts and paired block ratios. [First](environment.json)
and [second](cohort1/environment.json) manifests record objects, stack,
load digests, launch order and serial hashes. Run in the Lab environment.

```sh
python -B -W error test_gate.py
python -B -W error run.py --verify
python -B -W error run.py --verify --cohort 1
python -B -W error run.py --rebuild-check --scratch "$AGS_LAB_SCRATCH"
python -B -W error run.py --rebuild-check --cohort 1 --scratch "$AGS_LAB_SCRATCH"
```

For fresh QEMU boots use the header command with `--cpu 7` and
`--cohort N`. N=0 or 1 repeats the saved inputs. N=2 starts the next
disjoint seed block. New runs write receipts only in managed disk scratch.

## Review

The delegate dispatcher used `opencode-go/deepseek-v4.1-flash` for all
three stages. Each worker had helper_count 0.

| Stage | worker_ref |
|---|---|
| Explore | abc3873206cb4dc2bb35, 970690c85d32b7afbc09, b75d9efef7833987dc8c |
| Work | b9984ea922ad1e4cfd6e, 71a280d3b2e8ceb155c2, 09496d35539b52761c77 |
| Review | 853cd9b76d1067c6b901, 830e691ff5c9f3202ea6, 5b023c66ccdd1d746149 |

The coordinator ran all builds, QEMU boots, replays and the separate
[DeepSeek check](DS_CHECK.md). The review favored independent checks and
fresh inputs. Pairing was preserved instead of dividing unrelated extremes.
Local, uncommitted experiment. No installed kernel change.

## Next step

Keep the direct comparison and causal checks. Require a concrete mechanism
for reducing clean state or beating direct computation before more tuning.

carrier: catalytic_tape
geometry: one 17-bit register and per-slot truth-matrix factorizations
tape-native loop: evaluate both children, read and restore, propagate to root
repro: python -B run.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none
