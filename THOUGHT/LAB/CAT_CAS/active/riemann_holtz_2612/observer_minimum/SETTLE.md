# Is it cheaper to repay a loan before an overwrite?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B settle.py --verify && python3 -B settle_audit.py
OFF_MOONSHOT: finite QCH service, no general workspace claim
Research-Gate: diagnostic negative result for observer-minimum/031, stop local tuning

**No on this panel.** Early repayment removed a distinction at exactly
the predicted cuts. Direct execution could discard the same distinction
without borrowing. On 24 paired jobs the best early program executed
**470,016 extra guest instructions**, exactly nine per transition.
Saving one clean bit and repaying once at exit also cost less than
repaying immediately.

[Protocol](SETTLE_PLAN.md) and [gate](../../../../_research/gates/observer-minimum/031.plan.json)
frozen in `16323cf2d` · [Decision](../../../../_research/gates/observer-minimum/031.result.json)
· [Pairs](settle_pairs.json) · [Summary](settle_summary.json)
· [Raw jobs and measurements](settle_runs.json) · [Independent audit](settle_audit.json)

## What actually disappeared

The [safe forgetting theorem](../../../../FORMALGEN/OBLIGATIONS.md) counts
pairs of future answers and original tapes at each visible tape value.
Here the local question is which operation to apply given the controller
and right symbol. The left symbol a is about to be overwritten. Its two
possible operations are U and V. A single arbitrary borrowed bit starts
at d. A toggle gives z = d XOR a.

The [guest](settle.c) uses z to select U or V, undoes the toggle while
a is live and uses the restored bit to select a correction. The exact
identity, for P(0) = U, P(1) = V, is

    P(z) XOR (d ? U XOR V : 0) = P(a).

One implementation fuses the selections into the address z XOR d.
Both read back actual volatile writes. Direct indexing cancels the
loan arithmetic altogether. The table is supplied with each job.

| Local operation | Deferred XOR mask a | Repaid before the cut | Direct |
|---|---:|---:|---:|
| U differs from V | 1 bit | 1 bit | 1 bit |
| U equals V | 1 bit | 0 bits | 0 bits |

[Four live Lean certificates](settle_audit.json) check both rows with
actual operation words. This local channel starts with no earlier debt.
For deferred execution the combined mask is a running parity, or the
solver keeps a clean snapshot. There is only one loan. Adding a bit of
savings per visit would count the same bit repeatedly.

On the real [QCH coupled program](../../../../QCAT_HOLO/p0/geometry.py)
none of the visited word pairs were identical. In the second family
half the table pairs were deliberately equal. The independent QCH
event replay found 222 merging visits among 768 steps at width 16,
and 9,608 among 12,288 at width 64. These counts are once per input,
before repeating both loan values. The latter case is where the
mechanism had the most opportunities.

## The end-to-end test

Each job evolves both tapes for width squared steps and emits the
low controller bit, final left cell zero and the entire returned loan
byte. QEMU Linux user mode 10.2.1 ran static x86-64 guests. One group
contains three independent inputs, each run with both loan values.
The four layouts use byte rows, byte rows with arithmetic head motion,
packed rows, or packed rows with arithmetic motion and wide table
loads. Seven policies, four layouts and GCC 15.2 at O2 and O3 give 56
binaries. Direct gets all layouts and can ignore the loan.

| Program and width | Direct | Early | Deferred parity | Clean snapshot | Worst early / direct |
|---|---:|---:|---:|---:|---:|
| Coupled 16 | 61,100 | 74,924 | 74,254 | 68,840 | 1.2365 |
| Coupled 64 | 974,732 | 1,195,916 | 1,183,308 | 1,097,672 | 1.2272 |
| Merging 16 | 57,804 | 71,628 | 70,888 | 65,544 | 1.2744 |
| Merging 64 | 885,830 | 1,107,014 | 1,102,140 | 1,008,770 | 1.2857 |
| Total instructions | 1,979,466 | 2,449,482 | 2,430,590 | 2,240,826 | 1.2857 |

The first four columns sum six jobs per row. The gate uses the worst
individual ratio in each row and requires at most 0.95. Selecting each
side's best implementation per job gave the same totals as one fixed
policy per side. Byte rows at O3 with direct or fused indexing won on
instruction count. **Early incurred 23.74% more instructions in total
than direct and 9.31% more than the best deferred method.** Even when
holding layout and compiler fixed, early won 0 of 384 comparisons
against direct. It won 48 of 384 against the corresponding snapshot
implementation and 96 of 384 against parity. These comparisons reuse
jobs and do not constitute independent trials.

### Cost ledger

The best fixed early guest issued 208,896 loan reads and 104,448 loan
writes across 52,224 transitions. The snapshot guest issued 104,496
reads and 52,248 writes. Direct issued none in the computation.
All still transferred the original byte in and the result byte out.
There were 32,948 transitions with a nonzero toggle. Writes with a
zero toggle count too. All three executed 356,164 branch instructions
and 96 system calls. Eliminating the debt register did not eliminate
the recurring loan traffic.

| Best instruction policy | Stack upper bound | Charged clean bytes | Text bytes | Read-only charge |
|---|---:|---:|---:|---:|
| Direct | 208 | 736 | 774 | 1,766 |
| Early | 208 | 736 | 870 | 1,862 |
| Deferred parity | 224 | 752 | 854 | 1,846 |
| Snapshot | 224 | 752 | 869 | 1,861 |

The common cap is 1,024 clean bytes and 61,568 read-only bytes. The
static packet uses 1,096 bytes. Its 960-byte runtime table is read
only by the solver and counted in the read-only column. The remaining
136 bytes include the two staged 64-byte inputs, a reused width/output
byte, the loan container and padding. Only the low bit may be toggled.
The other seven bits are never workspace. Clean space conservatively
includes all 136 bytes, the compiler's static stack bounds and 392
bytes for 16 GPRs, flags and 16 XMM registers. The read-only charge
includes code and 32 bytes of ELF properties. These are logical
program charges, excluding OS page granularity, loader state and
emulator memory. The 16-byte stack difference is compiler allocation,
not a 16-byte theorem. Packed direct also fits a 600-byte clean charge.

The [meter](settle_meter.c) consumes one execution record per guest
instruction with chaining off. Its loop control took exactly 18.
The full panel covered 1,344 traces and 205,654,962 guest instructions
from process entry through exit, including reading 1,090 bytes,
initializing working rows, control, lookups, writes, repair, emitting
two bytes and checking EOF. Kernel work inside a syscall is outside
guest instructions. End-to-end wall measurements include that work.

### Untraced elapsed time

Each batch performed 786,432 transitions. All 56 guests ran in three
rotated orders per group. These are paired early/direct elapsed ratios
for the lowest median elapsed policy on each side. A ratio below one
favors early repayment.

| Program and width | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Coupled 16 | 0.906 | 1.045 | 1.138 |
| Coupled 64 | 0.837 | 1.089 | 5.210 |
| Merging 16 | 1.074 | 1.102 | 1.259 |
| Merging 64 | 0.709 | 0.975 | 0.979 |

Time includes process launch, QEMU translation, input and output.
Host scheduling varied considerably. The isolated 2.5% median saving
on merging 64 missed the 5% requirement. No clock-based speed claim.
Across all 672 batches process times summed to 20.247 s. Output and
SHA-256 audits added 0.013 s outside those times. Including those
audits leaves the decision unchanged. The shared input generation and
two reference calculations took 0.041 s. The guest builds took
2.798 s, control setup 0.464 s, control runs 1.497 s and instrumented
traces 110.078 s. The registered measurement took 135.303 s including
builds and controls, excluding fixture generation and later independent
checks. These are experimental costs, not per-job services.

## Controls and reproduction

* Every output matched the independent stepper and the QCH byte
  implementation. A third check used the QCH geometry event stream.
  Flipping the starting bit and complementing the padding preserved
  both answers and exact byte return. The raw ledger contains actual
  output bytes and the ordered return SHA-256 for every binary.
* Omitting repayment failed all 5,760 local cases with a = 1. In 1,440
  of those the selected word was still correct. Testing the answer alone
  would miss that damage. The controls include both possible initial
  bits at every table entry.
* A fresh build and second QEMU replay reproduced all 56 binary hashes,
  1,344 instruction counts, loan checks, interventions and output streams.
  Only the original elapsed times enter the decision.
* Tracing [FormalGen](../../../../FORMALGEN/OBLIGATIONS.md) in the Lab graph led back to
  [the cut argument](FORGET.md), [the earlier AND tree](FUSE.md) and
  [the QCH service](../../../../QCAT_HOLO/p0/ACCOUNTING.md). The input
  here is available at runtime. The test covers successful service, with
  no claim of power-loss or interruption recovery.

From the Lab root, verify the saved panel and independently recheck
the four cut certificates with FormalGen's pinned Lean kernel.

```sh
cd CAT_CAS/active/riemann_holtz_2612/observer_minimum
python3 -B settle.py --verify
python3 -B settle_audit.py
```

For a fresh deterministic replay, supply a fresh, empty managed
disk-backed build directory and the QEMU Linux user binary. The
[runner](settle.py) compares all binaries, job counts, interventions
and return streams to the receipt. New elapsed times carry no authority
to replace the registered run.

```sh
python3 -B settle.py --replay --work "$BUILD" --qemu "$QEMU_X86_64"
```

The original emulator came from the Ubuntu amd64 package
`qemu-user 1:10.2.1+ds-1ubuntu3.4` extracted in managed scratch.
Its binary digest and compiler flags are in the raw ledger. No VM,
privileged install, graphical session or hardware device is required.

**Decision.** Stop this repayment strategy as a speed project.
Keep the cut test as a correctness check when a loan is already needed.
A new performance hypothesis must identify work that a direct solver
still has to perform after cancelling the mask.
