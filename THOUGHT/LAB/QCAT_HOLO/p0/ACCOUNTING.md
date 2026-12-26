# QCH P0 · From a program to an answer and a restored loan

Research-Gate: diagnostic integration. The infrastructure passed. The dense strategy loses and is closed to local tuning.

**The five components work together. Direct execution wins.** The
program itself generates the routes and the alternatives. Compass can
distinguish questions that require different amounts of evidence. Two
arbitrary bits actually combine the partial observations, and both return
exactly. The expensive step is establishing which earlier writes are
consistent with the current computation. This implementation still stores
both rows. Even deleting the entire observation stage for free would leave
that cost.

[Roadmap](../ROADMAP.md) · [Goal and milestones](GOAL.md) ·
[Final protocol](ACCOUNTING_PLAN.md) frozen at `75a40bce8` ·
[Exact receipt](accounting_receipt.json) · [Host ledger](accounting_host.json)
· [Board decision](../../_refactor/handoffs/KBQA-20261226050827.md)

## Run it from the Lab root

```sh
python3 -B -W error QCAT_HOLO/p0/service.py --program coupled \
  --left 100 --right 110 --horizon 8 --question both --loan 3 --score
python3 -B -W error QCAT_HOLO/p0/replay.py
```

The example returns **[1, 1]**, returns loan byte **3** and reports
the exact unfiltered valid mass as the hexadecimal fraction **1/2**.
The first answer is the low controller bit and the second is the final
left cell zero. Use `low` or `cell` for one question. Omit `--score` to
avoid accumulating a large global rational. The [entry point](service.py)
also accepts [transition bytes](geometry.py) in hexadecimal. Supply equal
nonempty binary tapes, a nonnegative 64-bit horizon and an initial loan
from 0 through 3. The solver receives no seed, supplied history, route
table, evaluator, precomputed label or correct output.

[Replay](replay.py) recomputes all deterministic evidence, checks all
five cost snapshots and reconciles their common fixtures in separate
processes. `replay.py --receipts` skips new executions of the experiments.
Regenerate fresh time and memory measurements without changing the
committed snapshot with `python3 -B -W error QCAT_HOLO/p0/cost_accounting.py --measure`.
The recorded environment used Python 3.14.4 and NumPy 2.3.5.

## Where information enters the computation

| Component | What it supplies | What it still owes |
| --- | --- | --- |
| [Geometry](GEOMETRY.md) | Ordered first visits and exact last-writer edges in up to four steps, conditional on the incoming state | Identify the symbol at each external port |
| [History](HISTORY.md) | A normalized law from the counts on either side of each head, with all possibilities generated before rejection | Check their order against an explicit packed verifier |
| [Compass](OBSERVER.md) | A proved program projection and a smallest fixed subset of the last block's permitted probes | Pay for reaching those probes. Retain unresolved distinctions |
| [Runtime](RUNTIME.md) | The XOR of four corner products computes a conjunction independently of the initial loan | Pay for every predicate, return edge, debt bit and publication check |
| [Accounting](check_accounting.py) | Compare the whole service against ordinary execution and measure original path mass | Separate the paid solver from the independent evaluator and its stored history |

The last block is proposed once for observation and proposed again for
the final join. Both passes count. The output is staged before the last
verification and released only after restoration and a successful join.
The oracle cannot repair an incorrect readout. The signed verifier from
[the earlier Wall experiment](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_STREAM.md)
is separate. This service performs no signed sampling, amplitude
amplification, postselection retries, quantum state preparation or tensor
tree contraction. Their costs are zero because they are absent. The
explicit classical expansion and filtering costs are measured below.

## Independent checks

[The audit](check_accounting.py) observes each accepted block **after**
the service computes it. A separate ordinary interpreter reconstructs
its addresses, previous writers, action, controller and exact conditional
weight from the actual ordered cells. The audit multiplies those weights
independently. It compares the final controller, both tapes and reversal
count with the direct evaluator and uses the unchanged [Wall oracle](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
on the coupled inputs. The audit can store a trajectory. The service cannot
access it.

- **13,256 blocks agreed** across LOW and BOTH on eight coupled inputs
  and sixteen new inputs using 19- and 41-state programs. For both new
  programs, the two inputs at every width induced different head routes.
  All 48 service calls agreed with the direct methods and returned their
  loan. The controller projection left each of these programs intact.
- **Causal control** gave low bit 1 originally, 0 after changing the
  relevant earlier write and 1 after an equally sized irrelevant edit.
  Severing the required edge gave 0. The [historical regression](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md)
  still had a unique apparent solution in each of 19 cases and 14 wrong
  full outputs after earlier writes were disconnected.
- **Parity control** gave [0, 0] and [1, 1]. Once the identity-write sweep
  is specified, streaming parity and cell zero take one pass, 65 symbol
  reads in the [specialist](direct.py), a seven-bit integer sum at width
  64, loop control and no loan. The compiled path requested no terminal
  probes but still expanded 204 and 208 proposal steps. Fewer probes
  alone predict no end-to-end win.
- **Return and interruption** use the [P0.4 proof and exhaustive tests](RUNTIME.md).
  Return holds for all four initial values by the XOR identity. The
  verifier rejected partial publication. At 26,832 of 42,080 interruption
  cuts the two-bit clean debt was nonzero and supplied the inverse.
  Exclusive byte access and completion of the exception handler are
  assumptions. No process-crash or power-loss guarantee follows.

## Coupled application, width 64 and T = 4,096

The pair of inputs produces [1, 1] and [0, 1]. Each service receives
two immutable rows of 64 binary symbols per call, occupying 128 bytes.
A common generated program occupies 960 bytes for 480 two-byte words.
Its build cost is paid once in the measured two-call batch. It is the
only reusable program data passed between calls. Loaded modules and
Compass arrays stay resident. Derived controller classes, histories,
probe tables and answers are never recycled as advice.

| Work for BOTH per input | First | Second |
| --- | ---: | ---: |
| Validation / packing / extra immutable reads | 128 / 128 / 143 | 128 / 128 / 149 |
| Program refinement rows / independence checks / identity checks | 2,880 / 483 / 3 | 2,880 / 483 / 3 |
| Local entry calls / expanded steps | 29,073 / 116,292 | 29,462 / 117,848 |
| Offered blocks / verifier transitions | 28,340 / 21,267 | 28,649 / 20,928 |
| Packed verifier reads / writes | 84,828 / 8,192 | 84,858 / 8,192 |
| Possible words / pairs / masks checked | 38 / 703 / 491 | 52 / 1,326 / 502 |
| Certified groups / signed entries | 38 / 76 | 44 / 104 |
| Minimum fixed probes / actual bit requests | 7 / 532 | 7 / 616 |
| Extra probe reads from packed cells / overlay | 760 / 380 | 968 / 352 |
| Extra route steps / local writes | 456 / 912 | 528 / 1,056 |
| Corner tests / edge updates / nonzero updates | 152 / 152 / 28 | 176 / 176 / 24 |
| Normal rollback writes / retries | 0 / 0 | 0 / 0 |
| Direct packed reads / writes after packing | 8,193 / 8,190 | 8,193 / 8,190 |
| Direct byte-cell reads / writes after copying | 8,193 / 8,190 | 8,193 / 8,190 |

A normal inverse is part of the four edges per term. An exception can
cost one more byte update. The direct paths execute 4,096 transitions,
omit unused final motion and writes, and incur no proposal cost. Packed
simulation validates while packing with 128 input reads. Byte simulation
validates and copies with 256. The entire local expansion including access
to provisional branch labels and local writers is charged in steps and
service time. The read counters above distinguish actual tape traffic
from those provisional operations.

### Three quantities to track

| Quantity | Interpretation in this implementation | Width-64 result |
| --- | --- | ---: |
| Local entry generation | [P0.1 logical layout](check_geometry.py) at supplied block coordinates, including emitted event and port records | 1,621 bits |
| Explicit boundary | Padded index linking adjacent time blocks of the classical verifier | 224 bits |
| b, negative log₂ of unfiltered valid mass | Exact product over the original proposal probabilities, rounded outwards | [4,137, 4,138] and [4,125, 4,126] bits |

The local figure adds 1,309 block bits, 164 control and indexing bits
and 148 local scratch bits. It includes wiring inside a block and the
external requests. Resolving those requests costs more. At a fixed cut
the control is 36 bits, eight counts take 56 bits, two pending modes
take four bits, and two packed rows take 128 bits. The fixed time is
known on both sides. The resulting padded transfer has χ = 2²²⁴ indices,
including unused values. Therefore the ceiling of log₂(χ+1) is 225.
The runtime separately pays for its clock. This is the width of a
specified representation. It provides no lower bound on possible ranks.

The [graph-linked conditional result](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md)
needs a uniform isometric tree and a bound on **all** entry generation,
including navigation and precision. No such tree is constructed here.
The 1,621 bits describe local work, with the [history traversal](check_history.py)
and matching charged separately. They cannot be substituted alone for
the theorem's g. Nor does the solver wait for an event of probability
2⁻ᵇ. It enumerates alternatives and verifies the prefix. The score measures
the original proposal, with the terminal weight multiplied once.

### Workspace and precision

A 13-bit clock, two six-bit head positions, direction bits, reversal
count, controller, table and cell addressing are included in the fixed
layout. The packed direct query reserves 294 bits with its two output
bits. The [history layout](HISTORY.md#cost-of-the-two-width-64-cases)
reserves six traversal records, including a retained winner, with
16,830 bits in that part alone. Its answer-only totals before observation
are 19,137 and 19,129 bits. Local rational weights peak at 66 and 68
bits. Join operands peak at 138 and 136 bits. Tracking the exact global
score raises the history reservation to 31,722 and 31,564 bits including
intermediate products. All decisions and restoration are exact.

The projection retains another 9,600 bits for derived code, classes
and decoder during planning. Verdict payloads occupy 494 and 572 bits
in a layout with a nine-bit key and two bits per answer component for
abstention. Generating them also requires signatures, temporary programs,
group and mask lists, candidate rows, signed arrays, operation counters
and pair tests. The runtime uses a three-bit private target and a byte
with two arbitrary bits, two clean debt bits and four clean padding bits.
The component reservations describe different lifetimes. The next table
measures the simultaneous peak instead of adding unrelated maxima.

## End-to-end measurements

The [recorder](cost_accounting.py) ran eleven alternatives on the same
two width-64 inputs in 22 fresh processes. One worker per path measures
time, the other allocations. The active loan is reserved before service
imports. The timer includes path-specific initialization, generation of
the program, two calls and retention of their outputs. The extra process
column includes Python startup, shared imports, fixture generation,
serialization and process exit. Workers never read the reference receipt.
CPU time can exceed elapsed time because imported libraries use threads.

| Path for both inputs | Setup ms | Build ms | Run ms | Total ms | CPU ms | Process ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed low | 112.002 | 1.574 | 7.542 | 121.118 | 24.736 | 292.008 |
| Byte low | 65.292 | 1.350 | 2.115 | 68.757 | 15.973 | 234.489 |
| Projected direct low | 46.305 | 1.421 | 14.014 | 61.741 | 33.496 | 160.257 |
| Compass lookup low | 621.032 | 1.421 | 1303.953 | 1926.406 | 2979.065 | 2101.287 |
| Active low | 564.527 | 1.478 | 1335.644 | 1901.649 | 2999.113 | 2073.261 |
| Packed both | 108.932 | 1.578 | 7.514 | 118.024 | 24.696 | 313.820 |
| Byte both | 55.384 | 1.325 | 1.841 | 58.551 | 15.280 | 200.664 |
| Projected direct both | 105.827 | 1.308 | 12.615 | 119.750 | 34.094 | 291.381 |
| Compass lookup both | 535.301 | 1.593 | 1308.902 | 1845.796 | 2936.288 | 2003.670 |
| Active both | 655.377 | 1.447 | 1335.804 | 1992.628 | 2871.243 | 2161.082 |
| Active scored both | 643.433 | 1.493 | 1364.887 | 2009.813 | 2912.702 | 2188.236 |

The memory comparison counts all Python-traced allocations from service
setup through both calls. Only two bits of an active byte are borrowed.
The rest, including interpreter objects, caches and temporary tables, is
charged to the clean side. Added memory is the build-and-call peak above
the live allocation at the end of setup. The input fixtures and common
runner were created before tracing. Process RSS in the untraced worker
includes them, native libraries and interpreter overhead. RSS and traced
heap overlap and cannot be added. The host figures are implementation
measurements, separate from a formal multitape space meter.

| Path | Clean bits | Borrowed bits | Peak total bits | Added after setup, bytes | RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed low | 20,192,072 | 0 | 20,192,072 | 2,759 | 21,032 |
| Byte low | 17,437,224 | 0 | 17,437,224 | 2,804 | 20,320 |
| Projected direct low | 24,595,944 | 0 | 24,595,944 | 47,945 | 22,200 |
| Compass lookup low | 101,602,640 | 0 | 101,602,640 | 85,741 | 40,412 |
| Active low | 101,623,942 | 2 | 101,623,944 | 86,402 | 40,592 |
| Packed both | 20,190,776 | 0 | 20,190,776 | 2,804 | 20,440 |
| Byte both | 17,438,288 | 0 | 17,438,288 | 2,804 | 20,532 |
| Projected direct both | 24,594,728 | 0 | 24,594,728 | 48,170 | 21,236 |
| Compass lookup both | 101,608,040 | 0 | 101,608,040 | 81,446 | 40,460 |
| Active both | 101,604,734 | 2 | 101,604,736 | 81,852 | 40,224 |
| Active scored both | 101,598,214 | 2 | 101,598,216 | 82,924 | 39,740 |

Imports dominate every cold heap peak. The [Compass arrays](OBSERVER.md#host-snapshot)
alone have 2,856,960 bytes of logical payload. A slightly smaller cold
peak for a scored service cannot indicate free precision. The active
service retains 81,852 additional peak bytes above setup for BOTH in
this snapshot, versus 2,804 for the byte and packed paths. The [matched
readout comparison](RUNTIME.md#what-it-costs) removes the same compiler
from both sides. Direct access still needs fewer requests.

The full deterministic replay, including all five checks, receipt
validation, independent audit and historical subprocesses, took 99.976 s
wall and 55.806 s CPU in a separate run. The largest reported worker
high-water mark was 47,996 KiB. These are descriptive snapshots under
shared load. No statistical performance claim relies on them.

## What moves the frontier

**Keep the test, retire this mechanism.** The program-to-answer path,
the causal edit, the paid comparison and the recovery fault tests now
give a new proposal a common test. Compressing a question or making an
inverse cheaper cannot remove the two stored rows. With T = w² those
rows already cost 2√T mutable bits. The [balanced sweep](HISTORY.md#why-order-matters-and-when-it-does-not)
also defeats the counts as an order predictor in general.

A result that would change this decision must address the cost of
preserving or regenerating order across a cut. It must charge the route,
the observer and restoration against direct access on fresh programs.
No such result follows here. The [prior classical goal](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_CONSISTENCY_GOAL.md)
stays at its own checkpoint. No hardware, native `.holo` deployment,
quantum speedup or general C-Wall 2 result is claimed.
