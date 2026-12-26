# P0.1 · Discovering the wiring of a computation

Research-Gate: diagnostic conformance, counterexample and full-cost rejection of a reference binding. No performance promotion.

[Persistent goal](GOAL.md) · [Plan frozen at 27e671be8](GEOMETRY_PLAN.md) ·
[Compiler](geometry.py) · [Exact receipt](geometry_receipt.json) ·
[Host snapshot](geometry_host.json)

**The compiler found every read's source. Direct execution cost less.** Keep
the ability to generate an open block before the actual history is known.
Stop the dense binding as a route to sub-square-root space. This milestone
provides a compiler and a correctness reference for the generator.

## What the compiler produces

One table row per state and read pair specifies the next state, two writes,
two moves and two possible turns. The clock and reflecting endpoints follow
the coupled [C-Wall 2 machine](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py).
The compiler constructs the 480 S5 rows by permutation composition and
lexicographic ranking. Its only import dependencies are Python's standard
library. The harness and independent interpreter live in the evaluator.

`open_entry` takes the program, width, clock interval, entering controller
and a local branch number. It has no access to the tape or its prefix. A
four-step block can request eight bits. When a head first visits a cell it
consumes the next branch bit and marks an external port. On later visits it
uses its own last write, including a write of the same value. A head move
alone never creates a read. Unused high bits of the label have no effect.
The entering controller is an index of this conditional operation. A solver
must generate it and connect it to the preceding block.

`Geometry(program, left, right, T)` derives the actual path. It starts at the
fixed initial controller, resolves ports from packed cells and owner labels,
and commits writes in order. The returned block gives each read's source
time, values read and written, and the new controller including positions,
directions and reversals. The initial source is −1. External ports of an
unbound entry use −2. The closed API accepts no trace, callback, answer or
precomputed owner list. The test programs are fixed independently of inputs.
A table deliberately specialized to one answer would violate that contract.

**Why this works.** Before a block, each global cell contains its last value
and the identity of its latest writer. Before each step, the local map
contains exactly the cells written earlier in this block with their most
recent writers. Looking in the local map first therefore finds the unique
correct predecessor. The two symbols determine the transition, hence the
next addresses. Updating both maps in chronological order preserves the
invariants. This argument covers every well-formed program in this format
and arbitrary splits into blocks of one through four steps.

## Independent checks

The [evaluator](check_geometry.py) uses the original S5 group and an ordinary
two-row interpreter for all programs. It checks the event stream, every
incoming edge, final controller, both tapes, reversal count and low control
bit. It also checks late requests on a fresh instance. A closed run never
receives the branch labels derived afterwards to check open entries.

| Test | Result |
| --- | --- |
| All width 1–3 inputs at five horizons, including zero | 420/420 |
| Immutable coupled evaluator, widths 8, 16, 32, 64 | 8/8 correct, `PRUNED_NO_SUB_SQRT_SCALING` |
| Two fresh programs with 7 and 23 states at four widths | 24/24 |
| Edges from input / an earlier block / the same block | 3,203 / 51,702 / 26,687 |
| Cold requests for the final block | 368/368, including unaligned starts |
| Low bit under original / causal edit / irrelevant edit / severed edge | 1 / 0 / 1 / 0 |
| Invalid calls rejected, including attempts to supply history | 12/12 |

In total, 10,388 blocks consumed 40,796 transitions and 81,592 reads.
36,063 writes left the symbol unchanged. Their identities still matter.
The [open-label audit](audit_geometry.py) enumerates all 256 four-step
coordinates from the initial controller before binding any input. It found
4, 16 and 41 distinct histories at widths 1, 2 and 3. Exhaustive ordinary
execution gave the same sets. A history using k ports occurred exactly
2^(8−k) times. The [earlier signed regression](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md)
also replayed. Severing past writes left one apparent solution in each of
19 cases while changing 14 complete outputs.

## Resource ledger

For a width w input the two immutable rows occupy 2w bytes in this API.
Both paths validate and pack them once, reading 2w symbols, with no further
input rereads in that invocation. A fresh request repeats setup. Both use
the same 8 bytes per program state, 960 bytes for S5. Building the table
includes generating and validating the 480 words. It is reusable and
input-independent. No amplitude table, trajectory cache, recursion, dirty
bits, precision loss, retries, contraction or restoration work is used.
An untouched loan is the identity for every initial tape and gives no
evidence of useful catalytic execution.

For a full answer both paths do T table lookups, 2T writes and 2w final
cell reads. Direct reads the packed rows 2T times. The compiler reads one
global cell and owner per first visit, resolves the other reads locally,
and updates 2T owners. Direct low-bit execution skips the final writes and
motion. The compiler currently processes the full last transition for either
question. It streams blocks. Retaining a graph would add storage.
The 368 separate cold queries used 39,576 prefix transitions to return
1,220 steps. These queries do not have constant-time random access.

| Width | T per run | Packed rows, bytes | Owner array, bytes | Direct layout, bits | Compiler layout, bits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 64 | 2 | 128 | 161 | 2,552 |
| 16 | 256 | 4 | 256 | 212 | 3,657 |
| 32 | 1,024 | 8 | 512 | 295 | 5,818 |
| 64 | 4,096 | 16 | 1,024 | 442 | 10,091 |

These are declared simultaneous capacities from `wire_budget`, used by the
harness meter. They include the final answer. At width 64, both paths charge
128 row bits, 164 control and temporary bits and 150 output bits. The compiler
adds 8,192 owner bits, 1,309 block bits and 148 local scratch bits. Even
packing the timestamp alphabet tightly in fixed-width slots requires 1,664
owner bits for this representation. Even **free** timestamps would leave
2w = 2√T mutable cell bits. The small fitted exponent in the receipt reflects
large fixed costs. It cannot justify a crossing.

### Host observations

One Python 3.14.4 snapshot on the two width-64 cases. Times include one S5
table build, input validation, execution and returned values. Allocation
tracing runs separately. It reports additional Python allocations during
execution, including transient objects, frames and both returned results.
The table build separately peaked at 4,028 traced bytes. Process RSS includes
the interpreter, libraries, fixtures and measurement machinery. It is a
worker high-water mark. The declared layouts above describe an abstract
packed implementation. Python has additional object and interpreter costs.

| Path | Table build, ms | Execution, ms | Combined, ms | Execution peak, bytes | Process peak, KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct full | 1.253 | 7.169 | 8.421 | 4,393 | 20,596 |
| Compiled full | 1.401 | 16.744 | 18.145 | 6,857 | 20,464 |
| Direct low bit | 1.364 | 7.043 | 8.407 | 1,625 | 20,336 |
| Compiled low bit | 1.298 | 15.192 | 16.491 | 5,225 | 20,076 |
| Cold last four steps | 1.317 | 15.352 | 16.669 | 6,585 | 21,012 |

The independent 452-case audit, including reference setup, differential
runs, controls and rerequests, took 665.52 ms and peaked at 337,679 traced
bytes and 21,860 KiB process RSS. The separate historical regression and
open-label cross-check are outside that timing. Fixture generation is listed
separately in the snapshot. Timing excludes process startup and serializing
the report. This single observation supports no throughput claim. A direct
method that avoids building a table could remove more setup cost.

## What survives for the generator

Let c be the number of reads whose last writer lies in an earlier block.
Even granting free initial symbols and correct block controllers, **independent
fair guesses at the remaining ports** follow the correct deterministic path
with probability 2^(−c) if no extra hints are used. Condition on a correct
prefix. Every new guessed bit must agree with exactly one previously written
bit. Repeats inside a block cost no guesses. Multiplying the conditional
probabilities gives the result even with adaptive addresses. This is a
statement about producing the exact path, with no conditioning on acceptance.

| Width | c on first input | c on second input |
| ---: | ---: | ---: |
| 8 | 61 | 56 |
| 16 | 296 | 234 |
| 32 | 1,270 | 1,258 |
| 64 | 5,350 | 5,333 |

This deduction uses the recorded edges. It is specific to independent guesses
and imposes no lower bound on a correlated generator. The next question is
whether the program itself can generate **shared constraints between ports**
without carrying the dense frontier. Price the entry generator, the joint
index and the valid probability together. A product of guesses with a cheap
verifier already fails here.

## Cross-checks at this checkpoint

The [roadmap handoff](../../_refactor/handoffs/KBQA-20261226050827.md)
made the broken edge and a matched harmless edit mandatory controls. The
AGS graph traced the immutable harness back to
[dirty feedback](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/DIRTY_FEEDBACK.md).
That study retained an entire set of sweep heads even without a tape row.
Here we count writer names and head positions explicitly. Its balanced
one-tape result cannot settle this coupled case. The
[Compass ambiguity](../../_refactor/handoffs/COMPASS-20261226043800.md)
matters for milestone 3. Here the evaluator checks all output fields, since
the requested low bit alone can hide a wiring error.

## Replay from the Lab root

```sh
python3 -B -W error QCAT_HOLO/p0/check_geometry.py --check
python3 -B -W error QCAT_HOLO/p0/audit_geometry.py
python3 -B -W error QCAT_HOLO/p0/cost_geometry.py --check
python3 -B -W error QCAT_HOLO/p0/cost_geometry.py --measure
```

The first command checks the exact receipt and pinned historical regression.
The third checks the recorded host snapshot's source hashes, work counts
and paired answers. The last measures again without changing the snapshot.
