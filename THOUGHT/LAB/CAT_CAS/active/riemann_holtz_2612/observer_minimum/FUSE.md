# Can the step that restores a borrowed byte also do useful work?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse.py --verify && python3 -B fuse_audit.py
Research-Gate: diagnostic functional result and stopped timing trial 010

[Previous question](FORGET.md) · [Frozen protocol](FUSE_PLAN.md) · [Guest](fuse.c) · [Full results](FUSE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/010.result.json)

**Yes for the computation, no for a speed advantage on this tree.** The
restored byte supplied a necessary operand without saving the original.
A separate implementation produced the result and restored a register in
one XADD, with a charged copy and tape writeback. Even the fastest shared
method lost to the fastest direct implementation in all 48 QEMU pairs.

## Two distinct meanings of sharing

### The tape restore supplies an operand

Let D start at arbitrary byte d. Compute eight pairwise ANDs in parallel.

    D ← D XOR A
    y ← D AND B
    D ← D XOR A
    result ← y XOR (D AND B)

After the third line D is d again. Distributivity cancels the unknown
contribution, giving ((d XOR A) AND B) XOR (d AND B) = A AND B.
Only the masked intermediate is needed across the second toggle. There
is no separate saved copy of d. The second toggle is an actual memory
operation. The last line still requires arithmetic.

Omitting only that toggle leaves the same masked value on both sides
of the final XOR. QEMU returned zero on every byte triple in this control.
All 15,097,600 nonzero products disappeared, and 16,711,680 cases also
returned a wrong tape byte. This establishes a dependence *within this
implementation*. The direct AND shows that the task itself needs no tape.

### One instruction produces both register values

Keep d in a charged general register. Set the tape to the following
value using two byte subtractions, then reload it as z.

    z = A − d − (A AND NOT B)  modulo 256

A splits into disjoint bits selected by B and by its complement, so
z = (A AND B) − d. In AT&T order the single instruction
`xaddb %dl, %al` with DL = z and AL = d produces AL = A AND B
and DL = d. The guest writes DL back to the tape. The register names
here are from the compiled table variant. The operation restores the
register and computes the answer together. Restoring memory requires
the following store. This version retains a clean byte, included in
the same allowance as all other arms.

The split control performs the same preparation with separate addition
and return of the saved byte. Full XADD beat split in just one of 48
pairs. Median time ratios of XADD to split ranged from 1.052 to 1.081.
A shorter description of the operation did not reduce guest time.

## End-to-end comparison

Each input word has two bytes of leaves. For each of eight pairs, take
one leaf from each byte. Reduce adjacent results through widths 4, 2
and 1. Emit all 15 internal nodes in one 16-bit word. This makes all
intermediate results observable, even when the root is zero. For chains,
XOR the entire previous output into the next input before evaluation.
The first input has no feedback. Uniform words and the bitwise OR of
three random words test two densities.

Both shared implementations run either at all four levels or just the
first level with a public table for the rest. Three non-borrowing
controls use parallel Boolean arithmetic, AND plus lookup and an
eight-way unrolled lookup loop. The last uses an ordinary dependent
loop on chains. An additional control toggles and restores the tape
beside an independent direct calculation. The split control and this
independent control are excluded from both timing envelopes.

Each entry divides the fastest shared total by the fastest direct total
within each boot. Below one favors sharing. The spread is maximum absolute
deviation from the median of six paired ratios. Both envelopes use
hindsight. [Fixed method times](FUSE_TABLES.md) and [boot ratios](fuse_costs.json)
are also available.

| Trees per job | Workload | Uniform | One-heavy |
|---:|---|---:|---:|
| 64 | Independent | 1.709 ± .196 | 1.712 ± .102 |
| 64 | Chain | 1.449 ± .016 | 1.449 ± .015 |
| 4,096 | Independent | 2.592 ± .174 | 2.655 ± .178 |
| 4,096 | Chain | 1.633 ± .077 | 1.634 ± .040 |

On long independent uniform jobs the unrolled direct loop used 9.11
median ticks per tree. First-level XADD with lookup took 23.56 and the
snapshot-free variant with lookup took 25.87. On long uniform chains,
direct arithmetic used 16.39, versus 26.36 and 30.15. Full four-level
versions used 83.05 and 88.69 respectively on those chains. The direct
method already gets eight pair products from one byte AND. Both shared
methods add tape traffic and depend on the resulting values.

## Accounting and controls

- Six reduced-priority headless QEMU boots, seeds 10541–10546, completed
  in 7.79 seconds including verification. Each stratum uses 128 short or
  16 long jobs per boot. All arms see the same inputs and alternate order.
  The complemented tape replay also changes the guard pattern.
- Equal clean allocation of 224 bytes of dedicated stack including stack
  switch and 32 bytes for general registers, totaling 256 bytes per arm,
  below the 624-byte ceiling. No additional clean arrays. The largest
  kernel bound including switch was 44 stack bytes. Exactly eight arbitrary
  dirty bits are available to the borrowing arms, the same byte reused at
  every level. Direct controls touch no tape. The other 4,095 bytes of
  the guard region are never available to a kernel.
- The common executable occupies 16,384 page-rounded read-only bytes,
  including a 512-byte fixed function table with no fixture-specific
  data. Its writable segment is 49,536 bytes including fixtures, outputs,
  verifier and harness stacks. Timings include clearing the dedicated
  stack, switching, all loads, correction arithmetic, tape stores and
  reloads, lookups, control, feedback, every output store and return.
  No training or runtime calibration. Input generation, independent
  verification, guard setup, timing aggregation, boot and serial logging
  are outside the kernel time. Short jobs include first-use translation
  effects. These are guest TSC comparisons under QEMU.
- Before launch the build check encountered a separate read-only table
  segment. The loader validation was extended to charge that segment
  and enforce nonoverlap with writable memory. No timed boot preceded
  this check. [Raw records](fuse_boots.json) retain load bounds, compiler
  frames, disassembled method listings, hashes and serial results.
- Each boot exhaustively checked the 16,777,216 byte triples for both
  constructions and split, including exact tape return. All 65,536 tree
  inputs were also checked for every arm with a varying initial byte.
  Timed jobs and controls checked the source, stack guards and entire
  tape region after each job. All 15,925,248 timed and 15,925,248 control
  tree outputs agreed. [Replay](fuse.py) regenerates signatures and
  [independent audit](fuse_audit.py) rebuilds the tree via adjacent
  products, verifies trace fingerprints and checks timing summaries.

**Decision.** Stop local tuning. The constructions show two ways of
sharing a restoration step. Neither removes a costly operation that
the best direct tree must pay. The result is specific to this observer
and does not settle the cost of other catalytic computations.
