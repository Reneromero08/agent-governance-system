# Two dirty bits can serve nested calls. The return schedule still costs space.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: nested_predicate_reuse
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error stack_check.py --verify
Research-Gate: diagnostic theory and negative transfer, three rounds complete

[Goal](GOAL.md) · [Frozen plan](ADAPTIVE_STACK.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_treeeval_nested_predicate.py) · [Checks](stack_check.py) · [Receipt](stack_receipt.json) · [Board reply](../../../../_refactor/handoffs/KBQA-20261222014342.md)

**Decision.** C-Wall 3 supplied an adaptive way to avoid storing either
child's whole result while evaluating the other. The same two arbitrary
bits suffice for the borrowed data across all depths. The program still
has to remember where it is in a sequence of mandatory calls. Even an
ideal repacking of this schedule needs at least (b+1)H bits of clean
configuration at height H for b-bit nodes. This rules out the C-Wall 2
transfer by this mechanism. Both general questions remain open.

The [prior A5 board result](../../../../_refactor/handoffs/WALL3-20261222005600.md)
restored one register at completed nodes. The AGS graph led to the
[Wave 35 unwrapped checks](../../birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_qemu_wave35_vm.py)
and [Wave 44 restoration distinction](../../birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave44c_kbqa_space_cliff_and_catalytic_rescue.py).
Here we checked reuse while a caller still needed the overwritten bit.
The [ledger](../../c_wall_2_multitape/moonshot_core/TREE_LEDGER.md)
already warns that visiting every leaf costs linear control space. This
probe counts what remains when a dirty-dependent branch can skip visits.

## Round 1 · Adaptive calls and the two ways they can fail

For an arbitrary node f, let L and R be its children's b-bit values.
The requested operation is to XOR a single predicate P(f(L,R)) into
target t. For each possible left value i, set a = [L=i] and
c = P(f(i,R)). The formula below describes recursive calls. The machine
never needs both L and R in hand.

| Step | Action | Target change or scratch value |
|---|---|---|
| 1 | If borrowed s is set, invoke the left predicate | t toggles by s·a |
| 2 | Invoke the right predicate on s | s becomes s XOR c |
| 3 | If the new s is set, invoke the left predicate | t toggles by (s XOR c)·a |
| 4 | Invoke the same right predicate on s | s returns to its original value |

Together the two left calls contribute a·c. Exactly one row i has a = 1.
At a leaf, evaluating the pending predicate and toggling t suffices.
Induction now proves the schedule for every tree and every dirty seed.
A recursive call can borrow the other dirty bit even when it belongs
to an active ancestor, since it returns all non-target bits unchanged.
The root uses a clean output bit. Its first scratch is bit 0. Calls
targeting bit 0 use bit 1 as scratch and conversely. Output bits are
computed in sequence. No table of predicates is prepared.

| Single-node cases | Exact normal runs | Wrong output if both left calls always run | Damaged tape if final right call omitted |
|---|---:|---:|---:|
| All 16 one-bit gates | 512 / 512 | 256 | 256 |
| All 64 pairs for the width-3 core node, all three output bits | 1,536 / 1,536 | 816 | 896 |

Both initial target polarities and all four borrowed seeds are included.
**Skipping restoration left every one of these single-node output bits
correct.** Root correctness alone would have missed 1,152 bad returns.
The fixed-branch control rejects that particular deletion of adaptivity.
It cannot rule out other fixed algorithms.

## Round 2 · Actual unfinished calls

The iterative solver packs each pending row, target and phase into b+4
bits. It reconstructs a predicate at each leaf by following the right
edges back up until a left equality or the requested output bit. It uses
no Python recursion in the solver. A recursive oracle and a separate
packed binary traversal compute the expected answer. Verification
snapshots and counters are external and cannot supply a return address
or restore the tape.

All 1,132 unwrapped runs passed. These include every binary leaf vector
at heights 1–3, selected width-2 and width-3 vectors and the frozen
height-4 holdout, each with every dirty seed. The 772,192 child returns
preserved every non-target bit. On 93,472 returns a changed target was
also the target of an older pending call, distinct from the immediate
parent's target. Each output-bit boundary checked equality and SHA-256
of both borrowed values. None of these counts estimates performance
on random trees.

| Unwrapped width, height | Leaf probes | Node function calls | Direct probes / nodes | Pending frame bits |
|---|---:|---:|---:|---:|
| 1, 3 | 152–338 | 248–376 | 8 / 7 | 15 |
| 3, 3 | 28,365–76,259 | 46,080–76,032 | 8 / 7 | 21 |
| 2, 4 holdout | 31,620–82,504 | 53,024–94,752 | 16 / 15 | 24 |

These frame counts exclude the live address and scratch. The direct
packed traversal keeps at most bH payload bits plus a sentinel, H bits
of leaf address and O(log H + b) other control and arithmetic. It needs
no separate return-phase stack. Our explicit continuation costs (b+4)H
before the live address and predicate scan. An iterative interpreter
can still carry a full stack.

## Round 3 · Why a different row order cannot save this schedule

Let q = 2^b. Every internal invocation makes **two compulsory right calls
for each of q rows**, including when the dirty tests skip both left calls.
This holds in any adaptive row order that retains the required calls.
Consequently, even the right-only subtree of the call trace contains
(2q)^H leaf visits per output bit. The full number of probes for the
word is between b(2q)^H and b(4q)^H. There are at most H node evaluations
per probe. A call adds one push and one pop for each child. There are
at most b times the sum of (4q)^j for j from 1 to H child calls.
The [receipt](stack_receipt.json) includes the measured call counts.
The bounds apply to this schedule. Algebraically eliminating or combining
right calls would change the hypothesis.

Here is the transfer check, using the
[disjoint-configuration argument of Buhrman et al.](https://gwern.net/doc/cs/computable/2014-buhrman.pdf#page=8).
Fix the input. A deterministic halting computation cannot repeat a
configuration. Trajectories for two different initial dirty words cannot
meet either. A common suffix would return the same tape to both. With
d dirty bits and C bits for **all** other future-relevant configuration,
there are at most 2^(d+C) configurations over the 2^d runs. Count one
pre-read configuration per sequential leaf probe. The compulsory probes
alone imply

    2^d · b · (2q)^H ≤ 2^(d+C)
    C ≥ (b+1)H + ceil(log₂ b).

This counts control, input and work head positions, live output used as
state, and any program counter that would otherwise serve as a clock.
An external step number cannot be free. This bounds the combined state,
not necessarily the physical call-stack region. The measured counts
satisfy the inequalities on every run. The argument survives extra
arbitrary dirty bits, seed-dependent traversal and deterministic replay.
It says nothing against a method that avoids the mandatory visits.
The same halting-state accounting applies to any true unwrapped replay
of those probes without the original frames.

### Immutable transfer check and the wrapped control

The [core](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
wraps child indices modulo eight. We run the same solver in two-level
blocks, with no fixed values for lower nodes other than the preceding
computed frontier. The original hook and all four independent dirty
replays passed both input vectors at each height. The comparison uses
the same node primitive, source and two rolling buffers.

| H | Adaptive modeled bits | Direct modeled bits | Adaptive node calls | Direct node calls |
|---:|---:|---:|---:|---:|
| 8 | 127 | 72 | 55,200–67,680 | 64 |
| 16 | 130 | 73 | 110,960–134,800 | 128 |
| 32 | 133 | 74 | 222,304–269,216 | 256 |
| 64 | 136 | 75 | 445,216–537,824 | 512 |
| 128 | 139 | 76 | 889,808–1,076,272 | 1,024 |

These are abstract bounded-register budgets. The solver charges two
frontiers, two dirty bits, output, row and value scratch, step, frame
scratch, bit index, level counters, lane and ancestor addresses, depth,
scan, target, phase and finite control. SpaceMeter adds the live frames.
Direct charges the same frontiers, three operand/result words, indices,
level and finite control. The shared primitive and public dimensions
are part of the model. Python object overhead and external audit state
are excluded from both, so the numbers are neither host allocations
nor machine instruction costs.

The fixed harness returned PRUNED_LINEAR_HEIGHT_STACK with a final
ratio of 139/128. Its label alone is not evidence of a linear slope.
The wrapped implementation has just two live frames and logarithmic
height counters, as an ordinary direct rolling method also permits.
For a full tree, storing the first frontier above depth-k blocks costs
b·2^(H−k) bits. Keeping only a constant number of frames would leave an
exponential frontier. Enlarging k to H−O(log H) brings back linear
control within those calls. This transfer fails independently of the
harness threshold.

### Reproduction and closeout

Frozen in `0be217fdb`. Run the header command beside the receipt. From
`moonshot_core` run `python3 -B -W error core_wall2_harness.py candidates/cand_treeeval_nested_predicate.py`.
The 111-line candidate's first standalone harness pass took 3.2969 s,
over the Lab's two-second fast-prune target. No timing optimization or
second candidate was attempted. The untimed replay matched the stored
logical results. Core SHA-256
`beb11727f7d5f6674272faa135d26280ff731e54c849a555df1661c288b07dcb`.

**3/3 complete. Stop this branch.** Any proposed transfer must first
explain how it avoids the compulsory expansion of unfinished calls.
A cheaper node or a renamed control register does not alter it.
OFF-FRAME for a complexity crossing. No QEMU performance claim.
