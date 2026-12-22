# Shared gates eliminate tree expansion. The frontier still costs space.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_live_dag
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error dag_check.py --verify && python3 -B -W error dag_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** We can execute the shared computation
once and restore every borrowed bit. Direct streaming does this much
work with fewer registers. The useful constraint is how much information
must survive until the final question, given what can still be reread.

[Frozen plan](DAG.md) at 39c3a2f50 · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_live_dag.py)
· [Replay](dag_check.py) · [Independent audit](dag_audit.py) · [Receipt](dag_receipt.json).
The AGS graph pointed to [global consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md)
and the [prior board result](../../../../_refactor/handoffs/KBQA-20261222021023.md).
We test consistency across all possible continuations of one stored
state. [Earlier cancellation experiments](../../c_wall_2_multitape/catalytic_2026/wall2_cat_dag/REPORT.md)
did not settle this question for an adaptive encoding.

## 1 · Shared live values

One vertex per (sweep, column) consumes the preceding head and latest
column bit. The head feeds the next step, the bit waits for the next
sweep. Their common producer runs once. Store up to three column bits v
per word. For arbitrary original dirty word t, the two physical words
(clean, dirty) are (t XOR v, t) at even parity and (t, t XOR v) at odd
parity. XOR gives v and its parity locates t. Decode the column, run the
S5 transition and re-encode the new word. The invariant holds initially
and after each step, including a short last word. Retiring it gives
(v,t) exactly without a saved table of seeds, source reread or reverse
walk. The roles adapt to the data. The traversal order is fixed.

Widths 1–6 exhausted all 5,460 input/seed pairs. All 177,796 gate
positions, intermediate head and word values, outputs and restorations
passed. There were 91,232 changes of role and of dirty word inside
the sweeps. Treating the dirty rail as the original regardless of
parity broke 5,238 restorations. Omitting retirement repair broke 3,794.
Both faults preserved every answer. The audit initially assumed only
endpoint offsets mattered for the first fault. In fact each pre-update
odd word contributes its value to the drift by XOR. Counting these
independently recovers the entire fault census.

A consistent static encoding (t XOR v, t) also works. Removing masking
altogether leaves the same streaming computation. Adaptivity is needed
for correct decoding of this representation, with no evidence it helps
the task. For comparison the purely syntactic tree of the last head
expands gate counts by assigning 1 + h + old_column to both
outputs, starting from zero. At width 8 this gives 4,748,341 occurrences
versus 64 actual transitions. The audit propagated demand backwards.
This tree duplicates even repeated edges from one producer. Its size
is neither a lower bound nor a speedup against direct computation.

## 2 · A single question can force all answers to be retained

OFF_MOONSHOT: auxiliary family, no inference to arbitrary DAGs.

Fix a deterministic exact solver at a handoff before a question is
known. No answer has escaped. All mutable information, including heads,
time if visible, stack and control, fits s clean and d arbitrary borrowed
bits. Read-only program data are independent of the input and seed.
The seed is unavailable except through that state. Require restoration
for each possible question. For a fixed state and input there can be
at most one initial seed. Otherwise the same continuation would have to
restore two different strings. Thus if at most M distinct inputs can
share any state, on N possible inputs we need

    N 2^d ≤ M 2^(s+d),   hence s ≥ ceil(log2(N/M)).

Take w independent three-bit symbols, apply the public nonlinear
bijection (a,b,c) ↦ (a,b,c XOR ab) once to each, then share the results
across k=w/8 XOR accumulators specified by a public k by w binary
matrix. A question selects **one** three-bit answer. Permit one original
symbol probe after the handoff, even for repair. For any fixed state
the union of the addresses over all k questions has size at most k.
Each address can depend on that state and the question. We reason
about separate continuations, without assuming the solver can rewind.

If every nonempty row sum has weight greater than k, deleting those
columns leaves full row rank. Conditional on any assignment of the
probed symbols the remaining transformed symbols still range freely.
Exactly one fraction 8^(-k) of completions gives the required vector
of answers. Summing over assignments gives M ≤ 8^(w-k) and **s ≥ 3k**,
for any dirty budget. Equivalently, the late question can force the
entire answer vector's information to survive even with one reread.
Direct accumulation attains 3k data bits at the handoff with fixed
control. This says nothing about optimal peak scratch during the pass.

| w | k | Nonempty sums checked | Minimum weight | Active terms | Required clean data bits |
|---:|---:|---:|---:|---:|---:|
| 32 | 4 | 15 | 11 | 63 | 12 |
| 64 | 8 | 255 | 20 | 238 | 24 |
| 128 | 16 | 65,535 | 41 | 1,060 | 48 |

All three first draws passed. For all multiples of eight such matrices
exist. The probability of failure is at most (2^k−1) times the volume
of the binary ball of radius k divided by 2^w, by summing over nonempty
row subsets. Weight its binomial terms by (1/7)^j to bound the volume
by 7^k (8/7)^w. The resulting bound is below one since 14 (8/7)^8 < 256.
This is an existence argument with a supplied matrix. Its description
costs kw bits. Exhaustive certification costs O(k 2^k) w-bit word
operations offline and supplies no advice to the running algorithm.

Both streaming solvers read w symbols, transform w times, inspect kw
coefficients and perform the active updates above. Both use 3k clean
data bits plus two loop indices, dimensions and constant word scratch.
The adaptive solver adds 3k dirty bits, k initial copies, two rail reads
and writes with parity decoding and encoding per active update, and k
retirements. It restores **before** question arrival. The replay checks
all 896 answers on 96 pairs against direct streaming and row-first
evaluation. One-hot rows allow zero retained data via one probe. A
known question needs only one accumulator. With unlimited rereads even
a delayed question permits zero retained data by recomputing its row
from the selected source symbols. Charging this access is essential.

## 3 · What transfers to the actual core?

Both directions permute the 240 local (head, bit) states. Recover the
old bit by XOR with the nonlinear predicate of the new head, then
undo multiplication by the corresponding generator. The whole
input-to-(head,tape) map is injective for every width. At a cut before
any output, r subsequent binary input probes give at most 2^r decision
leaves per state, even adaptively. Each leaf fixes the whole result and
the returned seed. Thus **s + r ≥ w**. This applies to the specified
full-output handoff, even with arbitrary prior work. If output is
streamed earlier or input remains freely readable, the argument
cannot force this much workspace.

For a single late question on this same core, permit a choice of head
or any final bit, with one input bit probe. Take the head and first
k−1 bit questions separately. For each k-address set, group inputs by
probed values and sum the largest joint answer frequency in each group.
Maximize the sum over all sets to upper-bound M. This relaxes the solver
by letting all answers see the union. Smaller sets can be padded.
All inputs and sets were checked twice, by histograms and bitsets.

| w | k | Upper bound on M | Clean bits required | Identity control |
|---:|---:|---:|---:|---:|
| 8 | 2 | 12 | 5 | 0 |
| 10 | 3 | 26 | 6 | 0 |
| 12 | 4 | 56 | 7 | 0 |

These are finite lower bounds. The head alone has 120 possible values.
The table cannot establish asymptotic growth or transfer the auxiliary
family's bound to the S5 single-question problem.

### Work and memory on the fixed harness

| Width | Gates each | Direct clean | Adaptive clean | Borrowed | Adaptive total |
|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 54 | 72 | 8 | 80 |
| 16 | 256 | 68 | 86 | 16 | 102 |
| 32 | 1,024 | 90 | 108 | 32 | 140 |
| 64 | 4,096 | 128 | 146 | 64 | 210 |
| 128 | 16,384 | 198 | 216 | 128 | 344 |

The comparison uses explicit packed register budgets. These exclude
Python heap overhead and allow some spare registers. Allow both w clean live bits, six
width-sized counters of bit_length(w) bits, two seven-bit heads and
eight bits for direction, offsets and flags. Add six three-bit temporary
words and w borrowed bits for the candidate. Reuse scratch across
phases. Fixed S5 tables, w read-only input bits and w+7 write-only output
bits are common. If output is charged separately add w+7 to both. The
harness's own direct meter counts only w+7, or 135 at width 128. Its
candidate meter includes both rails. Neither convention favors a win.

Both read w input bits once, run w² transitions and emit w+7 bits.
Direct copies w bits and updates one cell per step. Adaptive packs
ceil(w/3) pairs, reads and rewrites both rails per step, decodes and
reassigns by parity, retires each pair and unpacks w bits. The harness
generates and checks a known dirty pattern in two additional word
passes. External random and exhaustive tests compare against the
original seed outside the solver. Trace logs, counters, oracle calls
and audits are verification costs outside solver state. No host
timing or QEMU claim.

The [immutable harness](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
passed both cases per width for correctness, then pruned both methods.
The candidate's fitted exponent 0.3242 is misleading because of additive
overhead. Its marginal bits per unit of sqrt(T) were 2.0938 versus
1 direct. Four additional input/dirty pairs per width passed all gates
and restoration. At T=w² the live clean rail alone still costs sqrt(T).

**Stop.** Sharing resolves repeated visits on this DAG. A viable new
mechanism must change the cost of retaining or reconstructing the live
information, with identical access for direct evaluation. These proofs
leave general multitape simulation open.

From this directory run the two REPRO commands, then run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_live_dag.py`
from the linked harness directory. The receipt pins source hashes.

OFF-FRAME for a complexity crossing.
