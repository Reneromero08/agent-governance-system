# A changed answer in two jumps, with an expensive compiler

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: changed_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error changed_check.py --verify && python3 -B -W error changed_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** After compilation, two lookups of
powered maps suffice to return a changed head and tape pair without
replaying its trajectory. The adaptive solver also reads routing advice
and sometimes one more input bit. The direct solver can always take the
same two jumps in a fixed order. Building the maps costs more local
transitions than simulating every possible initial word at each tested
width. The strongest result is a lower bound for predicting the output
that makes no assumption about how the internal transitions are evaluated.

[Frozen plan](CHANGED.md) at bb08d40b7 · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_changed.py)
· [Experiment](changed_check.py) · [Independent audit](changed_audit.py)
· [Receipt](changed_receipt.json). The AGS graph returned the
[previous card](../../../../_refactor/handoffs/KBQA-20261222025138.md)
and [global consistency study](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The semantic index reported a refresh warning. We checked the
[earlier return test](ENDPOINT_RESULT.md) and core source directly.
Here the measured answers are actual changes, including inputs with
no short return certificate. No special word was selected.

## 1 · Recover the route without a saved copy of the seed

Let P be a round trip on the complete S5 head and tape. Each local
update is a permutation, so P is invertible. On an even balanced run
take n=w/2, a=floor(n/3), b=n−a. Define A=P^a and B=P^b. The initial
state is (identity,x), abbreviated x. The unknown borrowed bit d selects
A first when zero, B first when one. Both orders give P^n(x).

For a middle state z, each image contains at most one source. If just
one route can reach z, the route follows from z alone. If both can
reach it from distinct inputs u and v, choose any j with u[j] ≠ v[j].
Store j and u[j] as public advice indexed by z. Reading x[j] recovers
the original route exactly. Without another read, the same z cannot
distinguish those routes. If u=v, even the entire source cannot recover
the seed from z. The solver detects this case before overwriting and
takes a direct path with the seed untouched. This trichotomy assumes
the persisted information is exactly z and access to immutable x.

Operationally the solver puts the low bit of z into the borrowed cell
and retains the high bits. The second stage reconstructs z, identifies
the route, restores d and performs the complementary jump. The
implementation charges the full transient index, including packing
and the lookup result. No saved copy of d crosses the handoff. A
direct solver stores z normally. Saving one clean bit at the handoff
alone cannot justify an extra table.

The four-source test exhausts all 24² ordered permutation pairs with
both seeds on each source. The 3,456 distinct-preimage cases each
needed one probe. Wrong routing broke every one of their complementary
answers. Omitting repair damaged 1,728 seeds. In the other 1,152 cases
the identical preimage forced the escape. This test uses the inverse
of each route followed by complement as its exit law, since arbitrary
test permutations need not commute. The core uses actual powers of P.

## 2 · All inputs, both seeds

| Width | Words | Tape changed | Only head changed | Zero extra reads | One extra read | Restored |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 64 | 62 | 2 | 128 | 0 | 128 |
| 8 | 256 | 256 | 0 | 510 | 2 | 512 |
| 10 | 1,024 | 1,021 | 3 | 2,026 | 22 | 2,048 |
| 12 | 4,096 | 4,095 | 1 | 8,118 | 74 | 8,192 |

The last three columns count seeded runs. All 5,440 full answers changed.
None used the escape. All 10,880 runs restored the bank. Reversing the
decoded route gave 10,880 wrong answers. Omitting repair preserved all
answers but left 5,366 dirty bits wrong. The independent permutation
replay verified output hashes, the two middle images, intersection
counts and the predicted amount of damage.

### What the compiler actually costs

Put N=2^w and M=120N. Encode a state as head index times N plus tape
word. Build the left sweep for every head and prefix, extending by one
cell at each level. Build the reverse sweep analogously from suffixes.
This costs 480(N−1) single-cell transitions in total. Compose them to
make P, then square to P². Width 6 uses P and P². Width 8 also composes
P³. Widths 10 and 12 use P⁴, paired with P and P² respectively.
The compiler does not run w sweeps for each answer. It covers the
entire one-trip state space, including the local behavior of the
queried path. Only the query avoids reconstructing that history.

| w | Build transitions | Composition entries | Replay one | Replay all N | Peak array bytes | Resident bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 30,240 | 15,360 | 36 | 2,304 | 99,840 | 69,120 |
| 8 | 122,400 | 92,160 | 64 | 16,384 | 399,360 | 276,480 |
| 10 | 491,040 | 368,640 | 100 | 102,400 | 1,597,440 | 1,105,920 |
| 12 | 1,965,600 | 1,474,560 | 144 | 589,824 | 6,389,760 | 4,423,680 |

Each composition entry reads two map entries and writes one. New arrays
are initialized too. The two sweep builders initialize and fill
480(N−1) entries plus two 120-entry bases. Each composition initializes
M slots. Route setup initializes M 32-bit owners and M byte tags and
scans N sources per route. It writes one owner and two tags per source
and tests for collisions. Two 32-bit maps, owners and tags peak at
13M bytes, then maps and tags occupy 9M. The compile-time meter adds
twelve 32-bit scalar slots, 16 control bits and one borrowed bit. These
are logical budgets for these widths. The Python runtime, test fixtures,
oracle calls and audit structures are separate.

A warm adaptive query reads w source bits, two maps and two tags,
conditionally rereads one bit, reads and writes the bank twice each,
then emits w+7 bits. An escape would repack the source and repeat the
first jump. Direct always composes two lookups with no routing tags,
reread or borrowed cell. It needs 8M resident bytes. The direct endpoint
table costs another 2N lookups and N writes to derive from the same maps
or can be built with N ordinary replays. It needs only 4N resident bytes
and one lookup. At width 12 this is 16,384 bytes, one 270th of the
adaptive tables. Even with free setup, direct wins on access
count and storage. No wall-clock or QEMU speed claim follows.

## 3 · What if a solver predicts only the changes?

Let F(x) encode the seven-bit final head and w final tape bits. Test both
F and D(x)=F(x) XOR (0,x). D is a different output contract. Turning it
back into F needs access to x or stored source bits. We grant D as an
easier alternative and test it separately.

For an input position j, hold all other bits fixed. Let u and v be the
two outputs for j=0 and j=1. Record the **ordered pair of masks**

    (bits rising from 0 to 1, bits falling from 1 to 0) = (v AND ~u, u AND ~v).

These masks discard every unchanged output bit. For each fixed j at
each tested width, at least one mask was nonempty. **Every assignment
of the other bits gave a different pair.** This is stronger than mere dependence on every bit.
The independent audit verified all 30,912 edges for each output contract.
It used raw permutations and no compiler code.

### A bound independent of the internal history

Suppose a deterministic exact solver can adaptively read single input
bits, retain s clean bits and d arbitrary borrowed bits, and write any
final output coordinate early exactly once. Output cannot be read back
or used as hidden state. Charge control, addresses, stack, any readable
logs and all persistent side information. Public tables are input- and
seed-independent. The bank must be returned exactly. No gate order or
trajectory requirement enters this argument.

Nonzero edge changes force every bit to be inspected on every input.
Stop immediately before the last previously unread bit j is probed.
The machine state specifies j. Flipping it cannot affect anything up
to this cut. The 2^(w+d) input/seed pairs thus form 2^(w+d−1) pairs of
continuations, even if j varies across executions.

From the cut state simulate both possible replies. If each continuation
makes at most r further binary source probes, give the decoder two
padded strings of length r. All addresses are inferred from the
simulation. Comparing the two output suffixes recovers the rising and
falling masks. Every earlier output was identical on both branches.
The masks and j recover the other w−1 source bits by the measured
injectivity. Either continuation recovers the original seed by exact
restoration. Consequently

    2^(w+d−1) ≤ 2^(s+d+2r),    so    s + 2r ≥ w−1.

This is a general implication of the signed changes being injective
for each j. If a mask pair occurs at most B times, the same proof loses
at most log2 B bits, assuming all edges remain sensitive. The premise
has been checked here only at the four finite widths. Earlier rereads
are unrestricted. The late-probe bound is a consequence of the same
census, without a separate tuning round.

### Direct test of compact decision diagrams

The full census considered every set of read positions and every
assignment to them. At a fixed cut two assignments can merge only
if every nonconstant output coordinate agrees on the entire unread
subcube. Coordinates constant on both sides may already be emitted.
Before completion no two distinct assignments merged for either F or D.
For adaptive read-once solvers a shared state must also have the same
unread set. Otherwise its next actions would eventually repeat a read
on one history or miss a required bit on another. The last-bit bound
above already handles arbitrary probe order.

| w | Read-once clean lower bound | Difference DAG edges | Packed DAG bits | Packed answer bits for N words |
|---:|---:|---:|---:|---:|
| 6 | 5 | 126 | 3,560 | 832 |
| 8 | 7 | 510 | 16,868 | 3,840 |
| 10 | 9 | 2,046 | 77,792 | 17,408 |
| 12 | 11 | 8,190 | 352,220 | 77,824 |

The concrete low-bit-first DAG emits newly fixed coordinates on edges.
The bit count includes a root mask and value and a next-state index,
mask and value per edge. It excludes the offline search over restrictions,
which processes 4^w output entries per representation. The DAG is built
from all N outputs and checked on every word. Its width doubles at each
nonterminal level. In contrast, bitwise complement changes every tape
bit but can stream F directly with constant data workspace, and D is
constant. Its compiled difference DAG has width one. Change alone
does not imply a storage barrier.

### Transfer and stop

The [immutable core](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
pruned the candidate. At width 8 it charged 3,195,281 bits including
construction. Widths 16, 32, 64 and 128 exceed the declared cap and
use ordinary replay, costing 68, 90, 128 and 198 modeled bits. The
extra eight fresh words per width passed. Of 80 seeded checks, 16 used
jumps and 64 used the fallback with the bank untouched. No large-width
prediction is claimed. Run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_changed.py`
from the harness directory in addition to the two REPRO commands.

**Stop after three rounds.** Two unequal jumps solve the changed-answer
problem after expensive compilation. The remaining obstruction is to
generate the needed map entries cheaply with little live state. The
last-bit test applies even when a solver has no interest in the history.
There is no general multitape bound or C-Wall 2 crossing here.

OFF-FRAME for a complexity crossing.
