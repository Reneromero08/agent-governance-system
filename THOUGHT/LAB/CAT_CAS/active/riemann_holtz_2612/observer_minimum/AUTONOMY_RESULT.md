# How much history does one final bit need?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: autonomous_question
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: final-only theory test. No new unrestricted solver.
REPRO: python3 -B -W error autonomy_check.py --verify && python3 -B -W error autonomy_audit.py
Research-Gate: diagnostic theory, one construction, stopped. Hardware dependency: none.

**The question can evolve by itself. Its description becomes expensive.**
We pulled a single final question backwards through every gate without
computing an intermediate answer on the actual input. A forward pass then
updated just the remaining question after each input bit. No recursion,
saved sweep heads or intermediate tape rows. One borrowed bit selected the
probe order and returned exactly. Removing it worked equally well.

**A finite optimum.** Ask only for final tape bit zero of the unchanged
width-16, 16-sweep S5 task. Read each original bit at most once. After
11 probes even the best adaptive scheme needs **2,046 distinguishable
states per starting tape**, and that many suffice at this cut. The best
fixed order needs 2,047. Both require 11 bits beyond the borrowed register.
This holds even granting free width-dependent compilation. It says nothing
about arbitrary rereads or the asymptotic growth of this specific task.

[Plan](AUTONOMY.md) · [Construction](autonomy.py) · [Census](autonomy_check.py)
· [Independent replay](autonomy_audit.py) · [Receipt](autonomy_receipt.json).
Run REPRO here with Python 3 and NumPy. The [board](../../../../_refactor/handoffs/KBQA-20261223205720.md)
asked for an aggregate that avoids generating its ingredients. The AGS graph
returned the [cold regeneration study](REGEN_RESULT.md), which keeps a
growing list of heads. [Earlier one-bit tests](PULL_RESULT.md) fixed a
middle cut. [Adaptive retirement](RETIRE_RESULT.md) required all outputs.
Here the target is one final bit and any adaptive order is allowed.

## 1. Evolving the question

Let P(q,x) ask for the desired final bit given a hypothetical head and row
at the current time. Initially, at the end, P is just the bit selector.
Represent it as 120 packed Boolean functions of w inputs. To move one gate
backward, for each incoming head q and each possible local symbol b, take
the row for the outgoing head q' = q g_b. If the flip predicate on q' holds,
shift by 2^i in the direction that exchanges address i's two halves. Keep
only positions whose incoming symbol is b. Union the two disjoint masks.
This permutes truth values by the actual gate. It never calls a routine for
the previous contents of a cell. Induction gives the original question
on the initial head after w² such operations. The trade is explicit. We
track a predicate on every hypothetical state, including unreachable ones.

At each input depth identify two remaining functions when equal, or share
one node with opposite signs when they are complements. Build bottom-up,
interning the two child labels after making the first sign positive.
The current signed label and the next source bit determine the next label.
At a leaf the sign is the answer. The dirty bit selects which address in
each consecutive pair to read first. Toggle it after each probe. At depth
i its value XOR the parity of i selects the proper table without a copy of
the initial bit. Even w restores either starting value. Any other dirty
bits remain untouched. This proves exact restoration for arbitrary starting
tapes on this even-width schedule. Fixed order needs just one table.

## 2. Why the adaptive bound holds

Fix the original dirty contents. At a cut, a history has read some set of
positions with particular answers. Its remaining question is a Boolean
function on all w addresses ignoring the ones already read. A shared
configuration must imply the **same function**, even when two histories
read different positions. From either history all unseen assignments are
possible. On any continuation the first attempt to inspect an already
read address would violate read-once on a valid completion. Thus we can
feed both continuations the same arbitrary full word. They must produce
the same answer and final dirty tape. This also separates distinct initial
tapes. Count the entire configuration, including any control or address
information that distinguishes futures.

For each free set U, vary every assignment to its complement and compare
the exact response vectors on U. A variable is essential when toggling
it changes at least one reply. Equal functions must have identical sets
of essential variables. With full support this forces equal U. For
deficient support the independent audit removes the unused arguments and
compares the reduced vectors with their actual address labels.

| Width | Free addresses | Sets | Restrictions | Missing at least one argument | Excess copies within sets |
|---:|---:|---:|---:|---:|---:|
| 12 | 6 | 924 | 59,136 | 0 | 0 |
| 14 | 6 | 3,003 | 768,768 | 0 | 0 |
| 16 | 6 | 8,008 | 8,200,192 | 0 | 0 |
| 16 | 5 | 4,368 | 8,945,664 | 650 | 2 |

No five-free restriction was constant. Thus no earlier path could terminate,
since a constant would extend to a constant restriction here. All 2^11
histories occur and are distinct partial assignments. At the first
different reply two paths assign opposite values to a common address.
None of the 650 deficient restrictions coincide across different U.
Only two duplicate pairs exist in the entire census. They are below,
with address zero least significant and free positions zero-filled.

| Free U | First assignment | Second assignment |
|---|---:|---:|
| 0, 7, 8, 13, 15 | 6758 | 18502 |
| 3, 6, 9, 10, 15 | 2099 | 26912 |

Consequently at most two of the 2,048 histories can be merged away.
To attain both savings, **read address 2 first**. If one, leave the first
set free. If zero, leave the second free. Read the other ten fixed positions.
Now encode the residual function including its support. Both pairs merge.
The audit verified this decoder on every 16-bit word. A fixed order picks
one U and can realize only one merge. With d borrowed bits and exact return,
there are at least 2^d × 2,046 configurations. Leaving them alone attains
that factor at this cut. This is an information optimum at one layer of an
unrestricted read-once decision diagram, not a peak implementation cost.
The last two duplicate pairs and the adaptive construction were derived
after the planned five-free check, then independently replayed.

## 3. Accounting and controls

| Width | One predicate in bits | Peak signed label bits, fixed | Packed fixed table bits | Packed two-order bits |
|---:|---:|---:|---:|---:|
| 8 | 30,720 | 6 | 589 | 1,186 |
| 10 | 122,880 | 8 | 2,477 | 4,970 |
| 12 | 491,520 | 9 | 9,213 | 18,450 |
| 14 | 1,966,080 | 11 | 37,605 | 75,210 |
| 16 | 7,864,320 | 13 | 160,981 | 321,962 |

The implementation builds old and new predicate layers, plus a constant
number of 2^w-bit masks and shift temporaries, looping over 120 heads for
each gate. At w=16 that routes 2,013,265,920 Boolean entries for one bit.
Each order additionally permutes w·2^w address bits and interns 2^w−1
pairs, using arrays of labels and a dictionary. Building the second table
retains the first. The table columns count the root and both child labels
at the next layer's width, before offsets, indexing, allocator and Python
overhead. These are logical payload counts, not measured heap peaks.
Online work is w probes and w transitions, plus w toggles for steering,
a depth counter and table addressing. The fixed solver matches those
probes with less storage. The compiled label widths include an explicit
sign. They need not achieve the cut optimum.

The direct in-place oracle at width 16 uses 16 input reads, 256 cell steps,
a 16-bit row and a seven-bit head plus counters, with no compilation.
It delivers every output. Our 13-bit label alone leaves out costs that
already disqualify the method. Even one uncompressed predicate costs
120·2^w bits versus the target below w by a fixed power when T=w².

Both dirty starts passed 184,064 answers in total. All words and all 15
coordinates at width eight, 128 fresh words and all 17 coordinates at ten,
and every word for bit zero at 12, 14 and 16 were checked against the core.
The independent tuple replay also checked bit zero over the full domain
at all five widths. Omitting the last toggle broke restoration on every
seeded answer while preserving output. Using the incoming head for the
flip changed 32,882 width-16 answers. Parity at width 12 kept just two
residuals per six-free set despite having full support. The test can detect
genuine forgetting.

For context the [previous full hybrid](PROJECTION_RESULT.md) was rerun on
the unmodified core and again pruned at 756 logical bits at width 128.
That is a separate reference, not a large run of this compiler. Stop this
branch. C-Wall 2 remains open. A useful successor must explain how it
avoids both the compiled truth space and a nearly lossless read-once
history. This test leaves source reaccess available.
