# One selective reread can replace two saved bits

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reprobe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite cut theorem. Separate unrestricted full-output transfer.
REPRO: python3 -B -W error reprobe_check.py --verify && python3 -B -W error reprobe_audit.py
Research-Gate: diagnostic theory, one construction, stopped. Hardware dependency: none.

**The selector eliminates exponential compilation. It reduces the information
kept at one boundary, but still needs a row to generate the address.** At
width 16, forgetting the whole prefix forces seven late probes in the
worst case, even with an arbitrary restored tape. A clean selector achieves
the same savings. C-Wall 2 stays open.

[Plan](REPROBE.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_reprobe.py)
· [Census](reprobe_check.py) · [Independent checks](reprobe_audit.py) · [Receipt](reprobe_receipt.json).
Run REPRO here with Python 3 and NumPy for the audit. The
[board predecessor](../../../../_refactor/handoffs/KBQA-20261223210851.md)
allowed arbitrary read-once order. The AGS graph returned
[ordered replay](REREAD_RESULT.md), whose bound assumes every sweep trace.
Here the boundary is fixed and later addresses can depend on the unseen
suffix. We require only one final answer and impose no trace requirement
on the lower bound. The earlier 11-probe optimum concerns a different cut.

## 1. Exact prices of a late address

Use the original S5 oracle at w=t=16. First see x at addresses 0..6.
Only after this boundary may the solver see the remaining nine bits y.
It may then access y and compute freely for the cut theorem. Count probes
of x separately. Return only final tape bit zero, f(x,y). Require exact
restoration for every initial d-bit bank. Count all input-dependent clean
state at the boundary, including control and any accessible logs. The
following minima allow unlimited later workspace and public tables.

| Allowed late prefix access | Minimum clean bits at boundary |
|---|---:|
| None | 7 |
| One address determined before seeing y | 6 |
| One address chosen after seeing y | 5 |
| Seven addresses | 0 |

**With zero clean bits, seven probes are necessary in the worst case.**
Here is a general reason. For each fixed x, mapping initial dirty states
to states at the boundary must be injective. A collision would give the
same continuation for fixed x,y but two different mandatory restorations.
With only the d dirty bits available the map is onto. Thus the very same
boundary state, say all zeros, must support every x. From that state the
continuation is an ordinary query algorithm on x for every fixed y.
This reasoning also applies when the dirty state is arbitrarily scrambled.
It assumes that the requested result has not already been communicated.
In this test every row of f varies with y.

For suffix integer 2 (only address 8 set), exactly **63 of 128** prefixes
give one. If every decision path omitted at least one prefix bit, each
accepting leaf would cover an even-sized subcube. This cannot sum to 63.
The weight is odd for 252 of the 512 suffixes. Reading all seven again
suffices. In contrast the positive control f(x,y) = x[y mod 7] needs one
probe and no summary. An address supplied by the suffix can be cheap.

## 2. How the selector works without a compiled answer table

The four masks 0, 85, 102, 120 place the seven nonzero three-bit vectors
at the seven prefix addresses when read vertically below the zero mask.
Positions 4 and 5 distinguish all four masks. Toggle one borrowed bit,
use the toggled value to translate position 4, and XOR away the unique
mask that clears both positions. Save the remaining five bits. The bank
and those bits determine a base B. The possible prefixes are exactly
B XOR each mask. Each starting value chooses a valid partition into
32 groups of four. A fixed zero translation works without a borrowed bit.

Generate the four answers a,b,c,e on those possible inputs and the same
suffix. If equal, return a. Otherwise interpret (b XOR a, c XOR a, e XOR a)
as a nonzero integer, least significant coordinate first. Subtract one
to get the address i. Return a XOR x[i] XOR B[i]. The vertical pattern
at i is exactly the required correction for all four possibilities.
Toggle the bank again. Both paths restore the bit, and every other dirty
bit remains untouched. No copy of the starting value is needed.

This works for **any** Boolean question on seven prefix bits and any
suffix when its four answers can be generated. The selector does not
learn which of the four prefixes was real. That is why one binary probe
can suffice despite two missing bits. The advantage over a fixed probe
depends on paying to calculate the question-specific address.

## 3. Why one probe cannot do better here

All 128 answer rows are different. With no late probe a configuration
identifies the prefix and starting tape. A predetermined address permits
at most two such pairs per configuration. Both bounds are attained by
storing the whole prefix or leaving out one fixed bit. For adaptive probes
we checked every one of the 10,668,000 four-prefix sets. The 512 suffixes
realize all eight Boolean splits on each set, identifying complementary
patterns. The independent check used adjacent pair differences on a
separately simulated transition table.

Fix a boundary configuration. For fixed x it cannot contain two initial
tapes. If it contains two different starting tapes, both probe replies
are needed just to separate them for every y. Each tape would then give
only one answer for each y, hence at most one prefix per tape. Three
starting tapes cannot fit. Otherwise consider five distinct prefixes
sharing the configuration and the same starting tape.

For a given y the answer across these five is constant or equal to one
of seven address columns up to complement. Thus there are at most eight
splits. Restricting to any four must give all eight, so every deletion
must be bijective on the splits. Normalize the first row to zero. Rows
two through four then form the three-bit cube. Deleting any one of these
three rows forces the fifth row to flip along that axis. It must be
parity or its complement. But deleting the first row now identifies
opposite cube points up to complement. Contradiction. The audit also
checks all 256 possible fifth rows.

There are therefore at least 128·2^d / 4 boundary configurations, requiring
five clean bits beyond d. This optimum and the zero-summary argument
hold regardless of the size of a hypothetical offline compiler.

**Multiple probes.** For a k-bit prefix, let R be the binary rank of
the prefix-by-suffix answer matrix. With s clean bits and at most r
adaptive late probes, a necessary condition is

    2^s · sum_{j=0..min(k,r)} binomial(k,j) >= R.

Index rows by (x, initial tape) and columns by (y, demanded final tape).
An entry is the answer AND the indicator of that final tape. Exact return
makes a block diagonal matrix of rank R·2^d. Within a single boundary
configuration each column is a decision tree on x of depth at most r,
with y fixed. Its polynomial over GF(2) is a sum of accepting path
products of degree at most r. Even for partially reachable configurations
one can prune unreachable branches. The monomial count bounds each
configuration's rank. Sum over at most 2^(s+d) configurations and cancel
the tape factor. Here R=128, giving s at least 7,4,3,1 for r=0,1,2,3.
The split argument strengthens the one-probe case. These rank bounds
need not be tight. No growth rate for R on larger S5 tasks is assumed.

## 4. Full costs and controls

The single-bit solver uses no recursion or width-dependent advice. It
keeps a reusable work row, sequentially simulating the four hypotheses.
At width 16 this costs seven initial probes, 36 suffix probes, zero or
one additional prefix probe, 28 candidate prefix writes and 1,024 S5
updates. Direct evaluation reads 16 bits and uses 256 updates. The
selector performs one mask lookup, a three-bit pattern calculation
and at most one conditional correction. Four fixed seven-bit masks
are the only added constants. The verifier's truth matrix, rank tests
and set enumeration are outside the solver. They are regenerated on
replay and never passed to it.

All 131,072 word/start pairs were correct and restored. There were
15,928 constant cases and 115,144 late reads. Rotating the selected
address by one gave 57,753 errors. Omitting the final toggle leaves
all 131,072 starts wrong. A clean partition reproduced all 65,536
answers. The verification also tested all 16 answer patterns per group.

For full output the candidate shares four endpoint rows across w+7
Boolean selections. It reads the original word once, then at most w+7
extra prefix bits. It performs 4w² S5 updates, writes four initial rows,
and toggles the bank twice. The stock harness treats output as write-only.
Logical peak reserves 1 + copies·(w+7) + 6·bit_length(max(w,t,7)) + 48
bits for the dirty bit, rows and heads, counters, labels, masks, answer
bits and control. The single solver uses one copy and the full solver
uses four. This is logical storage, not Python heap size.

| Width | Single peak | Full peak | Stock direct peak | Full steps | Direct steps |
|---:|---:|---:|---:|---:|---:|
| 8 | 88 | 133 | 15 | 256 | 64 |
| 16 | 102 | 171 | 23 | 1,024 | 256 |
| 32 | 124 | 241 | 39 | 4,096 | 1,024 |
| 64 | 162 | 375 | 71 | 16,384 | 4,096 |
| 128 | 232 | 637 | 135 | 65,536 | 16,384 |

Stock direct charges just a row and head. Giving it the same counters
and control reserve as the single solver still leaves it one dirty bit
cheaper. At 128 the full selector used 108–126 additional input reads
on 32 seeded holdouts. A stronger full-output control at the same
five-bit cut stores addresses 0..4 and recovers 5 and 6 later. It
takes w+2 reads if forced to inspect all seven first, or w if it can
defer two reads. It runs the computation once. All 80 fresh words across
five widths passed both fixed controls and both dirty starts.

From the core directory replay
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_reprobe.py`.
The unrestricted verdict was PRUNED_NO_SUB_SQRT_SCALING. Stop here.
The missing mechanism is a cheap way to determine the relevant address
without already simulating the alternatives. The finite cut result does
not rule out interleaving fresh input and rereads at other boundaries.
