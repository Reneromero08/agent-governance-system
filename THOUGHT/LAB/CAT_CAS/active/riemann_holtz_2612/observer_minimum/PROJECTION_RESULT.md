# Regenerating one block works. The computation already sees that block.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: streamed_projection
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: individual requests are diagnostic. Full transfer uses the stock grid.
REPRO: python3 -B -W error projection_check.py --verify && python3 -B -W error projection_audit.py
Research-Gate: diagnostic theory, one construction, stopped. Hardware dependency: none.

**Exact regeneration and restoration succeeded. C-Wall 2 stays open.**
One transform coefficient replaces the entire response array. The evaluator
forms its samples by computing each output block. It can instead select the
wanted block at that very moment. That simplification works at every depth,
even though the sweeps themselves are nonlinear. Both recursive methods
still keep one pending computation per sweep.

[Plan](PROJECTION.md) · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_projection.py)
· [Census](projection_check.py) · [Independent checks](projection_audit.py)
· [Receipt](projection_receipt.json). Run REPRO in this directory.
The [board request](../../../../_refactor/handoffs/KBQA-20261223204425.md)
came from [input-steered coverage](DISPERSION_RESULT.md). Searching the AGS
graph for regeneration led through [the cold replay card](../../../../_refactor/handoffs/KBQA-20261222043107.md)
to [its growing list of heads](REGEN_RESULT.md). Here the saved list and
the response array are both absent in the fully recursive version.

## 1. A single coefficient with an arbitrary starting tape

For width w, group consecutive addresses into n = ceil(w/k) little-endian
blocks of k bits, allowing a short final block. Borrow k bits once for
the whole computation. Use the previous k on all core sizes. For the
extra width-four test use two bits. Let N be the least power of two at
least n. It divides 2^k. Search for a prime p above 2^k with N dividing
p-1, a root g of order N and the inverse of N modulo p. No table of points.

For row r after r sweeps, let D_u be its block u. A request for block j
and terminal head returns the head and this scalar modulo p.

    F(z) = sum_u D_u z^u
    D_j = (1/N) sum_{z in <g>} z^(-j) F(z)

The inner geometric sum for exponent u-j is N for u=j and zero otherwise.
Each digit is below p, so there is no rounding or ambiguity. To form each
sample, visit the input blocks to sweep r in sweep order. Request block u
of row r-1 recursively. Take the preceding terminal head from the first
reply. Advance the actual S5 transitions bit by bit, using the current
sweep's head across blocks. Fold each new block into F and discard it.
At row zero read only that block of the immutable input. Every point
replays the same sweep and obtains the same terminal head.

At entry let the dirty register be d. Start with offset zero and use
z = g^((d+offset) mod N). Extend the visited integer interval by one on
the left for an odd F and right otherwise. Update the register by the
difference of offsets modulo 2^k. Before N visits the interval has no
repeated residue modulo N. The last visit completes a full cycle in any
order. Subtract the final offset. By induction each child returns the
very register it received, so every caller sees exactly its own walk.
The base reads no borrowed bits. This proves exact restoration for **every**
entry value and input, at every finite depth with valid parameters. No
saved copy of d, no random tape assumption. The audit alone saves copies
to detect even a transient failure at a return.

## 2. What the dispersion buys

Reorder the two finite sums above. The weight on block u is exactly
the indicator of u=j. Since the sample producer already computes every
D_u independently of z, one pass can simply retain D_j. This is a direct
algorithm for the identical request, implemented separately in the audit.
It needs no dirty bits, field arithmetic or sample table. It does still
need to advance the head through unwanted blocks. A **cold first-sweep
request including the terminal head requires exactly w reads**. Flipping
any one source bit changes the group product A g_b B by cancellation,
as the two generators differ. A deterministic path that skipped this
bit would be identical on both inputs. Direct selection meets the bound.
It does not follow that a block alone needs every bit or that later
requests with retained information obey this bound.

There is a real difference between access to a sample and access to its
producer. For arbitrary field coefficients, fewer than n distinct nonzero
samples cannot determine even the constant coefficient. Against the all-zero
transcript, the product of (X-z) over visited points has degree below n,
agrees there and differs at zero. This also handles adaptive choices.
That polynomial need not be a reachable S5 row.

For actual width-eight first rows, give an ideal lookup the terminal head,
starting cursor, requested index and all reachable responses for free.
Over 256 inputs × 8 tapes × 3 requests, the first unique answer came
after zero samples in 656 cases, one in 4,130 and two in 1,358. Fixed
order and feedback had identical histograms. At cursor zero, inputs
00001100 and 10000010 in address order both yielded head 33 and first
sample 5, yet block zero was 2 and 1 respectively. Two samples suffice
here even though the simple projection uses four. The lookup is a diagnostic
with an uncharged codebook. It is excluded from solver results.

## 3. Counts and stopping decision

Set B = nN. A single depth-r request reads w N B^(r-1) source bits.
Direct selection reads w n^(r-1). Multiply by n for the full output,
which the diagnostic checks one block at a time. A full recursive answer
makes C = n sum_{i=0}^{r-1} B^i positive-depth calls, performs w N C S5
updates and makes C N (n+2) modular power calls plus C (N(n+1)+1)
explicit modular multiplications outside powers. Each call makes N-1
moves and one undo. One shared cursor suffices. Fixed order uses the same
counts and can dispense with the cursor by indexing from zero.

| w | Depth | Input/tape pairs per order | Projection reads | Direct selection reads | Projection steps | Live bits charged |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 64 | 1,024 | 64 | 1,360 | 500 |
| 8 | 1 | 2,048 | 96 | 24 | 96 | 243 |
| 8 | 2 | 2,048 | 1,152 | 72 | 1,248 | 371 |

Counts are per complete answer. Both schedules passed all 4,160 cases
each, including 96,896 positive-depth returns per schedule. On the
width-eight first-block test, freezing the point caused 1,820 wrong
replies and omitting undo caused 2,048 restoration failures out of 2,048.

Let b = bit_length(max(w,t)), f = bit_length(p). Reserve k + 12f + 10b + 24
shared bits for the cursor, parameters, setup, source packing, loop state
and heads. Each positive-depth frame reserves 14f + 12b + 24 for field
values, wide products, modular power scratch, digits, indices, offsets,
heads and control. This is a conservative logical allocation, independent
of Python heap size. Charging setup in the same shared reservation covers
its peak even before the meter starts. The fully recursive implementation
holds r frames. Even one reserved field register per frame reaches at
least w bits at r=w. Direct recursion eliminates the transform but still
holds a chain of heads. No general workspace lower bound follows.

The unrestricted core run uses a **hybrid**. Request first-row blocks
one at a time in reverse order, immediately feed sweep two, then finish
in place. It holds a w-bit destination plus one frame and shared state.
It never runs the exponential depth-128 version. The independent paired
control computes the first head forward, then reads the source backwards.
At each address it recovers the written bit from the current backward
head and original bit, feeds sweep two, and undoes the first generator.
It spends 2w source reads, w inverse updates and two inverse searches
of at most 120 entries each in addition to w² normal transitions. It uses
a destination row, two heads, two inverses and logarithmic control space.

| w | k | n | N | Projection hybrid reads | Paired reads | Direct reads | Hybrid bits | Stock direct bits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | 3 | 4 | 96 | 16 | 8 | 251 | 15 |
| 16 | 8 | 2 | 2 | 64 | 32 | 16 | 416 | 23 |
| 32 | 10 | 4 | 4 | 512 | 64 | 32 | 508 | 39 |
| 64 | 12 | 6 | 8 | 3,072 | 128 | 64 | 616 | 71 |
| 128 | 14 | 10 | 16 | 20,480 | 256 | 128 | 756 | 135 |

At width 128 the hybrid uses 36,736 transitions versus 16,384 direct,
1,920 modular powers and 1,770 other modular products. Setup adds 133
trial remainders, eight powers and one inverse. These count operations,
not equal-time instructions. Stock direct charges w+7, omitting loop
control. Even the [earlier packed direct accounting](REGEN_RESULT.md)
with 208 bits here remains linear and smaller. The comparison does not
depend on those constants. Each method also emits the same final row
and head. The harness treats input, fixed transition rules and write-only
output as interfaces. No intermediate row gets this exemption.

Both orders passed 80 fresh balanced checks each. The unchanged harness
returned PRUNED_NO_SUB_SQRT_SCALING for hybrid and direct. Replay from
the core directory with
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_projection.py`.
The hybrid retains w bits and the recursive alternative retains w frames
at T=w². Stop here. A meaningful successor would have to propagate a
requested aggregate through the nonlinear transition **without first
producing its constituent blocks or parking a caller per level**.
