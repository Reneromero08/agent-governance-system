# Small active pieces still leave a linear peak

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: local_replay_width
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pebble_check.py --verify && python3 -B -W error pebble_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** Restarting earlier work kept the
active piece small. Its suspended callers still held a linear number
of heads. Materializing a single boundary row removed that stack, at
a cost of w bits plus sublinear overhead. At w=t=128 the row version
used 512 modeled bits, the earlier cursor 1,012 and direct 208.
Neither construction removes the sqrt(T) term.

[Plan frozen at f7c07d12d](PEBBLE.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_pebble.py)
· [Checks](pebble_check.py) · [Forward audit](pebble_audit.py) · [Receipt](pebble_receipt.json).
The AGS graph returned the [regeneration handoff](../../../../_refactor/handoffs/KBQA-20261222043107.md)
and [global consistency work](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The [cold access proof](REGEN_RESULT.md) counted probes. Here we
count simultaneous local values and test [shared products](BUNDLE_RESULT.md)
across temporal boundaries. No dirty bits or hardware dependency.

## 1 · A scheduling limit with a precise exception

A cell has two horizontal edges for the sweep head and two vertical
edges for the old and written bit. Consider schedules storing individual
edge values. Grant that a horizontal plus a vertical, or both horizontals,
reveal the whole cell. Allow arbitrary recomputation, discards and
overwriting inputs with outputs in one move. Charge one slot per
retained internal edge, even for a seven-bit head. Locations and control
are free in this lower-bound game. Only the tested implementations below
use packed bit accounting. They can also carry products outside this game.

**Local pair theorem.** In a w by w grid with w ≥ 2, reaching the
horizontal head at seam floor(w/2) of the last sweep requires at least
floor(w/2) simultaneous internal slots. This holds even granting both
outer head seams and the source bits for free. In the ordinary physical
pair model, only the initial head and source bits are free. Each new
head needs an adjacent head, so reaching the final head from the start
passes that central seam along the chain of turns. The free-seam relaxation
is for the interior target only.

**Proof.** Trace a schedule backwards from just the target. At a
useful cell firing, replace the demands it supplies by the pair it used.
Keep unrelated demands. The resulting set is contained in the values
available immediately before that firing. Follow the trace up to and
including the first pair touching any free edge. Count that pair before
dropping its free members. Two facts hold along the way.

* A sweep row with a demanded horizontal edge keeps some horizontal
  demand in that row. Every replacement uses a head of the same row.
  Traversal into a different row goes through a vertical edge between
  adjacent rows. Reaching the original input therefore requires a
  head in each of the w rows. At most one of those heads can be free
  on the first boundary move, leaving at least w−1 internal demands.
* Project horizontal demands onto seam positions 0 through w. A demanded
  vertical value in column i creates a link joining seams i−1 and i,
  regardless of its row. Track the interval of seam positions ever
  reached, starting at the target. Every connected component in this
  interval, including an isolated position, contains a demanded head.
  Indeed, moving a head to the opposite seam needs a vertical premise
  linking the two. A link can disappear only if the last vertical demand
  in that column is replaced by two heads, putting one on each side.
  Using a different vertical premise in the same column keeps the link.
  New positions are adjacent and joined by a link or occupied by a head.
  This proves the invariant by induction. For an interval of N positions
  with L distinct links, at least L vertical demands and N−L heads are
  necessary. Reaching either side requires N ≥ floor(w/2)+1. If only a
  side is touched at most one premise is free. A simultaneous touch of
  the input is covered by the first case.

The trace must eventually touch a free edge to terminate. This proves
the claim without assuming a particular order or limiting replay.

**Where the proof stops.** We enumerated all 240 transitions in each
direction and all 16 subsets of their incident values. Two heads
identify the generator because the two choices are distinct. Some
head/bit pairs are ambiguous, so the game grants extra moves. There is
also a genuine inference outside the pair rules. For 56 of 120 forward
incoming heads and 82 of 120 reverse incoming heads the written bit
is identical for both old bits. Such a head alone suffices to supply
the written bit. Backtracking it could split a link while supplying
only one endpoint. The component proof does not cover that move.

Equivalently, allowing u such single-head replacements in a backward
certificate weakens the bound to slots + u ≥ floor(w/2). Each can
leave at most one more component without a head. Pair moves cannot
increase that deficit. This does not bound the peak when u is large.

| Exact search, w=t | Pair rules | Also grant every incoming head its written bit | Drop head requirement | Drop bit requirement |
|---:|---:|---:|---:|---:|
| 2 | 1 | 1 | 1 | 1 |
| 3 | 1 | 1 | 1 | 1 |
| 4 | 2 | 2 | 1 | 1 |
| 5 | 2 | 2 | 1 | 1 |

Backward search closes every smaller positive capacity before accepting
a solution. The independent audit searches forward with named edges.
The second column of results is deliberately generous even where the
bit depends on the old value. The last controls allow an input bit alone
or a single head alone to supply the entire cell. The first can climb
one column and the second can walk across a row with one slot.
The small cases do not prove the stronger game has a linear bound.
Nor does the theorem cover algebraic codes, implicit edges or shortcuts
that omit the target. For example, with identity cells and a known
initial head, the entire answer can be streamed using just an index.

## 2 · Limit the active work to a square-root slab

For m=floor(t/2) round trips let b=max(1,ceil(sqrt(m))). A slab handles
at most b trips. For a slab of s trips, its first s input passes each
discover one new shared return head. The last pass emits the slab's
outgoing head as a header, then the updated row in order. The header
is already determined by discovery. A request for just the last return
head skips the last pass of the outermost slab. An odd trailing sweep
processes the output stream directly.

* **Restart earlier slabs.** Every input pass creates a fresh producer
  for the preceding slab. The current consumer is suspended while
  waiting for its next bit. During a descent to the source all slabs
  have live frames. Their local allocations sum to 21m bits for the
  three head arrays per slab, before control. Even without reserving
  unfilled slots, all emitting slabs need their crossing heads on the
  same descent. No intermediate row is retained.
* **Store one row.** Finish each slab before the next. Its last pass
  consumes input in order, so the output can overwrite that row just
  after each read. Only one slab is live. The first reads the original
  source and the last writes the answer. The stored boundary still
  costs w bits whenever more than one slab is needed.

All 2,046 inputs at widths 1 through 10 matched the full answer in
each version. Each also passed 8,876 cold requests covering every
available pair boundary. Zeroing the inter-slab head corrupted 1,963
of 1,984 multi-slab answers in each version. An initial instrumentation
check counted saved-row reads as original-source reads. We corrected
the source classification and replayed before recording the receipt.

### Accounting

Let k be the bit length of max(w,t,1). The packed driver reserves
6k+68 bits including indices, four fixed generator/inverse references,
output head, flags and scalar scratch. A slab with s pairs reserves
21s+6k+52 bits including six indices, six group slots and control.
The two inverse searches cost 68 table comparisons per call. The
read-only source, common S5 law and write-only answer are external.
Python object sizes and offline verification are outside logical space.
No saved answers, separate trace or precomputed schedule enters the
solver. The block size is computed by integer square root.

For a slab with p passes, p=s+1 except for the final head-only request
where p=s. It uses A=p(p−1)/2 previously discovered pair traversals,
A turn checks, s discoveries and w p input reads. This costs
2w(A+s)+s products and w(2A+s) flip lookups. An odd final sweep adds
w products and flips. Each earlier slab is invoked once per pass of
the next slab under restart, once total under row storage. A nonfinal
materialized slab writes w bits. The audit recomputes multiplicities
from the source upwards, independently of the measured generator events.

## 3 · Transfer and stop

Full-output peak logical bits. The nested version was executed through
width 32. Stars mark recurrence projections only.

| w | Active pair cap | Nested peak | One row | Previous cursor | Direct |
|---:|---:|---:|---:|---:|---:|
| 8 | 2 | 328 | 218 | 148 | 64 |
| 16 | 3 | 512 | 259 | 210 | 78 |
| 32 | 4 | 792 | 308 | 328 | 100 |
| 64 | 6 | 1,346* | 394 | 558 | 138 |
| 128 | 8 | 2,260* | 512 | 1,012 | 208 |

The one-row implementation matched all 55 full answers and 55 cold
last-head requests across eight fresh words and three patterns per width.
Nested execution matched the corresponding 33 of each through width 32.
Direct and prior cursor ran at every width. Independent tuple-permutation
replay checked the answer digests. The bare direct harness charges
w+7 bits, while the table includes its prior matched control allowance.

| Width 128, full output | Source bits read | Products | Flip lookups |
|---|---:|---:|---:|
| Nested, projected | 5,509,980,288 | 60,652,828,480 | 55,099,801,600 |
| One row | 1,152 | 90,176 | 81,920 |
| Previous cursor | 16,512 | 1,073,152 | 1,073,152 |
| Direct | 128 | 16,384 | 16,384 |

One-row execution also reads 8,064 saved bits and writes 896, with
288 turn checks. Direct reads and overwrites 16,384 live row bits.
For the width-128 cold last head alone the one-row solver still
needs 512 bits, with 88,128 products. The corresponding nested estimate
is 2,260 bits and 53,913,624,520 products. The full nested source
multiplicity is 9^8. The measured one-row peak is 116 driver bits,
128 row bits and 268 bits for one slab.

Run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_pebble.py`
from the core directory. The one-row solver received
PRUNED_NO_SUB_SQRT_SCALING, marginal 1.8438 bits per unit sqrt(T).
The row alone is sqrt(T) at t=w. Restarting leaves Θ(w) reserved
temporary head bits. **Stop at 3/3.** A better order of ordinary pair
moves cannot escape the local bound. Whether actual conditional
inferences or a different representation can escape it remains open.
No general S5 or multitape space lower bound is claimed.

OFF-FRAME for a complexity crossing.
