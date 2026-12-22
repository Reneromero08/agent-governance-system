# The cost of waiting for a child

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: coordinate_suspension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error suspend_check.py --verify && python3 -B -W error suspend_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · Conditional elimination. C-Wall 2 stays open.** A parent can use
a large workspace without retaining it across every child call. The
deciding quantity is the state needed at a query. In a structured
computation we paid for one row across the whole recursion, including
field-valued child answers. When the row itself depended on those
answers, two different schedules both kept a growing prefix. The
ordinary Boolean method can use the same successful schedule.

[Plan 632c03cec](SUSPEND.md) · [Code](suspend_check.py) · [Independent audit](suspend_audit.py)
· [Receipt](suspend_receipt.json) · [Previous board card](../../../../_refactor/handoffs/KBQA-20261222060606.md).

The AGS graph query for TreeEval surfaced [Neon's nonlinear gate test](../../../../_refactor/handoffs/NEON-20261222025311.md).
The [nested catalyst test](ADAPTIVE_STACK_RESULT.md) counts compulsory
visits even when dirty storage is shared. Here we change what is
live at every point of descent in the [block extension](BLOCKLIFT_RESULT.md).
This is a space and work audit. No hardware dependency.

## 1 · A sufficient condition and a consequence for general simulation

Let a deterministic scalar routine read fixed public data freely.
All access to the varying child vector is through a coordinate query.
Include control, addresses, counters, outstanding obligations and any
readable logs. At a request let r bits specify **everything** that
survives, including the requested address. Between requests allow K
bits of local work, including routing. The transition from that request
and a hypothetical Boolean reply to the next request or answer must
be regenerable with those K bits and public data alone. If it consults
more child data, those are additional requests. A fixed start and
terminal flags cost O(1) more. A long public computation is allowed.

### Boolean calls

The parent discards its local work before entering the child. On
return it uses the saved request, the reply and fresh workspace to
generate the next request. For height H this costs

    O(max K + sum of r over the active path)

plus the leaf provider and common driver. The sum is over actual live
requests. Explicit node names or public-input positions needed to
recover them must be included. The bound follows by induction because
only one inter-query computation runs at a time. The hypothesis that
r is small is substantive.

### Field-valued calls

Let q bound the number of probes in the Boolean routine and f be the
bit length of a field element. Use the prior weighted path construction
on **request states**, with N ≤ 2^r + O(1) states. Complete invalid or
overlong branches by a sink as in the prior study. An internal midpoint
frame retains endpoints, middle index, length, a running sum, a partial
product and control. At a unit transition compute *both* hypothetical
successors first. Keep only the requested index and two flags indicating
which successors match the desired target. Release all transition
workspace. Only now request the child coordinate z. Return

    [zero successor matches] (1−z) + [one successor matches] z.

This reordering is valid because the two transition computations
receive hypothetical bits, never the actual field reply. It handles
coincident successors. The same degree ≤ q and Boolean agreement proofs
apply per block. Depth-first evaluation yields a nested space bound

    O(max K + Σ (r + f + log(q+1)) log(q+1))

plus driver and leaf costs. The single K can be shared even if a
transition is expensive. This argument assumes a callable coordinate
provider of the specified form at each level. It gives no free random
access to a materialized interpolation point. Total degree of the
composed polynomial can multiply across levels. A low-degree outer
interpolation over the entire composition is not justified.

A unit of work between calls need not be cheap. With a deterministic
gap time bound G including both successors, the midpoint sum takes
up to (2N)^ceil(log₂ q) unit calls per entry, each costing O(G) plus
one point evaluation and arithmetic. If no better bound is known,
cap silent time by the configuration count with a charged counter.
The familiar Boolean shortcut follows just one successor per reply.
The implementation below tests the live-workspace distinction using
a small explicit interpolator. It does not build a full nested
midpoint simulation of a general machine.

### Why universal small suspension is a strong demand

Fix the public data. Make a branching-program node for each distinct
pre-query configuration. Label it by the requested coordinate. Its two
successors are obtained by running the gap on replies zero and one.
The entire program has at most 2^r query nodes, even with unrestricted
rereading. Consistent halting paths cannot revisit a node. If the
abstract graph has inconsistent cycles, time-layering at most 2^r
queries gives an acyclic program with O(2^(2r)) nodes. This is a
nonuniform existence statement. An effective small-space construction
of the transition table is a separate requirement.

In particular, if **every** B-step Boolean block admitted O(log B)
total query-state bits with *all variable input* behind the query
interface, every polynomial-time language would have polynomial-size
branching programs. Hardwire the program as advice, store only a
node index and scan the advice to obtain each transition. This would
give P ⊆ L/poly. See [branching-program background](https://people.csail.mit.edu/rrw/cs294-2018/nonuniform-lbs-for-p.pdf).
It is a conditional consequence, not a separation. Public data that
vary with the instance cannot be hardwired as length-only advice.
The consequence also does not follow for r counting only private bits
while an uncounted mutable catalyst survives.

More generally, r=O(B^c) gives nonuniform branching-program size
2^O(B^c) for that interface. With polynomial q and logarithmic f the
suspended cost per level is soft-O(B^c). If K is soft-O(B^a) and
H scales as T/B, the previous power test still requires a+c<1 for
the two-term budget to give a fixed saving. For a=1/2 even the
query-boundary exponent must fall strictly below 1/2. The fixed
power target does not require proving the logarithmic endpoint.

### Replay cannot be an invisible clock

For a fixed input and 2^d possible original dirty strings, suppose
there are at most 2^p private states at a particular kind of query.
Count every such event across all seeded halting runs. No full
pre-query state can repeat within a run, and two seeds merging would
require different restorations from an identical state. Thus the sum
of visits is at most 2^(p+d). Mean visits are at most 2^p. For a
seed-independent schedule this bounds every run. For variable lengths
it only bounds the mean. A finite control example assigns one query to each
nonzero seed and 1+2^d to seed zero, counting through the entire bank
before restoring zero. One private query flag suffices, plus the
terminal label outside the cut. The mean was two through d=6.

For the unpruned midpoint template with N=2^r alternatives and
q=w a power of two, require every unit call to ask the provider.
The count obeys L(1)=1, L(q)=2N L(q/2). At H=w levels the log₂
leaf count is H(r+1)log₂ w. For w=128 this is 115,584 bits at
r=128 versus 7,168 at r=7. These are counts from the recurrence for
a literal synthetic schedule, not executed large runs or lower bounds
for other schedules. They already require that much total private
control at the common leaf boundary for uniform fixed visits with
restoration. Equation checks cover all dyadic w from 2 through 128.
Skipping provably zero transitions or combining repeated calls changes
the premise.

## 2 · A working nested coordinate provider

OFF_MOONSHOT: a structured separation between schedules. It is not a
replacement for [Williams's general simulation](https://arxiv.org/pdf/2502.17779).

Take n=w² coordinates, k=log₂ w and H levels. Each level h has a
public w-bit word. Run w actual destructive S5 sweeps on that word
to obtain a row R. For output i, start at b=((2h+1)i+h) mod n.
Read k consecutive child coordinates starting at b, wrapping modulo n,
as a low-bit-first address. R at the address selects the child at
b+k or b+k+1. Over F_257 extend the lookup by the multilinear weighted
sum over all addresses. If that sum is v and the last two children
are l and u, return (1−v)l+vu. The degree per level is at most k+1
in the immediate child values. Internal answers are actual results
of recursive calls. Only the leaf vector and public words are given.

* **Retained.** Build R, hold it across address calls and evaluation.
* **Shared.** Get the address first. Build R, reduce it to v, erase
  the row and reuse the same pool for the remaining two children.
* **Boolean shortcut.** Use the same ordering and request only the
  selected last child. No catalytic tape is needed for any schedule.
* **Rolling.** Evaluate each public row just once per height. Compute
  the full next vector from the previous vector before advancing.

No field value is used to index a Boolean table in the field method.
Only the boolean shortcut uses a literal address. The direct oracle
and a separate pairwise interpolation routine both checked the root.

| w | H | Retained row bits | Shared row bits | Retained total | Shared total | Field leaf reads | Boolean shortcut reads |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 4 | 2 | 302 | 300 | 9 | 4 |
| 2 | 3 | 6 | 2 | 417 | 413 | 27 | 8 |
| 4 | 4 | 16 | 4 | 656 | 644 | 256 | 81 |
| 8 | 5 | 40 | 8 | 959 | 927 | 3,125 | 1,024 |
| 16 | 4 | 64 | 16 | 936 | 888 | 1,296 | 625 |

All 256 exhaustive Boolean cases and 16 fresh cases passed. The latter
split evenly between Boolean and off-cube inputs. Overwriting released
slots with a non-bit sentinel preserved results. Reversing the
selector at every level changed 84 roots. Several incorrect selections
can cancel or select equal values, so the fault need not alter every root.

For j=bit_length(max(n,H)) the packed model reserves 8j+48 driver bits
and 9k+8j+80 per level for the address, indices, head state, field
temporaries and control. Add wH or w row slots. This counts all active
frames conservatively even where temporaries can be shared. It excludes
the input, test oracles, counters and Python overhead. The actual pool
is preallocated to the reported capacity. Inverse setup for lazy replay
uses two group-table searches with two seven-bit results in driver
scratch. These are packed reservations, not measured hardware peaks.

With branching factor m, each scalar expands m^H leaf calls and
(m^H−1)/(m−1) row builds. For the public field case m=k+2, and
m=k+1 for the shortcut. Each build reads w public bits and uses w²
group products. The field variant adds wk+2 field products. Rolling
requires H builds plus Hn local lookups. Charging two packed vectors,
one row, driver and one frame gives 2n+w+driver+frame bits for Boolean
rolling and 18n+w+driver+frame for field rolling. At w=16,H=4 these
are 836 and 4,932 bits respectively. Ordinary Boolean rolling beats
the tested recursive reservation there. It also uses only 1,024 S5
products against 39,936 for the shortcut and 66,304 for shared field
evaluation. No speed or catalytic win is inferred.

At H=w the row reservation falls from w² to w and the total bound
from Θ(w²) to O(w log w). Relative to the structured reference scale
Hw²=w³ for S5 work, this is a cube-root power up to logs. It is a
derived bound for this family. The recursive time is exponential
in H log(k+1). The full rolling Boolean computation has indexed work
O(Hw² log w). This normalization is not a universal time simulation.
The public generator can be scheduled between calls precisely because
its input is independent of the children.

## 3 · Make the row depend on the child

XOR the first w Boolean child coordinates into the public word before
the sweeps. The comparison still gets the address first. In one
implementation the prefix grows as inputs arrive. In the lazy version
the first pass keeps only the outgoing head. Walk backwards, ask for
the bits again, undo each left generator, recover the first write and
run the second sweep. This eliminates the raw row, but now a prefix
of second writes must wait while further coordinates arrive. Reverse
their storage order and finish the remaining sweeps in place.

At the j-th zero-based request during the fill, j earlier bits remain
live. The maximum across the nested computation satisfies
M(1)=w, M(h)=max(w,w−1+M(h−1)), hence **M(H)=H(w−1)+1** in both
schedules. The lazy variant uses w extra inverse products per row and
two reads of each public bit. It has m=2w+k+1 instead of w+k+1.

| w | H | Row bits, both | Total bits, both | Ordinary leaf reads | Lazy leaf reads |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 3 | 301 | 16 | 36 |
| 2 | 3 | 4 | 415 | 64 | 216 |
| 4 | 4 | 13 | 653 | 2,401 | 14,641 |
| 8 | 5 | 36 | 955 | 248,832 | 3,200,000 |
| 16 | 4 | 61 | 933 | 194,481 | 1,874,161 |

All 264 Boolean cases passed both comparisons and poison checks.
At the largest width the two schedules performed 2,489,344 and
14,160,320 products respectively. Rolling still needs only four row
builds. The formulas concern these schedules. They do not rule out
a different way to compute the selected bit.

**Unrestricted check.** The prior [cursor](REGEN_RESULT.md) and direct
oracle matched full heads and tapes on the harness cases through
width 128. The core harness again pruned the cursor. Direct loads
127 earlier bits by the last probe at 128. The cursor makes 16,512
source calls and reserves 896 bits of head slots during its final
pass. Total modeled space is 1,012 versus direct 208, bare meter
135. Slot reservation is not independent information. No claim that
every solver must retain this much follows.

**Stop.** For a general improvement, the next proposal must explain
how it computes a scalar whose *working data* come from children
while retaining little at each request. It must count all child
accesses and expose the public transition generator. A new layout for
the same pending prefix cannot pass that test. We found a working
separation of costs and an obstruction to this transfer, no general
simulation or C-Wall 2 crossing.

Replay both commands above here. From moonshot_core the prior control
is `python3 -B -W error core_wall2_harness.py candidates/cand_s5_regen.py`.

OFF-FRAME for a complexity crossing.
