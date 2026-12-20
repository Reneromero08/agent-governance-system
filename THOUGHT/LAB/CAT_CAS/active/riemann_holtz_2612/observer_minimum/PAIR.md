# One borrowed bit removes a worst-case source revisit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair.py --verify && python3 -B pair_audit.py
Research-Gate: diagnostic space result and stopped timing trial 012

[Protocol](PAIR_PLAN.md) · [Assembly](pair_cut.S) · [Guest](pair.c) · [Timings](PAIR_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/012.result.json)

**An exact one-bit separation at a two-stage handoff.** With zero late
source reads the direct minimum is 2,049 clean bits. The catalytic minimum
is 2,048 clean bits using one arbitrary bit of the existing byte. The
strongest direct methods tested with rereads were faster in all 18 paired
QEMU timings, including when verification was charged.

## What changes from playback?

The first input is an ordered pair of distinct labels. Later, receive
two candidate pairs with all four labels distinct. One candidate is
exactly the first input, with the same order. Report which one. The
first input remains read-only. Reading it after the handoff is a late
probe. The late data is available only in stage B. No output or side
channel can carry information across the cut. Count every private bit
including control state. Correctness is exact for every legal input
and every initial borrowed byte.

Take three-bit labels for illustration. The input is (2, 7). The late
candidates are (4, 6) and (2, 7). The borrowed bit selects a position.

| Original bit | Chosen member | Clean upper bits | Transmitted low bit | Matching side | Restored rank |
|---:|---:|---|---:|---:|---:|
| 0 | 2 | 01 | 0 | 1 | 0 |
| 1 | 7 | 11 | 1 | 1 | 1 |

The receiver recognizes the member and recovers its original position.
For an actual bit change, take (3, 6) instead. Both choices flip the
borrowed bit. The late pair supplies its old value even though there is
no clean snapshot. The guest stores the extra bit of a 2,049-bit member
in the low tape bit. The other seven bits pass through unchanged.

In [reverse playback](REVERSE.md), all input histories allowed the same
future operations. Here the allowed query depends on the earlier pair.
Two pairs sharing a label cannot be competing candidates. This permits
overlap in their possible transmitted states. There is no contradiction
with the [common-continuation bound](FORGET.md). If the candidates
could overlap, (0, 1) with rank zero and (2, 0) with rank one could
send the same label 0 for the same question. Both the required answer
and the required restoration would differ. The promise is essential.

## Exact limits without late source access

Let N be the number of possible labels. A message is the entire state
at the fixed handoff. Allow arbitrary computation and representations.

**Direct.** Restrict inputs to pairs in canonical order. Any two disjoint
pairs must have different messages because a common late question can
ask which of those two was seen. Each message class is therefore a
pairwise intersecting family of edges. Such a family either shares one
vertex (a star) or lies in a triangle. Indeed, if two edges are ab and
ac and there is an edge missing a, it must be bc. No fourth different
edge intersects all three.

Suppose there were at most N−3 messages and s star classes. Remove one
center per star. At least r = N−s vertices remain. At most r−3 triangles
must cover at least r(r−1)/2 edges. This is impossible since
r(r−1)/2 − 3(r−3) = ((r−3)(r−4)+6)/2 is positive for every integer r.
Conversely, assign one message per vertex among the first N−3 vertices.
Send the first such vertex present, or a final message if both vertices
belong to the last three. Two disjoint pairs cannot both fit those
three. This gives exactly N−2 messages even with arbitrary pair order.

**Borrowed.** For even N, take N/2 mutually disjoint pairs. Each pair
and each of 256 initial bytes must produce a different combined state.
Different pairs can be put in competition. Different initial bytes for
the same pair must eventually be returned. Dividing by 256 available
tape states leaves at least N/2 clean messages. The member construction
meets this by dividing each member index by two and retaining its
remainder in one tape bit. Fixed-width clean storage is the ceiling of
the base-two logarithm of the respective message counts.

For N = 2^2049 these bounds give the following exact tradeoff.

| Constraint | Direct | Borrowed |
|---|---:|---:|
| Minimum clean bits with no late source probes | 2,049 | 2,048 |
| Minimum worst-case late probes with 2,048 clean bits | 1 | 0 |

One direct probe suffices. Find any word where the two late first
members differ. Read that word of the original first member. It must
agree with exactly one side. The retained 256-byte direct cache can
instead compare the 256 bytes to side zero and consult just the extra
byte if they agree. The bound forces a worst-case late access, not a
full scan or more total instructions. Adding a single free flag across
the cut, exposing the second input early, or restricting the universe
to 2^2048 labels removes this argument. The timing families are samples,
not the domain of the lower bound.

## QEMU results

Each of six boots measured 1,024 jobs in each family. Ratios divide
the member method by the fastest of five direct methods in each cell
and boot. Lower is better. Spread is maximum absolute deviation from
the median, not a confidence interval. The last column recomputes the
envelope after adding each method's integrity checks.

| Labels | Fastest direct by boot | Task ratio ± spread | With checks |
|---|---|---:|---:|
| Uniform | One probe × 6 | 3.985 ± 1.336 | 1.130 |
| 252 common bytes | Ends first × 3, selective cache × 3 | 1.735 ± 0.085 | 1.063 |
| Opposite extra bits on equal bodies | Ends first × 4, selective cache × 2 | 1.435 ± 0.042 | 1.040 |

All arms returned every answer correctly and restored the entire
guarded tape on 18,432 jobs and their complements. The selector differed
from the transmitted bit at 9,318 scored cuts. On the last family,
forcing rank zero and flipping the transmitted bit changed the answer
in 6,144 of 6,144 jobs while still returning the correct original byte.
This separates the dependence on the bit from a mere cleanup failure.
With unpaced guest memory the direct method can skip the early copy,
compare the candidates and often read just one word. The borrowed
method always copies a member and must identify its rank. A saved
late access did not offset those costs. Stop local timing work.

## Accounting and verification

- Frozen at 106d4fd76. GCC 15.2.0 and QEMU 10.2.1, i386 multiboot,
  six headless launches at reduced CPU and I/O priority, seeds
  12121–12126. Total host boot-through-exit time was 1.651 seconds,
  excluding build and offline replay. Guest timing includes the
  common workspace reset, dispatch, every input access, actual
  disturbance, comparison, output, restoration and return. Order
  rotates by job and reverses by boot. No training, calibration,
  artificial read delay or input-specific lookup tables.
- The full cache and member methods fill 224 bytes plus eight 32-bit
  registers. The freestanding guest uses ESP as data only while
  interrupts are disabled and methods make no stack accesses or calls.
  All methods use the same fixed wrapper. The saved harness continuation
  is outside the method, contains no encoded message and is used only
  after emission. A fixed compare clears any data dependence in arithmetic
  flags at the cut. A matching late first word lets the receiver reuse
  that register as temporary space. The code tests up to three labels
  and identifies the fourth by exclusion. Direct methods use zero dirty
  bits. The member method reserves the existing byte and modifies one bit.
- The shared image has 24,576 page-rounded read-only bytes under 61,568
  and 19,440 writable bytes including the verifier, fixtures, stack and
  guards. Each input label occupies 65 words. Only one bit of the last
  word varies. Padding is zero. The check includes the answer, both input
  regions, workspace guards and 4,096 tape bytes. Fixture setup, sentinel
  writes, deliberate fault controls, complementary runs, serial logging,
  boot and offline replay are outside task and audited times.
- Both input regions exist in guest RAM. The split is enforced by the
  assembly access pattern, not by a physical disconnect. [Replay](pair.py)
  inspects object relocations before boot. No early-source references
  occur in the member receiver. The [ledger](PAIR_TABLES.md) reconstructs
  source load counts by following the branches on the fixtures. These
  are logical loads, not sampled bus traffic. Direct timing covers five
  implementations. Only the worst-case probe count is proved optimal.
- Each boot also checked all 24 orders of four small labels, both sides
  and all 256 initial bytes. The [independent audit](pair_audit.py)
  enumerates the minimum direct cover for 4–8 labels (2–6 messages),
  checks 860,160 eight-label handoffs, regenerates fixtures and all
  timing ratios from [guest logs](pair_boots.json) and checks the
  [recorded costs](pair_costs.json). Run both commands above here.
  The [gate evidence](pair_pairs.json) uses the twins intervention as
  a common mechanism check. The timing decision is separate from the
  finite information bound.
