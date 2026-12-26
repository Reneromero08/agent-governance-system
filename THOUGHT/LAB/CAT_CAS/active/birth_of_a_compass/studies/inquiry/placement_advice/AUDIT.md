# Which facts must a helper transmit?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting

## Channel

Use the same [calibration family and physical game](../placement_gap/AUDIT.md).
There are m=2k ordinary targets, n=m-2 interior locations, N=m+2
possible target families including the observers and F=2f+1 private
copies per family. One calibration substitution is allowed across the
whole record. During deployment at most f binary replies invert,
with f >= ceil(log2(k)). The numerical run uses equality.

The buyer and helper have the same record and can extract the same
path and orientation. The helper can see the true table. The helper
sends one error-free symbol from L possible messages before the
buyer installs copies. Count worst-case installed copies, including
unused ones. A fixed binary wire with b bits permits up to 2^b
messages. The cost excludes learning the true table, establishing
shared addresses or detecting a dishonest helper. No timing channel
or additional signal about the true table is available before purchase.

## Lower bound, even for arbitrary encoding of the full table

For each interior location i choose one actual table. Replace the
singly observed secondary letter at i by the opposite parity. This
costs one substitution. It makes i conflict with **both** neighbors.
Those two conflicts coexist in the same table, so the helper must
choose a single message for both. Merely finding a separate table
per edge would leave this step unjustified.

Suppose every table can be served for NF+2+h copies. Consider a
message used by t of the n representative tables. Mark those t
locations. Every edge incident to a mark now forces a paid endpoint
in the purchase for this message. That stock is fixed before
decoding even if the buyer later gets the true table. The
[path bound](../placement_gap/Placement.lean) requires 1+floor(t/2)
ordinary upgrades for t>0, accounting also for the observers in
the full bill. It follows that each message can carry at most
2h-1 representatives. Therefore

    n <= L(2h-1)
    h >= 1 + floor(ceil(n/L)/2).

At h=1 each interior location must have its own message. The lower
bound allows encoders that give different messages to alternative
letters at the same location. Restricting to the chosen representatives
removes any potential benefit of that extra freedom in the worst case.

## Construction and matched control

Take L between 1 and n. Partition the n interior locations in public
path order into consecutive groups of sizes floor(n/L) or ceil(n/L).
Put the remainder in the first groups, one extra per group. Send
the group containing the changed support, or zero for a clean table.
No secondary letter value needs to be transmitted.

For a consecutive group of t sites, the incident edges form a
path of length t+1. Its maximum number of disjoint edges is
floor((t+2)/2). Paying the right ends of a greedy disjoint set
covers all threatened edges. The earlier prefix construction works
on the entire union for this message. Hence one stable controller
per message attains the lower bound. More than n labels cannot
improve on the individual price.

For the comparison assign sites by their index modulo L. At L>=2
the left edges of all sites in the same group are disjoint. Paying
every site in the group suffices. Exactly t ordinary upgrades are
needed, so the worst case costs NF+2+ceil(n/L). Both codes have
identical group sizes, and both send the clean case to group zero.
At L=1 both codes reduce to the original shared purchase.

### Exact support accounting

A group of t locations contains 63t tables with a changed support,
plus the clean table only for group zero. Outside the group all
supports are known. Inside the group each allowed change keeps
parity, and may omit the second letter. When t>1 the nominal
secondary at a site is possible because the change can be elsewhere.
For a singleton group excluding the clean world the nominal secondary
is impossible. The [buyer](experiment.py) removes that letter in
exactly this case. The verifier separately intersects and unions the
enumerated alternatives. The purchased plan is constructed from the
public record and the decoded group alone. The helper's truth, the
comparison tables and the stored optimal prices are for scoring.

## Computation and formal scope

* The test reuses the eight public records with m=4,6,8,10,12,16,32,62.
  Each arm tries every L from 1 to m-2. The 268 codebooks route
  619,684 table instances, including repeated uses of the same
  tables under different codes. The 5,050 message groups require
  1,594 distinct plan checks after sharing identical groups within
  each panel. There are 134 two-edge representative worlds. These
  counts are deterministic, with no inference about natural data.
* Through m=12 an independent calculation enumerates all 2^m
  subsets of ordinary paid targets. A representative is covered if
  its site is paid or both neighbors are paid. For each subset of
  representatives keep the fewest paid sites covering it. A subset
  recursion partitions representatives into arbitrary message groups
  to minimize the largest cost. This lower-bound calculation uses
  no consecutive grouping assumption. Its answers match the
  purchases for all 30 menu sizes through m=12.
* For L=1, 2 and n, taking distinct sizes, the replay tests group
  zero except at L=n, where it uses the last group. This deliberately
  exercises the singleton exclusion. Both encoders ran, even where
  they agree. The tests exhausted 96,248 serial fault assignments
  at m=4 and 6 and sampled 59,262 on larger panels. Every group
  also passed the structural stock and tree checks.
* [FormalGen](proof.json) verified 191 declarations with ten new
  [theorems](Advice.lean). `Hard` requires a single representative
  supplying both incident edges. `pooled` and `choose` restrict
  the game to one received message. `perMessage`, `capacity`,
  `exactPrice` and `budget` derive necessary conditions for any
  deterministic encoder under the stated witness, public conflict,
  inventory and decoder hypotheses. The arithmetic in `threshold`
  proves the rounding step. The representative construction, code
  attaining the bound, Python implementation and individual
  replays are outside that machine proof.
* The [results](results.json) store both exact message counts and
  fixed-width budgets. At m=62 a 33-symbol menu and a 60-symbol
  menu each require six bits. They cost 708 and 707 respectively.
  A six-bit wire can use all 60 labels that matter. Batches of
  symbols, calibration and controllers passed through the catalytic
  tape in 1,870 loans. The logical channel counts a symbol's
  fixed-width code independently of the test harness serialization.

carrier: catalytic_tape
geometry: a public order and the price of compressing placement instructions
tape-native loop: borrow, disturb, extract, restore, transmit, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
