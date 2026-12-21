# Hedge | Which trials can settle the comparison?

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B audit_hedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic identification theorem, exhaustive games and synthetic transfer

[Protocol](HEDGE_TEST.md) 28bd85832 · [Frozen run](audit_hedge.py) 8c6808f71 ·
[Evidence](hedge_stream.json) · [Memory](hedge.holo) · [Previous result](tide.md)

**A learned experiment can require arbitrarily many feedback rounds even
when its whole schedule fits in two short expressions.** The Compass
derived a test for ambiguous evidence, then generated lessons with that
test and learned how many trials to run together. The result matches a
direct solution. We supplied both learning tasks. Independent capability
chain growth remains unverified.

The surprising limit comes one step earlier. To explain why a comparison
is impossible, sometimes the observer has to remember **how a failure
would change if it tried something else**. The smallest example here
has five sites. This is a separate post-run deduction.

## The price of an absent alternative

Tide had no guaranteed way to price the strategy it passed over without
paying for extra evidence. Here we change the assumptions. Each of n
installations runs one strategy once. The incumbent would cost 2 or 4.
A new strategy adds the same unknown amount, +1 or −1, at *every* site.
S is a public family of legal sets of high-cost sites. The true set is
hidden. Decide which strategy costs less, with certainty, in the fewest
worst-case batches of simultaneous deployments. Sites cannot be reused.

Consider three sites where exactly one high bill is impossible. Use the
incumbent at one site. A high bill means that at least one remaining site
is high. Run the new strategy on both. A 5 reveals +1. Otherwise a 3 on
each must mean −1, and a 1 also reveals −1. After a **low** first bill,
instead assign one more incumbent and one new strategy together. If the
new bill is 3 the second incumbent settles it. A low incumbent implies +1,
a high incumbent implies −1. Always two rounds. Choosing all assignments
before seeing anything fails in some legal world.

## What was learned

The [unrestricted solver](hedge_oracle.py) enumerates mixed batches,
partial use, orders, outcomes and early decisions on raw invoices. In the
last round using all remaining sites weakly improves information at the
same round cost. On all 273 nonempty families through three sites the
[learner](hedge.py) got 7,029 terminal labels, including vacuous ones.
It identified the incumbent as independent of the effect. It retained
one of 448 Boolean tests and one of four recursive quantifier pairs.

Let P be the sites revealing a high incumbent bill, R those still
available. The test (2,6,7) says to try the new strategy on R if

    F(P,R) = ¬(P ∈ S and P ∪ R ∈ S).

Why? A bill of 1 or 5 gives the answer immediately. The only ambiguous
new bill is 3. If every new bill is 3 then +1 requires all those sites
low and −1 requires all high. The two corners above are the only pair
that can disagree. This reasoning also gives the supplied final decoder.

The learned quantifiers (1,0) yield

    W₀(P,R) = F(P,R)
    Wᵣ₊₁(P,R) = ∃ B ⊆ R, ∀ D ⊆ B, Wᵣ(P ∪ D, R ∖ B).

B gets the incumbent, D reports high. In the final batch, also give
every remaining site the new strategy. W₀ is a condition on that batch,
never a free observation. Empty intermediate moves are padding. Search
positive depths up to n.

**Why mixed schedules cannot do better.** Simulate any successful policy
along the branch where each early new bill is 3, reserving those sites for
the final batch. Keep its incumbent assignments and simulate no reuse of
reserved sites. Complete any unused sites in the last batch. If a simulated
branch is impossible, complete arbitrarily. Any final collision would give
two legal worlds with identical incumbent receipts and only 3s on all new
sites. Both would follow that very branch in the original policy through
its decision, a contradiction. This argument also handles early stopping.
It preserves a round bound. It need not preserve spending or average cost.

## A rule learned from the first rule

The first 1,559-byte archive was read back before generating 210 lessons
through eight sites. We supplied a special class where **one** interior
count k of high sites is forbidden. The learner solved its own games
under relabeling, then fit two programs among 7,396 per output. At sizes
2, 3 and 4 the remaining pairs of candidate counts were (1675,1675),
(16,281), (2,2). The last alternatives exchange operands and agree for
all inputs. The final 1,900-byte .holo was reloaded before transfer.

Let lo be the high count already seen, hi that count plus the remaining
sites. While lo < k < hi, set a = k − lo and b = hi − k. It learned

    next incumbent batch = min(a,b)
    worst rounds left    = max(a,b).

For one round left, assign the last site to the new strategy in that same
batch. If a gap hits zero earlier, give all remaining sites the new
strategy in one closing batch. We supplied the interval representation,
the lesson family, the syntax, largest optimal batch tie rule, closing
logic and execution machinery. Erasing the lessons leaves legal first
batches of both one and two in this grammar. That establishes ambiguity
alone. The independent hand planner reproduces the whole strategy.

**Sharp bound.** With m incumbent trials and i high replies the new gaps
are (a−i,b−m+i). A larger batch than min(a,b) permits all high or all low
to skip the hole entirely. Every remaining completion is then legal and
opposite effects can agree forever. A smaller batch lets the adversary
reduce only the smaller gap and keep the maximum unchanged. At equality,
unless a gap hits zero, both gaps are strictly below the previous maximum.
When the old maximum is at least two, an immediate closing batch still
fits. At (1,1) combine both arms. For the lower bound, when a ≤ b let
i = min(m,a−1), and reverse high and low for b < a. Any safe batch then
reduces the score by at most one, scoring a hit as zero. Induction proves
the bound. The deferral argument extends it to unrestricted schedules.

At n = 1,025 and k = 1 the longest path needs 1,024 rounds. On the
all-low +1 path there are 1,024 low incumbent receipts and a final 3.
Erase any incumbent receipt. Making that site and the final site high
with effect −1 reproduces all remaining bills. Erase the 3 instead and
use −1 with all sites low. All 1,025 deletion witnesses checked for this
fixed assignment record. That is evidence depth, not 1,024 inventions.

## Results and costs

The [checker](hedge_check.py) agreed with unrestricted depth on all 63
fresh four- and five-site panel entries. A permutation of each preserved
depth. Every fixed assignment was checked. The best fixed comparator
knows S and maximizes correct decisions under uniform legal worlds.

| Guarantee | Fleets | Cases | Compass answers | Best fixed answers |
|---|---:|---:|---:|---:|
| Fixed works | 35 | 1,132 | 1,132 | 1,132 |
| Feedback needed | 8 | 318 | 318 | 302 |
| No guarantee | 20 | 782 | 0 | 742 |

There were no wrong answers. Refusing whole families loses 742 answerable
cases to gain 16 on the other families. The full-cube closure by allowed
counts refused 1,076 cases. The uniform control enumerates all assignments
and has a different denominator.

| Panel policy | Refusals / cases | Rounds | Sites | Bill | Sent / received bits |
|---|---:|---:|---:|---:|---:|
| Learned | 782 / 2,232 | 1,916 | 6,892 | 20,672 | 26,136 / 20,676 |
| Fixed | 56 / 2,232 | 2,232 | 10,432 | 31,260 | 38,816 / 31,296 |
| Counts only | 1,076 / 2,232 | 1,568 | 5,456 | 16,348 | 20,528 / 16,368 |
| All assignments | 12,056 / 59,776 | 59,776 | 287,232 | 861,184 | 1,102,336 / 861,696 |

At scale the learned and direct planners each answered **23,925/23,925**
with identical ordered site, arm and bill receipts and round counts.
These executions include every legal world at 9 and 10 sites, smaller
samples at 17, 65, 257 and 1,025, and repeated worst paths. They are
not independent samples. Each planner used 90,833 rounds and 1,042,199
bill units. One random complete assignment per case spent 23,925 rounds
and 1,040,301 units with 1,298 refusals. Each used 347,258 sites,
2,490,754 outbound bits and 1,041,774 inbound. Wire counts charge an
index and arm plus a three-bit response, excluding setup, S and framing.
Each paid site restored a disturbed nonzero byte. General S can require
exponential storage. The single-hole input gives k directly.

Record CPU seconds were 0.044 initial induction, 0.014 compilation, 0.005
archive, 0.430 panel, 1.408 scale and 2.899 census. Total 4.801 seconds,
420,704 KiB process peak. Timed execution within scale was 0.401 learned,
0.309 direct and 0.309 random. These are local observations including
instrumentation. Proof and post-run checks are separate. No speedup.

## What an impossible comparison looks like

Across all 65,535 four-site families the reduced solver counted 61,689
one-round, 1,277 two-round, 10 three-round and 2,559 impossible. Two
families allow all counts 0 through 4. With masks {0,1,3,7,15} the high
sites form a prefix. Giving the new strategy to mask 5 works because
two nested prefixes cannot differ by those separated bits. With masks
{0,…,7,15} respond low on the fourth incumbent and high on all others,
3 on every new bill. Both corners always remain legal.

**Post-run falsifier.** A fixed pattern X of high replies to incumbent
trials blocks every strategy exactly when S contains every subset and
every superset of X. These are precisely the possible lower and upper
corners as the incumbent sites vary. Through four sites this simple
witness exists in *every* impossible family. A separate recursive check
requires both current corners and, for each possible next incumbent, at
least one reply preserving the obstruction. Singleton queries suffice
here because an unlimited-round observer can serialize any batch. The
two checks agreed on all families with 1, 3, 25 and 2,559 failures by size.

At five sites exclude just masks {8,9,10,12,15,17,18,20}. Every X is
comparable by inclusion to a forbidden mask, so **no fixed X works**.
Yet after the first incumbent site i, numbered from zero, use pattern
Xᵢ from [6,5,3,3,24] for all incumbent answers, including that one.
Every corner comparable to Xᵢ and matching it at i is legal. If there
is no incumbent, both extremes are legal. Give 3 on all new bills.
For each policy this constructs two fixed worlds in advance by following
its shared transcript. No installation changes midgame. The raw solver
confirms impossibility. Taking the product with unconstrained additional
sites extends this separation to every n ≥ 5.

**The limit of transfer.** If the true effect is −1 on the 1,024
incumbent sites and +1 on the last, the same all-low observations give
apparent +1 while the fleet total is −1,023. The effect promise matters.
The learner has yet to discover that promise or design a way to test it.
Stop this panel. The open question is whether it can generate a
conditional explanation of failure and use it to request a missing
experiment under a changed observation contract.

## Replay

From this directory run `python3 -B -W error audit_hedge.py check` and
`python3 -B -W error hedge_witness.py`. Run
`"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B hedge_proof.py`.
[FormalGen](hedge_proof.py) checked seven locked [Lean lemmas](Hedge.lean)
and rejected changing max to min. Coverage includes collision, corners,
overshoot, progress, resistance, short batches and minimax for the reduced
recursion. The deferral proof, closing convention, five-site argument
and Python implementation are outside that kernel check.
