# Who spends from the same supply?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_replay.py --check && python3 -B -W error resource_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic observers, no hardware claim
Research-Gate: diagnostic retrospective replay, no tuning or promotion

**Eight observers learned who would feel each debit in all 64 simulated
worlds.** They correctly predicted 6,144 later readings while spending
1.77% of starting credits in aggregate. In every world a larger supply
gave the same readings. Exact totals required extra evidence in our tests.
A simple strategy using that evidence alone recovered all the totals too.

[Original instrument](README.md) · [Live experiment](resource_live.py) ·
[Static controls](resource_static.py) · [Bounded batches](resource_bound.py) ·
[Receipt](resource_receipt.json) · [Replay](resource_replay.py) · [Interface checks](resource_audit.py)

## Replay

Run the two REPRO commands here with Python 3.11+ and NumPy. Use the same
Python random generator behavior as the reference run (CPython 3.14).
Check mode compares the full deterministic receipt, including source
hashes. Wall time varies and is excluded from equality. The second command
uses an arithmetic oracle in place of the instrument and enumerates all
4,140 partitions of eight labels at four widths. It also checks direct
depletion on each partition and the ambiguity of initially empty pools.
These are in-house checks. No independent replication is claimed.

## An intervention the observers can afford

The [shared-world study](../../geometry/shared_world/README.md) distinguishes mutual
influence from physical identity. [Hidden groups](../../geometry/hidden_groups/README.md)
uses a paid calibration channel. Here the channel measures something
observers spend. The simulator supplies nonnegative integer balances,
a fixed hidden partition, simultaneous snapshots, known additive charges,
a reliable clock and no replenishment. Each observer draws from one pool.
We supply the experiment design. The learner gets no pool labels, number
of pools or initial balances.

The existing [paired instrument](rig.py) takes the current balance as its
displacement. The learner sees only match, differ or dark. It uses the
first usable width m from 2 through 11. Every snapshot costs each observer
a multiple of m. Between snapshots one designated observer sends a
one-credit message. Repeat m times. Anyone sharing its pool sees every
residue once, hence exactly one match. Everyone else sees a constant
answer. The match position also gives the starting residue, and the m
messages restore that residue while permanently consuming credits.

For example at width 3 a balance of 7 produces differ, match, differ as
the sender spends. A separate pool initially holding 7 produces three
differences. A second pool holding 10 instead of 7 produces the same
sequence as 7 under the same actions until a boundary affects service.

Each observer takes a turn. Then 12 new rounds apply simultaneous message,
life and measurement charges, rotating types, with independently scheduled
amounts 1–5 per observer (four credits per pulse). The predicted residue
falls by the sum over the inferred group. Only the predicted divisibility
bit is scored. Challenges use seed 44100 plus source index in both suites.

We reused the 12 original and 20 transfer rows from [experiment.py](experiment.py)
twice with fresh instrument wiring and supplies. The first suite uses
groups of sizes 2+2+2+2 or 3+2+3. The second uses 8 or 5+3. In each suite
indices divisible by five instead have eight isolated observers. Generator
ranges are [4,12) and [9,12) million credits respectively. These are ample
test fixtures. Neither range is an input to the inference functions.

| Intervention or control | Evidence across both suites |
|---|---|
| Measure current balances | 64/64 partitions, 0 errors on 6,144 predictions |
| Debit normally but measure starting balances | 64 abstentions at the self-response check |
| Raise one initial balance by lcm(2,…,97) | 64 identical complete signal histories |
| Add paid jobs with acceptance feedback | 64/64 exact partitions and totals |
| Use job acceptance alone | 64/64 exact partitions and totals |

Any finite successful sequence of modular probes and known costs has a
larger alternative. Add a common multiple of its widths to a pool.
Induction preserves the readings, chosen interventions and charges.
This argument covers adaptive choices on that transcript. A refusal,
an absolute bound, balance-dependent timing or another sensor can
invalidate the premise. Synchronized separate accounts could implement
the same effects. The test identifies operational coupling only.

## What exact totals cost

Both exact methods introduce an additional primitive. A job of size k
either consumes k and reports success or consumes no work and reports
refusal. Each observer prepays 512 slots, including unused ones, so the
reply can arrive even after work exhausts the supply. Double requests
until refusal, then halve down to the minimum unit. With the inferred
groups the unit is m. Afterward the remaining amount is below m and its
residue is already known. Add it to the group's public debits. The
independent public ledger must match the simulator's itemized bill.

The direct comparator uses unit one, empties one pool and asks every
unclassified peer for one unit. Those who refuse share the drained pool
provided every untouched pool still has enough for the intervening tests.
Successful probes count against later balances. Empty unrelated pools
can give false links. In the supplied fixtures both methods fit the prepaid
window (maximum 360 and 404 slots respectively).

| Credits across 64 worlds | Live discovery and prediction | Live plus depletion | Direct depletion |
|---|---:|---:|---:|
| Pulses including challenges | 19,323,704 | 19,323,704 | 0 |
| Messages | 361,440 | 2,196,448 | 1,835,008 |
| Life | 31,420 | 293,564 | 262,144 |
| Controller allowance | 806,912 | 9,195,520 | 8,388,608 |
| Padding | 17,305,296 | 17,305,616 | 0 |
| Accepted work | 0 | 2,092,241,469 | 2,130,070,996 |
| **Total** | **37,828,772** | **2,140,556,321** | **2,140,556,756** |
| Credits remaining | 2,102,727,984 | 435 | 0 |
| Job requests including refusals | 0 | 10,027 | 11,943 |
| Refusals | 0 | 2,758 | 3,253 |

Each snapshot bills four credits per calibration/confirmation pulse,
14 for two signal bits to seven peers, one life tick and 32 controller
credits per observer. Pad to the paired worst-case tariff rounded up to
a multiple of m. Each prepaid slot costs 1+7+32 per observer with the
whole reservation rounded up to the job unit. Requests follow a common
schedule, so each observer can reconstruct them from replies. Counters
reached 24 bits for individual public bills. The live arm made 25,216
purchases yielding 2,543,517 internal response bits. Across all five arms
including controls, charges total 4,388,970,941 credits.

These are model charges. The fixed controller allowance does not measure
CPU work, storage or energy. Setup of synthetic worlds, scheduling,
instrument construction and harness checks are outside the tariff.
Survival buys ticks only. After the prepaid period just 108 of 237 pools
in the live depletion arm could fund another single life tick for every
member. No continuing-service guarantee or necessary cost of knowledge
follows. The job interface itself reveals a threshold.

## What happens without feedback from spending?

In the [static test](resource_static.py), a first mismatch after agreements
with period L proves displacement at least L. Record zero as the minimum
when no test fails. Search the 254 nonempty proper subsets of eight
observers for minimal constant positive sums of minima across ten batches.
Accept a hypothesis only when these subsets partition the observers.

We deliberately planted two groups of four with contributions chosen
from the first four usable period scales. Training permutations recovered
32/32 groupings and totals. Shuffling across groups returned none.
All 128 fresh permutations fit and 128 visible violations were detected.
Adding a common multiple in place of a zero hid **all 128 violations**.
All 3,072 pairs of receipts at widths 2–97 agreed for zero and that multiple.
Only 5/128 random redistributions preserving the true totals reproduced
the exact sums of minima. Training on redistributions yielded 31 abstentions
and one wrong grouping. This is a failure of generalization.

The static runs charge both setups, training, challenges and the full
width audit. They used 127,393 purchases, 150,448,295 instrument bits and
297,758,448 pulses (1,191,033,792 credits). Repeated simulator calls count
in full. These independent cases use the original pulse model.

## When an external bound really is available

For a batch with trusted total displacement at most B, subtract the sum S
of minimum displacements proved by first mismatches. Among n survivors
with common period L, at most min(n, floor((B−S)/L)) are positive.
The bound is tight for these match/mismatch transcripts. Each rejected
case can take its earlier period because the rejecting width does not
divide it. Assign L to as many survivors as affordable and zero to the rest.
The [enumeration](resource_bound.py) checks 12,442 transcript and cap pairs
using triples with sum at most 28. A guessed B would invalidate the proof.

Each of 32 sources gets 256 shifts in units of its usable initial period.
Structured batches use 128 zeros and 64, 32, 16 and 16 copies of 1, 2, 4
and 12. The cap is 384, then 448 with slack. Fresh batches use 128 zeros
and 128 draws from 1–31 with cap 2,560. Both rules get the same cap.
Stop only at zero possible false matches. Initial calibration costs
178,729,472 pulses per column per row, included below.

| Pulses | Cap alone | Subtract proved minima |
|---|---:|---:|
| Structured | 220,258,720 | 206,874,528 |
| With slack | 220,381,216 | 210,259,920 |
| Randomized | 243,666,364 | 242,902,466 |

Each entry sums the cheaper of Open and Next per source after replay.
This is a retrospective comparison. A deployed learner would need to
choose before seeing costs. The receipt also gives each fixed policy.
The 0.31% randomized saving supplies little reason to tune this rule.

**Stop here.** A useful further test would need to separate actual shared
depletion from synchronized independent accounts, or certify available
capacity while preserving a specified future service level. This replay
does not change a registered Compass gate or establish a general speedup.
