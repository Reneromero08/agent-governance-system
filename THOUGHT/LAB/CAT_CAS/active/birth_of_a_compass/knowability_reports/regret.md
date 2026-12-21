# Perfect replay, wrong moment to choose

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_regret.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning the stopping point from reconstructed worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references

Research-Gate: diagnostic failed external objective on every stratum

**Stop local tuning.** The learner reconstructed every world, predicted all
1,035 alternative runs exactly and lost all four cost comparisons. Even a
clairvoyant selector limited to these seven budgets loses both low-price
groups, with free planning. The next mechanism must change which
experiments are possible before making the commitment.

[Goal](GROWTH_TEST.md) · [Plan](REGRET_TEST.md) babf56898 ·
[Student](regret.py) and [grader](audit_regret.py) 6f787bb89 ·
[Gate](../../../../_research/gates/compass-counterfactual/001.result.json) ·
[Ledger](regret_stream.jsonl) · [Paired scores](regret_pairs.json)

Run `python3 -B audit_regret.py check` and `python3 -B regret_bound.py`
here. The latter reconstructs choices from earlier physical alternatives
as an independent check and computes the post hoc bounds below.

## A decision hidden by the current observations

Look at eight8192 rounds 3 and 19 (zero based). Both give exactly the
same six readings. The lamp accepts a, F(a,a), F(a,b), F(a,c) and rejects
b and c. They even agree on every other one-operation preparation.
These are the complete physical bills for each allowed prefix.

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 18807 | 19125 | 19125 | 13962 | 14424 | 14886 | 10066 |
| 19 | 22823 | 23507 | 23507 | 24191 | 24871 | 25551 | 26231 |

For either possible next world following the same past, a policy using
only this transcript must use the same distribution over prefixes.
The minimum of the column sums exceeds the sum of the row minima by
3,408. Under an equal prior even randomization leaves at least 1,704
expected excess units. This is a two-world counterexample, independent
of how histories actually differed in the stream. More generally the gap
is positive exactly when the compatible worlds lack a common minimizer
and all have positive probability. This follows by summing nonnegative
individual regrets. The criterion concerns actions, so distinct worlds
can be safely pooled when they share an optimum.

**A single reading costing five units can resolve this particular choice.**
F(a,F(b,c)) returns lamp bits 0 and 1 respectively. All three atoms
and nine single products agree. Three of the 54 two-product recipes split
the pair. Thus for this pair, with both hypotheses given, one can ask the
question and then follow the appropriate plan with at most five extra
units, counting undo and reusing any repeated reading. This witness is
mine after seeing the outcomes. It neither identifies arbitrary worlds
nor establishes that the learner could find the question. No policy was
refit. The ledger has 143 conflicting pairs at six8192 and 73 at eight8192
among identical unresolved transcripts within the same stratum.

## Where the money went

Totals over 96 each. Oracle chooses the cheapest prefix per world after
seeing the answer. Gross omits virtual charges. Fixed rivals get free
selection per stratum. The pooled learner also competed and never won.

| States / price | Live | Gross | Oracle | Replay charge | Best rival | Policy |
|---|---:|---:|---:|---:|---:|---|
| 6 / 128 | 156906 | 123460 | 123460 | 33446 | 84605 | prepay |
| 8 / 128 | 627236 | 583808 | 583808 | 43428 | 298661 | prepay |
| 6 / 8192 | 671719 | 644302 | 611308 | 27417 | 640136 | six |
| 8 / 8192 | 858607 | 815339 | 779120 | 43268 | 799423 | three |

At low price the learner already attained both prefix oracle totals before
training charges. On 99 of the 103 low-price worlds where ordinary closure
sufficed without any purchases, prepaying still cost less. An otherwise
redundant lamp can shorten the work of certifying products. At eight8192,
even the prefix oracle plus the fixed replay charge exceeds the rival.
Those charges are invariant here because a completed exact model can only
rename the reachable states. The same alternative programs ask the same
questions and populate the same expression caches.

Each recipe starts at a stock with a known model index. If its children
are modeled correctly, the checked product gives the right index for the
parent. This proves all recipe values by induction, including tests against
any purchasable stock. Deterministic policies therefore receive identical
bits step by step in simulation. This requires complete correct models
and stock-linked lamps. It does not predict unmodeled sensors or dynamics.

## Autonomy and accounting

One online memory, no resets or grading input. The learner saw 177
unresolved openings, chose zero in 99 and a positive budget in 78.
Relabeling the reconstructed states changed zero decisions.
The live run paid for 179 lamps versus 208 without training and a summed
orbit minimum of 92. Strict parent deletion and distance checks found
depth two on 5 worlds, one on 323 and zero on 56. The menu was held fixed
for the deletion check. No new depth record. The supplied grammar, feature
pair, prefix choice and learning rule still constrain discovery.

| Arm | Reads | Operations with rollback | Extra lamps | Query bytes |
|---|---:|---:|---:|---:|
| Live | 90257 | 1465068 | 179 | 1645582 |
| Pool | 91264 | 1480206 | 176 | 1662734 |
| No training | 84132 | 1307734 | 208 | 1475998 |
| Prepay | 69854 | 595328 | 768 | 735036 |
| All stock pairs | 112513 | 1852344 | 130 | 2077370 |

Per trained arm, 86,106 virtual products and 61,453 virtual lamp evaluations
were billed. There were 228,542 virtual sensor visits, 946,685 recipe
symbols traversed on cache misses, 5,057 reused physical reads and at
most 96,125 bytes of virtual cache keys excluding object overhead.
Live retained at most 126 integer totals. Whole recording including
verification and comparators took 4.93 s elapsed, 4.81 CPU s, reported
peak RSS 420704 KiB. Replay took 4.68 s elapsed, 4.67 CPU s, reported
23808 KiB. Those process high water marks are unattributed. No runtime
claim. The score excludes code execution overhead and independent grading.

Board checked. OpenCode Go did not launch because the automatic turn
lacked managed Scratch. All work was local. One deterministic trial,
no inference about a larger population or hardware.
