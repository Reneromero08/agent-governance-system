# Reusing partial answers under a memory budget

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies

The enhanced reader certified a minimum on **129 of 144**
independent cases, up from 99 for the strongest previous
combination. The benefit held in both cohorts. It lost no
previous certifications. A supplied balanced index rule
using the same operators matched every choice and cost,
including at the smaller budgets.

The [discovery](MECHANISM.md) was a pair of XOR instructions
and two counting rules inside an indexing procedure I supplied.
The reader observed its own search failure, recovered the
operators from unlabeled experiments, verified a correction
and stored them in EIGEN_BUDDY. This result establishes a
computational improvement in a supplied language. It does
not establish a new observation channel, independent invention
of the dictionary or an advantage of the planner over the
simple balanced rule.

## Frozen comparison

The [protocol](PROTOCOL.md) is at dd1fb33f. Training and
[operators](operators.holo) were sealed at b83277a1. An initial
startup failed before any transfer case due to a Python module
name shared with an earlier reader. Loading the local fixtures
by path fixed the conflict at 0212c4bf. Both [initial](cohort0.holo)
and [follow-up](cohort1.holo) predictions, confidence estimates
and complete dependence families were committed at b5485725
before scoring. Each cohort started in a fresh process.

The reader saw only anonymous measurement banks. An index stores
a shortest fragment for each encountered response. Another
fragment queries the index for its missing contribution. The
learned search uses the earlier exhaustive methods when a
forecast fits, then uses the index. The incumbent uses the
same forecasts followed by direct subset enumeration. This
is the stronger post-score combination from the [preceding
study](../pricing_a_measurement/REPORT.md), now evaluated
prospectively. The balanced rule uses the same exhaustive
methods and recovered operators, with the largest feasible
index depth costing at most half the visit budget.

| Full budget, independent cases | Certified of 144 | Candidate visits | Peak entries | Taps with fallback |
| --- | ---: | ---: | ---: | ---: |
| Prior combination | 99 | 3,348,882 | 2,048 | 1,060 |
| Learned operations and planner | 129 | 1,400,797 | 4,075 | 805 |
| Fixed balanced index | 129 | 1,400,797 | 4,075 | 805 |
| Random feasible depth | 116 | 2,355,005 | 3,388 | 927 |
| Index without price routing | 108 | 2,627,762 | 4,089 | 941 |
| Direct enumeration alone | 75 | 4,733,157 | 0 | 1,198 |

The unoptimized sensor used 1,701 taps. The independent lower
bound attained by the answer key was 662. An uncompleted search
kept the original sensor and made no claim of minimality.

| Paired results | Incumbent | Learned | New wins | Lost |
| --- | ---: | ---: | ---: | ---: |
| First 72 | 57 | 72 | 15 | 0 |
| Follow-up 72 | 42 | 57 | 15 | 0 |
| Generated networks, 48 | 25 | 40 | 15 | 0 |
| Random short solutions, 48 | 26 | 41 | 15 | 0 |
| Low rank or low nullity, 48 | 48 | 48 | 0 | 0 |

The first two rows and the last three are two breakdowns of
the same observations. The pooled gain was 20.83 percentage
points. The descriptive paired 95% bootstrap interval was
14.58 to 27.78 points using 10,000 seeded resamples of the
144 generated cases. This describes this mixture of generators.
It is not an estimate for an arbitrary new domain. Against
the balanced rule, the gain and paired interval were zero.

| Visits and records per request | Incumbent | Learned | Balanced | Random depth |
| --- | ---: | ---: | ---: | ---: |
| 4,096 and 512 | 89 | 108 | 108 | 96 |
| 16,384 and 2,048 | 95 | 124 | 124 | 111 |
| 65,536 and 4,096 | 99 | 129 | 129 | 116 |

Removing the index entirely reproduced the previous direct
fallback on the cases without a feasible exhaustive search.
This is an ablation of the index. The no-price and direct
controls still receive the same public instance and prior
sensor. Neither is a full retraining of the lineage from scratch.

## Reserved network topologies

Each row contains 24 distinct endpoint requests on a single
NetworkX topology. Their shared structure precludes counting
them as independent replications. The solver received mixed
binary coordinates, no distances or endpoint labels. The audit
compared every claimed length with a shortest path.

| Topology | Incumbent | Learned |
| --- | ---: | ---: |
| Tutte | 10 | 17 |
| Truncated cube | 24 | 24 |
| Desargues | 24 | 24 |
| Les Misérables | 15 | 21 |
| Hoffman-Singleton | 24 | 24 |
| Dodecahedral | 24 | 24 |

Across all 288 requests the counts were 220 and 263. All 25
unresolved requests retained a valid recipe and its complete
family. The largest network had 254 taps. With 96 taps the
first two nonempty layers contain 4,656 entries, just beyond
the storage allowance of 4,096. The planner falls back to
one stored layer and guarantees only three taps. Seven of the
follow-up short-solution cases had true minima of four or five.
Can it learn to exchange repeated work for memory here?

## Calibration and checks

The development estimate for a group of cases used its empirical
completion frequency shrunk toward the overall development rate.
Guaranteed searches received probability one. Brier loss on the
144 independent cases was 0.0825 against 0.1301 for a constant
prediction. The estimate for one group with guaranteed radius
three was 70.4% when only 5 of 12 completed. The remaining
group with radius three was estimated at 52.6% and completed
16 of 23. These estimates are unreliable for individual groups.

[Full scores](scores.json) include the independent optimum on
every case. The [auditor](judge.py) checked the original
coordinate system, independence of the transmitted silent
changes and all selected recipes. It used graph distances, an
independent elimination and 15,590,112 direct subset checks
below the hidden construction bounds. Six modified claims
were rejected. The [small tests](tiny.py) covered 1,365 maps,
360 incompatible targets and 21,348 combinations of feasible
target and index depth. Each succeeded optimally and failed
with one visit less. Incompatible targets were tested by an
admission check, not by routing them through the feasible solver.

Each cold start reproduced the earlier sensor tests on 48
and 528 systems, the earlier cost calculation on 5,917 systems
and both work forecasts on 56. [FormalGen and Lean](Joining.lean)
verified conditional invariants. They do not certify the
Python search, the training prompts or the simulator.

## Accounting

All comparisons use one visit per candidate built, probed or
examined, including repeated responses. Peak stored records
include the old table snapshot. The unit does not equalize CPU
time, Python object bytes or the cost of combining larger
subsets. Common input and immutable prior weights are excluded
from the index limit. The 288 public problems supplied 23,448
tap responses and 12,778 dependence generators. All arms over
all budgets were charged 32,473,959 visits. Identical runs
within an instance shared work for 14,930,399 actual visits.
Zero-index and direct replay checks added 10,563,870 visits.
See [development costs](MECHANISM.md) for fitting and checks.
The two sealed cohort packets occupy 376,873 and 971,102 bytes.
Initial successful cold runs used 40.44 and 43.65 CPU user
seconds with peak process RSS of 947,452 and 941,744 KiB,
including loading the inherited neural stack. Timings depend
on concurrent work. These are incremental costs on the current
lineage. Earlier exploration, environment startup failures
and all historical training are outside these timings. A
separate cold reproduction used 49.28 CPU user seconds for
the weight edit, 42.54 and 40.78 for the two cohorts, and
4.58 and 1.44 for scoring and corruption tests. The five
commands in the replay script reproduced the locked records
byte for byte.

Use Lab Python with NetworkX 3.6.1, Torch and Lean 4.35.0.
`python -B run.py check` reconstructs the edit, starts each
cohort independently and verifies the recorded digests and
fault controls.

carrier: catalytic_tape
geometry: equivalent measurements indexed by responses of partial recipes
tape-native loop: carry the unresolved family and learned search program on a disturbed loan, uncompute and verify the return digest
repro: python -B run.py check
hardware dependency: none
