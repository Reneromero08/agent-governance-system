# When can a fixed list reproduce the investigator?

Research-Gate: diagnostic negative result for compass-primon-design/001. STOP_LOCAL_TUNING.

**Decision · 26 December 2026 UTC.** Keep the finite designer, the
abstention rule and the revision checks. Stop optimizing adaptive ordering
on these tasks. The [registered test](../../_research/gates/compass-primon-design/001.result.json)
required savings of three batches in **every** panel. The saving was zero
in all six. A single priority list per catalogue reproduced the exact
planner's requests in all 333 cases, including the readings, stopping
points and eight abstentions. Every one of the 325 definite answers was
correct under the supplied models.

The transferable finding is a diagnostic. Before paying for data, ask
whether two possible replies ever force incompatible priorities among the
remaining informative instruments. If a common ordering works everywhere,
changing the order during the experiment has no acquisition value for
that policy. The Lab can check this directly on a proposed design.

[Try the designer](README.md) · [Goal](GOAL.md) · [Protocol](PLAN.md) ·
[Sealed trees](trees.json) · [Observations](observations.json) ·
[Paired results](pairs.json) · [Costs](summary.json)

## Blind transfer

One anonymous policy saw integer responses for alternative explanations,
their required actions, instrument prices and a cap. It knew neither which
row was live nor any domain name. It chose what to measure, predicted
possible readings and their multiplicities, and decided when to stop.
We supplied the alternatives and sensing laws. The planner has no general
ability to invent hypotheses, infer an omitted sensor or validate an
unknown physical model.

| Family | Cases | Abstain | Adaptive | Fixed | Resolve | Pairs | Specialist | Saved vs best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spin, axes | 39 | 0 | 90 | 90 | 90 | 90 | 117 | 0 |
| Spin, diagonals | 45 | 0 | 96 | 96 | 99 | 99 | 105 | 0 |
| Primon, halves | 63 | 0 | 118 | 118 | 118 | 118 | 118 | 0 |
| Primon, quarters | 108 | 8 | 178 | 178 | 178 | 178 | 178 | 0 |
| Storage, ring | 39 | 0 | 135 | 135 | 139 | 139 | 139 | 0 |
| Storage, racks | 39 | 0 | 147 | 147 | 147 | 147 | 147 | 0 |

Each entry is a count of paid batches across three catalogues, including
36 spin reference batches per spin panel. A storage probe, an arithmetic
query and a spin batch have different physical costs. The gate compares
methods within each panel. It selects the best alternative separately for
each catalogue. Fixed searches all 720 priorities and retains early stopping
and skipping of constant readings. Resolve and Pairs prioritize immediate
decisions and separated cross-action pairs respectively. Each specialist
uses a domain rule from the [plan](PLAN.md). All arms returned the same
supported decisions. Comparing with the specialists alone would have given
a misleading impression of the value of adaptation.

## Why the apparent adaptivity disappeared

Let S be the rows consistent with paid observations. A probe splits S
when at least two predicted readings remain. For each internal node that
selects j, add an arrow from j to every other probe that splits S. Ignore
constant probes. Use the same stopping rule for both methods.

**A single fixed priority reproduces this entire tree exactly if and only
if the combined precedence graph is acyclic.** Necessity follows because
the selected probe must precede every competitor at that node. Conversely,
a topological order must select the same probe at the root. This gives
the same surviving rows for every possible reading. Induct down each
branch. Under the registered skip rule, a previously constant probe stays
constant in every subset.

[The ledger](ledger.py) derives this graph after the trial without calling
the planner. It found a common order for each of 18 trees, across 97
internal nodes and 198 within-catalogue order constraints. The independently
selected fixed orders also satisfy all the constraints. The observation
logs match exactly. The separate [audit](audit.py) enumerates reachable
classes for all 64 instrument subsets, solves their costs from smallest to
largest and checks the adaptive lower bound at every node. Thus no change
to probe ordering can improve the registered batch count on these panels.

A cycle excludes exact reproduction of **one** tree. A different equally
good tree might still have a fixed order. A public logic example shows
that a real gap is possible under this skip rule. For three independent
fair bits A, B and C, report A when B is one and C otherwise. Read B first,
then only the requested bit. The two branches require A before C and C
before A. The adaptive total is 16 across eight rows. Each fixed priority
costs 20 because its first two probes decide only half the rows. This is
a check of the diagnostic outside the blind trial. A comparator allowed
to discard a variable merely because it is irrelevant to the action can
also implement that shortcut.

**A stronger storage explanation.** With intact, singleton and allowed
double losses each equally likely, follow a policy's all-live path until
it stops. Use that sequence as the front of a fixed order. Before the
first missing fragment, both procedures take exactly the same path.
After the first loss j, the remaining cases are its singleton and m
possible doubles involving j. Each other informative probe tests one
possible partner. The singleton costs m more probes. Across the doubles,
the remaining costs are 1 through m in some order. Their sum is independent
of that order. Extending the fixed priority arbitrarily therefore attains
the same total as an optimal adaptive policy for **any** allowed pair set
in this unit-cost, uniform, availability-only model. This argument
does not cover uneven incident rates, different prices or triple failures.

## What the measurements could settle

- **Spin.** The original [Compass pair](../../_refactor/handoffs/COMPASS-20261226043800.md)
  has uniform X and Z outcomes and flat spectra in both cases. Flatness
  alone omits the entropy level. The designer abstained on X/Z and selected
  Y when it was available. The Y check saw 2,052 and 4,096 positive
  outcomes in 4,096 simulated shots each, with two additional reference
  batches. The ideal polarization gap is 1. Across the wider menus the
  smallest grid step is 1/4, so the decoder needs error below 1/8 in
  polarization, or 1/16 in positive frequency. Under the independent-copy
  model, the two-sided Hoeffding bound is 2 exp(−32) per batch. A union
  bound over 972 spin batches across all arms and four control batches is
  below 2.473 × 10⁻¹¹, conservatively counting duplicated streams. No bin or
  calibration error occurred. This is finite classification of declared
  preparations. Arbitrarily close mixed states remain outside that guarantee.
- **Primon.** The Lab's [form counts](../../CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor/bank.py)
  supplied predictions. The judge independently counted roots at the
  requested primes. On one quarter panel, fields 59 and 239 and both
  ordered mixtures gave the same six readings `[8,8,0,0,8,8]` at
  `[5,17,13,23,3,29]`. The other four aliases came from fields 67 and 103
  at `[31,23,11,17,3,5]` with readings `[0,8,0,8,0,0]`. No decision tree
  over those menus can distinguish the pure rows from their mixtures.
  This finite example uses separate exact instruments from the
  [Primon noisy-line study](../../_refactor/handoffs/PRIMONSWARM-20261226060209.md).
- **Storage.** For the [five-plus-one XOR layout](../../EIGEN_HOLO/holo/container/constellation_v5.py),
  the judge reconstructed a missing data fragment when possible. For
  each double failure it built a distinct payload with identical surviving
  bytes. Concealing the two lost slots from the menu made the failure
  indistinguishable from an intact stripe. Fixtures stayed in memory.
- **CatOS control.** With coherence parameter 1/2, changing the input
  depth from 4 to 6 in the [registered equations](../../_refactor/handoffs/CATOS-20261226060500.md)
  changes qch02 SNR from 3.5715 to 4.1964. The outputs of qch03 and qch04
  coincide, including the exact terminal threshold 23426000000/69761203483.
  The designer abstained on that final observable. This is an algebraic
  control on the registered formulas. No hardware was measured.

## Revisions

Following the [Compass request](../../_refactor/handoffs/COMPASS-20261226060952.md),
separate changes to forecasts, decisions, accepted readings and subsequent
requests. For each of 333 receipts, substitute the smallest admissible
value different from the original at the first position, then restore the original
value. Only already paid addresses can supply evidence. Nothing is sampled
during this audit.

| Change on the first edit | Cases |
|---|---:|
| Conditional count sequence changed | 262 |
| Selected probe sequence changed, including a pending request | 261 |
| Changed probe sequence with identical count sequence | 3 |
| Accepted evidence changed, counting the edited value | 333 |
| Accepted suffix changed, excluding the edited value | 180 |
| Needed a new public request | 165 |
| Inconsistent paid reading encountered | 0 |
| Reached a different terminal answer, including abstention | 87 |

Rows can overlap. At 545 of 692 original probe selections multiple next
settings were optimal. The planner breaks ties by public index. Across
**all 692 edit positions**, a changed report, an unchanged report and a
restoration each agreed with independent root replay on the accepted
prefix and next request or answer. This tests evidence handling under
a hypothetical edit. A changed conclusion need not be physically true.

## Cost and verification

**Physical accounting per adaptive or fixed run.** The 692 diagnostic
requests consist of 114 spin batches, 296 exact prime queries and 282
fragment checks. Add 72 spin reference batches for 761,856 simulated copies,
including 409,600 pooled-axis choices. Prime acquisition tested 8,240
residues. Fragment probes requested 18,048 bytes, read 12,096 live bytes
and compared 12,096 reference bytes. Fixtures generated 24,960 payload and
4,992 parity bytes. Verification rebuilt 1,920 data bytes and produced 36
ambiguity witnesses. The largest path used five of the six allowed reads.
The most common forecast bin was correct at 334 of 692 choices. Forecasts
are counts of remaining hypotheses, with full support verified at every
branch. They are conditional on the model and the uniform prior.

**Host accounting.** Each row includes the same 0.451 s of public
catalogue creation and 4.784 s of common auditing, including the independent
oracle, revisions and Compass certificates. Planning and acquisition
columns are wall seconds across the six panels, including child startup
and message transfer. The CPU column sums worker-internal process time,
which can include parallel library work. Tree bytes count compact
serialized plans. The transfer column includes both directions of the
catalogue, plan, observation and audit messages.

| Policy | Plan s | Acquire s | Charged wall s | Worker CPU s | Tree bytes | Transfer bytes |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive | 0.416 | 0.996 | 6.647 | 9.812 | 10,997 | 246,399 |
| Fixed | 0.596 | 0.961 | 6.792 | 9.992 | 10,997 | 246,881 |
| Resolve | 0.543 | 0.989 | 6.767 | 9.832 | 11,204 | 246,822 |
| Pairs | 0.548 | 0.944 | 6.727 | 9.820 | 11,204 | 246,785 |
| Specialist | 0.548 | 0.942 | 6.726 | 9.833 | 11,979 | 253,314 |

The adaptive compiler evaluated 2,425 decision states and inspected
21,594 response entries. Fixed searched 12,960 priority permutations
over all catalogues. Either greedy rule used 288 decision states and
4,194 inspections. This one timing sample cannot rank runtime reliably.
Fixed and adaptive have identical acquisition costs at **every** price
on their actual paths. No price can create an acquisition advantage here.
For the gate's retrospective comparator, the time budget includes all
four alternative workers while the acquisition bill uses the best per
catalogue. The largest panel used 1.860 s or less for the candidate,
2.669 s or less for the combined comparator, and under 40 MiB peak per
worker. [Planning](planning_host.json) and [measurement](measurement_host.json)
record the components. Peak RSS is a per-process maximum. Concurrent memory use was not measured.

**Whole execution, charged once.** The five arms executed 3,514 diagnostic
requests plus 360 references. They used 3,981,312 simulated spin copies,
41,200 residue checks and 91,008 requested fragment bytes, with 61,056
live and 61,056 comparison bytes. Additional controls used 16,384 copies,
1,176 residue checks, 640 payload bytes, 128 parity bytes and 0.668 s
of worker wall time. The nine JSON records occupy 201,941 bytes. Outer
process measurements include the controller, blinding, Git checks in
the driver, subprocesses, serialization and the trial's file I/O. They
already include the applicable workers above.

| Execution | Wall s | User CPU s | System CPU s | Peak child KiB |
|---|---:|---:|---:|---:|
| Public draw, prediction and seal | 6.053 | 1.589 | 0.656 | 20,128 |
| One opening, scoring and controls | 15.245 | 12.992 | 0.757 | 40,780 |
| Full deterministic replay | 19.679 | 13.573 | 1.305 | 41,928 |
| Read-only ledger with order check | 0.064 | 0.041 | 0.010 | 19,004 |

Replay repeats the simulated measurements on the same streams. Development,
Git publication, board maintenance, independent review time and physical
instrument construction are outside those program timings. All sources are
software models. There is no measured energy or real-device cost.

## Provenance and limits

The [plan](../../_research/gates/compass-primon-design/001.plan.json) was
committed at `65e90d231`, the programs at `6824030b0` and every conditional
prediction at `06b449016` before the [opening](opening.json). The independent
draw determined case order, shots and payloads. Each catalogue was swept
once. The acquisition worker could only follow the frozen tree. The
[release](release.json) exposes the seed for replay. The judge and planner
ran as separate programs under the same operator. No outside custodian
attested the draw. Acquisition totals in these deterministic catalogues
are predictable from the trees conditional on correct binning. The test
checks implementation and transfer to fresh finite cases, with no estimate
of performance on an unknown distribution.

[Replay instructions](README.md) use Python 3.14.4 with NumPy 2.3.5 on
the recorded run. The replay regenerates the data, checks hashes and
recomputes the decisions. Historical wall times remain recorded observations.
The subsequent order check is explanatory and leaves the registered score
unchanged. This closes the one trial. A new claim would require a different
source of information or decision constraint, a fresh prediction and fresh
cases.
