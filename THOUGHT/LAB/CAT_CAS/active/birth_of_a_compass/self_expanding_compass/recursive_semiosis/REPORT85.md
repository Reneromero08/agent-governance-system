# Reader 85 | Which relationship should survive a failure?

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped below the strongest fixed-code margin in both panels

[Protocol](protocol85.md) · [Registered result](../../../../../_research/gates/compass-semiosis/008.result.json) · [Counts](counts85.json) · [Traces](traces85.json)

## What the Compass inferred

The Compass recovered all six renamed lamps and the more frequent future
role in all 64 blocks before seeing any test goal. Of the 720 possible
mappings, only four blocks allowed a single mapping by consistency alone.
The other 60 admitted between 2 and 248. The true mapping was the unique
maximum-likelihood choice in all 64. Nearest-row matching recovered 51
whole maps and historical goal co-occurrence recovered four.

Each block had its own hidden permutation and tendency to reuse the old
target or guard with probability 7/8. Four historical machines contributed
eight source and eight renamed rows each, with no paired input states.
Eight earlier goals supplied anonymous later target labels. Test machines
used 24 ordered source pairs absent from that history. The Compass chose
the bit to retain before the source intervention. It predicted the reused
role on 7,026 of 8,011 failures (87.7%). This is consistent with the
supplied frequency. We supplied the permutation hypothesis, stable input
coordinates, sparse prior, choice of two roles and likelihood algorithm.
The learned values were the correspondence and which role to expect.

## Why this did not pass the repair gate

Each column covers 256 fresh test machines in 32 blocks. Each eligible
destination allows one switch. Success means changing the requested lamp
and preserving its new guard. Changes of role and labels were hidden until
the destination was revealed. The decoder sees only the later labels.

| Policy | Distance 3, 3,908 failures | Distance 5, 4,103 failures |
|---|---:|---:|
| Learned mapping and forecast bit |1732|1792|
| Nearest-row mapping and forecast bit |1610|1720|
| Goal co-occurrence and forecast bit |1019|1017|
| Learned map, always old target bit |1697|1743|
| Learned map, always old guard bit |1716|1806|
| Learned map, isolate guard-only change |1675|1760|
| Learned map, failure alone |1629|1712|
| True map and true preferred role |1732|1792|
| Learned map and both readings |1746|1809|

The predicted-role policy gained 139 and lost 17 repairs against
nearest-row matching near, gained 93 and lost 21 far. Against always
keeping the guard bit the paired counts were 38 to 22 and 19 to 33.
Net +16 and −14 both missed the required +31 per panel. The two final
rows are references. No tuning or promotion. Tasks share machines and
block histories. These finite counts do not estimate independent trials.

## The asymmetry inside a failure

The source fails unless the target changes and the guard holds. Across
12,288 attempts, 4,277 succeeded. The remaining outcomes were

| Target moved | Guard moved | Count |
|---|---|---:|
| No | No |6277|
| No | Yes |983|
| Yes | Yes |751|

Given failure, a stable guard pins both readings. That happens in 78.4%
of failures. A changed target also pins both readings, but only in 9.4%.
This gives a reason to distinguish frequency of future use from the cost
of discarding evidence. It does not by itself prove which code wins.

In a descriptive split the two fixed role codes led to different actions
on 689 of 4,423 guard-reuse tasks and 228 of 3,588 target-reuse tasks.
When the forecast was correct its action always matched both readings.
Even on the 985 wrong forecasts, only 91 actions changed relative to full
memory. The net price of the missing reading was 31 repairs.

[Lean and FormalGen](Relabel.lean) checked the stable-guard implication,
preservation of maximizers under reindexing, and the exhaustive list of
binary partitions of three failures. Up to renaming bits there are three
nonconstant codes and one constant. This covers fixed deterministic
codes on failure patterns alone. A context-dependent encoder has more
options. A distinct future test could select the bit by expected repair
loss from merging two failure patterns, before the actual goal is known.

## Verification and cost

[Alignment](align85.py) · [Acquisition](source85.py) · [Decoder](reader85.py) · [Scoring](run85.py) · [Audit](audit85.py)

For a consistent mask of size k with c distinct observed cells the
likelihood contribution is 2^(-c) / (4 × binomial(8,k)). Multiplying
by the common factor 4 × 280 × 2^16 gives the exact integer contribution
used in the assignment. Products share the same scale across mappings.
The audit independently counted masks hitting all observed disagreement
edges and checked reversal of every assignment score. No learned map
changed physical identity under reversal. Ties otherwise choose the
lexicographically first mapping. A tie need not select equivariantly.

The [software register](memory85.holo) sealed all policies and audit
records before destination generation. Two sets of 16 EIGEN_BUDDY
page reads used 784 weight queries each. The packet occupies 321,668
bytes. A separate replay stripped the other streams and old outcomes,
packed 8,011 bits in 1,002 bytes and reproduced every learned action.
The bit budget excludes the fitted map, selected role, source context,
switch identity and failure eligibility. No encoding speed claim.

Per panel the methods used 2,048 historical rows and 256 historical goals,
six visible source rows per machine, 6,144 source flips and one new visible
row and terminal flip per failure per policy. Nine policies together
executed 72,099 terminal flips. Acquisition took 55.90 s and 528,556 KiB
peak RSS. Scoring took 10.41 s and 27,128 KiB. Trace fields are seed,
source pair, destination state, later target and guard labels, actions
and outcomes in table order. Replay in AGS Linux Python and Lean 4.35.0

    python -B source85.py check
    python -B run85.py check
    python -B audit85.py
    python -B certify85.py

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts
and three reviews. The audit addressed assignment ties, likelihood scaling
and possible leakage from the full memory stream.
