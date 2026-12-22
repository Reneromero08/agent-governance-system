# Study 291. What can the Compass discover before it sees a collision?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify291.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn relative invariants before seeing any collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: fixed catalogue with synthetic calibration and spatial intervals

Research-Gate: diagnostic synthesis, finite rank-one theorem and stopped one-bit comparison

**The Compass recovered order comparisons from calibration alone.** Its sealed policy restored 65/65 prior distinctions. On 2,520 new mixtures the advantage over simply choosing a balanced comparison missed the threshold in both panels. Keep the mathematical reduction. Stop tuning the selector.

![Census of the 36 orders, the spatial witness and both new panels](ORDER291.png)

## What the learner knew

The [plan](../../../../../_research/gates/primon-invariant/003.plan.json) at `549dae5c5` replaced the conditional query model in [288](STUDY288.md). [Synthesis](propose291.py) and the [423 context choices](sealed291.json) were sealed at `febce8687` before [grading](verify291.py) at `f7f5d17c3`. The human designer knew [290](STUDY290.md). The old merger is a replay. No outcomes, masks, spatial uncertainty widths, highlighted cases or target comparisons enter the synthesis or context scores. The public candidate sets and cross signs, six-channel arithmetic, dictionary of affine thresholds, transformations and objective were supplied. This is finite program selection. There was no Eigenbuddy weight update.

* On six anonymous inputs, try all 2,187 strict tests $c^T x+b>0$ with ternary coefficients and intercept. Apply four paired calibrations to all 729 ternary vectors. Removing constants leaves 2,172 tests. Adding seven leaves 420, halving leaves 140, stretching the negative gap sevenfold leaves 30 and stretching the positive gap retains 30. Every survivor is $x_i>x_j$. An exact class check runs after filtering.
* For each public context, take every possible secondary. Use the three Study 286 gas means per level rounded to integer trillionths. Rank-one covariance is $D=w(1-w)dd^T$ where $d$ is the primary minus secondary mean vector. Drop the common positive factor. Prefer a balanced predicted split, then the largest minimum absolute gap, then more positive outputs and finally lower slot indices. The margin is in the fixed gas scale. Only the comparison, once chosen, is invariant under arbitrary shared increasing recalibration.
* Apply the frozen choice to Study 290 spatial intervals. Send one if the first lower endpoint exceeds the second upper endpoint. Zero includes abstentions. The six original bits indicate which intervals exclude zero. An increasing map on the six final interval endpoints preserves this comparison. Recomputing the boxes from changed upstream sensors can change it. Even the original zero tests require a transported zero reference.

## A different answer to the old failure

The sealed choice at primary 47 and cross signs (+, −, −) was $D_{5,13}>D_{17,17}$. The hand repair had compared two variances. Here is the [independent check](audit291.json) for the three secondary candidates.

| Secondary | Predicted gas ratio | Spatial mask | Additional bit |
|---|---:|---:|---:|
| 67 | 2.892 | 29 | 1 |
| 71 | 47.313 | 63 | 1 |
| 73 | 0.791 | 63 | 0 |

All three spatial differences exclude zero. The denominator is positive in the ideal model. Legacy words keep suffix zero. Thus 29/1 and 127 (63/1) no longer share a legacy word with 73, and 71 separates from 73 on the new reader. Across all 362 cases, including intermediaries, the pooled graph retains 62/65 with flags alone, 64/65 with a reader tag, 65/65 with the fixed hand repair and 65/65 with the learned choice. Both graph closure and explicit intersection search agree. Part of the added bit's utility comes from separating legacy and new words. The tag control isolates that effect.

## New test and stopping decision

Two disjoint panels of 36 exclude 47, 67, 71 and 73. Each uses all 1,260 directed 97 to 3 mixtures. The levels and synthetic spatial instrument are familiar. Only the tasks are new. Public primary and ideal cross signs are given. Each number below is the mean count of wrong secondaries sharing the observed word in that context. Lower is better.

| Observation | A | B |
|---|---:|---:|
| Six flags | 7.156 | 7.035 |
| Best fixed comparison per panel in hindsight | 3.900 | 3.652 |
| Cyclically misbound choice | 4.673 | 5.098 |
| Direct balance with first lexicographic tie | 3.416 | 3.321 |
| Discovered class with margin tie-break | 3.378 | 3.325 |
| Ideal one-bit lower bound | 3.183 | 3.127 |

Direct balance can enumerate the 30 comparisons without calibration. It uses the same catalogue. The sealed rule removed 48 ordered rival pairs on A and added six on B relative to balance. Gains of 0.0381 and −0.0048 missed the required 0.05 on both. No sign or positive comparison contradictions and no reversal failures. There were 37 overlapping selected pairs of intervals per panel. [Registered result](../../../../../_research/gates/primon-invariant/003.result.json) · [paired observations](pairs291.json) · [raw evidence](grade291.json). **STOP_LOCAL_TUNING** after one trial.

The bound comes from dividing each existing block of size $n$ into two parts as evenly as possible. Each part of size $s$ contributes $s(s-1)$ ordered rivals. Even a truth-aware bit leaves 4,010 and 3,940 ordered rivals. The largest blocks have 23 and 24 members. At least five additional binary answers would be needed for complete identification in either worst block, assuming arbitrary partitions are available.

Costs per new panel include 108 public means, 540 archived coefficient boxes, 1,260 interval decodes of six entries, up to 30 comparisons per context scored over every hypothetical candidate, and one extra transmitted bit per observation. No new wave samples. Shared setup used 3,645 calibration vectors and 2,187 tests, charged in full to each panel. Both ends need a shared schedule or the public inputs and planner. A direct index costs five bits per context if stored. Scoring all alternatives and independent replay are audit work. No speed or memory advantage claimed.

## Why the order space has exactly 36 regions

This is a deduction after the trial. For a generic real three-coordinate contrast with nonzero distinct magnitudes, sort them as $0<a<b<c$. Assume $ac$ differs from $b^2$. The six unsigned products are already ordered except for one comparison.

$$a^2 < ab < \{ac, b^2\} < bc < c^2.$$

The sign pattern of the three cross terms has four possibilities since their product is positive. The diagonal gives six possible magnitude orders. Together these give 24 cases. If the extremes have opposite signs their signed product is negative, so the middle square already wins. If their signs agree, deciding $ac>b^2$ is necessary. Equivalently, compare the two consecutive gaps on a log scale. For each magnitude order two of the four sign patterns need this bit. Thus 12 cases split, giving **36 strict orders**. Different sign patterns are recognizable because the negative cross terms, when present, are exactly the first two entries. Diagonal ordering recovers the permutation. Magnitudes (1,2,3) and (1,2,5) realize both branches.

[Independent enumeration](audit291.py) found every one of the 36 among all 2,850 unordered contrasts in the rounded gas catalogue. This census concerns ideal means. It does not assert that spatial intervals resolve all 36. At primary 47, secondary 67 actually has norm 17 in the middle. For 71 and 73 the comparison is already determined by magnitude order. This trio alone would not establish the general theorem.

## Which calibration is shared?

For a common strictly increasing response, weak order is a complete invariant of a scalar list. Equal orders allow an increasing piecewise linear map through corresponding distinct values. In the affine threshold family, translation forces a zero coefficient sum and scaling forces a zero intercept for nonconstant invariant tests. With at least three nonzero coefficients one sign occurs twice. Put two of that sign at opposite ends of an ordered input. Stretching the first or last gap can then force opposite output signs with the same ordering. Only a pair difference remains.

For the specific learned comparison, separate positive gains preserve its threshold for every contrast exactly when $g_5 g_{13}=g_{17}^2$. In general its ratio is multiplied by $g_5 g_{13}/g_{17}^2$. With unrestricted axis gains every nonzero contrast can be normalized by $g_i=1/|d_i|$. All magnitudes then disappear and only the four cross-sign patterns remain for the ideal rank-one tensor. These are already public. This is an obstruction to any clever selector under that nuisance family. It excludes uncertainty widths, which may carry instrument identity.

A reusable Lab test follows. Specify the allowed transformations and what observations must remain fixed. Give a map carrying one candidate to the other, or a comparison that forbids such a map. Only then ask a planner to spend a measurement. This fits Compass's hidden sign witnesses and the memory lane's intervention checks. No transfer to their data or full automorphic functions is claimed.

## Reproduction

From this directory with managed disk Scratch, run `bash ../compass_cpu.sh SCRIPT --check` for `propose291.py`, `verify291.py`, `audit291.py`, `plot291.py` in order. Tests use integer arithmetic after rounding. The spatial coefficients remain numerical.

Carrier: catalytic_tape
Geometry: ordered partitions of six readings
Tape-native loop: lend the frozen comparison to the decoder and verify the original supports on return
Repro: bash ../compass_cpu.sh verify291.py --check
Hardware dependency: none
