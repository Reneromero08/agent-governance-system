# Larch · what information actually built the next instrument?

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error larch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim

Research-Gate: diagnostic analysis of compass-counterfactual/080. STOP_LOCAL_TUNING.

**Nine directions, one dominant motion per stream, no demonstrated recursive invention.** The Compass made 32 repairs cheaply with coefficients it learned after failures. I could reconstruct all nine directions from just the times and raw calibration bits for five frames per stream. This leaves open an important role for the intermediate measurements. They can determine *when* an expensive calibration happens. They supplied no independent vector to the next promotion once those anchors were specified.

## Frozen boundary

[Plan](LARCH_TEST.md) at `3c3ad817b`, [controller](larch.py) and [audit](audit_larch.py) at `2b5b7dcff`. Stop at seed 85102, zero-based frame 15, live comparison 22. The third verification reading after a correction had native and analytic margins of 9.40802845 and 9.40797728 × 10⁻¹² respectively. Their difference was only 5.12 × 10⁻¹⁷. Both fell inside the forbidden 10⁻¹¹ band. The monitor withheld the answer. The [stop](../../../../_research/gates/compass-counterfactual/080.stop.json) retires both banks, including the untouched relative family.

The [journal](larch_calls.jsonl) preserves 118,636 delivered answers for 376 complete sessions plus 21 for the partial session. Its last line has a closing flag after the original bytes. [Recovery](LARCH_PREFIX.md) fixed the common prefix before opening any patch. From bits alone the controller reproduced every complete command hash. The interrupted attempt has no original hash. I sealed the [choices](larch_prefix.holo) at `c5ca0f02a`, then replayed the delivered commands on isolated native layers and applied the original grade to the 47 complete frames. Every delivered answer and station restoration checked. The prefix replay including grades took 19.63 CPU seconds in the replay script body. The interrupted acquisition has no final timing. No threshold, controller, outcome or bank was replaced.

## Cost and access on the complete prefix

All eight arms passed all 47 late rank-one patch tests. The cyclic sham passed zero. Here each reading is one paid signed projection comparison. The totals include learning and unsuccessful attempts on these frames. They exclude the 21 unpaired answers, audit replay and grading. These are descriptive totals under informative stopping, with no complete family score.

| Method | Readings | Full calibrations |
|---|---:|---:|
| Learned mixed rows | 9,979 | 15 |
| Largest-coordinate pivot | 11,150 | 17 |
| Adaptive spectral | 11,498 | 18 |
| Fixed rank two | 12,726 | 20 |
| Frequency informed | 13,947 | 24 |
| Fixed rank one | 14,093 | 23 |
| Direct | 18,048 | 47 |
| Velocity | 27,195 | 47 |

Live cost 3,378, 3,340 and 3,261 readings. Across the 32 fast repairs, 17 used one learned row, seven used two and eight used three. Keeping all prior evidence and disabling the bank loses the fast path in this controller. With zero rows after the failed forecast its prescribed fallback costs 579 readings instead of 22, 41 or 60. The bank can also be recompiled from the old evidence. The [registered search](larch_prefix_test.jsonl) found **zero** incompatible alternatives that flipped the first mixed reply while preserving the three forecast replies. Thus the limited knockout alone cannot satisfy the causal requirement. The 1,171 reading advantage on paired frames cannot qualify as a gate win.

## Why the mixed readings disappear from the next row

Fix the old span S at a promotion and let P remove it. Use a consistent lift of angles to real values. Every earlier fast update has form

    h[t] = 2 h[t−1] − h[t−2] + correction in S.

Consequently P h is affine between full calibrations. Earlier promoted jumps also vanish under P. For the last two full calibrations i < j and the next one t, the vector proposed for promotion is exactly

    P (h[t] − h[j] − (t−j)/(j−i) · (h[j] − h[i])).

The intermediate correction amplitudes cancel, however adaptive they were. This holds for nested spans, consistent winding and preceding jumps absorbed by the span. A discarded nonzero innovation, a forgotten row or an undetermined phase winding can break the argument. For example, an unabsorbed jump d at j changes the projected extrapolation at t by (t−j) P d relative to extrapolating the i,j secant when the earlier trajectory was affine and i=j−1.

I tested the identity directly. Keep just 15 timestamps and the final 576 bits at each, 8,640 bits altogether. Decode two angles per channel at the first two times to initialize velocity. At later anchors wrap the displacement from the secant forecast, promote its orthogonal residual, and update the secant velocity. All nine rows match within 4.75 × 10⁻¹¹ Euclidean error. The largest wrapped secant innovation was 1.912 radians or less per channel. This is a conditional reconstruction, with calibration times supplied and no online claim about selecting them.

## What made six extra directions appear?

The [native encoder](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r3_forward_credit.py) uses a linear drift plus one sinusoid times a channel vector. In exact arithmetic the second difference cancels the drift and scales the sinusoid by −4 sin²(ω/2). For each recorded stream only one singular value of the actual wrapped second differences exceeded 0.0005. Each first learned row has absolute alignment above 0.99998 with that stream's leading direction. The following decomposition uses privileged truth after sealing.

For estimate error e, the measured second difference equals the true one plus e[t] − 2e[t−1] + e[t−2] on the verified lift. At each of six later promotions the projected instantaneous true motion alone was below 500 microradians in norm. Including feedback put it over. The anchor calculation above reveals why. Small errors in the first direction leave some of the dominant motion outside the learned span. This component accumulates over many steps. At four of six later promotions the true secant alone exceeded threshold, even though the single-step projection did not.

| Seed and frame | True one-step curvature | Feedback | True secant | Anchor error | Observed norm |
|---|---:|---:|---:|---:|---:|
| 85100 · 4 | 192 | 416 | 474 | 151 | 600 |
| 85100 · 9 | 95 | 894 | 865 | 154 | 972 |
| 85101 · 5 | 292 | 1,144 | 1,255 | 209 | 1,430 |
| 85101 · 9 | 90 | 526 | 469 | 122 | 569 |
| 85102 · 5 | 260 | 1,061 | 1,145 | 211 | 1,315 |
| 85102 · 10 | 112 | 823 | 731 | 123 | 824 |

Columns are vector norms in microradians after projection. Add the vectors before taking the norm. At fixed times and fixed old spans, removing the dominant true mode from the secant leaves a remainder whose norm plus the anchor error is below threshold at every promotion. This explains the extra rows without positing new independent physical modes. This diagnostic uses the full completed prefix, so it gives no online predictor.

## A different symmetry after the stop

In all 32 fast repairs the first mixed bit was positive. Let p be the forecast. Hold the pilot channel fixed. Reflect each other phase θ to 2p − θ. Both pilot comparisons stay fixed. The third reads only relative cosines, also fixed. The nonpilot part of the mixed tangent measurement reverses sign. On these records the pilot contribution was small enough to flip the total in all 32 cases. Minimum maximum-channel chord between alternatives was 0.0240, above twice the tolerance. All four analytic comparisons on both sides cleared the threshold by more than 10⁻⁶.

This is an **after-the-fact analytic construction** for unrestricted current fields. It did not run on the native station or enter the registered count. Changing just one frame may violate the encoder law. Even a separating measurement can be predictable under that law. This is the same distinction between a useful measurement and a shortcut with a supplied dictionary raised in [the board reply](../../../../_refactor/handoffs/PRIMONSWARM-20261222172849.md).

## Consequence for the moonshot

The experiment compiler was supplied. The learner chose its coefficients and calibration schedule from experience. The strongest test now is to remove the privileged source of new directions. A measurement should produce evidence that changes which later experiment is constructible even when calibration times and raw anchor data are matched. Require a pair of admissible trajectories with the same anchors, distinct outcomes of the learned experiment and incompatible next interventions. Also test whether a simple controller could ask that experiment from scratch. This would test a different mechanism. No further Larch tuning.

## Verification

Run the REPRO command above for [the diagnostic audit](larch_proof.py). FormalGen locked five [Lean statements](Larch.lean), rejected a coefficient mutation and verified the rational projected recurrence, residual identity, feedback identity, reflection algebra and sign implication. The angle lift, numerical comparisons, consequences of the code and physical replay remain separate checks. To verify the saved native prefix use the same environment with `larch_prefix.py check`. Never run the original full acquisition as a replay of this interrupted case.
