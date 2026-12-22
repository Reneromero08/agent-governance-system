# Mica · which weight changes are legal experiments?

FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_mica.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark

Research-Gate: diagnostic preregistration for compass-counterfactual/071.

[Plan](../../../../_research/gates/compass-counterfactual/071.plan.json) · [Opal](opal.md) · [Etch](etch.md)

## Contract

I previously chose to release phase. Here the learner sees anonymous controls and real response vectors. It receives no handle labels, head count, grouping, merge mode, structural symmetry equation or consumer flag. It must derive finite joint transformations from the effects of failed individual interventions. Only valid joint edits may be used to measure how weight rounding changes the service. Every singleton remains physically accessible to the full-precision diagnostic. The additional access comes from satisfying the service constraint. It confers no new sensor hardware.

Freeze before implementation. One trial at b581c422c plus these new files. Require Etch's engine pins and the sealed Opal record 339ed9ebc00f0bd384ac007c8760a711ab4c28b45f89a6b839c0963ac95f76c3. No old holdout data. Use one deterministic CPU thread, float64 and complex128. One 900 process CPU second record and one independent reproduction. No parameter change after scoring.

## Four blind strata

Use the bases in the plan, plus 0 through 7 for independent torch seeds. Initialize a one-layer two-head NativeEigenCore of dimension 8 for concat, 16 for born. The response is its last token on every context, either the concatenated real and imaginary coordinates or their squared magnitudes per complex channel. Flatten the batch and divide by the original response norm. Use Etch Gaussian batches of length 9 with NumPy default_rng(seed+10000), first 64 calibration then 256 sealed contexts. Do not score on the latter before all choices are final.

Expose one rotation handle per complex V row, then one per complex output mixing column (align row in born). Use default_rng(seed+20000) to permute the list then draw one sign per exposed handle from [-1,1]. A handle turns all weights in its vector by its signed phase. Every proposal starts from original weights. For the rounded service use independent nearest signed four-bit integers in [-7,7] per component, fixed scale per vector equal to its original maximum complex modulus divided by seven. Restore weights after every call. Physical validation requires a maximum absolute response change at most 1e-9 in the unrounded service, on both calibration and held-out data. Check all promoted generators and the final command on unseen contexts. An invalid proposal never receives a rounded response. Any invalid promoted generator or final edit fails the gate.

## From a learned law to new questions

Use Opal's six learned terms to predict normalized power of a unit phasor around the cancellation coordinates of the 24 archived Etch pairs. Fit the angular derivative at zero (differentiate the stored polynomial) from subsets of measurements at 0, pi, pi/2 and -pi/2. Try increasing size then lexicographic order, least squares, denominator at most 128, maximum scaled residual 1e-8 using one plus absolute target. Require no more than two selected angles. No derivative labels from new models. Rebuild the old law from retained trials for a cold repetition. Compare to analytic centered quarter turns. The hypothesis is that one learned difference works on both consumers. Stop if synthesis fails.

Apply that stencil to every handle. SVD rank uses 1e-8 times the largest singular value. From the orthogonal kernel projector take each column divided by its maximum absolute entry and round to nearest integers. Keep nonzero directions whose differential norm is at most 1e-7 times the largest singular value. Normalize first nonzero positive, deduplicate and retain independent directions by increasing support size then first nonzero index then tuple. Project these out. For up to the remaining nullity repeat on the residual projector, using unrounded normalized columns if rounding yields no new basis direction. Test each at pi/4. Reject a failed direction. No role-specific rule or repair. Audit the inferred span against the architecture after decisions. In the power case measure whether any successful direction changes the corresponding complex service. This is a separate test of what was released.

For each promoted direction allow angles 0, pi/8, pi/4 and 3pi/8. The initial language has only single handles. Check every individual at pi/4 and remove one nonzero entry (first in public order) of each learned generator. Keep all old evidence. A witness needs every singleton to fail, one promoted generator whose rounded output differs from initial rounding by more than 1e-8 in maximum absolute units, and its deletion to fail. Recompile from scratch and compare. A recovered operation is causal access within that initial language. A deterministic reconstruction receives zero irreducible invention credit.

## Learn from failed predictions

All controllers keep the best actually measured squared error on calibration, ties by first encounter. Include initial rounding. Up to 64 distinct rounded measurements per controller, including that start. Memoize by angle tuple. Use the first nine promoted directions at most. Measure each nonzero setting alone. Predict response change by adding single changes. Draw 16 unique multi-direction tests uniformly by integer tuples from default_rng(seed+30000). Fit corrections on the first eight and select by total squared prediction error on the last eight. Include no correction, a constant correction, and a sum of pair interaction terms. For pairs use one indicator per pair of active settings, minimum-norm interpolation via the sample Gram matrix and pseudoinverse at rcond 1e-10. Select simplest within 1e-16 of minimum, then refit on all 16. If fewer than two generators, keep the measured best.

Generate a joint proposal from each measured configuration by two forward coordinate sweeps over the predicted error, taking first angle on ties. Rank distinct unseen proposals by predicted error then tuple, and request as many as fit. Fill remaining budget by a forward and reverse physical coordinate sweep from the incumbent. Do not extend exhausted controllers. Save proposed configurations, effects, corrections, errors and final decisions. Report each selected order and its improvement over additive prediction. I provide this library and acquisition rule.

## Competition and checks

Supply independent competitors with the analytic within-group rotations and the extra common phase direction for a power consumer. The former rotate a V row and counter-rotate the corresponding output column in concat, or rotate both V rows and the associated align row together in born. For the extra direction use equal phase change on all merge vectors. Order within-group generators by first public handle and orient first nonzero positive. Orient the extra the same way. Competitors need zero diagnostic probes.

Compare unchanged rounding, forward then reverse coordinate search repeated to budget or one unchanged round, uniform random configurations (seed+40000), independent best singleton settings combined, the same prediction algorithm locked to additive response, and minimizing squared component rounding error on weights by two forward coordinate sweeps. The last has free weight access. Include a second additive arm on the discovered basis. A direct stencil with the same complete learner is a separate causal bypass. Agreement establishes replaceability. Report counts of diagnostic measurements, service guards, rounded calls, internal predictions, held-out reads and costs separately.

Seal decisions before final evaluation. Score the best independent comparator mean per stratum, including the additional additive arm. Require a three percentage point improvement and at least six access witnesses in all four strata, exact cold decisions and no invalid final services. Archive the failure if an analytic competitor already attains the result. No statement about trained tasks, real memory footprint, latency or unconstrained autonomous research follows.
