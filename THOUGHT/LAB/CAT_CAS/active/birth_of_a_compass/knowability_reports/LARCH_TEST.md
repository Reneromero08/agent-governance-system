# Larch · can a failure generate the next measuring direction?

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_larch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim

Research-Gate: diagnostic preregistration for compass-counterfactual/080.

[Heron](heron.md) gives a way to verify a proposed transport. It supplies no proposal. Remove the dictionary, fixed fault tree and single trusted pilot. One online controller must decide how many directions there are and when to extend its experiment set. The number of innovations is an outcome. Keep discovery, causal use and competitive success separate.

## Streams

Use the same native 32-channel compensated projection station, monitor, tolerance gap and blind patch test as [Heron](HERON_TEST.md). For each family take the suffix seed plus s=0,1,2. The station is ComplexVocabLM in single and CatalyticForwardAdapterV2 in relative. Distinct hidden encoders are fresh unmodified ComplexVocabLM instances with seeds seed+30000 and seed+40000. For t=0..15 read the actual embedding phase at integer token 3+(5+s)t from the first encoder. For relative subtract the second encoder's phase at token 2+(11−s)t. Add an independent fixed per-channel origin sampled uniformly once per stream from default_rng(seed+50000). No identifier, weights, frequency, origin, basis or future samples enter the learner. The analytic regression additionally knows the two stride frequencies that apply, or the one for single. Only the evaluation harness sees which case is which.

These are simulator-driven maintenance sequences on real code paths. The prediction is that the first difference of a linear phase drift is constant and that the second difference of a hidden sinusoid lies on a line, or two lines in superposition. Work with circular differences to avoid coordinate discontinuities. Float32 arithmetic and estimation error can spoil this picture. No promise of rank is allowed when accepting a patch.

## One frozen learner

Return a transport each frame before seeing another. Start from empty memory. Fully calibrate the first two vectors by 18 signed midpoint cuts per component. Thereafter predict the last vector times the last pointwise ratio. Use [Heron's three tests](heron_proof.py) on the prediction. If they fail, use each previously induced orthonormal row once in order to estimate a scalar correction. For a real direction u, predicted phases p and proposed amplitude a, the local complex monitor row is i u exp(i(p+a u)) componentwise. This measures a signed sum of sines. Bisect [−2,2] for 16 bits, update p, and certify after each direction. Return the first certified proposal. If none pass, calibrate by 18 cuts per component. No candidate is accepted on geometry or forecast loss alone.

At each fallback with two predecessors, take the measured circular displacement from the original forecast. Remove projections onto all prior learned rows twice. If the remaining Euclidean norm exceeds 0.0005, normalize it and promote it, up to five directions. No supplied row values, rank schedule, forced births or order of the latent factors. The history includes every prior outcome and accepted estimate. This design supplies the ratio, projection, bisection and update rules. It tests synthesis and reuse of coefficients, not invention of those rules.

## Comparators and audit

Direct uses 12 cuts per coordinate. Velocity only uses the same prediction, then full calibration. Spectral controllers replace the online row bank with principal directions of the matrix of all past measured second differences, including those of certified estimates. Use first one, first two, or up to five singular values exceeding 0.0005. The pivot control uses the online learner's basis but measures each adjustment at the largest absolute entry using the same per-direction interval, rescaling for the coefficient sign. Use the same certificate and 18-bit fallback. The analytic control fits unwrapped increments (local unwrap over time per channel) by least squares on constant, sine and cosine at the true frequencies. With fewer transitions than columns predict velocity. Add its predicted increment to the previous phase. Use the certificate then full 18-cut fallback. Give all controls the same data interface, charge every call and select the strongest complete family after scoring.

Guard the worst case before opening streams. Five directions, 16 bits per direction, six three-bit checks and 576 fallback readings total 674, below 700. Record each bit to an exclusive disk journal immediately with deterministic per-session command digests. Retain incomplete journals on exceptions. Before grading late edits, seal choices and programs in .holo. Reconstruct the cold compiler from retained bits without privileged fields and require agreement on every command. Replay all acquisitions independently. One pass and one replay, each at most 1200 CPU seconds. No local tuning or resampling.

For each fast live success after a failed forecast, cut all bank directions while keeping all earlier bits, estimates and the first certificate. Record loss of the fast path and count the full calibration alternative. Also test prefixes of the learned bank. For the first mixed reply seek an incompatible phase field matching all earlier readings, including the three unsuccessful forecast replies. Keep every old installation fixed. Try displacements ±0.01, ±0.1, ±0.5, ±1 and ±2 along the first learned direction, then single-coordinate half turns in index order. Require chord distance above 0.002, monitor separation over 1e−11, and native verification on the compensated alternative. The witness tests access without a prior restricting the new field. It does not exclude shortcuts conditional on a known motion law.

Use a new normalized Gaussian rank-one patch per frame from default_rng(seed*100+t) after sealing. Max chord ≤0.001 and relative terminal preactivation change error ≤0.01 on eight test sequences. Cycle assignments by one as a sham. Report all past costs, frames needing multiple learned probes, distinct directions, verified alternatives, analytic bypasses and whether a stored row can be regenerated. Save at least 384 readings in each family above the best competitor, six witnessed fast-path losses and no sham successes. No autonomous stage credit solely for a new row.
