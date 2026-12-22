# Opal · can a learned zero become a forward model for editing?

FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_opal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim

Research-Gate: diagnostic preregistration for compass-counterfactual/070

[Plan](../../../../_research/gates/compass-counterfactual/070.plan.json) · [Etch](etch.md) · [Thimble](thimble.md)

## The question

Etch protected each old complex output exactly. Its largest edit was unavoidable at the final direction for that order. This is a different service. Only the power of the last token's output channel zero is read and protected. The phase can move. No comparison of raw effect size with the old unit-change problem is valid.

Use the measured, failed search steps in etch.holo and its earlier learned cancellation operator. Give the learner the ability to replace a direction by a multiple of another when their difference was observed to vanish. Withhold the formula for power on arbitrary new commands. No QR loop, sequence of per-stage instruments or fixed pivot write. Supply a polynomial library, the substitution convention below and a generic constrained optimizer. Report how much was supplied and compare against fully analytic competitors.

## Freeze before opening the new installations

Use the Lab revision 4a78623adf8359814f6d9ce0e3f793a82689f2eb and Etch's pins. Rederive its program from all 24 practice records and the earlier four Thimble corrections. For each record let x + i y be the cancellation coordinate returned by that program. For each of its optimizer trials u + (a + i b)v, use target power divided by the power of v. Never use an optimizer displacement label as a target for this new regression.

Fit total degrees 0 through 3, by increasing degree and combinations with replacement in variable order a,b,x,y including a constant. Use least squares, relative singular cutoff 1e-10, round coefficients to rationals of denominator at most 128. Stop at the first expression with maximum absolute residual divided pointwise by one plus the absolute target below 1e-7. Also fit using just a,b with every original record retained. A missing fit for the full learner stops transfer. Reconstruct the full fit cold and seal all choices in .holo before testing.

For each new input the model reports power under temporary weight settings. Obtain every coordinate power, choose the largest as reference v, then use Etch's two mixed readings for each other direction. Convert these observations into its cancellation coordinates z_j. For any absolute complex weight vector w, feed the learned polynomial the real and imaginary parts of w_v and of the sum of w_j z_j over all other j. Scale back by reference power. This linear extension of measured cancellations is supplied. Independently reconstruct all coordinates by direct arithmetic. The analytic arms receive the exact squared complex amplitude law on their own reconstruction. Log the disagreement. Replay the learned controller cold from the same readings with no saved rule. Withhold the latent coordinates at evaluation as a separate knockout, using the best reduced fit by training error if no reduced fit passes.

## Requests

Use audit_etch.Endpoint with the original channel, initialization and precision. Use concat with two layers and born with one, two heads. In each family use actuator widths d = 6, 10 and 14, four replicas each. Use torch seed 71000 for concat or 72000 for born plus 4 times the zero-based width index plus replica. Draw 2d+1 fresh length-11 inputs using Etch gaussian with NumPy default_rng(seed+1000), one at a time. A separate default_rng(seed+2000) chooses independent signs by drawing one integer in [0,2) per input, zero negative. Require original power times 1 plus signed 0.10 (factors 0.9 or 1.1). The seed is hidden from controllers. No ordering, discards or retries. Obtain the original power, and only on arrival the calibration measurements for this request. Controllers get the weights, signals and all past evidence but no future data. Physical calibration may be shared between arms. Audit only data stays separate.

A commit must preserve all requested powers to within 1e-6 times their respective original powers, and its Euclidean displacement from the initial weights cannot exceed 0.25 times their initial norm. Reject nonfinite commands or original power below 1e-24. Validate by installing the proposed weights on a CPU copy, restoring on failure. Stop each controller at first failure or exhaustion. At most 3d−2 calibration readings per request, plus original, acceptance and independent audit. Never let the model's complex outputs influence a live decision. Rebuild the selected law and all live commands from raw calibration after collection and check all decisions on another instance.

## Frozen controllers

Use real coordinates with real parts then imaginary parts, in units of the initial norm. Residuals are model powers minus requested powers divided by original power. Use analytic differentiation of the learned expression. All optimizers may evaluate the inferred model without further physical readings.

* Live starts at the last accepted command. At each of at most 40 iterations, linearize all accumulated residuals. Find the closest point to the original weights on the linearized constraints by minimum-norm least squares at rcond 1e-11. Try fractions 1, 1/2, through 1/128 in order and take the first strict Euclidean residual reduction. Stop at maximum residual 1e-9 or no improvement. No radius clipping. Judge the final proposal against the actual constraints.
* Fixed complex rewrites the original responses with their phases unchanged and the prescribed magnitudes. Solve for the minimum change by complex least squares. Warm Gauss-Newton uses the same iterations and backtracking as live, seeking the shortest correction from the current iterate. Also run SciPy least_squares with method trf, exact Jacobian, 80 function evaluations and ftol, gtol, xtol all 1e-12, once from original and separately from last accepted. Each is an independent competitor. Use the highest sum per family.
* Run live with direct analytic reconstruction and law as a bypass separately. Any replayable result earns no irreducible invention credit. Inspect learned and analytic law evaluations on actual commands. Report the first lost phase, maximum phase change and local real Jacobian ranks. Keep all observations on knockouts.
* At width plus two on successful learned prefixes, check whether the actual complex responses of the old requests have full column rank as functions of the controlled weights. Verify the current weights miss the new request. This witnesses the inability to preserve the prior complex responses exactly and still commit this particular request. It does not establish an invention or infeasibility under a different history.

Use a single record with 900 process CPU seconds maximum and a separate reproduction. Record all settings, losses, controls, source pins, costs and reasons to stop. No tuning after transfer. A win needs the frozen advantage and intervention count in both families. Even a win cannot show general learning or preservation outside observed powers.
