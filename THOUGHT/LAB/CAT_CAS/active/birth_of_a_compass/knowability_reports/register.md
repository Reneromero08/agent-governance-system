# The Compass learned to reuse arithmetic, with a cost on broken repairs

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs

Research-Gate: diagnostic negative result for compass-counterfactual/104. STOP_LOCAL_TUNING. [Plan](../../../../_research/gates/compass-counterfactual/104.plan.json) and [protocol](REGISTER_TEST.md) at `5bd5d7ed3` · [Forecasts](register_forecasts.json) at `d107e6d95` before native evaluation · [Decision record](../../../../_research/gates/compass-counterfactual/104.result.json) · [Gate rows](register_gate.json)

**Gate 104 failed.** The induced programs got 4,447 of 6,144 entire failure sets right (72.38%). The frozen engineered predictor got 4,227 (68.80%) on the very same interventions. The pooled gain of 220 hides a gain of 253 on ordinary releases and a loss of 33 on analytic releases. Each panel had to clear 31 over its own strongest rival. Only one did.

![Exact forecasts for each panel with individual model gains and losses](register_chart.png)

| 1,536 actions per panel | Margin over 103 | Margin over private programs | Margin required over best | Decision |
|---|---:|---:|---:|---|
| Ordinary random | +165 | +36 | 31 | Pass |
| Ordinary splice | +88 | +25 | 31 | Miss by 6 |
| Analytic random | −36 | +33 | 31 | Miss by 67 |
| Analytic splice | +3 | +47 | 31 | Miss by 28 |

[All methods and sender-level counts](register_summary.json) include the 103 election, each unperturbed component, a fresh private program search with the same inputs and selection budget, and the controls. The old predictor was right and the new one wrong 445 times. The reverse occurred 665 times. The new one gained on 15 of 24 model-by-stream comparisons. These are exact counts on correlated actions from fixed checkpoints.

## What the Compass constructed

The isolated [learner](register_reader.py) received only anonymous intervention bits and binary consequences. It had no geometry menu or polytope, identities, job labels, old model, weights, gradients, old test feedback or test-time labels. The [driver](register_run.py) loaded the 103 bank for comparison separately. All 12 new programs were saved before drawing the challenge seed. All predictions were committed before the first new intervention ran.

I chose the arithmetic grammar, residual search, rule for extracting repeated calculations, cost, optimizer and validation. The learner chose which bits to combine, which values to reuse, where to send them and with which sign, the coefficients, and which program to keep. Nine chose overlapping uses, one chose disjoint reuse and two kept private calculations. Across ten models, deleting one register at a time revealed 131 calculations that actually changed decisions for multiple outputs on the training set.

The geometry has a precise limit. If $x_i$ is an anonymous signed input and $T$ is a learned list of terms, the program expands to

$$
\phi_t(x)=\prod_{i\in t}x_i,\qquad
f(x)=\mathbf{1}\{\phi(x) W R + b > 0\}.
$$

Here $W$ forms intermediate quantities and $R$ records their signed uses. In the expanded features, taking the sign already imposes linear boundaries. The all-pass set satisfies one inequality per output. Intersecting these with the bounded feature cube gives a polytope **by construction**. In raw bits the products allow more complicated boundaries. The learner built a particular representation inside this language. This trial cannot establish that it invented the general idea of polytope geometry, or even that the observed decisions require nonlinear features.

**Sharing changed learning.** Multiplying out $W R$ can always eliminate reuse at inference while preserving the function. Simply deleting the shared calculations without replacing them left 1,000 exact predictions. The more informative control was to learn independently from scratch. Private programs got 4,306 correct. Sharing won 338, lost 197 and added 141 net. Its effects of 36, 25, 33 and 47 cleared the separate signal floor of 16. Rotating inputs gave 127 exact predictions and shuffling the training correspondence gave 49. Constant controls, access checks, baseline replay and native inverses passed.

**The learned connections were poor labels for the underlying jobs.** Among unique pairs of outputs affected by a common register, only 19/89 ordinary pairs and 25/152 analytic pairs had the same hidden job. There were 67 such job pairs available. A useful common calculation can serve different jobs. Equating its use with a common physical cause would give 197 false associations. This is a different relation from the explicit output grouping in [103](section.md).

**Products made a small net difference in the fitted programs.** All twelve retained some cubic terms. The [expansion check](register_expand.py) reproduced the five learned and control forecasts and all active groups from the saved arithmetic. Removing terms above degree one changed 480 complete forecasts. A [post-score breakdown](register_attribution.py) found 195 cases helped by those terms, 181 harmed and 104 wrong either way. That is +14 at fixed coefficients. This diagnostic cannot attribute the pooled gain to nonlinearity or say what a separately retrained linear program would do. No additional optimization or challenge queries were made.

## When working repairs break

The 3,072 splices combined pairs of working repairs bit by bit. Of those combinations, 1,707 broke. The new programs missed 401 broken splices, versus 383 for 103. False alarms fell from 131 to 60. Of the 91 extra exact forecasts on splices, 71 came from correctly leaving working combinations alone and 20 from locating every failed input on broken ones. **Keep native verification.** The aggregate gain came with more broken combinations called safe.

Two examples use zero-based indices in [forecasts](register_forecasts.json) and [answers](register_answers.json). These are the first recorded broken splices satisfying each stated condition, found after scoring.

* On 272102, action 457 combined repairs of 538 and 719 entries into a 625-entry patch. Both 103 and the private program predicted no failure. The learned program predicted only input 3 would fail. Native execution agreed.
* On 271102, action 284 combined 710 and 758 entries into 741. The learned program predicted a clean result. Input 7 failed, exactly as 103 predicted.

## Scope, costs and verification

The twelve V4 blocks and row batches were originally initialized for a local precision experiment. The interventions restored actual changed state values from the lossless generation after a CatOS V5 handoff. Only the actions were new. No new model family, production traffic, weight update or installation was tested.

Both arms used 11,235 historical and 24,576 calibration batches. All 6,144 prior challenge actions were excluded. This trial added 6,144 new interventions and 24 native controls. The [fit and forecasts](register_cost.json) and [judgment](register_judge_cost.json) used 343.20 wall seconds, 1,048.92 CPU seconds and 490.84 MiB peak reported process RSS. Four isolated single-threaded readers could run concurrently. RSS is the largest process reading, not total simultaneous memory. These costs include the controls and old model inference. The sunk [103](section.md) trial cost 757.13 wall seconds including acquisition of its new calibration data, comparator training and judgment. Earlier historical acquisition, Git waits, independent verification and reporting are outside this trial. No speed claim.

**243 of 296 numerical fits hit the registered 400-iteration limit**, counting validation, growth, final fitting and shams. The remaining 53 returned success. The comparison measures the capped algorithm. Optimization to convergence was not demonstrated. The [program bank](register_programs.json), [draw](register_draw.json), [expansion](register_expansion.json) and [source ledger](register_ledger.json) are frozen.

The independent [verifier](register_verify.py) regenerated both streams and their exclusions, re-read the 103 predictor, and reproduced every native forward step and inverse against separate integer arithmetic on the 6,144 new actions. It checked the scores, active pair correspondence, cost arithmetic and decisions. It shares the archived coefficient generator. The expansion check uses a separate route through the saved programs. Neither check independently retrains or certifies the isolation mechanism.

From this directory, replay the records with the following commands.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B register_expand.py
bash register.sh check
"$py" -B register_verify.py
"$py" -B register_attribution.py
~~~

An optional deterministic refit with `bash register.sh replay` compares bytes with the sealed bank. No second fit was used to pick the reported outcome. The [chart source](register_chart.py) reads only the saved scores.
