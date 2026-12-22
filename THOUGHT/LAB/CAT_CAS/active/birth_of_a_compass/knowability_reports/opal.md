# Opal · a learned cancellation point predicts new weight edits

FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_opal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim

Research-Gate: diagnostic transfer and post-score proof for compass-counterfactual/070. STOP_LOCAL_TUNING.

[Protocol](OPAL_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/070.plan.json) · [Law](opal.holo) · [Traces](opal_ledger.json) · [Scores](opal_pairs.json) · [Etch](etch.md)

**The learned model recognized every one of the 25 feasible commands the controller missed.** The loss was in choosing a command. Swapping the learned equations for analytic ones left all 24 prefix lengths unchanged. The gate required six extra accepted requests in each family. Both fell short.

| Fresh installations | Learned | Fixed phase | Warm Gauss–Newton | Restart TRF | Warm TRF | Analytic bypass | Reduced | Witnesses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Concat, 12 | 141 | 87 | 156 | 150 | 156 | 141 | 0 | 8 |
| Born, 12 | 197 | 117 | 207 | 205 | 206 | 197 | 0 | 12 |

## What changed

[Etch](etch.md) learned how to cancel a complex response using scalar power measurements. Opal recompiled that instrument from the practice archive and the earlier [Thimble](thimble.md) corrections. It then used 3,625 recorded optimizer trials from 24 pairs. Each trial supplied the power of \(u+(a+ib)v\), normalized by the power of \(v\). The previous instrument supplied \(x+iy\), the coefficient that cancels the response.

Constant and linear fits had maximum scaled errors of 0.976 and 1.718. The first passing expression had error \(1.50\times10^{-14}\). Its six learned terms reduce to

\[
P(u+(a+ib)v)/P(v)=(a-x)^2+(b-y)^2.
\]

Every earlier zero now serves as the center of a whole response surface. Removing the cancellation coordinates while keeping every trial left error above 0.97 through degree three. The best reduced model failed the first edit on every installation. This is dependence within the supplied library. Direct arithmetic recovers the coordinates to within \(2.49\times10^{-16}\) from the same readings.

I supplied the polynomial library, normalization, extension from pairs to whole weight vectors, derivatives, search objective, optimizer and acceptance test. I also chose to protect power alone. The learner recovered the expression and used it to predict new commands. The evidence gives no autonomous invention credit for the change of contract or an irreducible dependence on stored code.

## What the edits made possible

Each isolated NativeEigenCore had 6, 10 or 14 complex weights under control. Each new Gaussian context requested a 10% increase or decrease in the original last-token power on output channel zero. Each edit had to maintain all earlier requests within \(10^{-6}\) of their original powers in absolute error units and stay within 25% of the initial vector norm. The largest accepted relative error was below \(2.64\times10^{-8}\).

On 20 installations the learned controller accepted request \(d+2\) even though the previous complex response map had full column rank and the previous command missed the new power by at least 0.0292 in normalized units. Exact preservation of those complex values would force the edit to be zero. This argument applies to the measured history. The smallest observed singular-value ratio was 0.00296 or greater. Phase drift exceeded \(10^{-6}\) radians at the second write in every model and reached 2.174 radians or less overall. Downstream use of phase could invalidate this service. Etch targeted a different output change, so its edit sizes are incomparable.

## Where the controller failed

The two controllers tied on 20 installations. On each of the other four the learned controller stayed inside the radius and failed power readback. Its prediction matched that readback to within \(4\times10^{-14}\). The accepted rival alternative at the same request always moved farther from the original weights.

| Seed | Learned prefix | Gauss–Newton prefix | Rejected residual | Rejected distance | Feasible distance |
|---|---:|---:|---:|---:|---:|
| 71006 | 7 | 12 | 0.00597 | 0.23075 | 0.23504 |
| 71009 | 6 | 16 | 0.00000333 | 0.08404 | 0.08456 |
| 72000 | 10 | 11 | 0.20539 | 0.17597 | 0.24056 |
| 72009 | 16 | 25 | 0.00227 | 0.13330 | 0.13530 |

After scoring, [the checker](opal_proof.py) evaluated the 25 archived extra Gauss–Newton commands under the learned expression. The largest predicted error was below \(9.87\times10^{-10}\) and the largest distance below 0.24513. This substitution is legitimate because the radius refers to the original weights and all targets are absolute. The first replacement meets every earlier live commitment. Later replacements also use later calibration data as each request arrives. This tests recognition only. A stopped learner had no access to future requests.

A geometric reason to separate the two objectives follows directly. Let \(r\) be the residual of one power and \(\delta\) the complex response change from any exact solution of the joint linearized equations. At step fraction \(t\) the actual residual is

\[
r(t)=(1-t)r+t^2|\delta|^2 .
\]

All exact tangent solutions agree to first order. The full-step error depends entirely on the power of the move. Pulling toward the original weights can add a direction invisible to the linearization yet costly at second order. Gauss–Newton minimizes the size of the current step. Neither objective guarantees minimum response curvature. The formula explains a mechanism for divergence without establishing which specific internal iteration failed.

## An independent capacity check

A common phase change leaves every power unchanged. At a nonzero weight vector \(w\) the Jacobian therefore kills \(iw\). At most \(2d-1\) real power targets can be independently controlled to first order. At full row rank, a nonsingular minor gives local control of sufficiently small target changes inside the edit budget. Compatible redundant targets can exceed that count.

The checker reconstructs rational response rows from the exact binary values in the receipts. It clears denominators and verifies by integer elimination that every final accepted live prefix has full row rank at its final command and each derivative annihilates the shared phase direction. Seed 72007 reaches 19 independent powers for 10 complex weights. In that reconstruction global phase is the only remaining first-order freedom. This certificate covers the inferred quadratic model. Actual CPU readbacks are numerical. [Lean](Opal.lean) checks the squared-distance identity, phase derivative and finite-step residual over rationals. FormalGen verified the locked statements and rejected a change to the quadratic term. The rank and transfer checks are separate Python computations.

## Costs and replay

The old archive cost 4,127 scalar trials. No new training calls were needed. Across 387 requests shared calibration used 12,060 scalar powers plus 387 original readings. The 20 witness audits added 220 passes. Across all seven arms validation used 4,256 batched passes. Independent cold reconstruction used 3,333 singleton passes. The learned and Gauss–Newton arms respectively used 724 and 774 validation passes and 6,990 and 3,769 internal surface calls. The learned law and every decision reproduced after forgetting controller state.

The record used 26.70 CPU seconds, 29.16 elapsed seconds and 388,120 KiB peak RSS. The separate reproduction used 25.79 CPU seconds and 27.02 elapsed seconds and matched the sealed packet, ledger and score bytes. Run the header command here, followed by `opal_proof.py` with the same interpreter. No production weights were changed. These fresh initializations and Gaussian inputs establish no semantic memory or generalization to ordinary traffic.

The next question is whether consequences can teach which quantities a future experiment must preserve. An independent evaluator needs to include tasks where releasing phase destroys a real capability. Reusing this optimizer with another step size would leave the central decision in human hands.
