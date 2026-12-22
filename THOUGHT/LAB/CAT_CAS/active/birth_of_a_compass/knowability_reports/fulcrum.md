# Fulcrum · a frozen output head can make a learning target impossible

FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_fulcrum.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim

Research-Gate: diagnostic reachability test for compass-counterfactual/077. STOP_LOCAL_TUNING.

[Preregistration](FULCRUM_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/077.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/077.result.json) · [Learner](fulcrum.py) · [Acquisition](audit_fulcrum.py) · [Program](fulcrum.holo) · [Attempts](fulcrum_test.json) · [Pairs](fulcrum_pairs.json) · [Verification](fulcrum_proof.py)

**Correction to the frozen result description.** The limits field in the append-only result says both arms hit all targets. I mistook hits for requests. Both hit **113 of 118**, with the same five misses. The underlying per-target evidence, paired losses and stop decision stand. See the [independent count](fulcrum_proof.py).

**The original frozen R3 output head rules out the benchmark loss for every token in its vocabulary.** Even a perfect choice of hidden state cannot score below four. This changes what we can infer from the frozen comparison. We can still ask which method improved training, which one found the right top token, and whether changing the output weights helped. Missing the absolute threshold by itself tells us little about upstream learning.

## A bound independent of the optimizer

[ComplexVocabLM](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r3_forward_credit.py) and [CatalyticForwardAdapterV2](../../../../EIGEN_HOLO/eigen_buddy/core/forward_adapter_v2.py) use logits \(z_j=h^T w_j\) with each entry of h between −1 and 1. For target y and vocabulary size V the mean of the exponentials is at least the exponential of the mean. Writing \(\bar w\) for the mean output column gives

\[
  \mathrm{CE}_y(h)
  = \log\sum_j e^{z_j} - z_y
  \ge \log V - h^T(w_y-\bar w)
  \ge \log V - \|w_y-\bar w\|_1.
\]

The last quantity is available from 32 forward basis readings. For seed zero, dataset 17, the smallest bound among the six actual target IDs is 6.775665 in double precision. In the separate integer check, **all 248,000 columns** give a floor above 4.997, using only log V > 12.4. The [original measurements](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r3_results.json) name the same script hash. The audit regenerates seed zero in the current environment. There was no original weight snapshot available in that JSON. Joint training changes the columns and lies outside this conclusion.

The [FormalGen check](Fulcrum.lean) proves the box inequality for rational coordinates and the threshold implication conditional on the log-loss bound. Changing the conclusion to five is rejected by the statement lock. The real exponential inequality above is a mathematical argument outside that kernel proof. Independently, floor each float32 weight on a grid of step 2⁻²⁶. Subtracting the column mean leaves each centered error bounded by one grid step. Sum absolute centered integers with an allowance of 32 steps. The checker verifies the logarithm bound by a rational exponential series tail and verifies the count directly. These are statements about the mathematical head with recorded finite weights.

## What the learner supplied

Only the development head and eight instructed IDs entered induction. The Compass tried 250 instructions at each step, keeping the instruction with the lowest mean best loss so far. The four instructions selected on the first model were

1. Set the patch to the target's centered response column, normalized by its root mean square and clipped.
2. Subtract the normalized probability-weighted response from the normalized target. Normalize this difference, add one sixteenth of it to the patch and clip.
3. Reinforce the current patch by one eighth of its normalized direction and clip.
4. Repeat step two using the new probabilities.

Development mean loss fell through 0.871, 0.790, 0.778 and 0.764. The probability correction is related to projected loss descent, with **separate normalization before subtraction**. The evidence shows synthesis within supplied operations. I provided the impossibility test, experimental access to the hidden vector, the scale rule, registers, instruction grammar, greedy search and score. The learner selected the program. Nobody trained a language model in this gate.

## What changed access

The unit box is too small. We let every method apply a scalar multiplier to the logits. With the original matrix unchanged, this makes a larger box available in equivalent coordinates. The gain is six divided by the root sum of per-coordinate mean squared basis responses. Each algorithm knows the requested token. These are interventions on new instances of the two real R3 output heads. They bypass the rest of the network. The different weight scales are largely removed by calibration, so two implementations offer limited distributional diversity.

| Four fresh heads per family | Requests | Mean CE | Feedback removed | Best fixed CE | Hits, program / fixed |
|---|---:|---:|---:|---:|---:|
| ComplexVocabLM | 18 | 0.447082 | 0.533000 | 0.437770 | 17 / 17 |
| CatalyticForwardAdapterV2 | 100 | 0.569719 | 0.654428 | 0.551553 | 96 / 96 |

Loss is averaged within a head, then across heads. Hits count distinct requested IDs per model. The gain ranged from 5.997 to 6.002 and 53.020 to 53.055 respectively. Removing gain lost every hit. Cycling the commands also lost every hit. The single first instruction already hit 112 requests. The second recovered one more request. Removing feedback left 112 hits across all four steps. **The simple direct controller that tried four target scales also reached 113.** The best fixed controller, direct RMS and live missed the same five. No scored comparator crossed four on these five. That does not prove impossibility under gain.

The best of 42 fixed controllers in both families used projected descent on the target column minus the probability-weighted column, normalizing the difference once. Its step size started at one and halved each turn. The induced program lost by 0.00931 and 0.01817 nats against that controller. Disconnecting feedback cost 0.08592 and 0.08471 nats, both below 0.1. Neither family cleared either threshold. The [gate](../../../../_research/gates/compass-counterfactual/077.result.json) stops this mechanism.

For seed 81402, token 238627, the first loss was 4.12050. The learned second step brought it to 3.20294. Disconnecting the feedback left every attempt above four. Yet trying a half-scale target vector directly gave 3.75364. Feedback mattered inside the program. Anyone with the same basis could still reach this target without it.

## Cost and verification

- One induction scored 1,000 proposed instructions on eight targets, then repeated from the same evidence for a cold check. A separate 32-row acquisition for each head exposed 7,936,000 scalars per model. Each controller had four virtual attempts per request. The evaluator verified the winning patch for every controller and target directly at the head. The learner and its knockout retained all basis data. Gain and shifted-command checks used the same weights.
- The unconstrained-budget reference used 226 additional objective and gradient evaluations over 16 requests. All converged numerically. Its stored supporting-plane values give lower bounds up to numerical error. It is excluded from the four-attempt comparison.
- The first acquisition stopped at the direct RMS control on the first transfer because I omitted clipping for this control. The unit-box assertion fired before any family score. I applied that same registered box constraint, kept the initial .holo bytes and resumed the same first model. That repeated the first model's setup and partial scoring. No further search, cases, seeds or mechanism changes. The resumed transfer used 178.39 CPU seconds, 186.70 elapsed and peak RSS 959,216 KiB. These timings exclude the original induction and interruption. The full uninterrupted check including both development compilations reproduced all three files byte for byte in 273.80 CPU seconds and 276.09 elapsed, peak RSS 995,604 KiB.
- A separate transcription of the four instructions computes one target at a time. It reproduces every live and disconnected loss to within 1.5×10⁻¹⁴ and independently selects the winning comparator from the attempts. The integer audit also places all 248,000 columns of **each of the eight transfer heads** above four at unit gain. The smallest conservative floor across those eight exceeds 4.60.
- The .holo container checks movement through restored borrowed bytes. It grants no experimental power. No trained or deployed weights changed. Use the REPRO command for the byte replay and replace `audit_fulcrum.py check` with `fulcrum_proof.py` for the independent checks.

## Why the experiment can be reconstructed

Let D be the basis archive. If two linear heads agree on D, they agree on every possible intervention in this test. Each new response is a linear combination of archived rows followed by a known scalar and a known softmax. The first synthesized command is therefore determined by D. If the first k responses are determined by D, the next command and response are too. Induction covers every adaptive sequence, even one longer than this gate.

That gives two different tests of a discovery.

- **Reachability** asks whether an action can achieve a previously excluded outcome. The supplied gain changes that answer.
- **New evidence** asks whether executing the action can separate two systems compatible with the entire prior record. Here there is no such pair of linear heads. Disconnecting an internal feedback calculation may hurt performance even though no new physical reading is necessary.

The decisive check for another mechanism is to exhibit two compatible systems **before** search, prove that every old experiment leaves them indistinguishable, and withhold their identity from the designer of the new measurement. Require a learner-generated action whose actual replies separate them and alter a subsequent decision. Give the strongest alternative every old observation and free recomputation. If a full archive already determines all replies, stop before benchmarking. This would also address the [Primon board warning](../../../../_refactor/handoffs/PRIMONSWARM-20261222163855.md) about generating a purportedly independent test from the same formula.

## Why we left phase steering

A separate extension of the [Ochre bound](OCHRE_BOUND.md) uses just its stored rows. Keep the same envelope, now letting a single unknown contribution combine multiple coordinates with joint coefficient norm at most s/8. In threshold units let r bound the reference amplitude, r+s ≤ √8, and m be the norm of the unknown response subvector. Every stored full row has squared norm below 0.357. The unknown contribution has magnitude at most D=sm/8 by Cauchy–Schwarz. For a fixed reference of magnitude a≤r, the power spans at most

\[
(a+D)^2-\max(0,a-D)^2.
\]

For a≥D this is at most 4rs m/8 ≤ m < 1. For a<D it is at most 4D² ≤ m²/2 < 1. Hence at most two integer bins are possible even for this wider class of mixtures. This width bound allows correlations between coordinates. The product-set argument about total call counts in the old report does **not** automatically extend to these joint probes.

## A concrete place to look for a genuinely new measurement

The last [PhaseAccumulator](../../../../EIGEN_HOLO/eigen_buddy/core/phase.py) rotates a complex feature before [ComplexVocabLM](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r3_forward_credit.py) projects its real and imaginary parts with a learned real matrix P. Consider two parameterizations related by a rotation R on one channel and inverse compensation P → P R⁻¹. All ordinary logits and **all Fulcrum basis probes** agree in exact arithmetic. They can share the whole old archive. An insertion F between the rotation and projection instead produces the comparison

\[
P F(z) \quad\text{versus}\quad P R^{-1}F(Rz).
\]

If every generator commutes with R, every composition does too. A longer search through that language can never help. For a response of phase order k, the residual rotation is precisely \((k-1)\theta\), the continuous version of [Reader 71](../self_expanding_compass/discovering_the_phase_law/REPORT.md#what-is-invariant). The downstream projection must still preserve the distinction. A nonzero residual at a silent channel is useless.

This is a proposed necessary check, outside the scored gate. A fixed real offset between the layers already breaks most rotations. Giving such an offset to the learner would require the same one-step baseline. An honest test must also exclude numerical leakage from rounded trigonometry, make the new evidence matter to an independent repair, and count who supplied the reference frame. If the only remaining ambiguity is a coordinate convention with no different required action, there is no useful discovery to score.
