# Sienna · a working experiment whose answer was already available

FRAME: readout
OFF-FRAME: learned measurement programs for changing inputs on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_sienna.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn model-generated observations into a physical experiment on a new context
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated rounding and Gaussian contexts with fixed weights, no deployment claim

Research-Gate: diagnostic transfer and post-score counterexample for compass-counterfactual/073. STOP_LOCAL_TUNING.

[Protocol](SIENNA_TEST.md) · [Frozen plan](../../../../_research/gates/compass-counterfactual/073.plan.json) · [Training seal](sienna.holo) · [Decisions](sienna_decisions.json) · [Truth](sienna_test.json) · [Scores](sienna_pairs.json)

**The Compass designed a calibration experiment before it had ever measured a triple.** On 32 new inputs it picked every least damaging weight edit and answered all 8,192 comparisons correctly. A fresh analytic method matched those decisions with 1,582 fewer readings overall. An additional check after scoring recovered the calibration from the earlier readings alone. This gate adds zero confirmed steps to the chain of discoveries that require a new experiment.

## What it learned

[Mica](mica.md) recovered eight disjoint rotations that preserve the terminal complex output before rounding. [Fresco](fresco.md) learned to recover a hidden reference from signed changes in root-mean-square magnitude. We used isolated one-layer, two-head NativeEigenCore instances, four Born and four Concat. Each had one Gaussian input for learning and four unseen inputs with different references. The model weights remained fixed between trials. Actions were temporary interventions with simulated rounding.

On each training input the learner measured a rectangle of 36 single-edit choices including identity under six settings of a reference handle. It found a quadratic transformation and rank two or four. It then asked for the pair of edits where six candidate composition laws disagreed most. That one additional reading left addition of latent coordinates as the only surviving law on all eight installations.

The learner used its model to predict outcomes on 40 single, 96 double and 96 triple patches. Each patch contains all subsets of its edits. The first unique linear dependency appeared at order three every time. No physical training record contained a complete triple. The learner recovered the weights

\[
 S=(-1,1,1,-1,1,-1,-1,1)
\]

in binary subset order. It scored 1,050 or 2,100 placements by predicted absolute contrast, then sealed one per installation before the first triple measurement. On the next input, six corners were already in the reference measurements. Two further readings completed the patch.

With signed change \(y\) and hidden reference \(b\), the squared response \((y+b)^2\) is quadratic in additive effects. Every term misses at least one of the three edits and cancels in its alternating sum. Thus

\[
 S[y^2]+2bS[y]=0,\qquad b=-S[y^2]/(2S[y])\quad\text{if }S[y]\ne0.
\]

The largest relative reference error was below \(3.06\times10^{-11}\). The placement mattered. On Born 75200 the fixed specialist tried levels (5,1,1,0,0,0,0,0). The last four readings repeated the first four exactly on all four inputs. It abstained each time. The learned choice (5,0,0,0,0,5,2,0) succeeded on all four.

**Who supplied what?** I supplied the edit interface, reference handle, polynomial degrees, six operations, subset construction, search for a null vector, placement criterion, calibration solver and reconstruction. The learner selected the transformation, rank, disambiguating pair, composition, order, coefficients, placement and pivots. The virtual trials expose consequences of a fitted quadratic model with additive effects. They supply no independent evidence about hardware. The alternating rule can be derived analytically. The learner had access to the underlying actions from the outset.

## Strict comparison

Every transfer required all 512 scalar forecasts within normalized maximum error \(10^{-6}\), all 256 pair decisions and the best absolute response. The 16,384 scored commands had four to eight active handles. No acquisition included them. The largest normalized error for the learner was below \(1.03\times10^{-10}\). The largest unrounded guard error was below \(5.01\times10^{-16}\).

| Method | Complete inputs | Training reads | Transfer reads | Born net | Concat net |
|---|---:|---:|---:|---:|---:|
| Learned patch | 32/32 | 1,736 | 4,896 | 1,164 | 1,164 |
| Fresh analytic calibration | 32/32 | 0 | 5,050 | 1,951 | 1,959 |
| Fixed patch specialist | 28/32 | 1,728 | 4,872 | 524 | 1,168 |
| Measured pairs | 0/32 | 0 | 8,512 | 0 | 0 |

Net credit is 280 less the readings for each complete input, zero credit for failures, minus all training reads. The required margin was +12 in each family. Observed margins were −787 and −795. At 119 or 187 measurements per input, the learned patch saved 154 transfer readings in total before training. This assessment covers four transfers per installation.

## What the knockouts establish

* Using the training reference with every reading and pivot retained broke 793 comparisons and 31 best choices. All 32 failed the error requirement. Concat 75103 input 2 kept every decision despite an error above 0.006.
* Summing raw changes with all readings retained missed 817 comparisons and 31 best choices. A direct alternating formula at the learned placements reproduced every forecast exactly. Cold reconstruction reproduced every acquisition and forecast.
* **Stronger test after scoring.** I [froze a bypass](SIENNA_BOUND.md) after seeing the scores and before checking it. Drop both new patch measurements. Use only the 36 rows at the zero and pivot columns to estimate the reference. At the right reference, differences across columns provide coordinates of the hidden response and the zero column is quadratic in them. A polynomial matrix therefore loses rank. A generalized eigenvalue calculation and a residual check on this strip recovered all 32 references within relative error \(1.39\times10^{-8}\). Reusing the paid single-edit cross gave every correct decision with maximum normalized error below \(2.04\times10^{-9}\). The cross locations depended on the original acquisition. The level estimate used none of those extra rows. This retrospective calculation has no competitive score and proves no universal uniqueness result.

The first knockout establishes that this implementation relies on updating its reference. The bypass shows why that alone cannot establish a new information source. For a stronger test, require a pair of admissible systems agreeing on all earlier observations and requiring different decisions. A new experiment can earn causal credit if its results distinguish that pair and enable a subsequent choice. Keep the same evidence available to every recompilation.

## Reproduction and exceptions

Run the following beside this report. The [audit](audit_sienna.py) regenerates the sealed artifacts with the [learner](sienna.py). The [checker](sienna_proof.py) verifies their hashes, the retained-data bypass and four locked [Lean statements](Sienna.lean) through FormalGen. The rational identities cover cancellation, shifting, uniqueness with nonzero denominator and a flat example. They give no floating-point or model guarantee.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_sienna.py check
../../../../../../.venv-linux/bin/python -B -W error sienna_proof.py
```

The plan was committed in 32d0ae887. The initial acquisition sealed training, then stopped before grading when the stale-reference control selected an unmeasured row on Born 75200 input 1. Initial source SHA-256 values were 5ba889b2805aae8dd8b2e9a661f635b23bd528e9e3c42478393e819956f3e806 for the learner and 2228629b79722e0b759074be8114538847603f00606ee14e2190a640520edaea for the audit. I fixed the control to reuse the exact measured rows and check equality, added a resume path pinned to the original training seal and amended the source commit to 4ad747541. I repeated preflight and resumed before any held-out score. The first unsealed input repeated 269 cached command pairs plus setup. No distinct commands were added to the policies. The interruption lacks a complete timing record. I reserved 90 of 900 CPU seconds for it. The resumed process used 51.26 CPU seconds.

The clean independent replay regenerated all four artifacts byte for byte in 60.01 CPU seconds or less, 44.71 elapsed seconds and 398,304 KiB peak RSS. Shared caches across methods used 1,736 training, 8,604 transfer and 16,384 scoring commands, each with a guard and rounded read. Each of 72 setups also used 32 or 48 diagnostic probes, 16 or 24 single turns, eight promotions, eight deletion checks and original readings. These common checks and evaluator reads are separate from the per-arm charges. Scores were committed in 165e6f0fb and the post-score check was frozen in 4e651b170.
