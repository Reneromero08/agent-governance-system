# From failed edits to an equation for protecting earlier outputs

FRAME: readout
OFF-FRAME: terminal complex projection on isolated CPU instances of NativeEigenCore
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_etch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce the equations for a reusable edit from observed consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software interventions on fresh initializations, no pretrained model or semantic claim

Research-Gate: diagnostic frozen constructive test after compass-counterfactual/069. No optimization or competitive promotion.

[Protocol](ETCH_TEST.md) 9a4540d7f · [Learner](etch.py) and [verifier](audit_etch.py) 322a648c4 · [Sealed program](etch.holo) and [transfers](etch_ledger.json) 97fc0394c · [Proof](Etch.lean) · [Checker](etch_proof.py)

**The Compass inferred the two equations that [Thimble](thimble.md) needed.** It learned from the measured effects of edits to one model. In 24 fresh NativeEigenCore instances it used the same equations to make 240 successive unit changes across the installations, up to 14 in one model. Earlier protected complex outputs changed by at most \(6.24\times10^{-13}\).

This is a rediscovery of complex polarization in a specified equation language. Direct arithmetic took exactly the same number of transfer readings and bypassed training. Some edits were thousands of times larger than the starting weights. Nothing here establishes useful changes to language behavior or protection of unseen inputs.

## What the learner had to supply

[Shelf](shelf.md) showed that a previously learned row operation could reproduce the best rival after I gave it the right system of equations. Here I supplied the task of combining two edit directions \(u,v\) as \(u+(a+ib)v\) so that one output stops changing. I gave the learner real arithmetic, a local optimizer, signed integer mixtures to try, a choice of affine or implicit relations, dependency testing, rational reconstruction and the earlier row operation. It received scalar squared changes only.

On 24 practice pairs the optimizer found displacements with worst residual power \(8.12\times10^{-22}\). The learner compared powers across trials and kept columns that added a direction. Its 26 probe types spanned four observed columns. It kept the first four independent commands, so **the ordering favored a simple solution**. The verifier did not supply a complex output, sign table, gradient, analytic target displacement or the two equations.

Write \(P(w)\) for measured change power. The retained columns were \(A=P(u), B=P(v), C=P(u-v), D=P(u-iv)\). An affine predictor still missed by up to 4.67 in displacement. The expanded language permits products of each reading with either unknown displacement coordinate. Four homogeneous dependencies survived. The first independent pair, multiplied by two, was

\[
 A+B-C+2aB=0,\qquad A+B-D+2bB=0.
\]

The maximum discrepancy from the searched displacements fell to \(5.36\times10^{-11}\). The equations and measurements were selected from training evidence before opening transfer. A fixed procedure supplied both model classes, their order and the decision to try the richer class after failure.

There is a structural reason to expect the affine language to fail universally. Scaling both commands by a common nonzero real leaves the correct displacement unchanged and rescales every power by its square. An affine predictor correct at all scales must have zero linear contribution on each such ray. Its constant term cannot encode two distinct displacements. The implicit equations circumvent that obstruction by dividing two quantities of the same scale when solved.

## How the experiment created another experiment

Each write changes just one complex output channel's mixing weights in the final attention layer. [Concat and born](../../../../EIGEN_HOLO/eigen_buddy/core/attention.py) use different combinations of the signal quadratures. Both are complex-linear in the weight increment for a fixed input. The [curvature term](../../../../EIGEN_HOLO/eigen_buddy/core/curvature.py) vanishes at the final token by padding. The [phase layer](../../../../EIGEN_HOLO/eigen_buddy/core/phase.py) rotates by a fixed angle. These facts explain the result after the fact.

Let \(U,V\) be the hidden complex responses of the two directions, \(V\ne0\). The equations give \(a+ib=-U/V\). A replacement direction therefore has zero response on this input. If both parents already preserved earlier responses, so does any complex mixture of them. Changing bases within their span preserves this property.

I supplied the controller that picks a pivot with largest power, writes a unit magnitude change, mixes every other direction with the pivot using the inferred rule, and orthonormalizes the survivors. The surviving directions form the allowed actuator for the next input. Its dimension falls by one at each independent response. The learner did not design that loop. Its repeated contribution was computing the mixture from the measured consequences. In all 1,208 combinations the original nonpivot direction alone changed the new protected output by at least 0.0021. All retained bases passed at tolerance \(10^{-6}\), with worst leak \(3.93\times10^{-15}\) or less.

| Transfer family | Instances | Writes | Maximum earlier drift | Maximum error in unit change |
|---|---:|---:|---:|---:|
| Concat, two layers | 12 | 120 | 6.24e−13 | 8.52e−13 |
| Born, one layer | 12 | 120 | 3.70e−13 | 2.85e−14 |

Each family had four initializations at each of widths 6, 10 and 14. Each terminal coordinate-response matrix reached full numerical column rank and stayed there at the extra input. At that point no nonzero linear edit within this actuator can exactly preserve every protected response. Depth here counts writes and accumulated constraints. It does not count new learning rules.

The discard, conjugated-coefficient and exchanged-reading controls all made the first write. Every one of those 72 sessions then failed the basis check **before** a second write. With the law removed and all measured powers retained, direct arithmetic reconstructed all 1,208 coefficients to within \(2.49\times10^{-16}\). Replaying the practice record and four earlier Thimble corrections also recovered the same program. Irreversible invention depth earned here is zero.

## A sharp bound for a single pair

The following post-score argument allows adaptive readings and exact arithmetic. It concerns a general unknown nonzero complex-linear response on two directions and asks for a nonzero vector in its kernel. Each reading is the squared magnitude at one chosen linear combination. The learned four readings suffice, exchanging the pivot if necessary.

Three cannot guarantee success. Give the first nonzero probe a response of magnitude one and fix its phase as a reference. Until an independent probe is chosen, all replies are determined by that choice. If an independent probe first appears on the last call its relative phase is wholly unknown. Otherwise take the first two independent probes as a basis and give the second a fixed positive magnitude. The last question now has fixed coefficients. For responses \(1,z\) on the two basis vectors the final power is \(|c+dz|^2\). Some phase of \(z\) makes the cross term zero, so both \(z\) and \(-z\) are consistent with all three replies. The two response rows have different kernels. If a particular original pivot must be nonzero, choose the second magnitude to avoid the single possible ratio that would cancel it. Dependent or zero probes cannot help.

This lower bound is for a pair in isolation. Shared pivot power and other measurements can be reused. No global optimality for a whole trajectory is claimed. [Lean](Etch.lean) verifies the learned cancellation identity, closure on a protected row, and the equal third readings at a zero cross term over rational coordinates. [FormalGen replay](etch_proof.py) rejects a mutated statement and binds the first two learned coefficient rows to the proof. The phase choice, reduction to coordinates, floating inference and rank interpretation are separate arguments and checks.

## The expensive part is the size of the edit

For an orthonormal basis of the currently legal subspace, let \(p_j\) be its measured powers on the next input. By Cauchy–Schwarz, a unit output change requires edit norm at least \(1/\sqrt{\sum_j p_j}\). The normalized conjugate response achieves that bound. The supplied pivot method costs \(1/\sqrt{\max_j p_j}\). At the last coordinate these coincide.

| Largest single edit norm in the four replicates | Width 6 | Width 10 | Width 14 |
|---|---:|---:|---:|
| Concat | 222.25 | 195.32 | 438.40 |
| Born | 40.57 | 230.78 | 62.29 |

All six peaks occurred in the last remaining direction and matched the corresponding peak lower bound numerically. The largest starting weight norm was 0.119 or less. A finer choice of pivot cannot fix the peak under exact preservation, this fixed order and actuator. A meaningful extension has to change what can be edited, when writes occur or how retention is specified. The experiment did not measure collateral change on ordinary unseen traffic.

## Cost and replay

Practice used 4,127 scalar trials. Transfer used 51, 145 or 287 readings per installation, totaling 3,864 for the learned law and 3,864 for direct arithmetic. Each made 6,272 full forward passes including validation, with 8,136 audit input–direction comparisons. Discard used 240 readings and each other disrupted arm 672 before stopping. The inferred rule occupies 278 bytes of canonical JSON without its interpreter, training record or inherited solver.

The record took 17.71 process CPU seconds, 27.85 elapsed seconds and 388,120 KiB peak RSS. The replay took 17.35 CPU and 24.26 elapsed seconds and reproduced both artifacts byte for byte. Times exclude imports and the separate proof. Run the header command from this directory followed by `etch_proof.py` with the same interpreter. The models were disposable CPU instances on Gaussian inputs. No existing model weights were changed.
