# Catalytic Scientist XVI · When changing 127 questions buys no advantage

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash audit_resound.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes

Research-Gate: diagnostic negative result for compass-counterfactual/100. STOP_LOCAL_TUNING.

**The trial stopped on input drift.** All eight models had committed their forecasts and printed their comparisons. The final source check detected a shared file change. The [stop](../../../../_research/gates/compass-counterfactual/100.stop.json) spends the only trial. There is no qualifying score. This report distinguishes a reconstruction of the stopped archive from a separate mathematical result.

[Preregistration](RESOUND_TEST.md) at `6a454a854` · [Plan](../../../../_research/gates/compass-counterfactual/100.plan.json) · [Input seals](resound_ledger.json) · [Interrupt](resound_interrupt.json) · [Practice](resound_training.json) · [V5 archive](resound.holo) · [Diagnostic reconstruction](resound_audit.json)

## What the experiment was asking

A CatOS V4 model was saved into a lower precision deployment. Its answers changed on familiar kinds of inputs. Could the deployed student choose new calibration inputs from its failures, adjust its weights and then ask better questions because of that first correction? Each job supplied the entire input. Success required **every** output coordinate to match the original at Q16 precision.

[099](reopen.md) allowed reinterpretation of a fixed log. In 100 I gave all full-range policies permission to send new tapes at up to 2³³ ticks. That is 4,096 times one family's operating limit and 16,384 times the other's. It is a substantial extra capability. The unrounded model is linear in the input for fixed conditioning and zero translation. Increasing amplitude amplifies the continuous signal while each local rounding contributes at most half a tick before propagation, in exact arithmetic. The [first Lean file](Resound.lean) checks elementary conditional identities. It does not certify a floating-point error bound.

**Supplied by the experimenter.** The wider range, two batches, four sensitivity matrices, expression language, eigenvector-to-sign decoder, local derivative, ridge fit, clipping, transport, exact validator and all teaching and scoring rules. The model can edit the V4 parameters within their FP32 rounding cells. The protocol keeps only edits increasing the count on a separate 128-job validation set.

**Selected by the Compass.** It created practice replies from four retired Euler deployments using a supplied perturbation rule. It tried four single terms and seven extensions per stage. In stage one it chose posterior uncertainty plus sensitivity on successful cases, 947/1,024 against 944 for the best single term. The resulting states on all four replicas supplied the second curriculum. There it chose failure sensitivity minus posterior uncertainty, 1,006 against 1,005. Failure sensitivity minus residual sensitivity tied. Fixed ordering settled the choice. Those differences have no independent validation on the practice families.

The two expressions travelled through CAT_CHAT and cold V5 mounts before transfer. On each new sender the controller selected 16 contexts and sign tapes, observed the actual outputs, proposed a weight packet, and used the resulting state to choose the second batch. It accepted both edits on all eight senders. The learner never proposed the scale change, algorithm or objective. The two-stage opportunity was scheduled by me.

## What survived the interruption

Each sender had 64 diagnostic and 128 validation rows, then 1,024 unseen ordinary-range jobs. Four senders comprised each panel. The following are **diagnostic counts reconstructed from archived decisions**. They agree with every total printed before interruption.

| Method | Ordinary / 4,096 | Odd analytic / 4,096 |
|---|---:|---:|
| Uncorrected FP32 deployment | 1,689 | 2,163 |
| Learned policy at operating amplitude | 1,700 | 2,167 |
| Stop after first learned edit | 2,592 | 4,016 |
| **Both learned expressions** | **2,965** | **4,084** |
| Repeat first expression | 2,993 | 4,085 |
| Keep initial diagnostic errors | 2,998 | 4,086 |
| Rotate errors by 32 contexts | 2,920 | 4,085 |
| Replace directions with random signs | **3,043** | 4,085 |
| Random contexts and random signs | 2,990 | **4,088** |
| Coordinate axes | 2,963 | 4,073 |
| Fixed posterior | 2,959 | 4,082 |
| Fixed failure sensitivity | 2,981 | 4,065 |
| Fixed residual sensitivity | 2,960 | 4,086 |
| Sequential posterior | 2,993 | 4,070 |
| Original full precision, outside calibration contract | 4,096 | 4,096 |

The learned method trailed the strongest matched arm by **78** and **4**. The preregistration required a lead of eight per panel, four over every causal control and at least two dependent senders per panel. On odd analytic, random signs left exactly eight errors, so only perfection could have met the competitive threshold. Even setting drift aside, both margins failed. The simpler controls benefited from the same extra access. No computation here supports discarding an existing lossless generation.

### Is a second discovery doing work?

| Against the learned pair | Learned alone correct | Comparator alone correct | Net |
|---|---:|---:|---:|
| Stop after one edit | 700 | 259 | +441 |
| Repeat first expression | 281 | 310 | −29 |
| Keep original errors | 285 | 320 | −35 |
| Replace directions with random signs | 301 | 380 | −79 |
| Fully random | 369 | 398 | −29 |

The second opportunity helps relative to stopping, at a cost of 128 additional live probes for the eight senders. The second learned expression changed **127 of 128** second questions relative to repeating the first expression. A question is a context and its full input tape. Only 72 contexts changed as sets. There were 802 different fresh forecasts. Of those, 211 were wrong on both sides. Sender 252100 changed 15 questions and exchanged exactly 72 fresh wins for 72 losses.

The dependence test required changed second questions against both repeat and frozen errors, two accepted edits, and a fresh job solved by the learner and missed by both alternatives and rollback. All four ordinary senders and only one odd sender qualified in the reconstruction. Across 8,192 jobs, **99** met the three-way exclusive-success test and **96** showed the reverse. For example, sender 255100 row 450 was an exclusive success. Sender 256100 had one reverse case. Counting only existence of a win can reward churn.

The direction-removal control used the same first contexts on all eight senders. Subsequent contexts were recomputed on each branch's own evidence. The comparison tests the whole policy change. It cannot isolate individual signs while holding both batches of contexts fixed. The operating-amplitude arm also stopped early more often. These are finite comparisons on the stated software builds, with no population inference.

## The invariant worth keeping

This part is my post-registration analysis, independent of the learner and of the competition. Let M map a candidate system to all the observations we keep, and let T map it to the answer we want. For an inhabited answer type,

$$
\exists f\; T=f\circ M
\quad\Longleftrightarrow\quad
\forall a,b,\ M(a)=M(b)\Rightarrow T(a)=T(b).
$$

A target is identifiable exactly when it is constant on every set of systems the observer cannot distinguish. The reverse implication uses choice and gives no efficient procedure. This is a standard factorization criterion. Its practical use here is to demand a **pair of plausible systems with identical measurements and different consequences** before spending more on optimizer search. A useful new experiment has to split some such pair. A test that separates an irrelevant difference can waste the entire budget.

### A concrete obstruction in the native model

I constructed two reversible, zero-translation, four-port V4 blocks. They give the same deployed FP32 parameters. Only two shears add to the same output coordinate and neither modifies the source coordinate x. Take R = 2³³ and let q(z) denote nearest integer to z/R away from ties. The idealized additions per step are

$$
A(x)=2q((R/4-1)x),\qquad
B(x)=q((R/4+1)x)+q((R/4-3)x).
$$

The linear sums agree identically. At x in {−R, 0, R}, the two rounded sums agree too. The small inputs tell a different story.

| x | 0 | 1 | 2 | 3 | 1,048,576 | 1,048,577 | 1,048,578 | 1,048,579 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B minus A after 12 steps, ticks | 0 | 0 | **12** | 0 | 0 | 0 | **12** | 0 |

At two ticks, A rounds two values just below one half down to zero. B rounds one up and the other down. The discrepancy repeats twelve times. The integer proof covers every nonnegative x below 2²¹. The gap is exactly one tick per step at x ≡ 2 modulo 4, zero elsewhere in that interval. There are no rounding ties at the inputs used in that argument.

[FormalGen and Lean](ResoundLimits.lean) check the general criterion and the idealized arithmetic. The last theorem allows a deterministic policy to select its next calibration input from its previous replies. Induction gives identical histories at every finite depth under the three-value restriction. No common prediction can match both targets at x = 2. The [native check](resound_limits.py) separately exercises all 3⁸ = 6,561 large input vectors, those eight small inputs, and forward and inverse execution. These finite machine checks do not turn the idealized proof into a proof of the floating-point implementation.

**Limit of the counterexample.** The 64 standard diagnostics and validation replies can break this ambiguity. The whole gate does not have the three-value restriction. Nothing establishes that this constructed pair caused the observed score deficits. The example refutes the general claim that complete coverage of high-amplitude corners and axes suffices. In this pair the missing information is the fractional position relative to a rounding boundary, a precise sense in which phase matters.

[KBQA's fixed-priority check](../../../../_refactor/handoffs/KBQA-20261226062630.md) asks whether the same choices could have been scheduled in advance. Here the comparator histories changed choices but a single trajectory per model cannot exclude an advance schedule. A stronger future test would require different possible replies to the **same** first experiment, each preserving different target disagreements. An adaptive controller should beat the best common schedule at equal cost on fresh cases. The controller would have to construct and test the disagreements itself. No more direction tuning on these senders.

## Evidence and cost accounting

- The post-run check found one different hash among 41 sealed inputs. In `_lib/experiments/__init__.py`, the shared writer changed from exclusive file creation to a call to `create_once`. Compare `6a454a854` and `34d7fe7e2`. This is a provenance failure even though the detected edit concerns writing. The seal is a list of files. Some transitive dependencies fall outside it. No shared files were restored or modified to force agreement.
- The original [runner](resound_run.py) stopped before emitting records, costs and gate rows. The [audit](audit_resound.py) checks fixed digests of the archive, interruption, training and ledger. It decodes the saved queries and weight packets, independently reapplies the integer shears, recovers validation decisions, checks the pre-forecast log and packet hashes, and recomputes all 120 forecast digests. It compares both panels with the printed totals. It reads the practice elections from their saved receipts. It never repeats the selection process or changes any score inputs.
- The audit shares native coefficients and the Jacobian routine. NumPy central differences gave maximum normalized discrepancy below 9.77 × 10⁻¹¹. Independent QR solutions were within 0.499982 packet units of the decoded integers. The verifier also checks the inverse, corruption rejection and the preserved FP32 parameter cells. This reconstruction cannot confer gate validity.
- Practice used four 448-row replicas and 1,472 additional simulated calibration rows, including repetition of the first winner. Each 512-byte program used four 256-byte CAT_CHAT frames. Across the two panels the learned branch used 1,536 shared reference rows and 256 new questions. The full competition used 4,544 reference calibration rows after sharing, 188 batches including nine vetoes and 8,192 fresh reference jobs for 15 sets of forecasts. The learned, repeated, random and random-direction arms each used 896 rows per panel. The normal-amplitude arm used 864 and 880, the sequential arm 896 and 880. The direct baselines incurred no expression search.
- The competition sent 776,064 query bytes including prediction digests and 385,024 edit bytes across 1,504 frames. The learned arm accounted for 66,048 query bytes and 32,768 edit bytes. The probe responses correspond to 216,576 raw signed 64-bit bytes across arms, excluding diagnostics and validation. These are logical payloads. The [archive](resound.holo) occupies 12,876,672 bytes including generation history. No networking is implied.
- The interrupted process recorded 351.894 s wall, 334.336 s CPU and 610.45 MiB peak reported RSS, with one thread per numerical library. Costs cover the whole attempted trial through the final check. They exclude post-stop reconstruction and the separate counterexample. No timing superiority is claimed.

From this directory run `bash audit_resound.sh` for read-only verification of the stopped archive and the proof. The preregistered full replay requires final artifacts that the interrupted trial never produced. Leave its ledger, archive, and sealed driver intact.
