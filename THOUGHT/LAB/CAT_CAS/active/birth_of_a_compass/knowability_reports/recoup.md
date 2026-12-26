# Catalytic Scientist VI · What crosses a model change?

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash audit_recoup.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound


Research-Gate: diagnostic negative result for compass-counterfactual/090. STOP_LOCAL_TUNING.

**The Compass carried a useful measurement from diagnosis into repair.** In 1,215 of 4,096 held-out cases a new model would have returned the wrong tape. An independently implemented receiver recovered all 4,096 exactly. The learned questions saved 86 and 934 bytes against the same learner deprived of the earlier discovery. Simple rounding rules still beat the complete messages by 198 and 444 bytes. Neither panel qualifies for promotion.

[Preregistration](RECOUP_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/090.plan.json) frozen at `46b4374ad` · [Stop](../../../../_research/gates/compass-counterfactual/090.stop.json) · [Measurements](recoup_records.json) · [V5 archive](recoup.holo)

## One mistake can look like seven

Take capture 116090, row 0. The recipient backed out five blocks and got coordinates 4, 5, 7, 8, 9, 10 and 11 wrong. Walk backward again. At forward shear 9 (reverse index 10), local column 5, the recipient computed 298048.51055677334 lattice units and rounded to 298049. The original update was 298048. Adding **one** Q16 tick after subtraction restored the intermediate state. Every remaining step then undid the original action exactly. All indices start at zero.

The number of damaged coordinates at the end measures propagation. Correcting the state along the way isolates which updates actually differed.

| Held-out capture | Steps × half-width | Wrong tapes / 1,024 | Wrong final coordinates | Nonzero corrections at individual shears | Largest observed drift in ticks |
|---|---:|---:|---:|---:|---:|
| Euler 114090 | 3 × 5 | 46 | 65 | 48 | 0.014839 |
| Euler 115090 | 3 × 5 | 43 | 74 | 45 | 0.017466 |
| Analytic 116090 | 5 × 6 | 582 | 3,476 | 869 | 0.134533 |
| Analytic 117090 | 5 × 6 | 544 | 3,011 | 770 | 0.106066 |

The drift column comes from an additional audit on aligned states. The receiver never sees this column.

## Who knew what

Native EigenBuddy V4 ran reversible Q16 trajectories. The sender knew FP64 model A and could simulate model B. CatOS V5 `try_promote` stored the parameters in FP32. A cold receiver lifted those values back to doubles as B. The ordinary receiver got the endpoint, public conditioning, architecture, B and the charged bytes. The judge separately retained A and original tapes for verification. The unassisted test is whether applying B's inverse to A's output returns the original. Same-generation undo had zero failures.

If a system can retain A until every outstanding operation returns, it needs **zero additional communication** for this recovery. This trial concerns a receiver that lacks A. The sender must still be able to prepare the message. These are untrained, randomly initialized software captures from the native parameter distributions with independent draws saved for replay. No operational incident, installed-model change or claim about FP32-origin senders follows.

## What the Compass chose

[Interchange](interchange.md) learned a diagnostic on forward operations. Here the controller ran that stored [program](interchange.holo) on the recipient's *current inverse state*. With pre-round value \(z\) in lattice units and active matrix column \(c\), its two useful registers were

\[
r=z-\operatorname{round}(z),\qquad
s=\frac{\lVert c\rVert_2}{\max(10^{-12},|0.499956729618134-|r||)}.
\]

I supplied four correction schedules, six telemetry channels, register access, greedy threshold search with a 56-bit split penalty, the residual protocol and the adaptive arithmetic coder. The controller chose the schedule, registers, tree topology and thresholds from failure costs. It had no predefined sign test in its search. The fixed competitors were separately given analytic rules. No weight update was attempted.

Training on ordinary blocks (112090, 2,048 tapes) gave 148 wrong returns and 155 local corrections in 131,072 positions. Selection (113090, 1,024 tapes) gave 76 wrong returns and 80 corrections. The [sealed decision](recoup_choice.json) preceded both new families.

| Candidate schedule | Selection bytes without questions | With questions |
|---|---:|---:|
| Whole trajectory | 222 | 221 |
| One block | 145 | 123 |
| Two shears | 146 | 79 |
| One shear | 132 | **59** |

The table excludes the common learner envelope. The winning tree first asks whether \(|r|>0.4967898428440094\). On that branch it asks whether \(r>0.000004157423973083496\), which separates signs there. On the other branch it asks whether \(s>16.13736915588379\). Tests use float32 features. Each of the four leaves learns frequencies of zero, +1, −1 and escape. The correction is decoded from the message. A leaf alone does not predict that a correction occurred.

The near-boundary branch captured 147 of 155 training corrections in only 879 positions. It caught **87 of 93** Euler corrections and **452 of 1,639** analytic corrections. On the latter family 1,171 more fell into the high-score branch and 16 into the low-score branch. The target distribution changed sharply.

Deleting the inherited operations and recompiling, or rotating correction labels across tapes in development, produced the same individual-shear schedule with zero questions. Both recovered all tapes. The inherited measurement helped the learner save bytes in this grammar. The supplied residual protocol already made exact recovery possible.

## What crossed the wire

Each family paid for a 256-byte CAT_CHAT frame for learned programs or one procedure byte for a fixed rule, two four-byte lengths and two records. Counts restart at each capture. The learned program was mounted from V5 before use. All listed methods returned the original tapes exactly. Bytes are measured on these finite captures.

| Procedure | Euler | Analytic |
|---|---:|---:|
| Learned questions | **350** | **1,333** |
| Delete inherited registers | 436 | 2,267 |
| Rotate feedback | 436 | 2,267 |
| Whole residual | 215 | 12,770 |
| Block residual | 188 | 3,639 |
| Two-shear residual | 191 | 2,944 |
| Single shear, unconditional | 181 | 2,012 |
| Signed log distance to rounding boundary | **152** | 900 |
| Scale by active norm | 164 | 896 |
| Scale by active and conditioning norms | 173 | 892 |
| Scale by column norm | 168 | **889** |
| Transmit lost model precision | 2,621 | 1,181 |
| Original int64 tapes | 163,849 | 196,617 |
| Compressed tapes | 69,528 | 83,060 |
| Compressed endpoint residuals | 555 | 7,229 |

Both families cleared the capability conditions including at least 64 wrong unassisted returns and a transferred nonempty program. The registered intervention took the smaller saving over whole residuals and rotated feedback, floored at zero. It yielded **0 and 934** against a required 32. The competitive test required winning by at least 16 bytes on each family.

* **Euler has a protocol obstruction.** The learned body was 86 bytes versus 143 for the best fixed rule. Even with a free body its 264-byte envelope alone exceeds 152. At exactly these body costs, sharing one program across five such batches would cover the 255-byte difference in procedure costs. That arithmetic is conditional and was never scored.
* **Analytic has a modeling obstruction too.** The learned body was 1,069 bytes versus 880. Eliminating the entire difference in procedure costs still leaves a 189-byte deficit. Reducing the frame alone cannot explain both losses.

## What survives a change of family

The sign split suggested a claim **after** scoring. I derived the following rule and tested it separately. Let \(a,b\) be sender and receiver pre-round updates at the same restored state. Let \(q_A,q_B\) be their nearest integers. After subtracting \(q_B\), add \(\delta=q_B-q_A\). Then

\[
|a-b|<\tfrac12,\quad \delta\ne 0
\quad\Longrightarrow\quad
|\delta|=1,\qquad \operatorname{sign}(\delta)=-\operatorname{sign}(b-q_B).
\]

For example, if \(q_B\ge q_A+1\), then \(b<a+1/2\le q_A+1\le q_B\). Reverse the inequalities for the other direction. The two half-cell rounding errors and the strict drift bound put the center difference below two ticks. [FormalGen and Lean](RecoupDirection.lean) checked the inequalities with integer scaling and a counterexample. At \(a=-0.6,b=0.1\), the correction and receiver residual are both positive. Precision conversion alone guarantees no such drift bound.

The independent audit reconstructed all 368,640 scalar positions. Every one of the 1,732 nonzero corrections obeyed the direction rule, including 1,193 outside the near-boundary branch. This is a conditional invariant. The learner found a sign split in one branch. The generalization and proof came from the analyst. They do not change the score.

**The remaining question is whether a crossing happened.** With a certified upper bound \(D\) on drift, \(D<1/2-|b-q_B|\) rules it out. Overlapping the boundary still leaves uncertainty. Can a controller produce a certificate from information actually available to the receiver, or exhibit two admissible senders that agree on that information and require different returns? That separates a missing measurement from an expensive encoding. These panels are retired.

[Recoup.lean](Recoup.lean) checks local correction, composition given exact local returns, and the distinction required between messages for different outputs. At fixed endpoint, conditioning and B, if the receiver must distinguish \(K\) originals, it needs at least \(K\) distinguishable messages, hence at least \(\lceil\log_2 K\rceil\) bits at fixed width. The 1,215 failures occurred across many endpoints. They do not establish \(K\) for any one endpoint. Lean did not verify floating-point execution or the codec.

## Integrity and replay

The initial run stopped during comparison of the Euler raw-copy control. Ten exact Q16 values arrived as float32 and the checker viewed them as five int64 values. The [continuation](recoup_continue.py) widens only raw and compressed-raw outputs to float64 at comparison. It checked the [ledger](recoup_ledger.json), elected choices and the unchanged 300,672-byte generation-24 archive prefix before continuing. Already written records were checked, missing controls and the second family completed once. [Continuation seal](recoup_continuation.json). No selection, target redraw or tuning followed.

[Costs](recoup_cost.json) include 140.4611 s elapsed including interruption, 9.8327 s wall and 7.8046 s CPU for the continuation, 447.508 MiB peak for that process alone and a 786,112-byte archive. The first process exited before recording peak memory and CPU. Resource compliance is unverified. The [diagnostic rows](recoup_gate.json) carry only continuation peak memory and provide no promotion receipt. A deterministic full replay took 15.542 s wall and 16.4746 s CPU. Replay cannot replace the missing original measurement.

| Per capture | Stored trajectory bytes | Calibration or scoring corpus bytes |
|---|---:|---:|
| Learn | 2,228,224 | 19,267,584 |
| Select | 1,114,112 | 9,633,792 |
| Euler | 1,064,960 | 9,175,040 |
| Analytic | 2,064,384 | 17,891,328 |

Run these commands in this directory. **Use the audit launcher below** in place of the original command embedded in the frozen protocol. It verifies the continuation and uses the saved captures. The second command checks the direction proof and runs the [independent decoder](recoup_receiver.py) with only the endpoint, receiver matrices and unpacked message. Its [judge](audit_recoup_receiver.py) reconstructs the original separately.

```bash
bash audit_recoup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B audit_recoup_receiver.py
```
