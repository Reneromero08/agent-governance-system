# Catalytic Scientist V · A reversible model can fail to undo its predecessor

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim

Research-Gate: diagnostic negative result for compass-counterfactual/089. STOP_LOCAL_TUNING.

**The Compass recovered a rounding diagnostic from failures on a real
CatOS model promotion.** It chose 782 confirmed failures with 2,304
target replays. Its original single-channel selector found 167. A
simple fixed rule found 791 with one choice, and another fixed rule
found 1,200 when allowed to spend the saved calibration budget. The
learned head tied its symbolic predecessor on validation and stayed out.

[Preregistered test](INTERCHANGE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/089.plan.json) · [Gate](../../../../_research/gates/compass-counterfactual/089.result.json) · [V5 bank](interchange.holo) · [Decisions](interchange_choices.json) · [Evidence](interchange_records.json)

## The experiment that should be in a model handoff

Suppose one observer has borrowed a tape, modified it using model
\(A\), and handed the intermediate state to a second observer. Can the
second observer use its own copy \(B\) of the model to pay back the
loan? In this test \(B\) is what the real [CatOS V5 vault](../neon_compass_aids/catos/v4/python/holo_drive_v5_bridge.py)
returns after promoting the FP64 block. The bridge casts parameters
and buffers to FP32. Both original and remounted blocks execute in
FP64. No faults were injected. The [V5 container](../../../../EIGEN_HOLO/holo/container/holo_v5.py)
also supports lossless storage, checked here in a prior generation.

Every original block reversed its own computations. Every receiver
did too. Yet **2,740 of 55,296 held-out inputs changed their outputs**.
For each changed output the receiving inverse failed to return the
original tape. With the lossless generation the corresponding count
was zero. This is a reproducible risk for an interrupted operation
that changes model generation. It does not establish a fault in
uninterrupted execution, a damaged container or a deployed incident.

### A trace the Compass actually requested

For seed 107089, bundle 1, trace 3, all zero-based, the first different
scalar was also the one the learned instrument ranked highest. This
is the first joint rescue in the analytic panel, in original order.
The [independent audit](audit_interchange.py) prints the complete vectors.

| Quantity in units of 1/65,536 | Original | Remounted |
|---|---:|---:|
| First shear, second dot product | 119491.500269 | 119491.497918 |
| Rounded update | 119492 | 119491 |
| Third coordinate after all shears | −148059 | −148060 |
| Sixth coordinate after all shears | 290630 | 290629 |

The dot products differ by less than 0.003 of a lattice unit.
They land on opposite sides of a half-integer. The second observer's
inverse on the first observer's output returns 251808 in coordinate
one, while the original value was 251807. Two other coordinates also
miss by one unit. The first Euler rescue likewise straddles a threshold,
at −35660.500580 versus −35660.499999.

### Why the crossed test is exact

Write \(D\) for the receiving inverse. Require both
\(D(B(w))=w\) and \(B(D(A(w)))=A(w)\). The second condition checks
the foreign output explicitly. Then

\[
D(A(w))=w\quad\Longleftrightarrow\quad A(w)=B(w).
\]

Apply \(B\) to prove the forward direction and \(D\) to prove the
reverse. Local success alone does not suffice. A constant decoder
could return the tested input for both outputs. FormalGen and Lean
verified [the conditional equivalence and a two-value counterexample](Interchange.lean)
without axioms. The harness checked the premises using actual
bit patterns. The proof does not establish float accuracy or global
invertibility for arbitrary models.

## What the Compass supplied

The [search](interchange.py) saw six numerical channels per scalar
update, 24 traces per bundle and one binary outcome per development
trace. It had no receiver weights, stage names or threshold constant.
Discovery contained 21 differences in 1,536 runs. Separate selection
contained 11 in 768. Only the tester was blind to the receiver.
The scoring service retained both models.

| Program generation | Discovery hits / 64 | Selection hits / 32 | Decision |
|---|---:|---:|---|
| Best raw channel, column norm | 3 | 0 | Keep as rollback |
| Subtract the rounded reading from the incoming one | 13 | 6 | Reuse |
| Divide column norm by distance to the observed residual limit | 15 | 7 | Deploy |
| Add active input norm | 16 | 7 | Prefer shorter code |
| Fit a reversible EigenBuddy readout on selected ranks and score | — | 7 | Reject tie |

The observer elected a two-instruction program after evaluating 720
expressions. With \(z\) the scalar before rounding, \(q\) the rounded
value, \(s\) the local shear column norm, and \(j\) indexing 16
scalar updates, it requested the trace with largest

\[
\max_j\frac{s_j}{\max(10^{-12},\,|0.499956729618134-|z_j-q_j||)}.
\]

The number came from the largest observed discovery residual. The
first instruction orders traces exactly as proximity to a half-cell
does on both panels. The second uses that instruction inside its
denominator. It changed 664 first choices across the two panels,
adding 95 hits and losing 79. Of its 782 hits, 617 were missed by
**both** raw rollback and retraining after rotating the labels.
This is a dependency inside the supplied language. A one-line
analytic alternative using 0.5 and column norm gets exactly the
same pooled count. The two agree on 1,984 of 2,304 first choices.

We provided the telemetry points, corpus, arithmetic and range
operators, ranking objective, stopping rule, verifier, head proposal
and experiment interface. The controller chose the channels,
operands, arithmetic, calibration value, depth and individual replays.
It did not originate the deployment question, invent the instrumentation
API, prove the theorem or improve its weights. The symbols represent a
learned test policy. They do not constitute a self-directed sequence of
new research questions.

## One choice and equal replay allowance

Each column includes all 1,152 bundles in that family, even when all
24 candidate traces agree. For a bundle to count, a replay must witness
an actual discrepancy with two exact local round trips. Each policy committed
its trace indices before any held-out B run.

| Policy | Euler | Analytic |
|---|---:|---:|
| Bundles with any opportunity, exhaustive verifier | 345 | 1,013 |
| Selected program | 257 | 525 |
| First expression only, identical to nearest half-integer | 251 | 515 |
| Best raw channel from training | 30 | 137 |
| Rotated development labels | 25 | 174 |
| Rotate the two rounding columns at deployment | 10 | 87 |
| First trace | 20 | 94 |
| Largest absolute incoming signal | 27 | 177 |
| Exact margin scaled by input norm | 259 | 532 |
| Exact margin scaled by input and conditioning norms | 264 | 522 |
| Exact margin scaled by column norm, also the calibrated expert | 256 | 526 |
| Three choices, scaled by input and conditioning norms | 339 | 861 |

With one choice, the strongest single shared rule uses input norm
and gets 791. Choosing the best comparator separately on each panel
gives 796. The fixed rule with three choices wins both full-budget
comparisons. The per-panel gaps were −82 and −336 against a required
+12. The capability checks passed with 223 and 394 joint rescues,
227 and 388 net hits over raw rollback, and no lossless-control errors.
The two model seeds contributed 128 and 129 hits on Euler, 266 and
259 on analytic. These are exact finite counts for four held-out
initializations. Bundles share models.

A useful upper bound follows immediately. Even perfect selection
in Euler could find only 345 bundles, just six above the fixed rule's
339. The required twelve are impossible once the outcomes are known.
Even if development became free, the current shared one-choice
comparison would still lose by nine. Stop this mechanism.

### What the limits mean for a live system

Use the original weights to finish an outstanding loan, or verify
equivalence before switching generations. In a full-access setting,
check the actual two outputs at the handoff. For a model already on
the FP32 grid, casting to FP32 and loading as FP64 preserves finite
FP32-representable entries. The earlier [Kinetic implementation](kinetic_bank.py)
used that convention. Here we deliberately tested native FP64 models.
A telemetry-only tester can prioritize likely failures. Its silence
cannot certify that a transfer is safe.

The next problem is how to **decide whether another experiment is
needed at all**. The conditional identity gives an exact test for
individual transfers. A controller should be able to discharge cases
from what it already knows and produce conflicting admissible outcomes
when its observations are insufficient. That would change the task
from prioritizing replays to identifying the missing information.
No follow-up training on these panels.

## Cost and custody

- [Plan](INTERCHANGE_TEST.md) frozen at `7b6a375cc`. [Trial ledger](interchange_ledger.json)
  seals the production modules and controller. One trial. Both panels
  retired. No installed models or live vault were changed.
- Every arm gets the same 27,648 original trace records per panel.
  The trained policy spends 2,304 source replays and 1,152 target
  replays. The fixed procedures can spend all 3,456 on targets.
  Development was performed once but charged in full in each panel.
  The judge replayed the full pool only after choices were frozen.
  Its separate 55,296 held-out comparisons, plus the 2,304 development
  comparisons, include repeated execution, checks on both directions
  and a prior-generation control. The comparison matches query allowances with shared telemetry.
  It does not estimate per-arm wall time.
- The [policy](interchange_policy.py) used 2,304 restored EigenBuddy
  speculative rows, one ridge fit, a strict out-of-sample promotion
  test and a deliberately rejected failed-restore submission. The
  retained observer head is generation 5. A matched CAT_CHAT frame
  sent the two-instruction program in 256 bytes, with a second
  256-byte validation frame. The archived model states and their
  priors remain in the V5 bank. These are local software observers.
- The [shared score run](interchange_cost.json) took 17.5165 seconds
  wall and 4.0767 CPU seconds, including imports and proof checking.
  Peak RSS by the larger process or child maximum was 447.508 MiB.
  The bank uses 297,024 bytes. Replay and the independent audit
  are outside that clock. Single-threaded numerical libraries keep
  the four-wide reductions reproducible. Hardware dependency none.
- [Read-only replay](interchange_run.py) checked the generation
  history, program, all decisions and result bytes. The second check
  loaded the archived states directly, used precomputed operators and
  NumPy integer tape updates, and verified the sends, returns, foreign
  undo, selected indices and all scores. No first rounding split
  disappeared by the final output on these inputs. This last
  observation is empirical.

From this directory run

```bash
bash interchange.sh replay
bash audit_interchange.sh
```

The Catalytic Scientist moonshot remains active.
