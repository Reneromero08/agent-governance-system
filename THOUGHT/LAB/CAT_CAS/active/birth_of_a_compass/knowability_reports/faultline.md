# Catalytic Scientist XVII · A one-tick regression with identical trainable weights

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash faultline.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes

Research-Gate: diagnostic negative result for compass-counterfactual/101. STOP_LOCAL_TUNING.

**The Compass used a rule learned on changing inputs to isolate single changes in model state.** It produced 141 verified regression examples across two previously unseen model families. A simple delayed bisection produced 167 with the same terminal budget. Shuffling the practice outcomes gave exactly the same second program and live actions. Both competitive and causal criteria failed.

[Protocol](FAULTLINE_TEST.md) and [registration](../../../../_research/gates/compass-counterfactual/101.plan.json) committed as `db32e4c75` before implementation · [Result](../../../../_research/gates/compass-counterfactual/101.result.json) · [Gate measurements](faultline_gate.json) · [Cold V5 archive](faultline.holo) · [Source pins](faultline_ledger.json) · [Practice](faultline_training.json) · [Every request](faultline_records.json) · [Independent audit](faultline_audit.json)

## Replay the most informative case

From this directory run `bash audit_faultline.sh witness`. The [small replay](faultline_witness.py) reads the bank directly. It uses **analytic sender 266101, job 12**, zero-based. The two input endpoints passed their cross-build checks. The original and the promoted copy both undid their own computations exactly. The learner chose a point only 2,638,880 / 2³⁰ of the way along the input segment. At that point the full FP32 export changed coordinate 4 from 255 to 256 Q16 ticks.

The controller searched the 157 changed scalar entries in state order. The successive prefix lengths it asked about were 78, 39, 19, 9, 4, 2 and 1. It isolated the **very first entry**. No earlier edits are needed in this case.

| Check | Original | Only the first entry rounded |
|---|---:|---:|
| `cayley_q[0,0]` | −0.5240703840620704 | −0.5240703821182251 |
| Trainable parameters changed | 0 | 0 |
| Second shear, column 4, before rounding | 689.499999880832 | 689.5000002657896 |
| Integer update | 689 | 690 |
| Terminal coordinate 4 | 255 | 256 |

The single edit reproduced the **entire** deployed answer. Reverting it on that copy restored the original. The test used 39 paid observations, including the four corner checks. The post-run inspection locates the rounding event. The Compass only saw terminal vectors when it chose the experiment.

In [EigenBuddy V4](../../../../EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py), `cayley_q` is a deterministic orthogonal basis held in a registered buffer. It participates in matrix conjugation. [CatOS V5 promotion](../neon_compass_aids/catos/v4/python/holo_drive_v5_bridge.py) casts the full state dictionary to FP32, buffers included. This one case disproves the sufficiency of matching trainable tensors and checking local reversibility to guarantee identical forward behavior. The earlier [canonical reconstruction](replant_lab.py) intentionally recreated deterministic buffers before copying parameters. That distinction matters when interpreting its contract.

Of 73 learned analytic witnesses, 36 involved a buffer entry, representing 21 distinct sender and buffer-coordinate pairs. The other 37 involved trainable state. Across both families there were 108 distinct sender and scalar pairs in 141 cases. Selection favored observable differences along a particular path. These counts do not estimate ordinary failure rates, attribute all risk to buffers, or prove that rounding a given scalar in isolation generally causes the discrepancy. The ordinal-zero example avoids that last ambiguity.

## What the machine learned

I provided the two axes, a midpoint operation, a way to compare the other build, a 62-program language for choosing a child interval, a timing language and a goal. When two builds disagree at an input the supplied controller opens the path of partial exports. I designed that transition. The Compass selected the observations and the rule it reused on that second axis. A terminal service kept coefficients, intermediate traces and direct comparisons of state values out of the search interface.

The first two contradictions both arose in the first ordinary practice job.

| Current rule | What failed | Surviving programs | First survivor |
|---|---|---:|---|
| Always left | Left and midpoint matched, right differed | 31 / 62 | Always right |
| Always right | Midpoint and right matched, left differed | 12 / 62 | Compare sums |

The interpreter preserved those failures, enumerated consistent tests and took the first. It did not derive a unique solution. The chosen program, opcode 27, says to **keep the right half if the left and middle outputs have equal sums, otherwise keep the left half**. In practice it encountered eight full-build disagreements at depths 23, 27, 24, 24, 29, 28, 23 and 28. Four reached the adjacent-entry certificate within the 64-call job limit. These outcomes supplied the second compilation.

For a candidate first check t and a recorded hit d the supplied penalty was d−t for t ≤ d, otherwise 8 for losing support beyond the observed path. Depth 23 minimized the observed penalty at 22, tied with four other programs. The constant was first in the enumeration. The chosen program skips 22 peer probes then checks every new midpoint. This did materially change the cost of finding examples. Reassigning the depths cyclically preserved the winner, as did restricting the language to constants. The learned, shuffled and constant-only arms issued identical requests on every attempted job. **No evidence that the timing policy used a relationship between the observed inputs and the appropriate depth.**

### A guarantee for the learned rule and its limit

Let C be the sum of an endpoint's integer output coordinates. Suppose C(l) differs from C(r). At midpoint m the rule keeps [l,m] if C(l) differs from C(m). Otherwise C(m) differs from C(r), and it keeps [m,r]. Each step preserves this particular contrast. Interval length shrinks until the selected endpoints are adjacent. No monotonicity is needed. This argument makes no reference to whether the varied coordinate is an input or a checkpoint. **That is what transfers.**

The [preflight Lean proof](Faultline.lean) covers finite paths and the elementary contraction facts. A separate [post-trial proof](FaultlineContrast.lean) verifies preservation under an arbitrary measurement with unequal endpoint values. It also checks a counterexample. If the three vectors are (0,1), (1,0), (1,0), the rule keeps two identical vectors. Even the first practice triple had sums 6,544, 6,544 and 6,544. Its changes canceled. The rule happened to keep the varying half there. It received no evidence against its orientation from that example.

On the actual learned trajectories all 146 horizontal starts and all 141 opened vertical intervals had different endpoint sums. Every opened vertical interval produced the exact original and deployed answers on its two adjacent states. The horizontal guarantee only preserves an input transition. It cannot guarantee that the two models disagree there. The proofs say nothing about the frequency of such changes in new families. FormalGen checked both Lean files. The finite neural computations were checked by replay.

## Capability and advantage

The scored queue contained 96 jobs per family across four fresh native V4 blocks. Some controllers spent their budget before reaching the end. The learned arm attempted 72 Euler jobs and 74 analytic jobs, including two final partially funded jobs. It reached three Euler senders and all four analytic senders. **No learned certificate came from a failing initial endpoint.**

| Completed regressions at 3,456 terminal evaluations per family | Euler | Analytic |
|---|---:|---:|
| Learned reducer and schedule | 68 | 73 |
| Learned reducer, immediate checks | 27 | 41 |
| Shuffled timing feedback | 68 | 73 |
| Constant-only fitted delay | 68 | 73 |
| Remove learned reducer | 0 | 0 |
| Restore both starting choices | 0 | 0 |
| Cold online induction, immediate checks | 32 | 46 |
| Full-vector bisection, immediate | 35 | 46 |
| Full-vector, start at 12 | 65 | 69 |
| Full-vector, start at 16 | 71 | 75 |
| Full-vector, start at 20 | 76 | 82 |
| **Full-vector, start at 24** | **80** | **87** |
| Full-vector, start at 30 | 76 | 80 |
| Scale-based delay | 72 | 77 |
| Right-first, start at 16 | 71 | 72 |
| Random interior points | 0 | 1 |

The registered dependence count was **68 Euler and 71 analytic**, zero reverse successes. Those jobs started with passing corners, used the transferred reducer on both axes, and failed under the always-left removal on the same attempted job. The other two analytic successes came after removal had already exhausted its queue. The knockout disables the reducer on both axes. It never found an opening, so it cannot establish an independent need for the learned vertical rule. The preregistered floor of 12 was met. The required leads of four over the best alternative and three over every causal control were missed.

As a cost diagnostic only, stop reading the fixed-depth-24 logs at 2,956 paid calls, the live budget remaining after the learner's practice. That prefix already contains 68 and 75 certificates. Giving both policies the same live allowance shrinks the gap to zero and two. This comparison adds no new cases or controller.

## What to carry forward

Keep the verified regression and the contrast-preservation argument. Stop tuning this timing language. The scientific question is which **observations can be discarded without collapsing a consequential difference**. A missed rounding boundary and an equal sum are two different ways for an observer to miss a change. The learner itself has not yet proposed or certified the condition that makes its own compression sufficient.

The [Primon handoff](../../../../_refactor/handoffs/PRIMONSWARM-20261226064112.md) constructs a common reply that defeats cheaper schedules. [KBQA](../../../../_refactor/handoffs/KBQA-20261226064612.md) separately observes a response that changes measurement priority. The distinction applies here. Feedback selects the branch, yet the time to start checking stayed fixed. A meaningful future test would let the controller identify aliases of its own observation and propose the missing distinction before any new timing study.

## Audit, cost and scope

- The two programs and two controls used 68 bytes of compact content padded to 1,024 raw bytes, transmitted in eight CAT_CHAT frames of 256 bytes. Each byte loan was restored. Damaged frames were rejected. The program interpreter was shared across observers. The [archive](faultline.holo) occupies 826,816 bytes. Practice and live JSON records total 4,080,385 bytes.
- Each trained method was charged all 500 teaching observations on each panel. All 16 arms spent 3,456 calls per panel. The 110,592 logical charges include repeated practice debits. Physical reuse required 31,729 distinct live observations, 500 teaching observations and 336 separate lossless control observations. Each observation includes a same-build inverse. Initial export checks and archive work were separate overhead. No unchanged control produced a regression.
- [Host receipt](faultline_cost.json) records 41.245 s wall, 32.904 s CPU, 447.51 MiB peak reported RSS through the main checks. These cover the shared CPU trial, including initialization, promotion and storage. Independent audit and playback are additional work. Equal evaluation budgets do not establish equal wall cost.
- `bash faultline.sh replay` regenerates policy decisions from saved captures and checks exact records without drawing new weights. `bash audit_faultline.sh` reconstructs checkpoints independently from their originals, replays all stored terminal observations using integer additions and NumPy rounding with the native matrix generator, and verifies program receipts, costs and each adjacent intervention. The full audit also runs the single-buffer replay. These checks cover the specified local software, known inputs, fixed interpolation grid and precision path. They do not establish a production incident, optimizer benefit or general autonomous discovery.
