# Sorrel · the failure can choose the next experiment

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error sorrel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim

Research-Gate: diagnostic analysis of compass-counterfactual/081. STOP_LOCAL_TUNING.

[Protocol](SORREL_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/081.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/081.result.json) · [Program](sorrel.holo) · [Calls](sorrel_calls.jsonl) · [Native alternatives](sorrel_test.json) · [Scores](sorrel_pairs.json) · [Independent checks](sorrel_proof.py)

**Eight of 64 installations met the three-link causal test and reached 80% of the best possible steering margin.** The strongest simple method did this on 32 installations with the same six live rounds. It also beat the learned program on 61 of the 64 individual margins. These results retire the present induction method. The observations do support a specific form of recursive access. In a successful chain an earlier answer supplied a new editable direction, the experiment in that direction changed the next question, and repeating the previous edits could not have achieved the goal.

## What the controller learned

A single edit to the input of a cached key should raise attention to it across eight code-token queries and four heads. Score each unit-budget edit by its **weakest** change in log attention odds against an unchanged competing key, divided by the best full-information margin. We used isolated [concat](../../../../EIGEN_HOLO/eigen_buddy/core/attention.py) and [V2](../../../../EIGEN_HOLO/eigen_buddy/core/attention_v2.py) projections at initialization. The study measures score control. It says nothing about language quality, persistent training of the model, or QEMU hardware.

The [port](sorrel_port.py) exposes a pull, which returns the edit gradient of a weighted sum of scores, and a push, which measures those scores for a proposed edit. Only combinations of returned edit vectors are executable. These restrictions model a controller without access to a coordinate basis. The gradient channel is more powerful than forward-only training. The full operator is hidden at transfer.

The [learner](sorrel.py) trained on two smaller operators with 16 constraints, then faced 32. It searched 672 one-instruction extensions in four greedy choices. Let N divide by RMS with a floor, y denote the latest response, s the best score vector so far, and p the dual weights that emphasize hard constraints. Its learned instructions were

    a = N(p) − N(y)
    a = tanh(N(a) − N(s))
    a = tanh(N(a) + N(p))
    a = N(a) − N(s)

The next pull uses the new part of a outside the earlier pull span. The new part of its answer outside the earlier edit span becomes the next push. I supplied the port, the two orthogonalizations, the convex solver producing s and p, the grammar, greedy search, task, evaluation and reflection tests. The Compass selected the program and generated its coefficients and questions during transfer. The program remained fixed. Rebuilding from the two acquired development matrices reproduces all four instructions. Deleting a stored copy while retaining that evidence removes no information.

Development mean progressed from 74.63% through 76.27%, 82.50%, 88.50% and 88.54%. That gain largely disappeared on transfer. The untrained starting rule, which reuses the last response, split the individual comparisons 32–32 with the learned rule.

| Method | Concat mean | V2 mean | ≥80% and ≥3 consecutive links, concat / V2 |
|---|---:|---:|---:|
| Learned, six rounds | 66.72% | 63.88% | 2 / 6 |
| Starting rule, six | 68.14% | 63.63% | 0 / 0 |
| Restricted dual alone, six | 54.11% | 53.49% | 0 / 0 |
| Regularized Gram estimate, six | 78.02% | 75.78% | 13 / 19 |
| Regularized Gram estimate, seven | 86.08% | 82.68% | 27 / 22 |

The gate required eight qualifying installations **in each bank**, a 0.02 absolute advantage over the strongest complete alternative and zero cyclic sham hits. Only the sham criterion passed in both. Counting consecutive links alone, 53 of 64 live runs had three or more, including seven with five. Some made many useful changes while staying far below the requested margin. The dual-only arm had at least three links in 60 installations and zero hits. **Counting links alone would reward the wrong strategy.**

The best competitor approximates how all 32 scores move together, including the part that has never been measured. With Y the measured responses on orthonormal edits and P the projector outside earlier pull directions, it estimates the score Gram matrix as YYᵀ + cP. Here c is one quarter of the mean squared raw pull response length. It asks for the probability mixture minimizing predicted squared response. This competitor won both banks at six and seven rounds. It is a useful analytic explanation of the missing information. The test did not isolate a unique cause of the training failure.

## An access result independent of training

Write the response as A. After k pulls the realizable edit space is the column span of X, the orthonormalized answers. Let Y=AX. The best margin is

    max over unit-ball u of min_i (Yu)_i = min over simplex p of ||Yᵀp||.

Any such p gives an upper bound by averaging the inequalities and applying Cauchy–Schwarz. For the reverse direction, project zero onto the convex hull of the rows of Y. If it lands at zero, use zero. Otherwise its unit direction has inner product at least the distance with every row, by the nearest-point condition. On the full maps the recorded primal and dual agreed within 1.5 × 10⁻¹³ relative.

Two different reflections answer two different questions.

1. **Was an extra direction required?** Set B=A(2XXᵀ−I). Every previous push lies in X and every previous pull answer lies in X, so every old response agrees. The full optima are equal by orthogonality. The average of A and B applied to any command is AXXᵀ applied to it. If the old dual bound is below 80%, even a controller with free coordinates cannot meet that threshold on both using the same command. For a qualifying link the new pull also differs and the measured margin improves by over 0.001 of full.
2. **Did the previous outcome affect which experiment came next?** Reflect the output about the span of the pulls so far and all push results before the latest one. Every earlier reading including the latest pull agrees. Substitute the changed last push reply and rerun the question selector. Count only a sine separation above 0.05 between the two proposed lines.

The [audit](audit_sorrel.py) installed both countermodels by changing actual K weights while leaving queries fixed. For a head with invertible complex query matrix Q, the real response [L R] requires solving conj(Q) K = (L − iR)/scale. Original weights were restored and hashed after each use. Numerical matches to the older evidence were required within 10⁻⁸ relative. The largest live discrepancy was below 1.7 × 10⁻¹⁴. The alternative weights need not follow the initialization distribution. No countermodel establishes that a different strategy must ask the same question.

## The registered reflection has a blind spot

The starting rule had zero registered links. Its next question is the new component of the last response orthogonal to the earlier pulls. Write V for that pull span. Every still earlier response is already in V by construction. The registered output reflection fixes V and negates the new component. Both queries span **exactly the same line**. Its sine distance is zero by algebra.

An equally admissible output transformation can fix V and send that component to a perpendicular direction in its complement. For unit orthogonal e and f use I−(e−f)(e−f)ᵀ. The [checker](sorrel_proof.py) verifies this linear-algebra counterexample for every one of the 384 transitions in the original seven-round starting-rule traces. No new native cases were opened, and the gate counts remain unchanged. A single reflection can certify a positive example. A negative result cannot establish that the question was independent of the reply.

## A stronger separation from fixed experiments

This is a **post-run theorem** for a specified class of operators, independent of the initialization banks and the learned controller. It illustrates how to ask whether feedback is essential even if every fixed competitor is replaced at once.

For d scores let e be an unknown coordinate vector. Let a satisfy aᵀ1=1 and aᵀe=||a||²=r<1. Allow any real response A with

    G = AAᵀ = (I−e aᵀ)(I−a eᵀ).

Such maps exist by appending zero columns to I−e aᵀ, with any input rotation. They can be realized with the same complex key interface whenever the per-head query matrices are invertible. The first factor has inverse I+e aᵀ/(1−r). Thus A has full row rank, and a positive simultaneous margin is possible.

**Failure of every fixed list of at most d−2 pulls.** Take the span V of the list and the all-ones vector. It is proper. Choose a coordinate e outside V, and set a to its projection onto V. This satisfies all three conditions. For every available v, aᵀv=eᵀv. Hence eᵀGv=0. The e score is zero for every command made from the returned vectors, even with unrestricted later pushes and nonlinear coefficient selection. At d=32 this defeats any deterministic list of 30 pulls on at least one member of the same class. The hard member may depend on the list.

**Three adaptive calls suffice throughout the class.** Pull ones and push its answer, normalizing and undoing scale if needed. The result is

    y = G1 = 1−a+(r−1)e.

The sole zero identifies e because all other entries have |a_j|<1. Summing y gives d−2+r, hence r and then a are known. Form G, minimize pᵀGp on the simplex, and pull that p. Its normalized answer attains the optimum by the convex-hull argument. The failed first edit supplies the information needed to design a second pull that corrects it.

The family promise is essential. For unrestricted operators any positive semidefinite perturbation killing ones preserves y and can alter G. A free coordinate actuator also breaks the fixed-span argument. The construction concerns deterministic worst-case access with exact arithmetic. It does not give a distributional lower bound for randomized strategies, prove minimality of three calls, or show that the Compass discovered this law.

## Reproduction and costs

Use the REPRO command above for evidence counts, the line counterexample and [nine locked Lean statements](Sorrel.lean). FormalGen rejected a changed coefficient and the kernel verified the scalar adjoint, reflection, convex mixing, obstruction, old-response preservation, erasure, reconstruction, unique zero and inverse identities over rationals. The vector-space existence argument, optimization and neural measurements remain separate.

For full verification use the same environment with `audit_sorrel.py check`. The two development matrices cost 32 pulls total, charged to each bank. Live transfer used 384 calls per bank, for 416 charged. Six-round controls used 384 and seven-round or pull-only controls 448. All competitors ran independently, with each six-round result taken from that arm's seven-round prefix. Audit and grading used an additional 79,172 and 77,132 native calls respectively across arms. The controls and audit cost are separate from deployment. The [journal](sorrel_calls.jsonl) stores the per-case compressed decisions and all returned vectors. Its contents were frozen before grading. Replay reconstructed development, decisions, numerical checks and outcomes byte for byte. Induction took 12.07 CPU seconds, transfer and grading 77.84, and independent replay 86.83. The timer starts after imports. These timings do not estimate production savings.

The single induction, transfer and replay are finished. Keep the negative result. A better test must distinguish the necessity of adaptive measurement from the convenience of a particular controller, and the discovery of a new update law from repeated execution of a learned one.
