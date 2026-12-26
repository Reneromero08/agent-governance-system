# Catalytic Scientist IX · What a failed experiment can teach

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash backcast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim

Research-Gate: diagnostic negative result for compass-counterfactual/093. STOP_LOCAL_TUNING.

**The Compass learned a repair from its own failed tests. It had no competitive advantage.** The controller generated 27 labeled problems, elected a reflection and used the resulting success table to learn where to apply it. Another 26 problems determined whether to change its weights. With the policy frozen, it returned 817 of 1,946 initially wrong tapes across eight new senders. The strongest simple repair returned 1,098, including every one the learner recovered. The practice cost adds another 49 to the deficit. Every released tape matched the judge's original.

The important limitation is visible in one row. At capture **187093, row 1**, the real trajectory had a single +1 tick discrepancy at shear 9, coordinate 3. The first proposed return also had a single discrepancy, −1 at shear 6, coordinate 11. The learner picked shear 6. It had located an actual error in its experiment. The original problem had a different error. Even an oracle choosing among all 20 locations for the same operation would have failed. Indices start at zero.

## What was available

[092](redial.md) found that an answer can uniquely match the wrong sender in a finite catalogue. Here the sender checks a proposed return directly. A is the original EigenBuddy V4 forward map at fixed public conditioning. C is the recipient's canonical map with the FP32 trainable weights from CatOS V5 lifted to doubles and native deterministic buffers. The models are untrained, independent, archived CPU software captures. The task is a restricted handoff with a callable forward service. If the original generation is available, use it. The judge recovered all 9,216 originals with its privileged inverse. [Neon's prevention work](../../../../_refactor/handoffs/NEON-20261226041500.md) is relevant when both versions remain available.

For an unknown borrowed tape \(w\), the recipient gets \(X=A(w)\), tries \(z=C^{-1}(X)\) and observes \(Y=A(z)\). Release only on exact equality with \(X\). The [Lean certificate](Backcast.lean) uses injectivity via a left inverse. The empirical audit separately checks this premise on the observed returns, including all negative controls.

On a miss, \(z\) is now an exact answer to a different question, how to invert \(Y\). During practice the second call is \(p=C^{-1}(Y)\), with reply \(V=A(p)\). This gives the learner the triple \((Y,V,z)\) without showing it \(w\). With \(T=C^{-1}A\), that teaching call repairs the original only if \(T^2z=z\). None of the 53 rejected practice cases did. Fixed competitors could spend the same call directly on repair.

## What the controller supplied

I gave the controller the teaching protocol, the two local trajectories, the integer grammar of at most three signed terms, feature reductions, the scoring procedure, the ridge fit and the evidence threshold. I also provided the analytic baselines separately. The controller chose the expression, produced new boundary labels from exact matches with its known practice inputs, ranked the features and decided on deployment. The practice protocol itself was engineered. This is a bounded example of learning from self-generated labels. The autonomous invention of that protocol remains open.

* Of 25 coefficient pairs, **\(2P-Q\)** reached the known practice answer somewhere on 26/27 rows, with 218 matching cells. Here \(P,Q\) are the desired and observed endpoints rewound to the same cut under C. The one-term grammar and one-row rotation of the supervision trajectories each found zero matches. Both defaulted to zero.
* The elected feature was the maximum absolute pre-round minus rounded residual over the updated half. That residual came from [089](interchange.md) through the [090 packet](recoup.holo). The feature hit 25/27 training rows. Without the inherited features the expression was the same, while the location rule changed. Inheritance gained 62 repairs on Euler and lost 93 on analytic. The fixed signed rule additionally uses the coordinates that changed and the direction of the change.
* The three selected ranks drove a real reversible EigenBuddy V4 readout. It scored 15 against the single feature's 24 on the 26 selection rows, 25 of which had a correct location. V5 rejected the update. No variant promoted a neural change. Each variant restored all 848 speculative states and verified its original weights. The deployed learner ran the symbolic rule. Its rollback is identical.
* The [frozen decision](backcast_choice.json) preceded target capture. Each receiver reconstructed its policy from a 256-byte CAT_CHAT packet cold-read from [the V5 bank](backcast.holo). The sender challenges used separate 256-byte packets. All target outcomes were judged after proposal.

## What transferred

The two ordinary practice models had 512 tapes each at half-width 4 and four steps. Each target column contains four models, each with 1,024 tapes and five steps. The [plan](BACKCAST_TEST.md) and [thresholds](../../../../_research/gates/compass-counterfactual/093.plan.json) were committed at `4f1da7d9c` before implementation. No reranking or new trials followed the result.

| Registered quantity | Euler, half-width 5 | Analytic 2×2, half-width 6 |
|---|---:|---:|
| First returns correct / 4,096 | 3,754 | 2,492 |
| Initial misses | 342 | 1,604 |
| Learned second repairs | 291 | 526 |
| Certified coverage after both attempts | 4,045 | 3,018 |
| Abstentions | 51 | 1,078 |
| One term / rotated labels | 0 / 0 | 0 / 0 |
| End cut / cold features | 82 / 229 | 57 / 619 |
| Raw step / input reflection / output reflection | 56 / 85 / 82 | 2 / 65 / 57 |
| First / last consistent cut / vote | 217 / 207 / 178 | 621 / 580 / 439 |
| Nearest / scaled / signed | 312 / 312 / **313** | 781 / 784 / **785** |
| All cuts with hindsight, diagnostic only | 315 | 791 |
| Minimum causal gain, required 8 | +209 | +469 |
| Repairs including practice, learner vs signed | 291 vs 362 | 526 vs 834 |
| Net margin, required +8 | **−71** | **−308** |

Both panels passed the specified capability checks. The [strict gate](backcast_gate.json) stopped both on external effect. Even allowing perfect cut selection at test time, the upper margins with the actual practice cost are \(315-362=-47\) and \(791-834=-43\). Even *free* practice would leave just +2 and +6, below the required +8 each. More work on selecting a single location cannot meet this gate with the elected operator on these cases.

A success makes the rule tangible. In Euler 183093, row 50, shear 9, coordinate 2, the two local readings were −388970 and −388969 ticks. The proposed state at that coordinate was \(2(-388970)-(-388969)=-388971\). Unwinding the prefix changed the proposed input from −400465 to −400466 there. The source reproduced the full endpoint.

## The invariant exposed by the loss

The following identities were derived after scoring. They explain the ceiling and add no credit to the learner. Write \(C=S_j F_j\) for the canonical suffix after a cut and the prefix through it. Set

\[
B_j=S_j^{-1}A,\quad D_j(t)=B_j(t)-F_j(t).
\]

At that cut \(P=F_j(z)=B_j(w)\), \(Q=B_j(z)=F_j(p)\). The reflected proposal \(r\) satisfies \(F_j(r)=2P-Q\). Rearranging yields an exact **observable** residual

\[
\boxed{ B_j(r)-P=D_j(r)-D_j(z) }.
\]

Thus the second test succeeds exactly when the discrepancy stays the same under the intervention. A rejected second reply measures its change. The equivalent judge-side condition is that the first trajectory is a midpoint at some cut,

\[
F_j(w)+F_j(p)=2F_j(z).
\]

This is a test for the reach of this particular operation. The judge can check it without enumerating any proposed repairs. The receiver lacks \(w\) and cannot consult this oracle. [FormalGen and Lean](BackcastMidpoint.lean) checked the algebra for integer vectors under the stated prefix and observation hypotheses. [The independent audit](audit_backcast.py) reconstructed the paths with integer ticks and checked the observable residual at every learned transfer attempt.

| Post-score path diagnosis | Euler | Analytic |
|---|---:|---:|
| Same single discrepancy on the true and first proposed paths | 313 | 778 |
| Any midpoint, including more general paths | 315 | 791 |
| No midpoint, single discrepancy on the true path | 19 | 442 |
| No midpoint, multiple discrepancies on the true path | 8 | 371 |

A local discrepancy compares the A update with the C update evaluated **at the same incoming A state**. This avoids counting a propagated difference many times. All 1,091 shared single discrepancies admitted a repair. Of the 840 unreachable rows, **461 had just one discrepancy on the true path**. Counting original faults alone misses the change induced by the experiment. The fitted rule and the signed baseline together leave the same 840 rows beyond this operation plus eight more where better placement was possible.

The next research question is whether a controller can turn a rejected repair into a new test of how its intervention changes the discrepancy, while still trying to solve the original problem. Successful repairs already label the real task. Rejections supply a measured change and eliminate a proposed answer. They do not uniquely reveal a replacement. Require a new mechanism and fresh families before testing. No more local ranking sweeps.

## Cost, controls and reproduction

Each method was charged the entire 1,024-tape practice phase per family. At most two sender calls per tape, with the second allowed only on rejection. Per arm including practice, Euler used 5,515 rows, 1,411,840 question bytes and 423,968 reply bytes. Analytic used 6,777 rows, 1,734,912 question bytes and 616,128 reply bytes. Learned policies add 256 bytes each. Fixed recipes are preinstalled. Per target miss a symbolic selector evaluates 20 locations and unwinds one chosen prefix. The harness also materializes all 20 reflected proposals for the fixed comparators and hindsight, sharing calls and computations where identical. The judge separately handles initial generation, lossless inverse checks, one-tick edits, archive verification and replay. No judge answers enter the election.

The shared [score run](backcast_cost.json) took 8.14 seconds wall, 5.80 CPU seconds and 447.51 MiB peak RSS. Both arms receive the full harness wall and peak cost conservatively. The archive occupies 534,208 bytes. The [receipts](backcast_records.json) occupy 2,028,545 bytes. One scored draw, followed by deterministic replay and a separate verifier. The verifier reads native shear matrices but implements the tick arithmetic independently. Its first version compared raw FP32 storage with the FP64 mounted fingerprint. Comparing at the mounted dtype resolved that checker error without changing any trial artifact.

The audit confirmed 38,936 physically evaluated proposal rows after sharing, including 16,000 accepted across the pooled comparisons. These counts include repeated alternatives and do not measure independent discoveries. Zero false acceptances, zero successful one-tick edits of 9,216 valid returns, zero rollback or channel discrepancies. All results are exact counts for these captures. No confidence claim for a larger population, trained models or hardware.

From this directory, `bash backcast.sh replay` checks the [source ledger](backcast_ledger.json), policy, bank and receipts. Then `bash audit_backcast.sh` checks archived questions, native coefficient paths, both gate totals and the post-score identities. The independent audit makes no new requests of a live sender.
