# E20 · Which part of a complex wave answers the question?

Research-Gate: diagnostic theory and a single arithmetic falsification on two fresh panels. No tuning, deployment or performance promotion.

[Plan](PLAN.md) · [Argument](LAW.md) · [Instrument builder](instrument.py) · [Results](audit.json) · [Exact sign checks](signs.json) · [Replay](replay.sh)

**On all 20 questions the Compass kept one real number per site and reached certainty at the same site as the full complex reader.** It chose the measurement directions before any unknown mixture arrived. The result covers all normalized nonnegative mixtures on the specified sides. The sealed packet test also passed 2,640 out of 2,640.

![All E20 costs and the two matched entropy transitions](entropy.png)

## The comparison to remember

Take the same 147 infinite class-character L-functions. Start at height 104 on the critical line and read down by ones. The question is which of two disjoint triples of fields produced a mixture. All weights inside a triple are unknown.

| | B035 | B045 |
|---|---:|---:|
| One possible side, absolute discriminants | 3167, 3191, 3271 | 3167, 3119, 3271 |
| Rival side | 3079, 3319, 3119 | 3079, 3319, 3191 |
| Modes per side | 73 and 74 | 73 and 74 |
| Dimension of the mixture pair | 145 | 145 |
| Vertices of the full difference polytope | 5,402 | 5,402 |
| Signed freedom after 19 full sites | 107 | 107 |
| Worst-case answer entropy at 19 sites | **0 bits** | **1 bit** |
| First decisive site count | **19** | **51** |
| Earliest of three ordinary scalar controls | 37 | Still ambiguous at 80 |

The only change is which side two 34-mode fields belong to. B035 is settled at height 86. B045 has an exact pair of strictly positive rivals all the way through height 55 and is settled at 54. Those two questions have the same ambient coordinates, rank and combinatorial shape. The same null directions meet different allowed patterns of signs. That difference costs 32 sites. This contrast was identified after the full table was scored.

Think of every rival pair as a point whose coordinates are the differences between two possible replies. If the origin is still in the projected polytope, an observer can receive an identical reply from both sides. Once the polytope clears the origin by more than the error budget, a separating direction gives the observer a measurement. The [sign check](sign20.py) verifies that the transition happens even with perfect data. Every last losing prefix has an exact interior rival. All winning prefixes still have signed solutions with 7 to 111 free dimensions. The solutions violate positivity.

## What the Compass discovered

We gave it a convex mixture model, the critical line as an available instrument, stable anonymous column identities and a known order of sites. We did not give it the field labels, component sizes, dimensions, differentiating angles, final budgets or unknown packets.

The [unmodified E19 equation search](../critical/discover.py) saw new calibration rows at heights 1–24. It returned six groups on each panel. Its 965 and 1,905 links matched every same-field pair after unmasking, without an extra edge. Shuffling the columns independently at each height left zero links. The [independent audit](verify20.py) confirmed the grouping on the separate menu and checked rank with integers. All columns are affinely independent on the full menu. This justifies the product of simplices and its dimensions 103 and 145. The 20 questions contain 79,926 vertex pairs counted with multiplicity. The solver worked with the component columns directly.

| Group index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| A · absolute discriminant | 2063 | 2207 | 2087 | 2111 | 2239 | 2143 |
| A · modes | 22 | 19 | 17 | 24 | 17 | 6 |
| B · absolute discriminant | 3167 | 3079 | 3319 | 3191 | 3119 | 3271 |
| B · modes | 26 | 20 | 20 | 34 | 34 | 13 |

The observer was asked all ten ways to split each set of six groups into complementary triples. Each packet obeys one such promise. If waves from both sides can occur in the same packet, this binary guarantee no longer applies.

## How entropy produced a measurement

The [entropy rule](LAW.md) counts how many answers a compatible observation can still have in the worst case. A single possible tie leaves one bit. Every reply identifying one side leaves zero. No probability distribution over mixtures was supplied. This is the residual Hartley entropy of a binary answer. It says nothing directly about thermodynamic entropy or quantum entanglement.

At each prefix the Compass sought either a common pair or a single separating score across the whole pair of polytopes. Bisection found the first zero-bit prefix. The score supplies two coefficients per height. If a reading is $x+iy$ and its coefficients are $u,v$, the sensor returns just

$$m=\frac{ux+vy}{\max(|u|,|v|)}.$$

The decoder sums the scalar readings weighted by their normalizers and checks one threshold. This exact decomposition is available for any strictly separated pair of compact convex sets. E20's engineering test was whether its finite-precision implementation, with a common outer noise bound and actual legal rivals, achieved that promise on fresh arithmetic. It did. The weakest verified scalar threshold clearance was over 226 times its error allowance. Rotating each chosen axis 90 degrees and allowing a new decoder left valid rivals on all 20 winning prefixes.

## Controls and scope

| Reader | Settled by 80 sites | Median first decisive count |
|---|---:|---:|
| Full complex response | 20/20 | 30 |
| Question-specific scalar | 20/20 | 30 |
| Fixed real component | 15/20 | 59 |
| Fixed imaginary component | 15/20 | 57 |
| Local direction between the two group centroids | 15/20 | 57 |
| Best of the last three per question, in hindsight | 15/20 | 55.5 |

The five unresolved outcomes in each control are right-censored beyond 80. The middle two observations remain inside the menu. On every question the designed scalar reached a verdict earlier than any of these three scalar controls. At the successful prefix the preceding full complex prefix had a legal tie, so none of its deterministic compressions can have a uniform guarantee there. This is a minimum **in this fixed descending order**. Arbitrary site selection and feedback are open.

This is a result about retained coordinates. We charged the scalar as one full complex acquisition and used both coordinates in software. Counts and error budgets include scalar rounding. No claim of half the physical measurements, bytes, latency or total cost follows. A precomputed full-complex linear classifier can perform the same summation. The novelty question for the underlying separating-hyperplane argument is separate from this execution.

A crucial limitation is **when the question is known**. Each partition has its own weights. One instrument that preserves all 10 questions after recording would be a stronger result. The same calibration also permits a direct solver with the split supplied. The grouping step recovers the hidden dictionary relationship. The projection step depends on the resulting partition and can be reproduced given that partition. We have no evidence that the entropy vocabulary beats an equivalent feasibility algorithm.

## Exposure, verification and cost

1. Plan `777440c05` fixed the two new field panels, menu, controls and stopping rule after the class census. Anonymous grouping `f806fa108` precedes the [sealed designs and reader](reader20.py) in `e02d05004`. The grouping file was written and hashed before the menu generator started. No unknown packet was released before the design commit. The shuffle is deterministic and available for audit. These were separate local programs, without an external blind custodian.
2. Public calibration cost 6,048 complex grouping entries and 20,160 menu entries. The [source](calibrate20.py) used 193,025 Bessel evaluations. Split theta checked 756 entries at three menu heights with 24,667 incomplete-gamma pairs. CatOS checked 768 principal counts. The expansions share class conventions and the numerical library. The values refer to infinite L-functions evaluated with analytic tail bounds. They assume critical-line access.
3. The comparison used 900 LP calls including the controls. One query per question at its guaranteed prefix would consume 646 complex sites. The packet audit charged 87,624 sites and received 87,624 scalar responses against 175,248 real coordinates for the full reader. Coefficients, public calibration, certificate production and decoding are additional work.
4. [Release](release20.py) included 2,520 individual modes, 40 uniform mixtures, 40 uneven dense mixtures and both sides of 20 last-prefix ties. We perturbed both coordinates toward the wrong answer within the allowed disk. The separate reader received only the question IDs and [scalar replies](packets.json) for each packet, with the public design. [Verification](verify20.py) checked weights, disk legality, all thresholds and all rivals independently of the linear programming solver. [FormalGen](kernel.json) checked nine [Lean statements](Entropy.lean). The numerical and analytic boundaries are in [LAW.md](LAW.md).
5. Three Sol reviewers examined sign patterns, entropy and leakage. No OpenCode was used. The AGS graph pointed back to [E19's open question](../../../../../_refactor/handoffs/PRIMONSWARM-20261226081439.md). [Compass grouping](../../../../../_refactor/handoffs/COMPASS-20261226082719.md) motivated separate group and decision checks. We kept per-question outcomes visible following [the graph review](../../../../../_refactor/handoffs/GRAPH-20261226082751.md).

Run `bash replay.sh` from this folder for the frozen test, followed by `python3 -B sign20.py --check` for the retrospective exact-collision proof. The Lab environment uses NumPy, SciPy, python-flint, system matplotlib and Lean. Set `ENTROPY_PYTHON` for an equivalent Python. Solver choices and serialized floats may depend on library builds. The records and proofs were reproduced locally.

**Next question.** If the question arrives only after the signal is gone, how much of the wave must the observer keep? A fair test would compare a single frozen recording language with the question-specific instruments and the full record. The limiting object is the set of separating directions that can be shared across questions.
