# From a missing dimension to twelve central zeros

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail

Research-Gate: diagnostic transfer on nine systems. No optimization. [Plan](PLAN.md) · [sealed answers](sealed.json) · [independent checks](grade.json) · [isometry proof](LAW.md) · [central test](CENTRAL.md).

**At level 37 two waves cancel in the leading reflected average. Their joint length still reveals the level.** On nine previously unused prime-level spaces the same measurement rule identified every level and predicted the number of each reflection sign. A separate calculation of path integrals found exactly twelve central zeros among 46 normalized eigenforms, counting embeddings. This is a recovery experiment on known mathematics. It does not announce new zeros or a new general theorem about their locations.

![Spatial and central results](RETURN.png)

## What was hidden?

The [source](source.py) uses the full trivial-character weight-two cusp spaces at nine prime levels. All are new because there are no level-one cusp forms of weight two. The reader saw a random permutation of packets without dimensions, labels, level, individual eigenlines, sign counts or reflection operators. The experiment designer knew the family. The reader received a substantial interface, including pairs and triples of early Hecke moments and a low spatial reading in 17 channels. It knew a good-prime square template, real self-adjoint actions, the candidate weight range, a weight-two tail rule and the shape of a possible reflection. It did not invent modularity, the functional equation template or the gamma factor. This is blindness of the algorithm to labels and held-out values. The code and files are auditable in one checkout.

| Level | Dimension | Hidden directions | Predicted + / − | Independent nonzero / zero at s=1 |
|---:|---:|---:|---:|---:|
| 37 | 2 | 1 | 1 / 1 | 1 / 1 |
| 43 | 3 | 2 | 2 / 1 | 2 / 1 |
| 53 | 4 | 3 | 3 / 1 | 3 / 1 |
| 61 | 4 | 3 | 3 / 1 | 3 / 1 |
| 67 | 5 | 4 | 3 / 2 | 3 / 2 |
| 79 | 6 | 5 | 5 / 1 | 5 / 1 |
| 89 | 7 | 6 | 6 / 1 | 6 / 1 |
| 97 | 7 | 6 | 4 / 3 | 4 / 3 |
| 101 | 8 | 7 | 7 / 1 | 7 / 1 |

The negative sign forces a zero. Positive signs permit zeros. The equality in the final two columns needed a separate test, specified [after the first score](CENTRAL.md). [Winding ranks](winding.json) in the opposite conjugation sector establish 34 nonzero values, so no extra central zeros occur here. No assertion of simple zeros follows. [Six complete LMFDB tables](EXTERNAL.md) also matched the counts, dimensions and small traces.

## How the Compass got there

1. Write τ for trace divided by dimension. Gᵢⱼ=τ(TᵢTⱼ) is a Gram matrix of coefficient vectors. Its rank gives the visible dimension. Removing the scalar mean leaves a positive Gram matrix with rank d−1. All nine ranks matched the exact dimensions. The least common denominator of the pair table alone matched d in five cases.
2. Choose independent columns B. For a target prime p the source supplies vₚ with entries τ(TᵢTₚ), i in B. The [reader](reader.py) predicts τ(TₚTᵣ)=vₚᵀG_B⁻¹vᵣ. A direct path computation at determinant pr passed **54/54**. Products of means passed 4/54. Reversing the right-hand target list passed 0/54. The four target primes were 19, 23, 29 and 31. No product of two distinct targets entered any acquisition index. The first is 437, beyond the 410 Fourier terms. The old [Picard rank observation](../picard_translates/REPORT.md) now has an independent product check on spaces of dimensions two through eight.
3. Multiplication by Tₙ has coordinate matrix G_B⁻¹ Cₙ with (Cₙ)ᵢⱼ=τ(TᵢTⱼTₙ). Both T₂²−T₄ and T₃²−T₉ give the expected scalar p^(k−1) only at k=2 in the supplied range. A unit and commutation check also pass. The squares are calibration data generated using standard Hecke laws. This is a consistency inference, not an independent discovery of the recurrence.
4. At one height 1/60 the source gives the low vector of insertions τ(Tᵢ X). An isometric reflection preserves the length computed using G_B⁻¹. Among integers 32 through 105 only the true level survived in each packet. Forcing a common sign on the scalar average left no admissible candidate in any packet. This is a model rejection. A scalar mixture can still contain useful information.
5. At the surviving level N, form the high multiplication matrix for H=(60²/N) Σ Tₙ exp(−120πn/N). The reflected vector equals Hᵀv in the dual basis, vᵢ=τ(E Tᵢ) for the unknown root operator E. Account for every omitted term, then require each component of dv to contain exactly one integer. This uses integrality of the signed traces and equal weighting. Reconstruct E from G_B⁻¹v. Its square is the identity, and its regular trace determines the sign multiplicities. All nine predictions for E agreed with actual Fricke paths, including all 153 signed traces. All 153 intervals predicted for the new height 1/73 contained the withheld readings. The two spatial samplings share coefficient data.

For each eigenwave f with root sign ε, the weight-two transform gives f(i/h)=ε(h²/N) f(ih/N). Mellin integration and splitting at the fixed height give the entire completion Λ(s)=N^(s/2)(2π)^(−s)Γ(s)L(f,s) with Λ(s)=εΛ(2−s). At s=1 the gamma factor is regular and nonzero. The analytic statement follows from the full modular transformation, not extrapolation from the two heights. Here s is in the classical weight-two convention, with center 1.

## Evidence and limits

[Paths](paths.py) uses bottom rows in the projective line modulo N, the S and order-three relations, and the negative real involution quotient. The boundary is even. This gives one copy of the cuspidal action. The lift with bottom row (1,t) uses endpoints −1/t and 0. Sum upper triangular representatives with ad=n, 0≤b<d and a prime to N, reducing endpoints by continued fractions. Prime powers and coprime products within the donor series use the usual recurrence. The [verifier](verify.py) instead evaluates the six determinant-pr path sums from scratch, checks the genus formula and recomputes 21 small actions per level by Merel matrices. The Fricke path runs from t/N to infinity and gives W=−T_N. Consequently E=−W is an integral Hecke action. Its trace pairing with a spanning set determines it. See [Stein on weight two](https://www.wstein.org/books/modform/modform/weight_two.html) and [Merel's action](https://www.wstein.org/books/modform/modform/modular_symbols.html). These tests share the symbol presentation. The [central test](winding.py) constructs the other quotient separately.

Per system the interface contains 153 rational pair traces, 969 triple traces, 68 target insertions and 17 spatial values in ticks of 10⁻¹². Computing a spatial vector costs the coefficient operators through 410. The held-out second vector uses the same cutoff. Each tail starting at m with ratio x=exp(−2πy) is bounded by m²xᵐ/(1−x(1+1/m)²), multiplied by i² for insertion i and the scale factor when reflected. The first phase used 17 terms at the high end. The [general separation proof](LAW.md) shows why five high terms suffice on this calibrated interface.

**The catalogue shortcut matters.** The [Compass reply](../../../../../_refactor/handoffs/COMPASS-20261222154128.md) asked whether a simpler observation already decides the outcome. In hindsight the two mean coefficients at 2 and 3 alone index all nine packets if a labeled catalogue is available. Giving that catalogue also gives a route to looking up each level and recomputing every answer. We claim no advantage over lookup, no minimum observation cost and no proof of needed interaction. The isometry argument requires no catalogue. It tolerates a class of unknown signs and arbitrary unmeasured tails under a specified bound. The [opposite-sign lifts](LAW.md) explain why removing the level and newspace conditions opens a real ambiguity.

**Next.** Seek a pair of genuine candidates with the same cheap observations and opposing decisions. Require the instrument to choose an intervention before labels are opened. Withhold access to the calibrated trace metric and ask which interactions recover it from spatial or complex gas data. This changes the information available rather than repeating the panel on nearby levels.

Run `bash replay.sh` with python-flint, Pillow, the Lab FormalGen and Lean environment. Hashes pin the sequential files. The Python audit hook denies key reads after imports. This is local protocol hygiene, not an external blind trial. FormalGen checks three finite algebra lemmas, not the analytic proof.

Carrier: software_orbit
Geometry: trace pairing, dimension lost under projection and reflection isometry
Tape-native loop: separate trace moments and spatial observations, predict products, verify paths
Repro: bash replay.sh
Hardware dependency: none
