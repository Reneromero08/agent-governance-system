# What travels across the channels?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model

Research-Gate: diagnostic theorem and falsification. No optimization.

Take the real logarithm continued from the right at fixed real part 12. For a split prime q choose a generator z, and write φ = 2 arg z. With center m and spacing h, the coefficient at n=q^l of the kth log contrast is

    X_k = (2/l) [cos((m+kh)lφ) − cos((m−kh)lφ)]
        = −(4/l) sin(mlφ) sin(khlφ).

Conjugating the generator changes both signs. The product survives. Inert factors are identical and the ramified factors cancel because m+kh and m−kh have equal parity. Normalization and extraction are in [SOURCE](SOURCE.md).

## From a triple to a conservation law

Write A,B,C,E for the first four values. Every split frequency has its own real slope u=2 cos(hlφ). Then

    X_0 = 0,   X_(k+1) = u X_k − X_(k−1).
    B = u A,   C = u B − A,   E = u C − B.

This predicts a relation A²−B²+AC=0 with no dependence on m, field or frequency. Divide by A² when A≠0. All the points (B/A,C/A) lie on one parabola. If A vanishes this family gives a zero sequence at this frequency, so its slope stays unknown. A nonzero A fixes both u and the next value under the recurrence hypothesis. A triple alone allows arbitrary fourth values outside this hypothesis.

The map on successive pairs is the matrix [[u,−1],[1,0]]. Its determinant is one, so the oriented area of two successive columns is conserved.

    X_k X_(k+2) − X_(k+1)² = −A².
    AC − B² = BE − C² = −A².

This also follows by substitution for all k. This is the same determinant mechanism as the [infinite-wave calculation](../one_digit/STUDY273.md) applied here to rotation in angular order. It explains why fitting a cubic or extrapolating the raw readings misses the point. The recurrence is local to each prime power. The slopes need not agree after summing over frequencies.

**Failed claim.** Translating the first conic by one slot would give B²−C²+BE=0. The actual residual is B²−A². [Lean rejected the proposed proof](rejected.lean.txt). The independent [rational check](verify.py) found a nonzero residual in 48 of 48 cases. [Lean](Angles.lean) and [FormalGen](kernel.json) check the original conic, the determinant step multiplied by A and a polynomial comparison used in [PHASE](PHASE.md). The deduction for nonzero A uses cancellation over the reals. The trigonometric, analytic and numerical arguments are separate. The statement lock rejected a changed premise.

## Discovery test

[learn.py](learn.py) groups by identical detected support with at least three positions. It exhausts the 80 signed homogeneous three-term quadratics on each of 140 unordered triples, allowing six monomials, choosing three distinct terms and fixing the first sign. Each retained law must contain zero in its interval evaluation at every detected frequency. Exactly eight laws remain. The supplied orientation rule labels the squared variable touching the mixed term A, the other squared variable B and the remaining one C. A compatible interval alone cannot prove exact equality. The split-prime calculation does that for this source.

[predict.py](predict.py) uses the ratio at the first detected frequency n₀ to choose a row (B−u₀A)/(1+|u₀|). This cancels n₀ and keeps all 40 other detected coefficients away from zero across eight groups. This finite check gives no lower bound for the sum of the surviving frequencies. None of 48 single-slot duplications passed the oriented conic at all detected frequencies. Two identical inputs still carry no evidence of which physical copy was original.

Carrier: software_orbit
Geometry: angular recurrence on a common split prime and reflection of a quadratic theta wave
Tape-native loop: observe anonymous gas contrasts, seal groups, predict a missing angular channel, check through spatial sums
Repro: bash replay.sh
Hardware dependency: none
