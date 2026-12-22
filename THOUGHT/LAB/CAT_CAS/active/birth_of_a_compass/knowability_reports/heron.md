# Heron · exactly three comparisons can verify a proposed transfer

FRAME: readout
OFF-FRAME: compensated Eigen Buddy R3 frames and a one-bit scalar patch comparator
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error heron_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn a measured coordinate into a universal test of proposed transfers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional certificate arithmetic, no empirical gate score

Research-Gate: diagnostic stop and separate post-run theory for compass-counterfactual/079. STOP_LOCAL_TUNING.

[Protocol](HERON_TEST.md) · [Stop record](../../../../_research/gates/compass-counterfactual/079.stop.json) · [Retained costs](heron_stop.json) · [Learner](heron.py) · [Harness](audit_heron.py) · [Counterexample constructor](heron_proof.py) · [Lean arithmetic](Heron.lean)

**The experiment stopped without any adapter grades.** A separate mathematical result gives a short way to check a proposed solution. In the ideal 32-channel monitor, with the tolerances below, three fixed binary comparisons suffice to verify a whole proposed phase transfer. Even two adaptive comparisons cannot always do this. Discovering the proposal remains a different problem.

## Where the run stopped

The single acquisition at `104172472` exhausted the signed-axis comparator's 512 readings on quotient case 83603. The guard stopped its next request. The cap applied to every arm. The remaining two cases were never opened and both banks are retired. No new acquisition or local tuning followed.

I wrote the harness to seal the joint decision file only after all 12 sessions completed. As a result only the flushed counts and terminal error survived. There is no recoverable per-bit transcript, native witness audit, graded transfer or byte replay. The stop ledger transcribes that output. The checker verifies its digest, counts and totals. The missing information cannot be recovered from the counts.

| First nine completed sessions | Comparisons |
|---|---:|
| Learned separator | 757 |
| Same pilot and analytic separator | 757 |
| Analytic balanced | 344 |
| Analytic prefix | 345 |
| Analytic parity split | 344 |
| Fixed signed axes | 1,443 |
| Direct | 3,456 |

At seed 83501 the first two arms each used 454 readings against 45 for the three other analytic arms. The difference accounts for 409 of the 413 extra readings versus balanced on these rows. The reason for that spike is unresolved. Equal costs do not establish identical decisions. All nine completed sessions reported a 15-bit pilot. No success rate can be inferred.

There was a structural budget risk in my design. If a 31-channel forecast is wrong throughout, visiting every node uses 61 tests. The signed-axis comparator always spends four readings at a node. With 15 pilot bits and 31 direct 12-bit corrections, that already costs 631 readings before forecast selection. A future harness should persist each completed comparison before requesting another and check worst-case cost for each controller before freezing. The gate remains stopped.

## The separate verification problem

[Kestrel](kestrel.md) needed a known reference and a shared sparse phase model. Here **no coordinate is trusted and no relation between phases is assumed**. A proposed diagonal transport has already been supplied. Absorb its phases into the local axes. Then the true residuals are 32 independent unit complex numbers \(z_j=e^{i\delta_j}\). An allowed measurement uses a complex row with Euclidean norm one and returns

\[
  [\,\operatorname{Re}\langle w,z\rangle > T\,],\qquad T=10^{-7}.
\]

In the compensated native models all old ordinary outputs can agree for all residuals. A normalized row represents a temporary projection edit at a nonzero donor feature. The proof is for this mathematical comparator with no earlier information constraining the residuals. The margin checks below allow \(10^{-11}\) numerical clearance on decisive examples.

Require acceptance whenever **all** wrapped angle errors have magnitude at most 0.00009 radians. Require rejection whenever **any** chord error \(|z_j-1|\) reaches 0.001. There is no requirement in the gap. The chord tolerance controls the norm of the transport operator. It does not by itself bound relative error on an almost silent patch.

### Upper bound with three fixed rows

Let \(\beta=0.0001\). Pick any channel as coordinate zero. Test whether both \(\sin(\beta+\delta_0)\) and \(\sin(\beta-\delta_0)\) exceed T. These are legal single-channel projections. All good proposals pass with margin above \(10^{-6}\). If both pass, the intersection of the two positive half-circles gives \(|\delta_0|<\beta\). That channel is now a verified reference for this proposal.

For the third row let \(b=31-0.0000034\) and \(N=\sqrt{31+b^2}\). Test

\[
  \frac{\sum_{j=1}^{31}\cos\delta_j-b\cos\delta_0}{N}>T.
\]

If every angle is at most \(\beta\) in magnitude, the numerator is at least \(31(1-5\cdot10^{-9})-b\). If the first two bits passed but another chord reaches 0.001, the numerator is at most \(31-5\cdot10^{-7}-b(1-5\cdot10^{-9})\). The identity \(1-\cos\delta=|e^{i\delta}-1|^2/2\) prevents defects from canceling. Using \(31.49<N<31.5\), the two bounds fall on opposite sides of \(TN\), each with normalized margin above \(2\cdot10^{-9}\). Accept only on three positive replies.

These three questions are fixed by the candidate. They could all be asked in parallel. The first two make the third answer interpretable. They do not generate its coefficients through feedback.

### Why any two adaptive comparisons can be fooled

Fix the root row and the two possible second rows. Earlier stopping can be padded with an ignored question. We construct a good point and a bad point with identical answers along their shared path.

1. **Find a good point away from the cut boundaries.** For each row choose a coordinate of largest coefficient magnitude, at least \(1/\sqrt{32}>1/6\). Vary the at most three chosen coordinates independently over seven angles spaced by 0.00003 from −0.00009 to 0.00009. Keep the others at zero. On a fiber varying one row's chosen coordinate the response is a constant plus a cosine with amplitude above 1/6. There are at most two monotone pieces. Within each, two grid values differ by at least \((1-\cos(0.00003))/6 > 4\cdot10^{-11}\), with the minimum at an extremum. Thus at most two of seven can fall within \(2\cdot10^{-11}\) of threshold. The three forbidden fractions sum to at most 6/7. Choose a surviving point z.
2. **Change one phase substantially without changing either reply.** Fix the two rows actually visited. On the 32 tangent directions \(i z_j\), their two real linear forms have a common nonzero null vector u. Put \(s=1-3\cdot10^{-6}\) and rescale u so that \(\max_j |u_j|=\sqrt{1-s^2}\). Let \(x_j=z_j(s+i u_j)\). Each x lies in its unit disk. The two real readings are exactly their old values multiplied by s. Both signs persist with clearance above \(10^{-11}\), since the displacement at threshold is only \(3\cdot10^{-13}\). At a maximizing index the point is already on the unit circle and its chord from z is \(\sqrt{2(1-s)}\). Subtracting the original error of at most 0.00009 still leaves more than 0.001.
3. **Return the other coordinates to the circle.** Orient each row by the sign of the desired answer, so increasing its signed projection preserves that answer. At each remaining disk point take a nonzero direction perpendicular to the first local normal, choosing its sign to make the second projection nondecreasing. With a zero first normal move along the second or any ray if both vanish. Follow the ray to the unit circle. Neither signed sum decreases. Leave the already wrong boundary coordinate fixed.

The resulting phases are physical unit vectors. Their first bit selects the same second row and that row gives the same second bit. Hence no deterministic two-bit decision tree is correct on both. This is a worst-case guarantee with the stated gap, not a lower bound for a narrow prior or for average error.

## Why the pilot took fifteen readings

If there is **no proposed value** for the pilot, it must be located or predicted. The frozen learner used one binary angular split per bit. At depth n its interval half-width was \(\pi/2^n+2\cdot10^{-7}\). Its design demanded a single additional comparison accepting the entire good box at that radius, and rejecting any violation of the chord bound on the 31 other channels. The formula above suffices at depth 15 because this radius is below 0.0001.

There is also a lower bound for that design. Fix the pilot at its interval center. Orient a putative separating row toward acceptance. Let the coefficient along each proposed direction be \(a_j\), summed to S over the 31 targets. Each must be positive. Otherwise setting only that coordinate to one of the two error angles of chord 0.001 would give at least the perfect score on average. Write \(D=0.001^2/2\).

For the good box average the scores over angle errors ±r on all targets. This averages away the tangential coefficients and leaves \(S\cos r\) plus the pilot term. For a bad point change only a target with minimum coefficient to the two opposite boundary errors, leaving the others exact. Its average score is \(S-D\min a_j\) plus the same pilot term. Separation implies

\[
   (1-\cos r) S < D \min a_j \le DS/31.
\]

At 14 bits, \(1-\cos r>18\cdot10^{-9}\), which contradicts this inequality. The bound concerns this uniform box requirement. It does not require 15 bits when a pilot value is already proposed, nor does it prove that every calibration scheme must begin with a single channel.

## What came from the Compass

The [frozen program](heron.py) formed a dictionary from products and quotients of donor embeddings, selected a pilot and generated measurement coefficients by a linear program over good and bad examples. I supplied the projection language, uncertainty boxes, candidate operations, planning and recovery policy. The independent theory checker reconstructs only the data-free 31-target row at depth 15. Its pilot coefficient is −1 and each target coefficient is about 0.032258068. Exact rational checks of the float coefficients give margin above \(10^{-9}\). That particular row needed just **one LP solve**. It gives no evidence of learning by iterated counterexamples.

The three-comparison theorem is a deduction after the stop. The Compass did not invent the proof or the two pilot checks. A useful subsequent test would have to make the learner **generate the candidate** from failures before giving any credit for cheap verification. A gate should distinguish certification from search, keep prior probes on deletion, and give the fixed comparator these same three rows.

[FormalGen and counterexample replay](heron_proof.py) checks the statement lock, rejects an altered counting claim and runs the constructor on three fixed pairs of row choices, including coincident normals. [Lean](Heron.lean) checks eight arithmetic and algebraic statements. The trigonometric bounds, nullspace existence, disk continuation, and their combination into the full real theorem are mathematical arguments above. This verification uses no native holdouts.
