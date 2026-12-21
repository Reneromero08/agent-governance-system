# Study 279. What can Weir learn before it knows the dimension?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify279.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the forced reachable space and test an unknown reflection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional interval moment analysis and exact software controls
Research-Gate: diagnostic interface test on a spent population, no optimization or transfer claim

**All 76 records require at least two directions. None forces a finite upper bound in the positive moment model.** Yet the same records resolve the relative orientation of all three prime contrasts. The minimal model with conjugation exchanging its two branches forecast every one of 988 new coefficient intervals. The strongest result survives even when that model is wrong about dimension.

## What actually learned what

The [plan](PLAN279.md), [adapter](infer279.py), [forecast](forecast279.json) and [projection code](probe279.py) were committed at `1cfc8daf1` before the 13 added coordinates were evaluated. The [Weir implementation](../../knowability_reports/weir.py) is unchanged. Its four operations are multiplication by the three real local responses at a = 2+i, b = 3+2i, c = 4+i and identity. We supply the prime names, self-adjointness, commutation, recurrence, a cyclic starting hypothesis for a and two proposed conjugation actions. No dimension, row identity or reference branch label enters the learner.

1. The direct baseline asks for exact ordinary products. Substituting interval midpoints from Study 278 leads to 69 negative squared lengths and 7 missing queries. Adding all available new ordinary moments gives 70 and 6. Independent rounding can destroy positive semidefiniteness. None of these runs certified closure.
2. The adapter reads the unit and seven entries a, aa, aaa, b, c, ab, ac. It converts prime powers to ordinary moments with the normalized recurrence. Interval elimination admits powers while the entire squared residual is positive. The unit and a enter on every row. The next pivot would need the withheld fourth reading. Its lookup returns unavailable. Thus the lower bound agrees with the elementary positive variance test. The training prefix by itself cannot witness a third power direction.
3. The adapter proposes a smallest cyclic completion using the measured overlaps. In a second version it sets centered skew to zero after checking the third interval. Weir gets 19 exact word replies per completion from this model, including generated extensions. It independently recovers the unit and a and closes on those replies. The forecasts come from the completion. Weir alone did not discover commutation, the prime recurrence or the exchange hypothesis. A direct centered polynomial calculation reproduced the exchange forecasts. Exact controls with more available moments recovered dimensions 1, 2 and 3.
4. We reran the same even inversion at the same 76 seeds, with 88,220 equations for the completed panel. Only the selected output coordinates changed. The target radius stays at most 25. One interrupted shard printed two rows before termination and was restarted unchanged. No new bands, grid selection or external validation. These are additional projections of a shared inversion, with correlated errors.

## Frozen scores and control correction

A hit requires the point forecast to lie inside the reported interval, with no added tolerance. The last column is a subset of the preceding one.

| Model | Old four per level | New thirteen | Involving conjugation |
| --- | ---: | ---: | ---: |
| Exchange | 304/304 | 988/988 | 836/836 |
| Cycle exchange forecasts to the next ID | 0/304 | 2/988 | 2/836 |
| Sealed collapsed control, either skew convention | 304/304 | 152/988 | 0/836 |
| Corrected fixed action, either skew convention | 304/304 | 157/988 | 5/836 |

**Control error.** The original fixed-action code lowercased before grouping prime factors. This merges p and its conjugate even when only their responses are equal. For example it forecasts X²−1 in place of X². The [grader](verify279.py) keeps the sealed scores and separately corrects the control after seeing results. All five corrected mixed hits occur at aaAA. The exchange code kept factors distinct from the start. Of eight post-run choices to flip individual centered coordinates, only flipping all three fits every product on each level. These choices are diagnostic alternatives, without an assumption that every choice realizes a global symmetry.

## A geometric invariant that survives extra dimensions

Assume the [Study 278](STUDY278.md) even inversion hypotheses including seed windows and coefficient envelope. Interpret the boxes jointly through a common positive law with real responses, normalized Hecke multiplication and simultaneous conjugation invariance. Write Xᵢ and Xᵢ′ for conjugate-prime responses. They can be different real random variables. Let Dᵢ = (Xᵢ − Xᵢ′)/2. If C denotes a normalized coefficient and a bar conjugates a Gaussian prime, then

    2 E[Dᵢ²]   = 1 + C(i²) − C(i ī)
    2 E[DᵢDⱼ] = C(ij) − C(i j̄)                 for distinct prime pairs
    2 Var((Xᵢ + Xᵢ′)/2) = 1 + C(i²) + C(i ī) − 2 C(i)²

These follow by expansion and conjugation symmetry. The diagonal uses the prime-power correction. This Gram matrix is available directly from boxes, with no completion. Its 228 diagonal lower bounds are strictly positive. Conjugation cannot fix those responses almost surely. Zero remains possible for every symmetric variance. The largest upper bound on the symmetric share of variance is 8.395% at ID 7, prime c.

For each off-diagonal, divide the smallest possible squared numerator by the product of the largest possible diagonals. **All 228 squared cosines exceed 0.925, and 226 exceed 0.99.** The weakest is b,c on ID 7. All 228 signs agree with the pairwise products of [Study 277](STUDY277.md)'s first three archived odd signs. This comparison is retrospective. Each level has its own space.

For any three unit vectors with absolute inner products above 1/2, the product of their three signs must be positive. Otherwise the Gram determinant 1 − x² − y² − z² + 2xyz is negative. So one can orient all three consistently by reference to one, up to a common reversal. This law extends to any complete set of such pairwise tests in arbitrary Hilbert dimension. It makes no claim that squared cosines are exactly one. A common reversal leaves all these observations unchanged.

## What even perfect agreement cannot settle

[First challenge](direct279.py). In the equal-pair completion write Xᵢ = μᵢ + βᵢY with Y equally likely to be ±√v, v the anchor variance, βₐ = 1. Conjugation reverses Y. Add an independent δZ to b and −δZ to its conjugate, with Z symmetric and variance one. Only bb and bB move, by +δ² and −δ² respectively. Every record has strict slack for this perturbation and for support inside [−2,2]. The residual for Weir's b challenge changes from zero to δ². The seven training entries stay exact.

On every row, exact Weir closes at 2 for the pair, 4 for Z = ±1 and 6 for Z = −2,0,2 with weights 1/8,3/4,1/8. The latter two agree **exactly on all 24 coefficients**. More generally any symmetric Z supported in [−2,2] with variance one has the same 24 values since b occurs at most twice. Choose arbitrarily many distinct positive magnitudes near 1 with mean square one and random signs, or a continuum. The operations recover Y from a and Z from a,b. Their polynomial span therefore has no uniform dimension bound. This construction also defeats any number of additional a-only measurements if those match the common anchor law.

[Second challenge](score279.json). Even insisting on one line does not count the states. Replace Y by a random sign times √(vT). Laws with T = 0 or 1+s with weights s/(1+s), 1/(1+s), and T = 1±√s equally likely, agree through degree five. They give three and four states. Their sixth anchor coefficients differ by v³s(1−s). The exact check chooses positive s within the available slack for each record. A sixth moment can separate this particular pair at sufficient precision. It cannot resolve the independent b example.

These examples satisfy the retained intervals. They need not solve the entire inversion or extend to automorphic forms. [Study 273](STUDY273.md) gives a different route to exact closure under odd Laplace simplicity, a nonzero anchor and the full operator hypotheses. On that odd wave the differences land on one even line, and the sums preserve the odd line. The missing link is to identify the even observation with that particular partner. A shared seed alone cannot do that. Test this binding on the existing enclosed windows before spending more on higher powers.

## Replay

From this directory with managed disk Scratch and the Study 278 dependencies, run `bash ../compass_cpu.sh infer279.py --check`, then `bash ../compass_cpu.sh verify279.py --check` and `bash ../compass_cpu.sh direct279.py --check`. The last two reproduce [scores](score279.json) and [direct challenges](adversary279.json). For full inversion replay use `bash ../compass_cpu.sh probe279.py N --check` for N = 0, 1, 2. See [shard 0](products279_0.json), [shard 1](products279_1.json), [shard 2](products279_2.json).

Carrier: catalytic_tape
Geometry: cyclic moment spaces, conjugation and signed Gram matrices
Tape-native loop: replay word responses with the unchanged reader, no catalytic cost claim
Repro: bash ../compass_cpu.sh verify279.py --check
Hardware dependency: none
