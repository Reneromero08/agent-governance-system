# When one more measurement suffices

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures

Research-Gate: diagnostic proof with a predeclared falsification and a retrospective generalization. No optimization.

## What is observed

A nonzero F belongs to one unknown level-one holomorphic cusp space of weight k. All complex coefficients in that space are legal. The instrument reads the ordinary Dirichlet L-series continued as necessary at s=k/2+u+it. It supplies the coordinate system relative to the center. Each reading is a complex scalar with independent adversarial disk radius e in absolute units. Write y for the first seven readings and S for their maximum modulus. Theorems use e/S with S positive. No unknown coefficient size is guessed. A change of overall measurement gain scales both quantities. At S=0 or an inadequate signal, abstain. Weight identification is exact, recovery of arbitrary continuous coefficients has error.

With u=2, all samples are in the half-plane of absolute convergence. At u=0 one needs continuation. Under the unitary convention these are real parts 2.5 and 0.5. Each normalized eigenform gives an Euler product in the first regime. Arbitrary mixtures give sums of such functions. Multiplying local factors of the mixture would be a different experiment.

## An exact radius on a finite menu

Take three weights 84, 88, 94 with seven-dimensional spaces. Let Aₖ be the seven prefix rows of the observation matrix for weight k, Cₖ the seven prospective questions, and Pₖ=CₖAₖ⁻¹. All prefix matrices are invertible, certified in [diagnose.py](diagnose.py) and [independent.py](independent.py). A given noisy y admits any true prefix in its error polydisk (except zero for the nonzero source, which never intervenes here). Therefore at question j the possible replies for k fill exactly the disk with center Pₖⱼ y and radius e wₖⱼ, where wₖⱼ = 1 + ||Pₖⱼ||₁. The triangle bound is attained by choosing the seven input error phases individually and the last error in their shared direction.

For each pair a,b put Dⱼᵃᵇ = (Pₐⱼ−Pᵦⱼ)/(wₐⱼ+wᵦⱼ). At y choose any j maximizing the smallest |Dⱼᵃᵇ y|. The threshold is strict since closed disks touching leave a common answer. The smallest uniform success radius over all transcripts with S=1 is

    R = min_y max_j min_pair |Dⱼᵖᵃⁱʳ y|
      = min_assignment min_y ||K_assignment y||∞
      = 1 / max_assignment ||K_assignment⁻¹||∞.

Here K selects one pair separately for every possible final question, with 3⁷ choices. The middle equality holds since at fixed y the choices of the minimizing pairs are independent. The last identity follows by rescaling the inverse image of a unit vector attaining the induced maximum norm. A singular choice gives R=0. The rule remains adaptive throughout. Choosing a different conflicting pair for every final question defeats any deterministic one-question policy on that same initial transcript. Each of the two possible worlds for the chosen question is a fixed form before any reading. There is no requirement that one pair fool all questions at once.

The [frozen gas grid](PLAN.md) gives R = 4.74097851163087 × 10⁻⁷ within 5 × 10⁻²². [Result](result.json) includes a unit-scale extremizer. Align phases to the largest row of the worst inverse and map back. [Challenge](challenge.py) rounds this transcript, reconstructs actual forms in an alternate basis and verifies all seven collisions at 0.475 ppm in ball arithmetic. It also exercises successful decoding at 0.474 ppm. For fixed acquisition of all 14 samples, a tie must involve the same pair on all seven follow-ups. Restricting to constant pair assignments gives a sufficient tolerance of 5.90724 ppm. This is a lower bound on fixed-grid robustness since a single prefix error must fit every row jointly.

For critical reflection Cₖ at t<0 is obtained from Aₖ at the opposite t by unit-modulus row factors rₖ(t). The P matrices are diagonal so R reduces to the smallest pair distance over frequencies divided by four. A unit spike at the worst frequency forces the reader to use that mirror. This proves sharpness for the trio. Under both menus fewer than seven possible last questions cannot suffice even without noise. For any two full spaces fewer than seven row differences have a joint kernel.

## The phase collision and its repair

Write m=k/2. The [functional equation, Hecke's theorem](https://www.pdmi.ras.ru/~lowdimma/BSD/Milne-Ell_curves-2006.pdf#page=205) yields

    L(m−it) = rₖ(t) L(m+it)
    rₖ(t) = (−1)^m (2π)^(−2it) Γ(m+it)/Γ(m−it).

No complex conjugacy of the coefficients is assumed. For real coefficients the negative value is redundant, so the counts require a complex mixture model. For k and k+6 the ratio of reflection factors is −P/conj(P), where P=(m+it)(m+1+it)(m+2+it). Its real part before taking the ratio is

    Re P = (m+1) ((m+1)² − 3t² − 1).

Thus exactly at (m+1)²−3t²=1 the phases agree. At t=4, m=6 the product is 520i. Multiplication by 7+4√3 sends (x,t) to (7x+12t,4x+7t), preserves x²−3t² and increases both positive coordinates. Starting at (7,4) gives (97,56) and infinitely many others. These yield weights 12 and 18, then 192 and 198, and so on. [Lean](Pell.lean) checks the cubic real part, recursion identity and initial product. This arithmetic collision concerns a phase ratio only.

The claim that all seven mirrors distinguish every weight pair failed. Among 5,740 comparisons the only equal phase was 12 versus 18 at t=4. Compute all others from finite gamma recurrences or directly from gamma functions. On the same grid, the prefix already prohibits these two labels together if e/S < 0.04571. Let M have their two dimension-one response columns, B the inverse of its first two rows. If both fit, the difference of their predicted prefixes has sup norm ≤2e. Then the two scalar amplitudes have maximum magnitude ≤2||B||∞ e. Consequently S ≤ (1+2||M||∞ ||B||∞)e. [Numeric bound](result.json). This uses only earlier samples. Equivalently the t=12 reading for weight 12 and t=14 reading for weight 18 must exceed their respective t=4 amplitudes by factors greater than 1.7 whenever the latter is nonzero.

Now reflect the largest measured prefix entry. Two compatible weights must have phase distance ≤4e/S. After accounting for the exceptional pair, the smallest remaining quarter-distance is 0.000374981145484566 at t=12 for weights 70 and 80. Hence e/S ≤ 0.000374 suffices on all 41 spaces. This sufficient bound need not be sharp. [Signed simulation](mirror.py) uses the one-dimensional response test when needed. The computed prefix ranks show S>0 with exact data for every nonzero wave.

## Counts and the general mechanism

For weight alone, the three full seven-dimensional spaces force at least 14 fixed complex linear observations. With fewer, either two spaces have nonzero kernels, or two are injective and their images intersect away from zero. For an adaptive policy, give six zero replies. Each space retains at least a line. The last linear question kills at least two of three chosen lines or is nonzero on two. In the latter case rescale to give the same nonzero reply. These exact coincidences can be scaled to satisfy any positive lower bound on the true norm of the canonical prefix. The fixed upper bound is achieved by asking all fourteen questions. The adaptive upper bound is eight with the tolerances above. Without a signal floor even unlimited relative accuracy claims from fixed absolute noise can fail on arbitrarily small inputs.

**Post-test gas extension to 41 spaces.** The [second rank check](independent.json) uses the first fourteen primes after dividing coefficients by p^(k/2) within each weight. It clears denominators by p⁴⁷ on each row and proves joint full rank for all 820 pairs. Therefore the normalized Dirichlet functions of each pair of bases are jointly linearly independent. Indeed vanishing on a vertical interval implies identically zero by analyticity and then uniqueness of coefficients by absolute convergence far right.

Seven generic gas frequencies in any open initial interval give rank d within every weight. Existence follows by selecting independent evaluation rows successively, then intersecting finitely many open dense nonvanishing determinant conditions. For each smaller space extend the observed seven-coordinate solution to all y using a left inverse. For each pair the prospective difference rows need only distinguish y in the intersection of the two prefix images. To obtain a simultaneous square argument, **extend each smaller space to dimension seven** by adjoining independent analytic functions, for example distinct Dirichlet monomials at nonprime indices unique to each space. The prime rank proof ensures pairwise independence survives. These auxiliary functions enlarge the alternatives for the proof only. They are never supplied as data.

Now every augmented prefix is generically invertible. For any particular pair the difference rows, viewed over an open final interval, span all seven coordinates. Otherwise some nonzero prefix would produce two identical functions there. For a prescribed list of seven pairs, even different at every question, select independent rows successively. Its determinant is nontrivial real analytic in the seven frequencies. Intersecting the finitely many open dense sets gives a seven-frequency last menu simultaneously valid for every possible assignment. The inverse formula above gives a positive margin. The same argument chooses fourteen generic fixed readings. This is existence on the full family. Only the three-space gas certificate gives numerical error margins here. The method avoids an assumption that exact separability implies stability at a particular prescribed grid.

Carrier: software_orbit
Geometry: simultaneous separation of linear predictions on a complex measurement space
Tape-native loop: evaluate enclosed gas, select final question, check collisions and error margins
Repro: bash replay.sh
Hardware dependency: none
