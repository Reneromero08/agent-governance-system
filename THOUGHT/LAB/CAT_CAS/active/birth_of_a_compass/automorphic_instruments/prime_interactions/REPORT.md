# When does the missing part of the wave have to exist?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compute the joint kernel on full cusp spaces
OFF-FRAME: separate gas, Fourier and Fricke experiments with distinct hypotheses

Research-Gate: diagnostic theory and falsification. Two frozen panels and one retrospective proof with direct rank checks. No optimization or promotion.

**A correct reconstruction can be one of infinitely many answers allowed by the readings.** We found the missing degree of freedom, then computed exactly when a global symmetry rules it out for a whole class of holomorphic waves.

Take two recordings of one wave. One omits every even Fourier index and the other omits every multiple of three. Together they miss every sixth coefficient. For a weight-12 cusp form of known level and Fricke sign, the results are especially simple.

* At levels 6, 12 and 18 either sign determines the entire wave from the two recordings.
* At level 36 the negative sign still suffices. The positive sign leaves precisely one unknown multiple of Δ(6z). Measuring the sixth coefficient fixes it. More precision on either recording can never do that.

Read the [general proof and full-space checks](FRICKE.md). With deleted prime product D and level N, ambiguity in the fixed sign space is zero unless D² divides N. When it does divide, the hidden waves are exactly the scaled copies of the same sign space at level N/D². The latter space can be empty. This moves the [previous single-prime calculation](../hidden_direction/REPORT.md) beyond a supplied base and its copies. The theorem concerns known holomorphic symmetry classes. For the [occupied Gaussian Picard chamber](../picard_occupancy/OCCUPANCY.md), a [separate spatial proof](PICARD.md) shows that deleting every mode whose norm is divisible by any of finitely many primes still leaves an injective observation on full-level cusp waves. This requires infinitely many resolved modes.

## 1. What a single gas coordinate can tell us

[Plan](PLAN.md) · [Observer](reader.py) · [Independent evaluation](check.py) · [Results](results.json)

The instrument can delete all multiples of each selected prime. Let the five primes be 2,3,5,7,11. Write x_p=p^(1/2−s) and F=L₀ C(x), with normalized Euler base L₀. The supplied C grammar allows integer coefficients of magnitude at most two, constant one, at most four active variables, degree at most one per variable. The reader knows the grammar only. For a deletion set S,

    H_S = L₀ · Π_{p∈S} P_p(p^(−s)) · C(x with S set to zero).

Here P_p is the base inverse Euler factor. This follows by deleting multiples in the convergent series, then by continuation. Weight two makes each monomial x_d the actual cusp dilation d f(dz) in unnormalized Fourier coordinates.

For one unused prime r every ratio H_r H_j/H_rj equals F. We do not know r. Seek a prime with mutually overlapping incident ratio boxes and take their hull. Such a star exists and any passing star contains a true edge, since it includes the edge to r or is itself centered on r. Stop on unresolved denominators. For each pair write C=a+b x_i+c x_j+d x_i x_j. Then

    F H_ij − H_i H_j = L₀² P_i P_j x_i x_j (ad−bc).

Over the rationals distinct irreducible factors of a multiaffine polynomial use disjoint sets of variables by additivity of degree in each variable. The minor ad−bc equals C C_ij−C_i C_j with subscripts here denoting derivatives. It vanishes identically for different factors or unused axes. For i,j in the same irreducible factor f, removing the other factors leaves their square times f f_ij−f_i f_j. If zero, f divides one of its two nonzero smaller derivatives, impossible. The graph of nonzero minors therefore recovers all interacting groups. A singleton does not distinguish absence from a one-variable factor.

**Why the chosen point is decisive.** At s=7/6, x_p=∛p/p. A potentially nonzero minor has at most two other variables, each at most quadratic. The nine products of powers 0,1,2 of two distinct prime cube roots u,v are rationally independent. Indeed if v=a+bu+cu² for rationals a,b,c, send u to ωu for a primitive cube root of unity. The image must be v, ωv or ω²v. Comparing the coefficients of 1 and ω over the reals leaves respectively a rational multiple of 1, u or u². Cubing contradicts prime valuations in every case. Thus the second cubic remains irreducible (a real field would have to contain the real root). Add unused variables if needed.

The minor has coefficient absolute sum ≤128 by expanding its two products. Multiplying by the squares of the two underlying primes clears the denominators, with multiplier at most 11⁴ < 2¹⁴. Every conjugate of this algebraic integer has modulus below 2²¹. A nonzero norm has absolute value at least one. Hence the minor has modulus above 2^(−8·21−14). Each base local parameter has modulus ≤1, with at most two per prime. Therefore |L₀|≥ζ(7/6)^(−2)≥1/49 by integral comparison, |P_p|>1/4 and x_i x_j>1/81. The complete nonzero difference exceeds 2^(−210). A box excluding zero proves a link. A box containing zero and wholly below that floor proves independence. An unresolved box would halt the run.

At s=3/2 the same test can fail. The true 3,5 link of 1+x₃x₅(1−2x₂) disappears at x₂=1/2. And without the unused-axis promise the pair 1±x₂x₃x₅x₇x₁₁ has identical readings for all 31 nonempty deletions everywhere. No additional point on those tapes can separate them.

**Observed results.** Use the level 24,32,36 weight-two newforms in [Martin and Ono, Theorem 1](https://uva.theopenscholar.com/files/ken-ono/files/026_8.pdf#page=2), each with both quartic twists mod 5. The combinations of their dilations are deliberately constructed cusp forms, generally outside the eigenbasis. The base menu, form labels, twists and signs were withheld from the reader. All 152 maps matched independent exhaustive coefficient factorizations across cuts, including 303 linked pairs among 1,520. Before seeing either complex target, select the first independent pair. The ratio then predicts F at 0.5+1.91i and 0.37+2.61i. **304/304** absolute errors were below 2×10⁻⁶⁰ against a 10⁻⁵⁰ target. The best single fixed pair in hindsight with the same ratio rule got **244/304**. The price was 15 calibration readings plus six target readings per case, against six alone for the fixed rule. This comparison establishes no cost optimum.

The [source](source.py) uses pentagonal series and a central Mellin split. The checker uses eta logarithmic differentiation, direct character values, a Gauss sum quotient, direct local determinant and split 6/5 with dual 5/6. Both use Arb and the standard twisted functional equation. For g=2π/(5√N) and v=s or 1−s the tail uses |aₙ|≤n for normalized coefficients, |n^(−v)|≤n and |Γ(v+1/2,x)|≤2x exp(−x) for x≥4 by integration. With x=gtn at split t the bound sums geometrically from m=1280 or 1700 with ratio (1+1/m)³ exp(−gt). The checker includes a further g^(−2) allowance for its scaled power before the common prefactor. All 3,192 supplied complex readings were checked within 10⁻⁸⁰. The two procedures share analytic assumptions.

## 2. A stronger principle than independent primes

[Second plan](JOINT.md) · [Reader](corners.py) · [Independent Fourier grading](corners_check.py) · [Results](joint_results.json)

Drop the unused prime and allow overlapping groups. For any Dirichlet series A with first coefficient one, take the **formal** logarithm. No analytic branch choice is required. Deletion commutes with multiplication and therefore with log. Inclusion-exclusion now says exactly what every tape together misses.

    log A − Σ_{nonempty S} (−1)^(|S|+1) log H_S
        = part of log A supported on multiples of D.

Here H_S deletes the prime multiples in S and D is the product of all instrument primes. This is coefficientwise. Exponentiating gives the exact invisible multiplicative factor. For example, if every factor of A involves a proper subset of the instrument primes, the right side is zero even when factors overlap. The converse needed for reconstruction is just vanishing of that right side. It is a substantive prior.

Let Ω count prime factors with multiplicity. Because Ω is additive on products, multiplying coefficients by Ω is a derivation. With B_n=Ω(n)[log A]_n we have

    Ω(n) A_n = B_n + Σ_{1<d<n, d|n} B_d A_{n/d}.

At visible indices solve for B_n. At hidden indices set B_n=0 under the prior and solve for A_n. Only proper divisors enter the sum. This determines the entire missing sector under the promise, including arbitrary higher prime powers.

The second panel used 126 weight-two cusp combinations at levels based on 11,14,15. The reader saw 75 exact coefficients per case and a known first coefficient. All five primes were active. It recovered **504/504** hidden Fourier coefficients at 2310,4620,6930,11550, including 24/24 on overlapping chains. Multiplying individual prime powers got **16/504**. All 488 nonzero targets were recovered. The independent check expanded every dilation and regenerated the underlying eta series by a different recurrence.

**The limitation is exact.** Adding x_2310 or x_4620 to the dilation polynomial gives 252 rivals. Every visible coefficient stays fixed because the extra series is entirely supported on multiples of 2310. Each change shifts its first affected coefficient by 2310 or 4620 respectively. These rivals violate the log promise. The first invisible term can even be correct while the next one is wrong. This is why the independent Fricke test matters.

## 3. What counts as discovery

The instruments, bounds and priors were designed by the researcher. The reader inferred the interaction partition and selected the measurement. The researcher derived the logarithmic rule and the full-space theorem. Neither panel measures spontaneous discovery of a functional equation. The Fricke check came after the panels and is a separate test. Its known sign is extra information.

[Lean](Joint.lean) via [FormalGen](kernel.json) checks the determinant identity, the fact that any two nontrivial binary cuts share a crossing pair, and uniqueness for an abstract triangular recurrence with nonzero weights. The cut lemma explains why two different proposed separations of factors must agree on F whenever their common crossing ratio is defined. The analytic bounds, factorization argument, formal series derivation and modular theorem are outside the Lean proof.

Reproduce with `bash replay.sh` in this directory with python-flint 0.9 and the Lab FormalGen/Lean environment. Readers and graders are separate processes. The readers restrict file opens after imports. Shuffles, commitments, requests, replies and predictions are retained. The author knows the family. This is a procedural leakage control, not an external blind trial. A stale one-prime header and one trailing space were removed after the runs. [Metadata check](metadata.py) reconstructs both original manifests byte for byte from the corrected inputs. No thresholds or answers changed.

**Next falsifier.** In the Picard chamber replace individual Fourier modes by the actual angular gas sums. The translation proof no longer applies directly. Seek a nonzero cusp wave annihilated by all allowed shell functionals, or prove an explicit finite rank lower bound on a space containing at least two independent waves. Require a proof or a pair of genuine rival waves before any new sweep. Keep the occupied window separate from identifying its Euler branches.

Carrier: software_orbit
Geometry: intersections of prime erasures with an eigenspace of reflection
Tape-native loop: predict the joint kernel from the level, rank the visible Fourier data, challenge with a missing coefficient
Repro: bash replay.sh
Hardware dependency: none
