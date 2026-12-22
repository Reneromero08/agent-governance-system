# Which part of a missing prime can the wave give back?

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar

Research-Gate: diagnostic transfer and theorem. The mixture extension follows the frozen single-source test. No optimization.

**A missing prime trace came back as the multiplier of a transformed wave.** The multiplier is independent of where we look, wherever the denominator is nonzero. The same operation distinguishes the two possible prime-level signs from every level-one source in the specified family. Yet an entire subspace vanishes irreversibly. These statements concern genuine holomorphic cusp forms of trivial character before twisting.

![The return multiplier and what it separates](RETURN.png)

The [earlier sensor](../cusp_rejection/REJECTION.md) used a manually chosen quarter shift, height and analytic remainder. Here the [learner](learn.py) received only calibrated records and a language of allowed transformations. I supplied the recurrence, inversion rule, permitted folds, normalization, error model and search for a linear response. The learner inferred the hidden period, erased prime, surviving phases, sparse inverse, dilation polynomial, scale, fold, response slope and threshold. It received no outsider waves, predicted signs or challenge weights. This is a synthesis test within that grammar. The author knew the old example and chose the grammar with the identity in mind.

## Frozen result

[Plan](PLAN.md) · [Calibration grid](grid.json) · [Pinned instruments](instruments.json) · [Pre-score forecast](FORECAST.md) · [All site enclosures](results.json)

| Original prime | Hidden phase | Shifts in units of 1/q | Point reads per site | Sufficient bits at site 1 / 2 | Compatible / excluded |
|---:|---|---|---:|---:|---:|
| 3 | quadratic mod 3 | 0, 1 | 20 | 15 / 21 | 5 / 8 |
| 5 | quartic mod 5 | 0, 1, 2, 3 | 104 | 17 / 22 | 5 / 18 |
| 2 | quadratic mod 8 | 1, 3 | 10 | 16 / 20 | 5 / 3 |
| 5 | quadratic mod 5 | 0, 1, 4 | 78 | 17 / 22 | 5 / 18 |
| 2 | odd mod 4 | 1 | 5 | 15 / 20 | 5 / 3 |

All 25 masked level-one cases recovered the normalized local trace. All 50 masked newform cases were rejected with the correct original Fricke sign. No unresolved readings. Each of the 150 complex ratios agreed with the coefficient forecast to better than 10⁻²⁰. Both sites agreed by interval overlap. Only the last mask admits the old quarter shift alone. All five reversed reference pairs failed. The wrong sign failed at all 100 outsider sites.

This covers **34 distinct sources**, five level-one forms and 29 newforms. Some were used previously, including weight 36 at level two. The test transfers to levels three and five. Repeated twists and locations test consistency. They do not increase the number of independent spectra. The plan and forecast were written in sequence locally, without an external timestamp authority.

## Why an infinite series returns the same answer everywhere

Write k=2m and use e(z)=exp(2πiz). The instrument sees the periodic modulation F with Fourier coefficients χ(n)aₙ. The instrument combines translations and folds with a change of cusp. All sums over j use 0 through p−1.

- U g(z) = (1/p) Σⱼ g((z+j)/p) extracts coefficients at pn.
- V g(z) = g(pz). Thus P = I − VU deletes all multiples of p.
- W(n) g(z) = (√n z)⁻ᵏ g(−1/(nz)) reverses the cusp.
- H=Pf is obtained from F using the learned shifts. Set D = W(p²) H using level p squared and set R H = p⁻ᵐ P U D.

For a normalized level-one eigenform let X=aₚ/pᵐ. At indices pʲ times any index prime to p, the normalized local sequence starts at 1,X and obeys hⱼ=X hⱼ₋₁−hⱼ₋₂/p by the [Hecke coefficient relation](https://math.mit.edu/classes/18.783/2025/LectureNotes24.pdf#page=6). Its formal convolution inverse is (1,−X,1/p). Multiplying the recurrence proves cancellation at every order beyond the finite symbolic checks. Therefore

    H = f − aₚ V f + p^(k−1) V² f
    D = f/p − aₚ V f + p^k V² f.

Level-one inversion reverses the three normalized dilations exactly at scale p². Extracting indices pn for p∤n in D reads the first linear nonconstant return from that reversed polynomial. The full wave satisfies

    R H = −(1−1/p) X H.

For a primitive level-p source, [Atkin–Lehner theory](https://kimballmartin.github.io/mfs/mfs.pdf#page=141) gives W(p) f = w f and aₚ=−w p^(m−1) with w=±1. Here U f = aₚ f. Hence

    H = f − aₚ V f
    D = f/p + w p^m V f
    R H = w (1−1/p²) H.

These are identities of analytic functions, valid even at zeros. Only division needs a nonzero H. The [Deligne bound](https://kimballmartin.github.io/mfs/mfs.pdf#page=141) puts the level-one multiplier in the interval ±2(1−1/p)/√p. The separation from either possible outsider value is

    (1−1/p)(1−1/√p)² ≥ 0.042893…  for p ≥ 2.

Both factors increase with p. Even the smallest gap exceeds 2/64 + 0.001. The learner rounded the member envelope plus 1/64 upward to the next 0.001. Its cutoffs are 0.723, 0.786 and 0.732 for p=2,3,5. No outsider values enter this rule.

**The infinite L-function connection.** For either eigenform the gas for H is the Dirichlet series for f with its p-factor removed. If Λₕ(s)=(p/2π)ˢ Γ(s)Lₕ(s), then Λₕ(s)=iᵏ Λᴅ(k−s) in classical weight normalization. Substitute y ↦ 1/(p²y) in the Mellin integral on the imaginary axis. Both cusp expansions give exponential decay at the corresponding ends, so this integral continues the identity from absolute convergence. The return reads the p-once coefficients of the dual series D. Their common scale against the surviving coefficients carries the deleted local trace or sign. This uses spatial access to inversion. A finite Euler product does not supply that access.

## What happens to an arbitrary mixture?

This is a **post-test theorem**, separately checked by [exact matrix arithmetic](project.py). Take any f in the full level-p cusp space, with no promise it is an eigenform. Define A=W(p)−p⁻ᵏ U W(p) U. The two dilation identities for reversal give

    W at level p² applied to Pf = p^m V W(p) f − p^(−m) W(p) U f
    R P = P A.

Thus R acts directly on the visible functions. The invisible kernel is exactly V applied to level one. Indeed if Pf=0, g(z)=f(z/p) has period one. Its modular group contains the conjugate of Γ₀(p) with upper right entry divisible by p, hence the lower unit shear. This shear and the unit translation generate SL₂(Z). Its Fourier expansion vanishes at infinity. Conversely every such dilation disappears. Two different sources f and f+Vg then have identical masked waves at **all** locations. Even infinitely many further reads from this channel cannot resolve them.

On the quotient, the old space carries −(1−1/p)Tₚ/pᵐ. The two new sectors carry ±c for c=1−1/p². Let L be the characteristic polynomial of that scaled level-one Hecke operator. The gap guarantees L(±c)≠0. The three exact projectors are

    J₊ = (R+cI)L(R) / (2c L(c))
    J₋ = (cI−R)L(R) / (2c L(−c))
    Jold = I−J₊−J₋.

They act as one on their own sector and zero on the others by the eigenbasis decomposition. The old characteristic polynomial suffices even if some old eigenvalues repeat. On these spaces the largest degree needed is four. A single site ratio can be misleading for a mixture. For example, a nonzero combination of two same-sign newforms can vanish at a chosen point, taking its return with it. Adding this combination to an old wave leaves that site's ratio unchanged. The projector statement concerns functions, with no finite-noise stability promise for arbitrary mixtures.

| Weight | p | Original dimension | Lost | Old visible | Sign + | Sign − | Fourier indices through |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 2 | 5 | 2 | 2 | 1 | 0 | 12 |
| 24 | 3 | 7 | 2 | 2 | 2 | 1 | 24 |
| 24 | 5 | 11 | 2 | 2 | 4 | 3 | 60 |
| 36 | 2 | 8 | 3 | 3 | 1 | 1 | 18 |
| 36 | 3 | 11 | 3 | 3 | 3 | 2 | 36 |
| 36 | 5 | 17 | 3 | 3 | 6 | 5 | 90 |

The [rational check](projectors.json) uses the full period-deleted coefficient map through kp(p+1)/12. It has rank equal to the visible dimension, so these finite coordinates already distinguish visible functions. It checks the three projectors after P for idempotence, disjointness, ranks, the signed W and U actions and old annihilation by L. This establishes the algebra on 44 visible dimensions and the 15-dimensional kernel summed over six spaces. It does not entail 44 independent measurements or a proof of arbitrary spectral membership.

## Calibration, independent checks and costs

[Source](calibrate.py) evaluates Δ and genuine character twists by Gauss sums. There are 384 complex readings with the reference reused. [Inference](learn.py) reads the two rows per case on j/64+i/2. Inverting the horizontal DFT for n≤32 and undoing attenuation costs at most

    2 exp(πn) 10⁻⁸⁰ + (n+64)^7 exp(−64π)/(1−2^7 exp(−64π))

in rounding and aliasing, using |τ(n)|≤n⁷. Each bound is below 10⁻³⁴. Gaussian integrality fixes the coefficients and the reference has no zero among them. Any two periodic candidates of period at most 16 agreeing for 32 terms agree forever. To see this, shift the first period by the second and compare a full period of the first. The learner uses the smallest consistent period. It blocks further file opens, socket connections and process launches after loading the grid. This is a data-flow check within Python, without adversarial isolation.

On the q-shift grid Fourier interpolation fixes the multiplier at every surviving residue. Free choices at multiples of p change the translation weights by a constant within each index class modulo q/p. Every such pattern is attainable by the shorter Fourier transform. Canceling the most frequent weight in each class gives the exact smallest support for this linear inverse on this grid. The code works modulo the cyclotomic polynomial of order lcm(q,4) and checks every residue. The [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261222084230.md) raises a useful counterfactual. Could calibration disappear from the compiled device? At p=5 the two masks both take value 1 at residue 1, but take i and −1 at residue 2. No single fixed multiplier inverts both, even up to nonzero overall scale. This establishes dependence for this inverse, while allowing that a different classifier might skip the inverse.

[Construction](spaces.py) uses a separate weight-k cusp basis at each prime. With a=24/(p²−1), take A₀=η(pz)^(pa)/η(z)^a, B₀=η(z)^(pa)/η(pz)^a and n=k(p+1)/12. The products A₀ʲ B₀ⁿ⁻ʲ for 1≤j<n satisfy the [eta quotient criterion](https://users.wfu.edu/rouseja/cv/etaquos.pdf#page=2), with cusp orders j and n−j. They span by their distinct leading orders and the valence bound n with a required zero at the second cusp. Fricke exchanges j and n−j with factor p^(a(p+1)(n−2j)/4) since k is a multiple of 12. Exact U, W and T at the smallest other prime restrict to signed sectors. Simple eigenlines are isolated by disjoint rational root brackets. Spatial evaluation uses modular eta functions and the coefficient forecast uses series recurrences. The level-one spectrum uses the [prior T₃ basis](../blind_projection/waves.py). The projector check separately uses Δ and E₄ to compute the old polynomial. These checks share the transformation theory and the prime-level basis.

[Scoring](test.py) uses z=1/17+i and −1/11+3i/2. The sensor receives a point oracle, k, z and the pinned plan. Only the scorer sees the source and local coefficients. The stored real and imaginary ticks each have error below 10⁻²⁶. We use 1536-bit balls in spectral construction and 512-bit balls for sensing. There were 9,132 calls to twisted points before reuse. Let A₁ be the sum of absolute inverse-shift weights and B₁ the sum of absolute fold and inversion weights before those shifts. For absolute complex error ε per point a sufficient bound for 1/64 ratio error is

    ε < |H| / ( A₁ (64(B₁+|RH/H|)+1) ).

This follows by charging the numerator and denominator together. The table uses ε=2^(−bits) and the worst sufficient exponent at each site, evaluated after acquisition. It excludes positioning, calibration drift and hardware costs. Near a zero the needed precision can grow without bound.

From this directory with python-flint 0.9.0, Pillow and DejaVu Sans, run

    for stage in calibrate learn test project plot; do
      taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

Replay took 0.13, 0.15, 2.84, 0.14 and 0.36 seconds respectively with peak 45,168 KiB. The first projector check compared a zero matrix with scalar zero. Corrected to rank zero before recording its output. No test criteria changed. No external OpenCode review was available because managed Scratch could not allocate this turn. No proof-assistant verification.

**Frontier.** Can complex gas measurements alone realize this dual response with a certified finite error, without supplying a spatial oracle or assuming the missing local coefficient? This is the unresolved access question linking the [global compatibility problem](../global_compatibility/) to the [Picard tests](../picard_tail301/). The holomorphic proof gives no Picard occupancy guarantee.

Carrier: software_orbit
Geometry: kernel and spectrum of a compressed cusp transformation
Tape-native loop: calibrate, transform, separate and characterize the invisible directions
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
Hardware dependency: none
