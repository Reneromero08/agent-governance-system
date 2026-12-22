# A variance test for spectral presence

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains

Research-Gate: diagnostic proof after a fixed two-component test. The many-component extension and three-component falsifier are follow-ups on the same data.

## What survives the observer

Fix a common h in {0,4,8,12,16} and let k=82+h. Feed the spatial observer of [Bounds](BOUNDS.md) a positive superposition of unit-normalized cosine projections of the seven occupied Picard parents. Model the raw error per normalized component, or per unit total positive amplitude by linearity. All components share a single calibrated height grid. Downstream, allow a common multiplicative factor C D^s, C,D>0. The two statistics are

    K₀ = J₈₂ J₈₆ / J₈₄²          K₁ = J₈₄ J₈₈ / J₈₆².

They eliminate both nuisance parameters. Conversely any pair of positive responses with equal K₀ can be matched exactly through the first three coordinates by this freedom. Solve for D² from the ratio of consecutive readings and then C from the first. This does not allow an independent shift per component.

Strip the nonunit terms temporarily. Weight each component by its share of the initial radial moment H(k,r). Set X=k²+r², d=4(k+1), e=d+8. With m=EX, v=Var X, w=E[(X−m)³], the successive normalized readings after removing powers of 4π² are

    1, m, U = E[X(X+d)], T = E[X(X+d)(X+d+e)].

This follows by the gamma recurrence. Write q=K₀−1=(dm+v)/m² and K₁=mT/U². Every pure radial response lies on the same curve at fixed h,

    F(K₀) = 1 + (e/d) q/(1+q).

**A one-sided defect.** Expanding the difference gives the identity

    U² (K₁ − F(K₀)) = m w − m v (e + 8m/d) − (1+e/d) v².

[Lean](Spread.lean) checks the cleared polynomial, the support identity and gain cancellation. The choices of measure, moments and inequalities are mathematical arguments outside Lean.

On any positive distribution supported on [L,R] of width W, w≤Wv. If W<e+8L/d, the right side is strictly negative for every nonzero variance. For W≤L we also have v≤W²≤Wm, hence

    F(K₀) − K₁ ≥ α v,
    α = (e+8L/d−W) / (R³ (1+(d+W)/L)²).

This bound applies to a continuum as well as to a finite list. It only controls the radial part. Positivity and common calibration matter. For instance a signed choice of masses 2 and −1 on two nearby points has negative algebraic variance, so the one-sided argument breaks. Far-separated positive supports need a separate bound on skewness.

## From radial shape to the infinite series

Each actual moment differs from its radial term by less than 4·10⁻¹² relatively, including the arithmetic series, mesh and declared measurement errors. Positivity preserves this relative bound under addition. The absolute change in either K is below 2·10⁻¹¹ by multiplying two upper factors and dividing by two lower ones, using K<1.1. The spatial projection is linear before errors. Display rounding is at 10⁻²⁴.

[Exact rational checks](proof.py) compare every frozen interval with its center-model value, including the error above, using E=4.6·10⁻¹⁰ for the combined allowance. The seven support windows have X radii below 1.4·10⁻⁸ and total width below 67. The possible K₀ values including v≤W² cannot enter any other h template. For a match at center x of the same h,

    |q − d/x| ≤ E,   |K₁ − (1+e/(x+d))| ≤ E.

Since F has derivative at most e/d, simultaneous acceptance forces

    v ≤ E (1+e/d) / α = V,
    |m−x| ≤ V/d + E R²/d.

Assume the alleged window is absent. For interior centers let A,B be the upper and lower edges of the neighboring windows. Every possible X then satisfies (X−A)(X−B)≥0. Taking expectations forces v≥(m−A)(B−m). The minimum over the permitted m occurs at an endpoint. This contradicts V for every interior center and h. Even in the closest comparison the lower bound exceeds 9.10 and the upper bound is below 4.26. For exterior centers the mean alone is impossible. See [rational margins](proof.json), with columns h, center ID, upper variance, lower variance and upper mean displacement, last three in thousandths rounded against the proof.

**Conclusion.** A passing pair of curvatures forces positive mass in the indicated window under this model. Neither multiplicity nor purity follows. For any strictly accepted pure response, continuity admits a sufficiently faint second component. The curve also accepts an arithmetic-free radial response, so the test cannot discover the Euler law.

## Testing a different invariant on the same pixels

Choose i<b<j. For t the initial radial share of i, q(t)=d/m + t(1−t)g²/m² where g=Xⱼ−Xᵢ and m=Xⱼ−tg. The derivative is ≥g(d−g)/R². Endpoint responses bracket the target, even with the bounded arithmetic changes. By continuity an exact K₀ match exists for the actual noiseless linear stencil. No discrete search assumption is needed.

The [share certificate](proof.py) bisects the ideal equation 64 times. It expands the bracket by the allowed q error divided by the minimum derivative. Moving each X by δ changes the mean by ≤δ and the variance by ≤4Wδ, so the extra q allowance is (d+4W)δ/L²+2W²δ/L³. Changing from radial to actual moment shares costs <10⁻¹⁰ from the relative envelope. The diagonal observable is linear in these actual shares. Checking both endpoints against inherited coefficient intervals, including their padding, separates all 175 cases by more than 0.0343. This includes exact analog matches and any first-stage acceptances for those pairs.

**Counterexample beyond pairs.** Take target 3 and sources 0,4,6, with zero-based IDs. Set the high-side source to a continuous positive mixture of 4 and 6 including either endpoint. Its K₀ stays below target by the radial derivative bound for that pair, the separation of the centers and the same error envelope. Source 0 stays above. For each fixed high-side mixture vary the share of 0. The exact matching equation after clearing K₀ is a quadratic with opposite endpoint signs, hence has exactly one interior root, varying continuously. At one end the matched pair (0,4) undershoots the target diagonal, at the other (0,6) overshoots it. [The signed interval check](audit.py) verifies these signs for every h. Somewhere strictly between, both K₀ and the diagonal agree exactly. Common gain and dilation then match the first three moments and the diagonal simultaneously. The variance argument still excludes that mixture at the fourth moment. Here the diagonal is the measured prime proxy including aliases. The same signs hold for the ideal norm-two coefficient with the same first-moment weights.

Carrier: software_orbit
Geometry: Mellin curvature under dilation and the projection to a Gaussian residue class
Tape-native loop: compress raw samples, predict a pure window, challenge through a discarded channel
Repro: bash replay.sh
Hardware dependency: none
