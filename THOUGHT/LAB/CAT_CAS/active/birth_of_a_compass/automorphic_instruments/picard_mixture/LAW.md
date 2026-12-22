# An infinite angular gas identifies a finite mixture

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector

Research-Gate: diagnostic mathematical proof and counterexamples. No optimization.

**Claim.** Fix a nonzero multiple n of four and orient the Gaussian plane. Take any finite complex linear combination of distinct unit-invariant, normalized, spherical joint Hecke cusp eigenforms at full Gaussian level with real spectral parameter r≥0. Use the common Fourier and L normalization below. Delete every shell whose norm shares a factor with any fixed positive integer B. All remaining order-n shell sums uniquely determine the combination, with its nonzero weights and branches, up to reordering. Equivalently one may supply the entire complex deleted Dirichlet function in its half-plane of absolute convergence.

**Conservation of rank.** If the reduced mixture has K components, the largest rank of any finite matrix of remaining shell values Y(uv), with every row index coprime to every column index, is exactly K. A finite witness for the lower bound always exists. There is no bound here on the largest prime one will need. An arbitrary finite transcript of linear readings cannot certify a global upper count if the admissible number of components is unrestricted.

These are deductions using established structure. [De Clerck, Hartnoll and Yang, equations 79–94](https://arxiv.org/pdf/2507.08788#page=19) supply the unit convention, real Hecke traces, reflection and Euler products. They already point out recovery of a **single** form from one suitable angular L-function. The questions addressed here are erasures, finite sums and the exact difference between a lower witness and an upper guarantee. No novelty claim.

## Step 1. The arithmetic survives one oriented projection

For a normalized pure form f, write

    b_f(m) = Σ_{μ modulo units, |μ|²=m} c_μ(f) exp(−i n arg μ)
    L_{f,n}(s) = Σ_m b_f(m) m^(−s/2),   b_f(1)=1.

The first sum counts Gaussian associates once. The coefficients c_μ are in the unit-normalized Hecke convention. The angular signal of a mixture is the linear combination of these individual coefficient series. An arbitrary spatial slice at one height of a superposition with different r has different Bessel weights and is not this signal. Coefficients are multiplicative at coprime **rational** norms by unique factorization and the coprime Hecke law. Uniqueness of absolutely convergent Dirichlet coefficients follows by isolating the first different term along the positive real axis.

For a split rational p and π above it, θ=arg π,

    b_f(p) = (c_π+c_conjπ) cos(nθ) − i(c_π−c_conjπ) sin(nθ).

Both multipliers are nonzero. Otherwise π/conjπ is a root of unity, impossible for nonassociate primes. Hence the oriented complex value determines both real traces. Inert p gives a single prime at m=p² and ramified 2 gives one at m=2, with known unit phases. Use these m as the elementary address t(p) of each rational prime. Equality at the retained elementary addresses implies equality of the entire deleted series for pure forms by prime-power recurrence.

## Step 2. Two distinct pure forms disagree away from every finite ban

Let P_{f,n}(s) be the product over primes π above B of (1−c_π z+z²) where z=exp(−i n arg π)|π|^(−s). The deleted gas is H_n=P_{f,n} L_{f,n}. Equality of two H_n functions implies equality of their negative-order partners because traces are real. Use the meromorphic continuation and the full-level reflection

    G_r(s) L_n(s) = G_r(2−s) L_{−n}(2−s),
    G_r(s) = π^(−s) Γ((|n|+s−ir)/2) Γ((|n|+s+ir)/2).

The γ arguments and common scale are supplied. Far enough to the left the reflected right side is finite and nonzero by absolute convergence and the Euler product. A finite product P has no zeros sufficiently far left either, since its leading local powers dominate uniformly. Thus the zeros of H_n there are exactly the gamma pole ladders −|n|−2j±ir, double at r=0. Equality forces the same r. This is an identity argument, not a numerically stable continuation procedure.

For that r the gamma terms cancel in a comparison of the two reflected H ratios. Each inverse polynomial satisfies

    P_{f,−n}(2−s) = C_B(s) P_{f,n}(s−2),
    C_B(s) = Π_{π above B} exp(2i n arg π) |π|^(2(s−2)).

This follows by taking z to its reciprocal, and C_B is common. Therefore the quotient of the two candidate P_n products is 2-periodic in s. Shift to the right by positive even integers. Both products tend to one, so the quotient is identically one. All equalities can first be taken off zeros then continued. This also gives an exact reconstruction expression. With

    D(s) = C_B(s) G_r(s) H_n(s) / [G_r(2−s) H_{−n}(2−s)]
         = P_n(s)/P_n(s−2),

we have P_n(s)=lim_{J→∞} Π_{j=1}^J D(s+2j)^(−1) by telescoping. Full L, prime traces and Fourier expansion now coincide. Thus distinct forms disagree at some elementary address outside every finite ban. Angular order zero fails this argument at the step of labeling the two split traces. Its cosine sums admit the actual reflected rivals in the experiment.

## Step 3. A finite certificate against any fixed finite list

Write Y(m)=Σ_i w_i b_i(m), with K different forms and nonzero weights. Fix one target i. For each rival j pick a fresh rational prime p_j outside the ban at which it disagrees with i. On arguments coprime to these addresses let E_p send a function Y(m) to Y(t(p)m). Evaluate

    [Π_{j≠i} (E_{p_j} − b_j(t(p_j)) I) Y](1)
        = w_i Π_{j≠i} (b_i(t(p_j)) − b_j(t(p_j))).

Only squarefree products of **distinct elementary addresses** enter. This kills every other branch and never kills i. In particular the difference of two proposed finite mixtures cannot vanish everywhere. For K potential branches, at most K−1 addresses per test word suffice if one knows where to look. This bounds word length, not sample count or the prime cutoff. The formula is a proof of separation using a rival list, not a blind choice rule.

The [Lean proof](Mixture.lean) verifies this elimination over a field for abstract letters and arbitrary finite forbidden lists. FormalGen also checks the multiplication identity for the filter and the two-tag moment determinant. [Receipt](kernel.json) includes an intentionally rejected theorem mutation. Number-theoretic hypotheses and interval computations are outside that kernel proof.

## Step 4. Rank and a constructive blind search

Any such finite matrix H has form U diag(w) Vᵀ for U_{ui}=b_i(u), V_{vi}=b_i(v), so rank ≤K. Apply the filter argument for all targets to obtain a finite row family whose columns are independent. Ban every prime just used and repeat for columns. Choose K independent rows and K independent columns. Their H is invertible. The argument survives any finite deletions and also gives two disjoint full-rank families even when all amplitudes sum to zero.

With a tight upper count, a blind exact reader can enumerate legal minors until one reaches that count. For unused m coprime to all chosen rows and columns,

    H_m H^(−1) = U diag(b_i(m)) U^(−1),    (H_m)_{uv}=Y(umv).

Successive fresh prime addresses refine the joint eigenspaces until all are lines. A finite set suffices because every pair eventually disagrees. Scale the columns using the unit row (include it in the chosen independent rows, possible since it is nonzero). Then the unit column gives w by linear solve. Further coprime queries recover all remaining b_i outside the enlarged ban. Step 2 determines the functions uniquely from that infinite remainder. This gives finite branch separation under a tight count and exact data, not a finite algorithm for arbitrary new spectral parameters. Near-coincident eigenvalues can still spoil conditioning. Our finite run uses the cheaper special structure of two reflection pairs instead of this general search.

## Why a finite count needs a promise

Allow arbitrarily many normalized eigenforms and arbitrary complex weights. There are infinitely many choices in this setting. The compact-resolvent odd chamber gives infinitely many spectral parameters, and joint decomposition in the unit-invariant sector supplies normalized Hecke forms. Fix the realized branch of a deterministic adaptive policy taking m complex linear readings. Choose m+1 fresh forms outside the current support. The m linear constraints leave a nonzero signed or complex combination of these forms invisible on that branch. Include any extra linear normalization in the count. Adding it leaves the first reading unchanged and inductively forces the same choices, replies and stopping decision. Repeat on fresh disjoint sets for arbitrarily many extra components. By Step 3 these are different infinite gases. For randomized policies this is pathwise after fixing the coins. This proof does not address positivity-constrained mixtures, nonlinear oracles or a known finite spectral catalogue.

This answers the [Canon's projection question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) in one setting. The rank of the whole family survives every finite prime ban. A particular finite view can only put a floor under it. Changing angular order to zero can lower even the infinite rank.

Carrier: software_orbit
Geometry: rank of a single angular channel on superpositions of Picard eigenforms
Tape-native loop: enclose a second line, read angular shells, identify branches, challenge at withheld norms
Repro: bash replay.sh
Hardware dependency: none
