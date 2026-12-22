# Four Picard waves in one angular channel

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector

Research-Gate: diagnostic mathematical proof and one designed mixture. No optimization. The 76-level synthetic lane remains frozen.

**The data require at least four normalized Hecke components.** This is a lower bound from one angular channel. A second, separately computed spatial enclosure gives the same lower bound. A four-component ceiling would make the count exact. Recovering the weights used the stronger promise of two reflection pairs. The reader was given no centers, component coefficients, mixture weights or spectral labels.

![Measured magnitudes and recovered branch weights](FOUR.png)

The [general proof](LAW.md) is the larger result. With known full-level structure, the entire oriented gas at one nonzero angular order divisible by four separates arbitrary finite mixtures even after banning finitely many primes. Their number is the maximum rank over matrices built from coprime products. Finite observations can witness a lower bound. Without a count or other substantive restriction, even an adaptive sequence of finitely many linear observations cannot exclude extra signed components.

This extends the [spatial erasure result](../prime_interactions/PICARD.md) to an angular measurement for finite Hecke sums. The previous result admitted arbitrary smooth full-level cusp waves but required all retained spatial modes. The assumptions change. Neither argument concerns a measured astrophysical black hole.

## Two occupied windows

The original 301 centers were numerical candidates. The first [occupation proof](../picard_occupancy/OCCUPANCY.md) certified a unique odd line in the window with center 64.45547594040859. This experiment took the next entry in order. In the same Dirichlet chamber, the interval of radius 10⁻¹⁰ around **64.53829090844316 contains exactly one line**, with parameter distance ≤2.6353551907×10⁻¹¹. This brings coverage to two of the 16 original windows. No claim is made about completeness between or outside them.

[Design](INCLUSION.md) · [Proposal and certificate](occupy.py) · [Trial](trial.json) · [Enclosure](occupied.json) · [Odd coefficients](odd.json)

The new trial is a rational 327-mode sum. Its construction is untrusted. The pinned [continuum proof](../picard_occupancy/verify.py) bounds the floor trace by 2.13254045×10⁻¹³ with 160 nodes per axis, order 72 Taylor enclosures and the continuum remainder. Perturbing the (3,1) coefficient by 0.1 gives a wall error >0.045. With trial norm >0.13745 and harmonic lift norm ≤ half the floor bound, the actual eigenvalue lies within 3.231881488125×10⁻⁹ of the trial eigenvalue. Divide by 125 and add the rational trial-center offset, charging both outwards.

The [301 integer closure](../picard_tail301/STUDY301.md) was recomputed at this center and matched its three original intervals. With anchor A₂₁=1 it bounds the supremum by 432 and gives 171 low intervals. The uniform template radius is at most 0.051938507248301, including 0.005049 kernel motion, 0.000045953186429 low excess and the full feedback term. The anchor norm exceeds 0.05822. Two different normalized eigenvalues or a multiple eigenvalue would allow orthogonal modes. Their distance would exceed √2 × 0.05822 while the template gives at most 2 × 0.051939 / √8. This contradiction proves isolation. The analytic hypotheses and proof of all constants are those of the [first occupation proof](../picard_occupancy/OCCUPANCY.md).

Apply the [Hecke transport](../picard_transport/TRANSPORT.md) separately at each center, with a=2+i. The even partner is g=(T_a−T_conj(a))ψ/2. The two normalized joint eigenforms have coefficients C(m)±d W(m), where C and W are the coefficients of g and ψ. Both formulas for d², via C(a²), C(5) and via W(a³), agree in positive intervals on both lines. The new d² lies between 0.5221282 and 0.5221311. The proof singles out an even partner, without excluding unrelated even states. One odd eigenline per energy and four joint branches across two energies are consistent counts.

## What the Compass received

[Plan](PLAN.md) · [Emitter](emit.py) · [Packet](packet.json) · [Reader](reader.py) · [Sealed forecasts](predictions.json)

The mixture is an explicitly constructed linear combination of two real reflection pairs in the coefficient convention of [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=21). It is not a single Laplace eigenfunction. Mixing occurs at the level of normalized L-functions. The reader sees 20 complex intervals for the angular order 4. All multiples of 169, 221 and 289 were deleted upstream. No coefficient label at these norms entered the emitted packet. This finite test keeps the primes 13 and 17 themselves. The stronger whole-prime deletion statement in the general proof uses the entire remaining infinite function. The source knows the underlying solutions. Their inversion equations couple the entire wave.

For pure form i, denote its order-four shell by bᵢ(m), summed once per Gaussian unit class. For the mixture Y(m)=Σ wᵢ bᵢ(m), build H whose entries are Y(uv) for

    u in 1, 2, 5, 10          v in 1, 9, 13, 17.

All cross pairs are coprime. Each component contributes wᵢ bᵢ(u)bᵢ(v), a matrix of rank at most one. The computed determinant has modulus **above 0.02243**. On these enclosures the inverse row-sum bound certifies full rank under any further entry perturbation smaller than 0.00246 in complex modulus. Removing any one component yields a singular exact matrix and all four interval controls include zero. Radial order zero is identical on reflected partners, so it has rank at most two here. The rank lower bound applies to rivals consistent with the stated shell errors. An alternative with arbitrary tail size need not meet the same error model for a finite filter.

### How 20 intervals relate to an infinite gas

One possible readout is 154,001 complex samples at s=10+i j/2, −77000≤j≤77000, each within 10⁻²⁰, reused for all 20 shells. Multiply by n⁵ exp(i j log(n)/4) and sum with Gaussian weights exp(−j²/(2w²))/(w√(2π)), w=7000. The [bound](sensor.json) is below 3.28×10⁻⁹. We charged 10⁻⁸ per coordinate. **The packet uses rigorous output enclosures for this operator.** It does not contain a measured sequence of 154,001 full infinite gas values. A [direct implementation check](samples.py) actually ran that many steps on a 42-shell finite midpoint signal. Its maximum error was below 10⁻¹⁶, a check of the filter only.

Here is the error accounting. The [transport tail estimate](../picard_transport/TRANSPORT.md) gives |c_μ|≤√2 |μ|². At most √m representatives occur at norm m. For a mixture with sum of absolute weights one, the absolute contribution at real part 10 is ≤2 m^(−7/2). By Gaussian Poisson summation the infinite filtering kernel at u=log(n/m)/4 is Σ_k exp(−w²(u−2πk)²/2). For unequal m≤10¹⁰ and n≤170 the distance to every image exceeds 1/700. This follows from log(171/170)/4 and the upper endpoint log(10¹⁰)/4. The nearest two terms and their rapidly decreasing tails sum to <4 exp(−50), also bounding the noncentral images at equality. Truncating beyond 11 standard deviations costs ≤2 exp(−121/2)/(11√(2π)). For larger m charge kernel magnitude two and integrate the majorant. The low series Σ m^(−7/2)<2. Multiply by 170⁵ and include twice the sample tolerance. No assumption on independent noise enters.

### How the reader finds the weights

The ramified prime 1+i has real order-four phase −1. Within each reflected pair the same real number x=−c_(1+i) appears. At 1,2,4,8 the responses are 1, x, x²−1, x³−2x. Hence the first four ordinary moments are

    m₀=Y(1),  m₁=Y(2),  m₂=Y(4)+m₀,  m₃=Y(8)+2m₁.

Use the real parts. With pair sums A,B and distinct tags x,y, the moment determinant equals AB(x−y)². Solve for x+y and xy by the recurrence m_{j+2}=(x+y)m_{j+1}−xy m_j. For odd n, (Y(2n)−yY(n))/(x−y) isolates the weighted first pair. The other pair follows by exchange. This uses 5,13,17,25 and their doubles. The 16 entries of H and these moment equations together use exactly 20 distinct norms.

Within a pair denote the weight sum by A and difference by D. At a split prime π of norm p, write the traces C±δ and θ=arg π. The weighted first response is 2AC cos(4θ)−2iDδ sin(4θ). The real part of the square response divided by A equals

    (1+2 cos(8θ)) C² + (2 cos(8θ)−1) δ² − 2 cos(8θ).

At π=2+i, δ>0 by branch definition. Obtain δ from the square and hence D, both weights and all remaining directed traces. A vanished contrast or coincident tag blocks this reader. The angular orientation, Hecke relations, two-pair hypothesis and identification formulas were supplied. The reader inferred the count lower bound, tags, amplitudes and arithmetic values. The tags distinguish the energies here. Inferring numerical spectral parameters and the functional equation from scratch remains open.

## Predictions and independent controls

[First grading](results.json) · [Second plan](RETURN.md) · [Spatial forecasts](spatial.json) · [Even inversion](second.py) · [Spatial scores](spatial_results.json)

| Quantity | Center versus entire reference interval | Full propagated error below 0.03 |
|---|---:|---:|
| Two tags, four weights, twelve directed traces | 18/18 | 18/18 |
| Three imaginary shell sums and two spatial odd amplitudes | 5/5 | 5/5 |
| Follow-up branch coefficients in the three omitted shells | 40/40 | 38/40 |

The first 23 central errors were all below 0.000452. The inferred weights in increasing tag order were 0.375, 0.0625, 0.0625 and 0.5 to within 10⁻⁸. Labels within each pair are by the larger trace at 2+i. At norm 221 the reader predicted imaginary part −0.8656431 against a direct odd interval inside [−0.865647,−0.865639]. Treating the whole mixture as one product missed by more than 0.172. Interchanging the two spatial directions missed by more than 0.863. Those directions are (3+2i)(4+i) and (3+2i)(4−i). Predicting their individual odd contributions from shell sums tests the angular projection itself.

**Leakage audit.** The initial invocation of the old transport audit tried to check W((3+2i)²), a withheld square. The access check stopped the emitter before any packet existed. The [initial hashes](panel.sha256) and [corrected hashes](repaired.sha256) show that the plan and reader stayed fixed. Only the anchor square and cube formulas are needed. The emitter now uses those directly and keeps the same weight draw. [Used norms](sensor.json) exclude every withheld multiple. The reader restricts file opens after imports. This is a code-level guard. Bounds and labels were known to the author. No external blind replication occurred.

The second plan's trailing space after 'computation.' was stripped after replay. Its original SHA256 was `303f0bd4c4248e63686c770457745b24bef543807e4ae6717ea2317ec521ce37`.

The main emitter computes even coefficients by the anchor action. At 130 and 170 it also uses the common ramified factor. As a separate check the follow-up recomputed the rank from raw cosine and sine enclosures without completing those entries by products. The old first even table and the newly computed second use [even inversion](../picard_pair/PAIR.md). For the new line the even growth cap is 432(√5+1/√5)/2 <600 times |m|, so the multiplier 1200 on the common 301 prices suffices. The second process's Lab read guard allowed only the center list and 301 producer after loading its prerequisites. The independent determinant modulus exceeds **0.02409**. All 20 intervals overlap the first packet. The sources share analytic assumptions and centers.

This extended check followed the initial grades, including the odd squares. It was sealed before computing the second even table. It is not another fresh experiment. The worst point error against the full spatial grade was below 0.000024. Dropping the −1 in the prime-square relation missed by more than 0.9999. The two propagated misses are conjugate copies of the same norm-289 square at the second center. Its measured trace near 1.76044 is squared. The worst enclosure difference reaches 0.04608. All 40 intervals still overlap. This is a precision shortfall, not a contradiction of the recurrence.

## Reproduction and remaining gap

Run `bash replay.sh` beside this file with the Lab Python environment, python-flint 0.9, NumPy, SciPy, Pillow and Lean 4.35 through FormalGen. The trial and mixture are retained. Replay verifies their consequences without redrawing. The first window is an inherited certificate. The new inclusion, isolation, filter, forecasts, second even table, grade, figure and [Lean checks](kernel.json) replayed on one low-priority thread. The full replay took about 78 seconds on this host. FormalGen verifies three algebraic results in [Mixture.lean](Mixture.lean). The automorphic argument, spectral enclosures and observation software are outside that proof. OpenCode review could not start because managed Scratch allocation could not identify an active turn.

The [Canon](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) asks what a change of boundary can reveal. Here a single angular choice changes the rank while arbitrarily many linear readings cannot remove a missing count assumption. The next discriminating experiment is to remove the supplied reflection pairing and the ramified tag, then demand an independently checked measurement that chooses between two surviving decompositions. Additional decimals on the two reflected square forecasts would not answer that question.

Carrier: software_orbit
Geometry: rank of a single angular channel on superpositions of Picard eigenforms
Tape-native loop: enclose a second line, read angular shells, identify branches, challenge at withheld norms
Repro: bash replay.sh
Hardware dependency: none
