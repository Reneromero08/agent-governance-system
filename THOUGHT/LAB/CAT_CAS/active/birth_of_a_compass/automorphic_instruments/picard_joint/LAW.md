# A nonvanishing vector that points in every complex direction

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds

Research-Gate: diagnostic theorem and falsifiers. No optimization. This is a proof conditional on the inherited occupied Picard branch, with exact inequalities on its certified input intervals.

## Which signal?

Take the [third normalized Picard branch](../picard_unpaired/REPORT.md) at r=64.64224840134801±10⁻¹⁰. We inherit the full-level Gaussian Hecke equations and the odd-sector isolation. No even-sector simplicity assumption is needed. On the right use the infinite product Gₕ(w) with twist exp(−ih arg p) and weight q^(−w/2) at the ideal with generator p and norm q. Let

    w=σ+iT,       Zₕ=log Gₕ − log G₋ₕ,       Z=(Z₄,Z₈).

Use the holomorphic Euler logs. [Root bounds](../picard_transport/TRANSPORT.md) ensure normal absolute convergence for σ>3. Flipping the whole hand negates Z. A nonzero Z distinguishes the two orientations given the reference pair, without supplying an absolute name for the positive hand. Inert and ramified terms cancel. At σ≥4.5 each |Zₕ|<1/4 by [integer bounds](exact.json). A tie between the two nonzero values at order h is equivalent to Zₕ=0. A zero of a general linear combination means a loss of that contrast, without any implication that an individual L-function vanished.

For a split rational prime q let p be its representative in the open first octant, z=exp(−4i arg p) and c=C(p)+dW(p), e=C(p)−dW(p). The third window has W(4+i)=1 and d²=C(4+i)²−C(17). With P₀=2, P₁(c)=c, Pₖ₊₁(c)=cPₖ(c)−Pₖ₋₁(c), the sum of the kth powers of the two Euler roots is Pₖ. Subtract the two [local log expansions](../picard_turn/LAW.md) at opposite angles. For n=qᵏ the contribution to Z is

    i aₙ n^(−w/2) (1,uₙ),       aₙ=2(Pₖ(c)−Pₖ(e)) Im(zᵏ)/k,
    uₙ=2 Re(zᵏ).

The double-angle identity is the key. The same complex phase multiplies both components. The three leading slopes are u₅=−14/25, u₁₃=−238/169 and u₁₇=322/289. A separate phase choice per angular order would invalidate this vector law.

## Upper bound on the number of channels

The [two projected inequalities](DUAL.md) yield

    max(|Z₄|,|Z₈|) > 0.001 · 5^(−σ/2)       for σ≥4.5.

This applies even on the larger torus of phases, one free unit multiplier per split norm with its powers locked. It implies absence of common zeros. For the comparison itself, define Pᵣ=(Z₈−r Z₄)/(1+|r|). Choose r=u₁₇ through

    σ* = 9 + 2 log(23/25) / log(5/13) ≈ 9.1745277032,

then r=u₁₃. For σ≤9 the first bound in [the proof](DUAL.md) from convexity applies. Above 9, x=(5/13)^((σ−9)/2) is decreasing. If x≥.92 the first projection gives scaled modulus at least .0398·.92−.0356=.001016. If x≤.92 the second gives at least .01535−.01555·.92=.001044. A narrow overlap [.9199,.921] tolerates rounding in that decision. Both measurements enter either projection.

### Independent accounting

[Arb](joint.py) and [integer arithmetic](exact.py) use different prime enumeration, arithmetic and interval propagation. For each projection they enclose the first eight powers of all 44 split primes through 484. For k≥m, m=9 there and 1 otherwise, the reciprocal root bound implies |Pₖ|≤q^(k/2)(1+q^(−k)). Write a=(σ−1)/2, t=q^(−a). The unscaled omitted mass in either coordinate is bounded by 4(1+1/q)tᵐ/[m(1−t)]. The same bound holds on either normalized projection by the triangle inequality, with no assumption about the direction of any unmeasured term. For the sum beyond N=100000 include all integers and use

    4(1+1/N) N^(1−a) / ((1−N^(−a))(a−1)).

In the integer route coefficients are rounded outward in units of 10⁻¹⁸. Trigonometric factors come from exact Gaussian integer powers, and positive fourth roots use two integer square roots and outward rounding. `fourth_exponent` is 2σ. Angular slope and prime norm are supplied. No claimed gain involves learning them in this run.

## Why every constant row fails

This is the converse. Fix any complex row (α,β)≠(0,0). Write f(u)=α+βu. Scale the row so max(|f(u₁₃)|,|f(u₁₇)|)=1, possible since the slopes differ. Affine interpolation shows |f(u₅)|≤1 and |f(u)|≤2 on [−2,2]. The latter follows by bounding (|u−u₁₃|+|u−u₁₇|)/(u₁₇−u₁₃) at both endpoints. If f(u₅)=0, then |f(u₁₇)|=1 and |f(u₁₃)|=2312/4563.

Write F=α Z₄+β Z₈. Its first surviving term has norm p=5 ordinarily and p=13 if f(u₅)=0. In the latter case the powers of 5 start no earlier than 25. Fix σ=4.5. These are the [rational bounds](scalar.py) on the two cases.

| First p | Entire local p contribution, upper | Later fundamental, lower |
|---|---:|---:|
| 5 | .001511 | .005590 at 13 or 17, whichever has unit visibility |
| 13 | .003942 | .005590 at 17 |

To verify the upper bounds, put X=p^(−9/4). At 5 and 13 both local traces have absolute value below 2, so the local roots lie on the unit circle. The first magnitude is 4d|W| X |Im z| |f(uₚ)|. The second uses c²−e²=4CdW and costs ≤16 |C|d|W| X² after allowing |f|≤2. (In fact 8 suffices.) From the third onward pay 16 X³/[3(1−X)]. The lower bounds need only the first coefficient at a later prime.

**Winding obstruction.** Multiply each term at qᵏ by λ_qᵏ for a unit complex λ_q. Fix the phases other than at p and the indicated later prime q. The sum excluding p, as a function of λ_q, has first Fourier coefficient exactly the indicated q fundamental. Its supremum is at least this magnitude, by integrating against the inverse character. Choose and hold a phase attaining at least that magnitude. As λ_p runs around its circle the entire twisted F at σ=4.5 stays in a disk missing zero, so the winding number is zero. For all sufficiently large real σ the first surviving term dominates uniformly in λ_p by absolute convergence and its strictly smaller norm. It is linear in λ_p, so the winding number is one. Continuity forces a zero at an intermediate σ for some shared phase assignment.

Freeze those phases. The twisted F is holomorphic and not identically zero by its first term. Enclose this zero in a disk strictly inside Re w>4.5 with positive minimum modulus on the boundary. As in [the vertical-limit argument](../picard_turn/ZEROS.md), finitely many prime phases suffice for uniform approximation on that circle, since the tail converges absolutely. Unique factorization makes the finite prime logarithms rationally independent. Each nonconstant Fourier character of their vertical flow has vanishing time average. Approximating a bump function gives arbitrarily large positive times with all the required phases close. Rouché transfers the zero to the original scalar function in infinitely many disjoint translated disks. This step applies separately to each fixed scalar. It would not transfer a simultaneous zero of two functions.

**Consequence.** The map w ↦ [Z₄(w):Z₈(w)] visits every point of the complex projective line infinitely often. For a target [a:b], use the row (b,−a) and the fact that Z never vanishes. In particular every positive-degree homogeneous polynomial in the two coordinates has a zero, by factorization over the complex numbers. A nonlinear real statistic such as |Z₄|²+|Z₈|² can stay positive but erases the sign. Rows varying with σ are outside the fixed-row claim. Scaling, exchanging hands, or an invertible constant complex change of basis preserves the projective conclusion.

## Transfer and limitation

For each other window use [the archived masses](../picard_turn/cross.json). On σ=4.5 denote the norm-5 magnitude in order four by A and the two absolute remainder budgets by B₄,B₈. The scaled projected lower bound is at least

    5^(9/4) (|u₅−r|A − B₈ − |r| B₄)/(1+|r|).

Every relative remainder decreases farther right. [Both rows pass](switch.json) on each of the three, with worst lower bound above .036. These windows are counterexamples to a universal two-channel requirement. Even order four alone separates there. The third window forces the minimum of two fixed linear outputs for the entire panel, or a menu of two rows with one chosen from σ alone.

The analytic arguments are written mathematics. [Lean](Joint.lean) checks the angular and affine algebra and the last two inequalities of the projection argument, including the switch. Occupancy, interval arithmetic, convergence, winding and Rouché are outside that certificate.

Carrier: software_orbit
Geometry: shared prime phases and linear projection of two angular log contrasts
Tape-native loop: derive prime directions, eliminate one contribution, certify the remaining gap against infinite tails
Repro: bash replay.sh
Hardware dependency: none
