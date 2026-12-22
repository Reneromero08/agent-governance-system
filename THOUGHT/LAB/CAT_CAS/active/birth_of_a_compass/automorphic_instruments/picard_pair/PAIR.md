# Equal intensity can hide opposite phase

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error pair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window

Research-Gate: diagnostic theorem and retrospective comparison on one occupied window. No tuning, new band, or change to the frozen synthetic lane.

**All six agreements are nonzero.** The two angular gas functions on the [occupied Picard line](../picard_occupancy/OCCUPANCY.md) have a common magnitude above 0.242 wherever they agree on s=1+it, 0 ≤ t ≤ 12. On that entire segment at least one has magnitude above 0.127. Their zeros are simple and disjoint. These bounds use the unit-normalized Gaussian Euler series, with one representative per unit orbit and the exponent |m|⁻ˢ.

![Individual angular functions, equality, opposite phase and zeros](PAIR.png)

| Event on the closed segment | Count | Observable consequence |
|---|---:|---|
| Same complex value | 6 | No precision in this channel at that t resolves orientation. |
| Opposite complex values | 9 | A phase reference separates them. Intensity alone loses the sign. |
| Same intensity | 15 | Exactly the union of the first two rows. |
| Zero of order +4 | 9 | Order −4 remains nonzero. |
| Zero of order −4 | 8 | Order +4 remains nonzero. |
| Joint zero | 0 | The signal pair never disappears. |

The orientation convention is the positive gap at a=2+i, with angular factor exp(−in arg m). Changing global convention exchanges the last two individual counts. The previous [six zeros](../picard_mellin/MELLIN.md) belonged to the odd difference. The individual zero counts here are new to this record. No conclusion about off-line zeros, larger heights, other spectral parameters or physical black holes follows.

## The invariant behind the count

Let L₊ and L₋ denote the angular orders +4 and −4 of the same normalized joint eigenform, equivalently the two reflected branches at order +4. At s=1+it the **same** nonvanishing factor M(s) makes both real. Write

    M(s)L₊(s) = E(t) + B(t),     M(s)L₋(s) = E(t) − B(t).

E is even in t and B is odd. Thus the squared magnitude difference is 4EB/|M|². At B=0 even perfect phase information leaves an ambiguity. At E=0 a detector discarding phase treats opposite values as equal. A branch vanishes on a different line, E=±B. These statements apply to any pair made real by a common nonzero factor. The **absence of a shared zero** makes the four lines disjoint along this trajectory. It is a quantitative result here, not a general assumption.

The vector (E,B) stays more than 737 from the origin in completed units. It rotates in both directions. Crossing the negative real ray at a downward zero of B counts +1 and an upward crossing counts −1. The three negative-ray crossings contribute +1, −1, +1. Starting on the positive ray, the path ends in the third quadrant. Its continuous change of polar angle therefore lies between π and 3π/2. This is an open-path angle change. It is not a zero count from the argument principle.

## Constructing the correct even signal

The [plan](PLAN.md) used the first window, center 64.45547594040859, half-width 10⁻¹⁰. We inherit the [spectral inclusion and simplicity](../picard_occupancy/OCCUPANCY.md), the unit-invariant Gaussian Hecke and reflection conventions in [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=21), and the [transport argument](../picard_transport/TRANSPORT.md). Let ψ be the odd wave with W(a)=1. Its coupled even partner g=(T_a−T_conj(a))ψ/2 has C(1)=1. The eigenforms have coefficients C(m)±d W(m), with d>0. We require no uniqueness in the entire even sector.

From [301](../picard_tail301/STUDY301.md), |W(m)| ≤ 334 |m|/2. The two upward and at most two downward Hecke neighbors then imply

    |C(m)| ≤ 334(√5+1/√5)|m|/2 < 450 |m|.

This is the one growth bound needed to ensure that g is covered. [even.py](even.py) solves the cosine-sector inversion inequalities without loading odd or even coefficient tables. Unit normalization, reflection, the center and the analytic growth bound are supplied. The Python read hook allows only the pinned 301 source and center file within automorphic_instruments during construction. It checks three denied reads. Replay reads its saved output before this guard for comparison. This is a code-level check, not sandbox isolation.

Use the 2,560 inversion pairs of [the Mellin reader](../picard_mellin/MELLIN.md). For m=a₁+ib₁ take a₁≥b₁≥0, a₁>0. After dividing the Fourier field by four, the real basis is

    cos(2πa₁u)cos(2πb₁v) + cos(2πb₁u)cos(2πa₁v),

halved on axes and diagonals, whose orbits have half as many elements. Even inversion subtracts the second spatial value. Negating that row preserves absolute derivative charges. The basis bound 2 and the shell count (j+1)² used by 301 still hold. Keep 726 modes through radius 42. The 301 integer witness gives a three-term record pᵢ,aᵢ,bᵢ for each low coordinate, in units 10⁻²⁹. Use only |Cᵢ−pᵢ| ≤ aᵢ+900 bᵢ. The factor 900 pays for the growth cap and both omitted tails. No inference from the optional odd sup-norm closure enters the even bounds. [208 coordinates](even.json) through radius 22 are enclosed.

As an arithmetic check, use the independently bounded odd coefficients on the same spatial grid and the exact formula

    2 C(m) = W(am) − W(conj(a)m)
           + [a divides m] W(m/a) − [conj(a) divides m] W(m/conj(a)).

All 44 eligible intervals overlap for 5|m|² ≤ 484. Omitting the two divisor terms leaves 36. These tests share the spectral center, geometry and underlying inversion code. Overlap checks consistency. They do not independently certify the spectral assumptions.

## Even completion and the two branches

Write y=exp u, ρ=|m|, K*(x)=exp(πr/2)K_ir(x) and sum over the closed octant. With multiplicity w=1 on axes and diagonals and 2 elsewhere, define

    Fₑ(u) = y⁵ Σ w C(m) (a₁⁴−6a₁²b₁²+b₁⁴) K*(2πρy).
    E(s)  = ∫ Fₑ(u) exp((s−1)u) du.

Here E(t) above denotes the value at s=1+it. The polynomial is ρ⁴ cos(4 arg m). The fourth horizontal cosine harmonic first occurs at degree four in the Taylor expansion at the vertical axis. Its coefficient is proportional to Fₑ/y⁴ by expansion of the plane waves. The height shift under spherical inversion depends only on horizontal radius, so lower harmonic terms cannot contribute angular order four. Thus Fₑ(u)=Fₑ(−u). The integrand decays rapidly in both directions. Direct spatial evaluations at u=±1/14 overlap and exclude opposite sign.

By the [Bessel Mellin identity](https://dlmf.nist.gov/10.43#E19), first for Re s>3, then by analytic continuation,

    M(s) = exp(πr/2) Γ((s+4+ir)/2) Γ((s+4−ir)/2) / (4π^(s+4)),
    E(s) = M(s)(L₊(s)+L₋(s))/2.
    M(s)(L₋(s)−L₊(s))/(2i) = 2d I(s).

I is the earlier odd Mellin integral. Its parity gives B(t)=2d Im I(1+it). E(s)=E(2−s) and I(s)=−I(2−s) now give the exchanged completion law directly on this pair. The critical values are real after common completion by the cosine and sine integrals. This derivation uses spatial symmetry from the start. Finite measurements did not discover or verify an unrestricted global identity.

At 10+i the two spatial boxes overlap their corresponding [infinite gas boxes](../picard_transport/transport.json) and both exclude the exchange. No archived gas values enter [the integration](pair.py). The comparison occurs in [audit.py](audit.py).

## Numerical enclosure and counterchecks

The even kernel uses the same 512-bit radial enclosures and shifted derivative estimates as [the odd calculation](../picard_mellin/MELLIN.md). There are 172 retained squared radii. Multiplicity times coefficient is bounded by 900ρ, below the 1000ρ allowance. The omitted shells from j=22 onward therefore fit the same envelope. The low end is different. The unit mode requires both a term at u=0 and a longer integration interval.

On |Im u| ≤ 0.6 put Y=exp(|Re u|). The absolute envelope starts at shell 1. Its successive ratio is at most (3/2)⁷ exp(−4.8)<1/2. The entire integrand, including the bound for one t derivative, is dominated by

    A exp(7.2) Y¹⁵ exp(−4.8Y),     A = 2·1000·2⁷·10⁴⁶.

Use step 1/56 through u=4. The strip integral is bounded by 2A exp(7.2)14!/4.8¹⁵. Multiply by 2/(exp(2π·0.6·56)−1) for the infinite trapezoidal error. The remaining real sum costs ≤2A·54¹⁴ exp(−324)/5 using exp(4)>54 and the log slope of Y¹⁴ exp(−6Y). The combined allowance is below 10⁻²⁴. The odd channel keeps its earlier separately checked remainder.

[The paired tape](pair.json) holds degree-24 Bernstein intervals for both real components on each unit panel. For the finite even cosine sum with weights v_j and nodes u_j the Taylor value error is at most Σ |v_j| u_j²⁵/25!, and the first derivative error uses 24! instead. Add the trapezoid allowances and the odd errors scaled by 2d. The resulting common fees are also valid for each sum and difference. Coefficient balls additionally include field and normalization uncertainty.

* [Subdivision](segment.py) encloses values and derivatives separately by integer, outward-rounded de Casteljau splits. Differentiate before splitting. Each of the 3,072 closed cells is covered. Consecutive cells unresolved for sign have one common strict derivative sign and opposite signs at their outer boundaries. The odd origin is exact. This counts simple roots, including any lying on a subdivision seam. [Exact brackets](segment.json) are integer multiples of 1/256.
* [Second calculation](audit.json) uses the same polynomial intervals, evaluates them directly at rational midpoints and bounds each cell by the first-order Taylor estimate with the Bernstein second-derivative bound. It agrees on all four counts and every bracket intersects its counterpart. Both methods put √(E²+B²) above 737 everywhere. They are different verification algorithms on a shared analytic certificate.
* [Observation classes](events.json) include all 32 disjoint event brackets. The equality at zero counts once. At agreements the smallest certified |E| exceeds 1,408. The [chart](PAIR.png) uses midpoint reconstructions, not another sample search.

For conversion to gas magnitudes put x=(r+t)/2 and z=(r−t)/2. Use the [half-integer gamma identity](https://dlmf.nist.gov/5.4#E4) with recurrence. The exponential in M cancels against the cosh denominators up to a factor bounded by 2. For c=1/4,9/4 the product (c+x²)(c+z²) is at most (c+r²/4)² since t²+8c<2r². Thus

    |M(1+it)| ≤ (1/4+65²/4)(9/4+65²/4)/(2π⁴) < 5800.

The larger of |E+B| and |E−B| is at least √(E²+B²). Divide by 5800 for the stated bounds. They concern magnitudes, not the precision needed to resolve nearby orientations.

## Replay and scope

Use NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0 and Pillow 13.0.0 with DejaVu Sans for plotting. In this directory run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in even pair segment audit observe plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

The first four replays took 18.28, 3.70, 0.78 and 0.38 seconds respectively with a 389,000 KiB peak. Observation and plot replay also passed. These costs exclude the inherited proofs and initial archive. The evidence consists of written arguments with executable integer and interval checks. No proof assistant or independent spectrum acquisition. OpenCode could not start on this automatic turn because no managed Scratch allocation was attributable. The checks ran locally.

**Next falsifier.** An on-line count can miss a symmetric pair of off-line zeros. Use the newly accessible complex completion to count zeros independently along a closed contour, with explicit boundary clearance. Compare the winding count with the certified line count in exactly the same height range. A surplus would need localization before interpretation. This finite rectangle test could not settle any unrestricted hypothesis.

Carrier: software_orbit
Geometry: common phase, sum and difference, intensity and angular orientation
Tape-native loop: invert the even wave and check both branches on continuous panels
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error pair.py --check
