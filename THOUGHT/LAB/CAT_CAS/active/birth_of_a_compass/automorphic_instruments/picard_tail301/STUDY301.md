# Study 301. Can the infinite tail rescue a reversed prime?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves

Research-Gate: diagnostic retrospective conditional exclusion. One frozen design, no tuning or promotion.

**Zero of 48 alternatives survive.** Across the 16 archived locations, every qualifying nonzero odd wave must have the same relative orientation as the two archived even fits. At a fixed r in those windows the odd wave space has dimension **at most one**. Existence remains open. An empty interval would pass every exclusion test here.

![Relative prime signs and the smallest ratio](TAIL301.png)

| Half-width in r | Largest ε, rounded up | Both ratios signed | Reversals excluded with reference uncertainty | Cyclic mismatches |
|---|---:|---:|---:|---:|
| 10⁻¹⁰ primary | 0.000150 | 16/16 | 48/48 | 16/16 |
| 10⁻⁹ | 0.000211 | 16/16 | 48/48 | 16/16 |
| 10⁻⁸ | 0.000825 | 16/16 | 48/48 | 16/16 |
| 10⁻⁷ | 0.007002 | 16/16 | 48/48 | 16/16 |

These are nested tests of the same 48 alternatives. The nearest approach to a sign change is A₃₂/A₂₁ at r₀=64.45547594040859. The primary enclosure is [−0.003777622682212, −0.003775704728028]. Even at ±10⁻⁷ it is [−0.003993240199096, −0.003560087211144]. Reversing 3+2i alone requires a positive ratio. Every other coefficient was allowed to help.

The key number is ε. It bounds how much of the full wave's size can be explained without the first prime after eliminating the other coordinates. The two omitted tails cost at most 10⁻¹⁵ S per inversion pair and 0.000107284497694 S on the fundamental domain. With residuals and spectral uncertainty added, ε stays below one. Across even the widest windows S ≤ 10,593 |A₂₁|. This bound is deliberately loose. It proves that the first prime is a valid normalization without assuming any of the 16 fitted amplitudes.

## Question and quantifiers

The [graph and board handoff](../../../../../_refactor/handoffs/PRIMONSWARM-20261222040130.md) records 16 numerical candidates in [Study 300](../picard_global300/STUDY300.md), each with three rejected relative branch exchanges. The earlier projection allowed arbitrary *retained* nuisance coefficients. Here the competitors may change all other modes at once, starting with low frequencies, and the entire infinite remainder. We do not treat the earlier fitted coefficients as observed boundary values.

Take a nonzero bounded odd Picard cusp wave in the symmetry class of [Study 270](../one_digit/STUDY270.md). Let S be the finite, positive supremum of its absolute value. Assume periodicity, inversion, reduction of the supremum to heights y ≥ 1/√2, and the expansion

    ψ(u,v,y) = Σ A_ab y K*_r(2πρ y) f_ab(u,v)
    ρ = √(a²+b²),  a > b > 0,  K*_r(x) = exp(πr/2) K_ir(x)
    f_ab = sin(2πau)sin(2πbv) − sin(2πbu)sin(2πav).

Use the common real convention for the coefficients. Our A absorbs the factor of four in the earlier code. The ratios are unchanged. A complex common phase also cancels. The inference to arithmetic uses [Study 286](../one_digit/STUDY286.md)'s paired assumption, under which the three half-gaps d are proportional to (A₂₁,A₃₂,A₄₁). The analytic test itself uses neither the even coefficients nor an assumption that a particular prime coefficient is large.

The statement is universal **if such a wave exists in the given interval**. No count of eigenvalues or proof of occupancy was imported from the lower windows of 270. Neither the center strings nor the even matrices are certified spectral data. A real center outside the tested intervals, another symmetry sector or another pairing model would be a different question.

## Bounding infinitely many coefficients

The argument adapts the [270 enclosure](../one_digit/field270.py) to higher r and new geometry. For x>0 shift the bilateral form of [DLMF 10.32.9](https://dlmf.nist.gov/10.32.E9) by i(π/2−α), 0<α<π/2. The vertical sides vanish by exponential decay. With v=x sin α and 64<r<66, the scaled integrand is bounded by exp(66α−v cosh t). Differentiating with respect to r at fixed x costs at most α+|t|. The Gaussian bound cosh t ≥ 1+t²/2 gives

    |K*| ≤ exp(66α−v) √(π/(2v))
    |∂r K*| ≤ exp(66α−v) [α√(π/(2v))+1/v].

At the fixed argument x=r₀−2 the Arb enclosure at r₀ minus the derivative allowance for 10⁻⁷ verifies xK*>4√2π. On the unit torus ‖f_ab‖₂²=1/2. Project at y=x/(2πρ) separately for each mode. Then |A_ab| y K* ≤ √2 S by Cauchy–Schwarz. Consequently **|A_ab|≤ρ S/2** at every frequency. This argument uses the expansion at all heights. It assumes no local temperedness or fitted normalization.

For j≤ρ<j+1 count at most (j+1)² positive ordered pairs. As |f|≤2, the absolute contribution in units of S at any height ≥h is bounded by

    b_j = (j+1)³ h exp(66−t j) √(π/(2t j)),   t=2πh sin(1).

Indeed y times the shifted kernel envelope decreases once 2πρ y sin(1)>1/2. From J onward the ratio is at most ((J+2)/(J+1))³ exp(−t) < 1. Sum the geometric series including the possibly double-counted boundary. Use twice this allowance at (J,h)=(42,1/2) for a pair of locations and once at (22,1/√2) for the entire fundamental domain. Absolute values let every omitted term help an alternative.

## A finite witness against any completion

The first heights h are .50 through .71 in .03 steps. Pair each with h′ in {.51,.57,.63,.69,.74,.79,…,1.29}. The radius t=√(h/h′−h²) makes the inversion denominator t²+h² equal h/h′. At angles (2j+1)π/160 for j=0,…,19 let (u,v)=t(cos θ,sin θ). Inversion sends (u,v,h) to (−u h′/h,v h′/h,h′). Oddness gives a **sum** at the two positive horizontal radii equal to zero. Points outside a fundamental tile are allowed by periodicity. These 2,560 constraints come from the model without seeing a new wave.

Use [proof301.py](proof301.py). Keep 655 columns through radius 42. The first 171 through radius 22 suffice to bound S with a controlled remainder. A floating singular-value decomposition proposes multipliers for each low coordinate, leaving the first column free. All actual payments are then checked with integer matrix products. The selected singular values affect tightness only. Here is the exact accounting.

* Q=10¹⁵. Arb at 512 bits encloses the spatial factors h f and the scaled kernels at the center. Each is rounded with error <1/Q. For x>130 the analytic envelope certifies rounding to zero. The spatial factor has absolute value ≤2.58 and the kernel is checked below 5 in magnitude. For the two products and the final rounding of their sum, 32/Q per matrix entry is conservative.
* Each entry of the derivative matrix D is rounded **up** in units 10⁻⁹ using the two shifted derivative bounds and spatial factors inflated by one tick. For half-width δ the entrywise charge is 32/Q + δD. The code rounds up again in the integer product. The pair tail is a separate charge against S.
* Let C be the rounded matrix and w one row of proposed integer weights divided by 10¹⁴. Write pᵢ=−(wC)₀ where 0 denotes the first coordinate A₂₁. For j≠0 use Eᵢⱼ=|1ᵢ₌ⱼ−(wC)ⱼ| plus the propagated entrywise charge. The first column has the entrywise charge only. With pair tail T, every wave obeys

      |Aᵢ−pᵢA₀| ≤ Σⱼ Eᵢⱼ |Aⱼ| + ‖w‖₁ T S.

  The integer weights define w exactly. No extra claim about the floating solve or its rounding is needed.
* Start with the exact anchor symbol and |Aⱼ|≤(⌊ρ/2⌋+1)S on all other coordinates. Substitute the inequality six times on the low block, retaining the cap for higher columns. Each finite substitution is valid without a convergence assumption. The result is |Aᵢ−pᵢA₀|≤aᵢ|A₀|+bᵢS. The saved triples are pᵢ,aᵢ,bᵢ in units of 10⁻²⁹.
* Bound each low spatial basis over y≥1/√2 by minimizing the shifted height envelope over valid shifts. Combining low coefficients and the global tail yields S≤M|A₀|+εS. If ε<1, then A₀ cannot vanish since S>0. Only now divide to obtain the signed ratio intervals with radii aᵢ+bᵢM/(1−ε). The verifier independently rechecks every sign with the rounded-up M and ε.

A second nonproportional real odd wave at the **same** parameter would let us cancel A₂₁ by linear combination. The combination would obey all the same homogeneous constraints. Thus a successful contraction proves dimension at most one at each fixed r, even before asking which prime signs it carries. It does not preclude two different eigenvalues in a window.

## What is invariant?

A linear functional extracting A₂₁ has a trivial kernel on each admissible fixed-r solution space. That is the coordinate-independent content of the dimension bound. Under an invertible basis change the functional has to move with the basis. The individual signs still require a dictionary identifying the primes.

In the paired model, the observable relative signs are the signs of the off-diagonal entries of ddᵀ. Along any closed chain they multiply to +1. More generally, consistent nonzero pair signs on a graph with c connected components leave 2^(c−1) orientations modulo simultaneous exchange. Propagate a root sign along a spanning tree in each component. Cycles check consistency, while flipping one whole component leaves every recorded edge unchanged. Here two edges from 2+i already span the three primes. The third is a consistency check. Local unordered pairs or diagonal entries alone leave all four orientations possible. A simultaneous reversal always survives.

## Leakage, controls and limits

The [plan](PLAN301.md), [extractor](centers301.py) and proof code were frozen in f4d482475. The extractor reads the pinned primary search and retains only its accepted r strings. The [guard](guard301.py) restricted Python open events inside the Lab to the code, plan and centers until the proof was computed. All nine attempted prohibited reads failed. The audit covers these scripts at the Python level. The location selection itself comes from Study 300 and its outcome was already known. This test is retrospective.

The [enclosures](proof301.json) and [comparison code](verify301.py) were sealed in 7e4428554 before grading. Both location grids fall within the primary windows. Two separate even fits agree on every edge sign. The [grade](verdict301.json) checks the signs with integer inequalities, checks the global reversal and its complements, and compares each candidate with both fits. A zero dual cannot exclude any flip. Keeping only squares cannot distinguish any flip. A cyclic shift breaks 16/16 matches. This control detects misbinding here, without establishing a unique labeling across the whole archive.

For each flip, take the largest conflicting normalized off-diagonal magnitude after taking the smaller of the two grids on each edge. The smallest such witness is ≥0.002744351784, over 27 times the stipulated ±0.0001 entry perturbation. That perturbation tests the comparison and supplies no estimate of actual even-fit errors. The result constrains relative signs. It does not certify the archived matrices, exact coefficient values, or an infinite L-function identity.

The next meaningful falsifier is an independent existence and localization test. A validated quasimode would need a residual bound tight enough to put spectrum of the right symmetry within one of these same windows. A miss would remove that candidate from the physical interpretation even if its conditional bound remained valid.

## Replay

From this directory use a managed disk-backed environment with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0 and DejaVu Sans.

    bash ../compass_cpu.sh -O -W error centers301.py --check
    bash ../compass_cpu.sh -O -W error guard301.py --check
    bash ../compass_cpu.sh -O -W error verify301.py --check
    bash ../compass_cpu.sh -O -W error plot301.py --check

The second command regenerates the integer multipliers, checks the residuals and repeats all ball calculations. The third checks the sealed results and their relation to the archive. Numerical library changes can change the proposed multipliers and their fingerprints. Full proof construction including geometry took 78.96 s at 409,844 KiB peak on one low-priority CPU thread. The full replay took 73.80 s at 409,972 KiB and matched byte for byte. Extraction, comparison and plotting each took under two seconds. This excludes the earlier archive acquisition, environment setup and review. No new spectral search or speed claim.

Carrier: software_orbit
Geometry: inversion duals and orientation constraints
Tape-native loop: reconstruct all witnesses and check integer residuals from the frozen list of centers
Repro: bash ../compass_cpu.sh -O -W error verify301.py --check
Hardware dependency: none
