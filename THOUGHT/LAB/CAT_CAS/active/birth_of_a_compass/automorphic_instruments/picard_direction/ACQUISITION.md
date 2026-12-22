# Continuing a prime-deleted spatial wave

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence

Research-Gate: diagnostic acquisition argument for a fixed panel. All infinite bounds are conditional on the parent enclosures and supplied automorphic laws.

## What the sensor receives

Use [the earlier Gaussian convention](../picard_transport/TRANSPORT.md), one representative x+iy per unit orbit with x>0, y≥0. Use the normalized positive branch c(μ)=C(μ)+d W(μ), with W signed under reflection. Given a target λ, only allowed oriented coefficients enter [the high samples](spatial.py). The chart conversion knows λ but never looks up the missing trace for use as the local factor. It chooses among 2+i, 3+2i, 4+i excluding the target norm, taking the largest available lower magnitude of W. For retained anchor m,

    d = √(1+C(m²)−C(m)²) / |W(m)|.

This follows from averaging the two prime-square recurrences. It does not use the deleted ideal. An octant row stored in the upstream files is shared by conjugate indices. A permitted conjugate depends on the same chart coordinates as the missing coefficient. The provenance is deletion at the oriented coefficient interface, not re-solving the original eigenvalue problem from partial data.

[filter.py](filter.py) records the permitted indices, enclosures and center. Each mask is evaluated in a separate process with a file guard. Every norm through 484 is enumerated and the permitted support checked exactly. No later reconstruction process reads the parent tables. The emitter originally requested the filename used by the guard's denial self-test. It stopped before transmitting anything. The corrected emitter uses a byte-identical private copy of the packet permutation named order.json. [audit.py](audit.py) checks the original algorithm hashes by reversing only this filename change. The isolated reader receives neither name.

## High samples and unknown translates

Write u=log Y, ρ=√N=|λ|, L=log ρ and w=exp(−4i arg λ). With r in the certified window, define

    G(u) = Y⁵ Σ_{λ ∤ μ} c(μ) conjugate(μ)⁴ exp(πr/2) K_ir(2π|μ|Y).

Let F include all indices. The [spatial fourth-harmonic inversion](../picard_pair/PAIR.md) gives F(−u)=conjugate(F(u)). Use coprime multiplicativity and define bⱼ=c(λʲ)/ρʲ. Then

    F(u) = Σ_{j≥0} bⱼ wʲ G(u+jL),     b₀=1,   |bⱼ|≤j+1.

The bound follows from [the local root argument](../picard_transport/TRANSPORT.md). No values of the higher powers are supplied. At small positive v up to 0.16 both G(v+jL) and G(−v+jL) are measurable. Subtract the conjugate expansion at −v from the expansion at v to obtain a homogeneous real system D b=0. Keep both quadratures except the zero real row at v=0. Withhold the pair at index 3 from the reflection equations. The direct value G(−3Δ) is removed before any reconstruction. Positive G(3Δ) remains visible.

## Eliminating the inaccessible side

[continue_wave.py](continue_wave.py) uses the supplied determinant-one recurrence b₁ bⱼ=bⱼ₊₁+bⱼ₋₁/N, with b₋₁=0. Applying it in the absolutely convergent expansion yields the spatial identity

    G(u) = F(u) − w b₁ F(u+L) + (w²/N) F(u+2L).

For v≥0 define Aⱼ(v)=wʲG(v+jL). For v<0 use conjugate(Aⱼ(−v)). Thus F(v)=A(v)·b. Define the tridiagonal operation (T A)ⱼ=Aⱼ₋₁+Aⱼ₊₁/N, taking A₋₁=0. For each low sample use the row

    A(u) − w T A(u+L) + (w²/N) A(u+2L).

This is linear in the unknown sequence. It is the local recurrence, applied before integration. The code never inserts a fitted trace into a full-wave critical-line answer. It does rely on the recurrence and on an implicit calibration of that very trace.

Set M to the nonconstant columns of the midpoint defect matrix and U to the midpoint of the solve (MᵀM+10⁻⁸ I)⁻¹Mᵀ. This is just a choice of real row multipliers. Recompute E=UD with interval D. Starting with b₀=1 and |bⱼ|≤j+1, intersect each unknown with −(Eⱼ−eⱼ)·b four times. Every feasible sequence survives because E b=0. For a desired row v, intersect v·b and (v−mid(v₁: ) E)·b, padding for all omitted shifts in the constant columns of D and v. The same procedure bounds the held spatial value and the entire integrated row. The singular values or numerical accuracy of U are never treated as a proof.

## Error accounting

* **Spatial samples.** At Y≥exp(−0.16)>0.85, use the [earlier shifted K bound](../picard_completion/LAW.md) for spectral motion through 10⁻¹⁰. With α from the fixed list and v=x sin α the derivative costs exp(66α−v)(α√(π/(2v))+1/v). Use direct 512-bit Arb at the center or the unshifted bound 10⁴⁶ exp(−x) for x>155. For shell l≤|μ|<l+1 the coefficient sum including the fourth power costs at most 3(l+1)⁸ from lattice count and |c(μ)|≤√2 |μ|². Charge shells from l=22 inclusive with α=1.1. At t=2πY sin α use first term 3·23⁸Y⁵ exp(66α−22t)√(π/(44t)) and geometric ratio (24/23)⁸ exp(−t). Intermediate boxes round outward at 10⁻¹⁶.
* **Mesh.** Δ=L/ceil(56L). On the strip |Im u|≤0.6 and Y=exp(Re u)≥1, the absolute bound for F is B Y⁵ exp(−4.8Y), B=6·2⁸·10⁴⁶. Indeed the unshifted contour gives 2π cos(0.6)>4.8 and successive shell majorants shrink by a factor below 1/2. Reflection bounds the other half by analytic continuation of the conjugate identity. Each edge integral for F costs ≤2B·24/4.8⁵. For G shift the three F terms horizontally, charge 1+2+1/N≤4 and exp(0.6·2.25) from the frequency. Fourier contour shift and summation charge twice this edge cost divided by exp(2π·0.6·56)−1.
* **Ends.** Use at least [−4−2L,4] on the mesh. Beyond each end every F argument after reflection has Y>54. The decreasing real envelope B Y⁵ exp(−6Y) is bounded there by P=B·54⁵ exp(−324) with log slope at most 5−324. Integral comparison costs ≤8P/319 including both ends. Together the mesh and end costs are below 10⁻²⁰. The independent full-wave reference uses step 1/60, folds only F and uses the same conservative budget.
* **Translate truncation.** If m is the last positive mesh index, h the number of calibration steps and k=L/Δ, retain J=2+ceil((m+h)/k) unknowns. For j≥J−1 every G translate needed in the expansion beyond the column cutoff is already above log height 4. Set values beyond that height to zero in the rows. The first omitted value costs at most P, then the ratio is at most (√2)⁵ exp(−6·54(√2−1))<0.01. This holds also for the first dropped shift within the retained columns. Since J≤15, with weights j+1 each such shifted sum costs <100P. Include conjugation, both sides of the defect and both neighbors of the recurrence with a common 10⁶P<10⁻⁴⁵ allowance. [Numerical bounds](bounds.json) check the constants.

## Reader and grading

For j=±1,…,±9 integrate against exp(iju/4). If the rectangle contains zero, send an erasure. Otherwise normalize by the signed modulus of its midpoint, forget absolute sign and round outward. The reader receives the resulting box, which retains directional uncertainty. It never ranks candidates by width. For each proposed trace a and q in [the local model](GEOMETRY.md), require Im(J conjugate(1+q²−a q))=0. At fixed a the extremes occur at the four corners. Keep the union of half-lines where some corner is nonpositive, then the analogous nonnegative set. Each lower affine bound pays six times its slope uncertainty since |a|≤√17+1/√17<6. This is a necessary test. A unique survivor is meaningful given that a true solution is promised. Several survivors need not be genuine waves.

The [reference](reference.py) opens the complete charts after the calls are sealed. It folds F directly and applies the withheld local polynomial for grading only. Intersections test consistency. The two computations use the same radial kernel code, parent spectral input and structural laws.

Carrier: software_orbit
Geometry: continuation of a deleted angular wave and projective phase on the critical line
Tape-native loop: filter before calibration, eliminate unknown shifts, seal directions, infer prime, open reference
Repro: bash replay.sh
Hardware dependency: none
