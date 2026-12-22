# All 17 zeros accounted for in a finite height range

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error contour.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: argument principle on the certified angular pair
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window

Research-Gate: diagnostic proof on the same certified window. No optimization or new spectral acquisition.

For one Gaussian Picard eigenform, the two angular functions have **exactly 9 and 8 zeros** respectively over all real parts for 0 ≤ Im s ≤ 12. All are simple, on Re s = 1 and disjoint. We use the length convention |m|⁻ˢ, one representative per unit orbit and the positive orientation at 2+i. This is a computer-assisted calculation for a specific eigenline. The number 17 counts zeros of these angular functions, not Picard levels.

![Winding on the boundary and the independent line count](CONTOUR.png)

The [line calculation](../picard_pair/PAIR.md) could have missed a pair away from the line. We computed a second total on the enclosing boundary without using any root brackets. Each arc carries one of four signs per function. Once justified on the whole arc, these signs determine an integer that cannot change as the unseen curve moves inside the permitted half-planes.

| Order | Boundary turns | Simple line zeros | Remaining multiplicity | Lower bound on completed magnitude on the perimeter |
|---|---:|---:|---:|---:|
| +4 | 9 | 9 | 0 | 9479.749101 |
| −4 | 8 | 8 | 0 | 24.721471 |

## Why these totals suffice

Use the [occupied odd chamber](../picard_occupancy/OCCUPANCY.md) at 64.45547594040859 ± 10⁻¹⁰, its [Hecke partner and normalization](../picard_transport/TRANSPORT.md) and the [parity integrals and completion](../picard_pair/PAIR.md). The Gaussian Hecke laws and the spatial symmetries are supplied, following [De Clerck, Hartnoll and Yang](https://arxiv.org/pdf/2507.08788#page=19). In these conventions

    Λ±(s) = M(s)L±(s) = E(s) ∓ 2i d I(s)
    M(s) = exp(πr/2) Γ((s+4+ir)/2) Γ((s+4−ir)/2) / (4π^(s+4)).

Both completions are entire by double exponential decay, and Λ±(2−s) = Λ∓(s). The [gamma factors](https://dlmf.nist.gov/5.2#i) have no zeros and their poles have imaginary parts ±r outside this height range. The zero counts of L and Λ thus agree throughout it.

1. For σ = Re s ≥ 4 the linear coefficient bound |cₘ| = O(|m|) gives absolute convergence since the Gaussian lattice has O(R²) points up to radius R. At each prime p the Hecke recurrence sums to 1/(1−cₚX+X²), with |X| = |p|⁻σ. Multiplying the absolutely convergent local series by this denominator gives one, hence each local factor is finite and nonzero. The sum over primes of absolute deviations from one is bounded by the absolute sum over all nonunit terms. The Euler product is nonzero. Reflection excludes σ ≤ −2.
2. Inside the rectangle [−2,4] + i[0,12], the [argument principle](https://homepages.uc.edu/~herronda/complex_analysis/Texts/Intro2ComplexAnalysis.pdf#page=262) counts all zeros with multiplicity. There are no boundary zeros by the bounds below. The certified simple roots exhaust the total. By reflection the lower half has the exchanged counts, so each branch has 17 simple zeros in |Im s| ≤ 12 and none on the real axis.

## How to verify the arcs

Follow the [plan](PLAN.md). Put z=s−1, h=1/56, uⱼ=jh, aⱼ=hFₑ(uⱼ), bⱼ=2dhFₒ(uⱼ). Include a through j=224 and b through j=168, setting later b to zero. The finite approximations are

    P±(z) = a₀ + Σⱼ≥₁ [aⱼ(exp(zuⱼ)+exp(−zuⱼ)) ∓ i bⱼ(exp(zuⱼ)−exp(−zuⱼ))].

The [odd](../picard_mellin/MELLIN.md) and [even](../picard_pair/PAIR.md) strip estimates hold uniformly here. On |Im u| ≤ 0.6 the new weight is bounded by exp(7.2)Y³ with Y=exp(|Re u|), below the allowance Y⁹ exp(7.2) in both estimates. Thus the [whole-line trapezoid bound, Theorem 5.1](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf#page=16) and the existing real tail bounds give a combined absolute error at most (1+2d)10⁻²⁴. The node balls separately enclose spectral uncertainty, omitted spatial coefficients and arithmetic roundoff.

Let ℓ be an arc length in the input rectangle and x the maximum absolute real part of z on it. The second derivative of P along that straight edge in unit speed has magnitude at most

    D = 2 Σⱼ≥₁ uⱼ² (|aⱼ|+|bⱼ|) cosh(xuⱼ).

Linear interpolation on the edge has error ≤ Dℓ²/8 in each coordinate by the two-point remainder. [The generator](contour.py) rounds the sum of this charge and the analytic error upwards in ticks of 10⁻⁶. Each [record](contour.json) stores the left vertex in z units of 1/4096, the two complex endpoint boxes there and the outgoing charge. The list is cyclic. Each accepted edge has a coordinate with both endpoint intervals strictly beyond the charge on the same side of zero. All 96 edges passed for both branches. The displayed clearances are conservative bounds for this subdivision, not estimates of the closest zero.

## Why four symbols work

E, N, W, S mean respectively positive real part, positive imaginary part, negative real part and negative imaginary part. Each continuous arc has an argument lift less than a quarter turn from its label's direction. Consecutive labels cannot be opposite because they share a nonzero endpoint. Lift each new label by the shortest quarter step, including zero steps. At the common endpoint the two argument intervals overlap in a single consistent lift. Closing the cycle, the total signed step count divided by four equals the winding. This argument applies to any continuous closed curve with such a cover.

[The integer checker](degree.py) verifies orientation, extent and every signed inequality. It also counts crossings of four rays for two different polygons obtained from opposite box corners. Each polygon is homotopic to the actual image in the same edge half-planes. Reversals give the opposite degree. Dropping a corner, erasing the first clearance guarantee without moving any vertex, and passing a diameter through zero all fail. The last control follows [the earlier KBQA audit](../../../../../_refactor/handoffs/KBQA-20261215134944.md). The [two words](degree.json) require 384 bits at two bits per symbol given the cyclic order. That describes the labels only. Certifying them requires the enclosures, analytic bounds and prior work.

**Counterexample to a shortcut.** Even exact values at every sampled vertex and both reflection identities need not force the answer. Let V be the finite vertex set in z coordinates, and set

    P(z) = ∏ᵥ∈V (z²−v²)(z²−conj(v)²),   c = P(1+i/2),
    H(z) = (1−P(z)/c)(1−P(z)/conj(c)).

Here c is nonzero. H is real-coefficient and even. Multiplying both entire functions by H preserves every vertex reading, their exchange under z ↦ −z and their reality on the critical line. It adds zeros off that line, including at s=2+i/2. This alternative need not satisfy the Euler laws or the growth and arc bounds. The counterexample isolates what goes wrong if the observer keeps point samples and reflection alone. The [earlier Euler obstruction](../global_compatibility/GLOBAL.md) addresses a different class of alternatives.

## Replay and scope

From this directory use python-flint 0.9.0 and Pillow 13.0.0 with DejaVu Sans. The degree checker alone uses the standard library.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in contour degree plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

The contour replay took 6.20 seconds and 33,636 KiB peak, excluding earlier certificates. The [segment](../picard_pair/segment.py) and [midpoint](../picard_pair/audit.py) checks also replayed. During generation the file guard denies access to the line results and gas tables. The line count was already known to the author. Both routes share the spectral input and the parity enclosures. The degree checker needs the generator replay to verify numerical charges. No external review or proof assistant ran. OpenCode lacked an attributable managed Scratch allocation.

**Next test.** Freeze this as a known-system reference. Withhold the symmetry dictionary on a different automorphic system and ask which candidate transformations predict unseen complex readings. Require separation from alternative completions and an explicit undecided answer when readings agree. A taller rectangle on this same pair would leave the discovery question unanswered.

Carrier: software_orbit
Geometry: phase winding with a continuous half-plane cover
Tape-native loop: enclose arcs and compare their degree with line brackets
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error contour.py --check
Hardware dependency: none
