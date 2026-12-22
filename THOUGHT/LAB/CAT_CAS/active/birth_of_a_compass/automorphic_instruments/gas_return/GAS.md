# The gas recovers the missing prime, even when its phase is unknowable

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types

Research-Gate: diagnostic transfer and post-test projection theorem. No tuning or claim of hardware efficiency.

**A finite panel of complex gas readings recovered the erased prime, the character and the local arithmetic in 56/56 masked records from 26 distinct holomorphic eigenforms.** The reader received the weight and complex values alone for each record. The previous [spatial experiment](../cusp_return/RETURN.md) required a calibrated mask and point access. This test removes both requirements. It retains a supplied modular law and a restricted family.

**[A single residue class suffices](RAY.md).** In a further replay the class-1 return alone resolved all 56 records after prime detection, without choosing a phase. All 300 class responses agreed with the predicted character law. The proof gives an exact formula for recovering the entire visible wave from one class.

The first step toward that result came after scoring. At prime 7 the two possible phases agree on residue classes 1, 2 and 4 and disagree on 3, 5 and 6. **Either half determines the prime response. Only the second half can identify the phase.**

![Two candidates and two residue filters](GAS.png)

## What was run

[Plan](PLAN.md) · [Pre-score sign prediction](PHASE.md) · [Source](source.py) · [Isolated reader](read.py) · [Scorer](run.py) · [Disks and verdicts](score.json)

| Prime | Weight | Masks | Distinct forms per panel | Masked records | Old / new + / new − | Worst radius on the return |
|---:|---:|---|---:|---:|---:|---:|
| 7 | 12 | principal, quadratic | 6 | 12 | 2 / 6 / 4 | 0.0000011642 |
| 7 | 24 | principal, quadratic | 13 | 26 | 4 / 12 / 10 | 0.000015757 |
| 5 | 24 | both quartic | 9 | 18 | 4 / 8 / 6 | 0.0000000001 |

The two weight-24 level-one forms recur in both prime panels. The level-7 newspace contributes 16 new sources beyond the previous level-2, 3 and 5 test. The 10 old cases yield the missing normalized coefficient via a known slope. The 46 new cases give the original Fricke sign, which fixes their coefficient. The wrong sign failed in every new case. Both locally admissible phases were tested on every record.

**An actual failure.** The first decoder stopped before any verdict. It required every tested determinant up to 21 to have error under 0.1. Its bounds at 17 and 19 were approximately 0.775 and 180.46. The corrected reader reports those two as unresolved and requires exactly one forced zero among the narrow tests. Under the supplied single-prime promise a forced zero identifies the erased prime. This was a post-plan change in how a failed precision check is handled. It did not change the sample bytes, thresholds, locations, inference budget or source. Both versions saw gas SHA-256 `2b3e407c78ed18643bdc453b8b87a396e87d7206c1d63846c1d8c161af61126d`. The initial reader's SHA-256 was `f1aa1f0887cd56066c80fca7331920200404c35f0edc710739d87edd118f034c`. No recovery at 17 or 19 is claimed.

## The invariant behind the two phases

Let k=2m, f a normalized level-one or primitive level-p holomorphic eigenform of trivial character, p an odd prime. The measured L-series has coefficients bₙ=χ(n)aₙ for a character mod p, extended by zero. Set vₙ=bₙ/nᵐ. The [good-prime Hecke recurrence](https://math.mit.edu/classes/18.783/2025/LectureNotes24.pdf#page=6) gives

    ℓ ((v_ℓ)² − v_{ℓ²}) = χ(ℓ)².

Here the first term means the square of v at ℓ. At p both coefficients vanish. At every other prime the determinant has unit magnitude. At a primitive root the square leaves two choices differing by the quadratic character ψ. All the local multiplicativity and good-prime recurrences survive that ambiguity, since ψ²=1 on units.

Write P for deletion of multiples of p and W for reversal at p², W h(z)=(pz)⁻ᵏ h(−1/(p²z)). Demodulation by the correct candidate gives H=Pf. The other gives G=f⊗ψ. The previous [return proof](../cusp_return/RETURN.md) gives the coefficient of index 1 in WH as 1/p and the coefficient of index p divided by pᵐ as

    λ = −(1−1/p) aₚ/pᵐ       for level one,
    λ = w(1−1/p²)            for level p new, w the original Fricke sign.

By [Atkin–Lehner and Deligne](https://kimballmartin.github.io/mfs/mfs.pdf#page=141), aₚ=−w p^(m−1) for the latter, and the former lies within ±2(1−1/p)/√p in λ units. These ranges are disjoint. The reader selects the phase by index 1 alone, then measures λ. It never consults exact target coefficients.

For the other candidate there is a much stronger identity. The [Gauss sum calculation](PHASE.md) gives **WG=εG**, ε=ψ(−1). Indeed each translation a/p becomes −a⁻¹/p under reversal using one matrix in Γ₀(p). The quadratic weight changes by ε. Thus the wrong branch gives (ε,0) at the two measured indices. Every one of the 56 wrong branches satisfied both predictions. At 7 the wrong first coefficient was −1 and at 5 it was +1. The competing theory makes a sharp prediction of its own.

## The phase choice can disappear from one answer

This section follows the test. It relates to the [Compass question about cheaper alternative decisions](../../../../../_refactor/handoffs/COMPASS-20261222085636.md) and the [Canon question about different missing boundaries](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md).

Let Q=P W on visible waves. The reversal identities on the two families give QH=H/p, since only f/p survives the second deletion. The competing phase satisfies QG=εG. Define S=H+G and T=H−G. S retains twice the coefficients in the square classes, T twice those in the nonsquare classes. For either X=S or X=T,

    H = (QX − εX) / (1/p − ε).

The argument is linear, so it extends to mixtures of level-one and level-p cusp forms. The old dilation f(pz) stays invisible. No finite sampling or numerical accuracy guarantee for arbitrary mixtures follows. A zero first coefficient in a mixture may also remove the orientation reference.

For the normalized single source, the reader knows the two candidate characters as an unordered pair. Adding the two demodulations gives S independently of which character is chosen first. Subtraction gives ±T. The dual coefficient pairs are respectively

    (1/p + ε, λ)     and     ±(1/p − ε, λ).

So S gives λ directly. For the difference the first entry fixes the sign. If the question is which character was applied, the records restricted to square classes coincide exactly for χ and χψ at every index. Even infinite precision on these classes cannot decide it. The same loss permits full recovery of H. This is a difference between two questions asked of the same information.

[Independent rational audit](split.py) · [Exact results](split.json). Adding and subtracting stored complex disks and charging both radii gave 56/56 correct classifications for each half. The worst combined radius was 0.0000315139. The audit uses a separate Δ and E₄ construction and checks sign changes of the rational Hecke polynomial on disjoint old intervals. The signed counts agree with the trace of the prime-level Fricke involution. It checks orientation without the original viable flag.

These are two algebraic filters of one gas record. They share estimates of p and χ² and the initial gas measurements. The certified disks concern the underlying exact filtered coefficients. Rounding errors may be correlated. This did **not** halve gas acquisition, or prove that every alternative observation strategy needs both phases.

## Why finite readings suffice here

The input is L(m+24+2πij/log(896)), |j|<3584, with real and imaginary tick spacing 2⁻²¹². The [source](source.py) sums through 768 with ball arithmetic. The coefficient estimate |aₙ|≤n^(m+1/2) follows from the divisor bound on normalized coefficients. Thus the omitted sum after N is at most N^(−22.5)/22.5, below 0.01 tick at 768. Per-coordinate rounding is checked within one tick. The reader allows two ticks of complex error in every sample independently.

To recover the first M=448 weighted coefficients, demodulate each frequency log n by the normalized triangular weights (J−|j|)/J², J=3584. The Gram entry at circular separation d in units of log(2M) is

    (sin(πJd)/(J sin(πd)))².

The diagonal is one. Adjacent points are separated by at least 1/(M log(2M)) including the wrap. On each side, the j-th point within a half-circle has distance at least j times that spacing. Using sin(πd)≥2d for d≤1/2 and Σ j⁻²<2 gives an off-diagonal row sum less than (M log(2M)/J)²<3/4. The inverse has maximum absolute row sum below four by the geometric series. The ball solve also checks the row sums directly. For each coefficient bₙ/n^(m+24), an additional error disk of radius

    4 ( 2⁻²¹¹ + M^(−22.5)/22.5 )

covers all input error and the entire series beyond M. No independence is assumed. The same radius, multiplied by the absolute weight sum, covers each dual filter.

For dual index h=1 or p, apply weights to the recovered coefficients equal to the midpoint Fourier average of (pz)⁻ᵏ exp(−2πin/(p²z)) at height 1/2 with 8p phases, compensating the attenuation exp(−πh). Divide by pᵐ at h=p. This is a precomputable linear functional. The only target-dependent inputs are the gas samples. For each evaluation argument of imaginary part y the omitted Fourier tail after M is bounded by

    (M+1)^(m+1/2) exp(−2π(M+1)y) / (1−ρ),
    ρ = ((M+2)/(M+1))^(m+1/2) exp(−2πy).

The code checks ρ<1 and charges the full reversal weights. The remaining midpoint aliases h+8pj have the separate [bound](PHASE.md). Stored disks include arithmetic rounding and output quantization. The challenge therefore applies to all true infinite gas values consistent with the stated error assumptions. It never evaluates a truncated Euler product on the critical line.

## Source coverage and limits

For levels 5 and 7 take n=k(p+1)/12. The η(z)ʳη(pz)ˢ basis uses r+s=2k and r+ps=24j for 1≤j<n. Both cusp orders j,n−j are positive and s is even, satisfying the [eta quotient criterion](https://users.wfu.edu/rouseja/cv/etaquos.pdf#page=2). The leading coefficients give a unit triangular matrix. The valence bound n and the other required cusp zero give completeness. Fricke reverses this basis with factor p^((r−s)/4) for these weights. Signed U eigenspaces are checked against Fricke, and T₂ has simple roots in every tested sector. No T₃ fallback was needed. Both T₂ and T₃ are verified beyond the basis prefix. Old sources use the previous [level-one solver](../blind_projection/waves.py).

Source and scorer share a process. The reader runs separately on weight and tick arrays, with file opens, network connections and process launches blocked after imports. This is an audited data path, without adversarial security guarantees. Matrix right hand sides are independent. No answer labels enter the solve. The designer supplied the local recurrence, symmetry model, single prime promise, weight, normalization and candidate construction. The Compass discovered which prime, phase and local type within that language. These results do not establish a functional equation from scratch or certify arbitrary membership. The [finite-panel counterexample](../global_compatibility/GLOBAL.md) remains valid outside this family. There is no new Picard existence claim.

## Cost and replay

Each record uses 7,167 complex samples, 401,352 values in total. Conjugate partners were reused during generation. Real weights and conjugate masks permit this symmetry. These are counts of input entries rather than independent oracle calls. Large precision and the absolute-convergence line pay for removal of spatial access. The earlier spatial control used 5 to 104 point readings per site on its own panels. Costs are in different units.

With python-flint 0.9.0, Pillow and DejaVu Sans, from this directory run

    for stage in run split audit_ray plot; do
      taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

The full acquisition and reader replay took 37.75 seconds with 357,580 KiB peak reported by GNU time, using one numerical thread per stage. The separate single-class replay took 38.01 seconds with 356,472 KiB peak. The two small checks are separate. The raw records stream through a pipe. The digest, disks and generator are durable. No OpenCode review was obtained because managed Scratch could not attribute this automatic turn. No formal proof-assistant verification.

**Next test.** The quadratic result asks a more general question. On a genuinely unfamiliar system, can the observer learn which character components return under inversion and which change places, without being given a list of local types? The phase of the wrong reconstruction itself now carries a predicted symmetry. It can test a proposed transformation law.

Carrier: software_orbit
Geometry: logarithmic sampling, dual cusp coefficients and complementary residue projections
Tape-native loop: detect the missing prime, falsify a local phase and verify the returned arithmetic
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
Hardware dependency: none
