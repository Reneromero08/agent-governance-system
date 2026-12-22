# One residue class recovers a full-level Picard wave

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access

Research-Gate: diagnostic mathematical transfer and a post-test squarefree extension. No optimization or new spectral search.

**On the full Picard quotient a single nonzero residue class determines even the coefficients divisible by the missing Gaussian prime.** There is a formula for each coefficient. The argument uses translations and inversion. It needs no Hecke recurrence or eigenvalue lookup. The [squarefree extension](SQUAREFREE.md) allows one invertible class modulo a product of distinct Gaussian primes.

The finite check on two reflected eigenforms recovered **16/16 prime and square coefficients** within 0.03. The eight local determinants all enclosed one and excluded zero. This measures the consequences of a supplied symmetry. The point oracle is generated from full spatial waves. This is neither a new spectral acquisition nor a test of gas-only access on Picard.

![Independent coefficient intervals and the branch decision](PICARD.png)

## Why the distinction matters

The [holomorphic test](../gas_return/RAY.md) allowed sources at level b. There a dilation can be completely invisible. Here the same **full-level** wave must return under undilated inversion. The missing channel becomes a difference between two scales of the same wave. The stronger conclusion comes from full level. The argument does not need the extra spatial dimension to produce this change.

This realizes one question from [The Final Polytope](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md). Two observers with disjoint nonzero classes can agree on an entire wave, if both know the global law and the class phases are aligned. A magnitude-only observer or one given an unknown common complex factor has a different identification problem.

## Proof

Use the [Picard upper half-space and Fourier conventions](https://arxiv.org/pdf/2507.08788#page=34) with e(t)=exp(2πit), z complex, height y>0, and modes e(Re(mz)). The [occupied Dirichlet line](../picard_occupancy/OCCUPANCY.md) and its [Hecke partner](../picard_transport/TRANSPORT.md) supply the two examples. More generally f can be a scalar cusp wave invariant under PSL₂(Z[i]). Denote composition by evaluating on the transformed point, so W Tₐ f means translate the point **after** reversing it.

Let b be a Gaussian prime, q=|b|², and Tₐ translate by a/b. For indices modulo b the pairing e(Re(ma/b)) is perfect, since integrality of Re(ma/b) for a=1 and i forces m/b to be Gaussian integral. Define

    Eᵣ f = (1/q) Σₐ e(−Re(ra/b)) Tₐ f,
    P = I−E₀,   H = P f,
    D f(z,y) = f(b² z, q y).

Let W act by the matrix with rows (0, −1/b) and (b, 0). Equivalently dilate the point by b² then apply S(z,y)=(−conj(z),y)/(|z|²+y²). Thus W f=D f. For a≠0 the translation matrix times W equals a determinant-one integral matrix times translation by d/b where d≡−a⁻¹ modulo b. In fact the integral rows are (a, (−1−ad)/b) and (b,−d). Hence W Tₐ f=T_d f.

**First recover the indices prime to b.** Write Q=P W. The nonzero translates are permuted by an involution. Their combinations of weight sum zero have no indices divisible by b, both before and after W. Thus Q² is the identity on these combinations. Meanwhile QH=H/q, since P D f=0 and Σ_{a≠0} P Tₐ f=−H. For r≠0, the difference (q−1)Eᵣ f−H is exactly such a zero-sum combination, by canceling its T₀ term. Therefore

    H = (q−1)(I−Q²) Eᵣ f / (1−1/q²).

**Then recover the deleted part.** Every translate has the same E₀ component and the nonzero weights in the character sum total −1 before division by q. Therefore

    q E₀ W Eᵣ f = D f − E₀ f,
    L = H − q E₀ W Eᵣ f = (I−D) f.

Iteration gives f = L + D L + D² L + … with the remainder Dⁿf tending to zero at positive height by cusp decay. For a single nonzero Fourier index this is finite. With radial term y K*(2π|m|y), where K*(x)=exp(πR/2) K_{iR}(x), each dilation contributes q. Thus

    c_m(f) = Σ_{j≥0, b^(2j) divides m} q^j c_{m/b^(2j)}(L).

In particular for uᵢ the coefficient of W E₁ f at bⁱ,

    c_b = −q u₁,          c_{b²} = q(c₁−u₂).

Neither equation implies the Hecke relation. A mixture can obey both equations and violate that relation. A counterexample to extending full recovery to arbitrary level b is g(bz,|b|y) for any nonzero full-level cusp wave g. It is invariant under Γ₀(b) by conjugation and has only divisible indices. A constant would also survive I−D without cusp decay.

## What the instrument actually observed

[Forecast](PLAN.md) · [Point source](oracle.py) · [Reader](sensor.py) · [Sealed returns](return.json) · [Grade](audit.json)

Use the spectral interval R=64.45547594040859 ±10⁻¹⁰. The two unit-invariant joint forms are normalized by c₁=1. Their exponential coefficients are C(m)±d Wodd(m), with d positive, following the existing [transport](../picard_transport/TRANSPORT.md). Here Wodd denotes the odd coefficients, unrelated to the reversal W. The source reads [even](../picard_pair/even.json) and [odd](../picard_mellin/wave.json) intervals through radius 22. It uses the cubic expression for d². The real sine convention is converted to complex exponential coefficients by summing all four unit rotations and both conjugates, with a stabilizer correction on axes and diagonals. In particular the full odd component uses four times the normalized sine difference.

The reader receives projected complex intervals at the reversed points, the prime b, power, spectral interval and normalization. It never uses an orientation label to compute the result. For m=b or b² use y=10/|m| and the torus grid j/(3m) over Z[i]/(3m). Every projected point is a sum over q translations. Rational coordinates and squared heights are reduced by integer translations and inversion until y≥3/4. The source does not use the two return formulas. It evaluates the original spatial series with the same global symmetries the proof assumes. The formal sample count is 7,632 projected complex readings or 90,576 base wave values before caching. This counts requests for the two waves separately.

The simulator knows the full waves, including the targets. This verifies the consequences of restricting the reader to E₁. It does not show that a source built without the missing coefficients could provide those readings. The [rational grade](audit.py) opens the independent transport output only after acquisition. The grade uses a different inversion grid for the odd chart and a transported even partner, but shares the spectral certificate and theoretical normalization. For a square it uses the separately predicted trace squared minus one. Accordingly the determinant check is a consistency check, not independent discovery of the recurrence. All forms, locations and older scores were familiar to the investigator.

## Infinite tails and arithmetic checks

The bounds |C(m)|≤450|m| and |Wodd(m)|≤167|m| from the prior certificates and d<1.1 give |c_m|≤650|m|. The [301 contour shift](../picard_tail301/STUDY301.md), using the [integral representation of K](https://dlmf.nist.gov/10.32.E9), gives, for v=x sin α and 0<α<π/2,

    |K*(x)| ≤ exp(66α−v) √(π/(2v)),
    |∂R K*(x)| ≤ exp(66α−v) (α√(π/(2v)) + 1/v).

At retained modes the reader and source inflate for the whole R interval. For x>160 the source uses zero plus exp(πR₀/2+1−x), from the unshifted integral. The annulus j≤|m|<j+1 contains at most 16(j+1) lattice points by enclosing their unit squares between radii j−1/√2 and j+1+1/√2. With α=1 and t=2πy sin(1), sum from j=22 using first term 650·16·23² y exp(66−22t) √(π/(44t)) and ratio at most (24/23)² exp(−t). Counting the radius-22 boundary twice is safe.

The reader's grid projects onto m(1+3Z[i]). Every alias is divisible by b. From the exact E₀ equation its coefficient after multiplication by q is bounded by 1300 times its length, including the dilation contribution. Noncentral factors 1+3j have length at least two. With t=20π sin(1), the same shell calculation starts at 2 with first term 13000·16·3² exp(66−2t) √(π/(4t)) and ratio (4/3)² exp(−t). The scaled alias fee before dividing by y K*(20π) is under 2×10⁻¹². The denominator is enclosed away from zero. Input uncertainty is charged pointwise and independently. Tighter correlated bounds might improve the intervals.

## Results and limits of the decision

For the positive branch, with endpoints rounded outward,

| b | Returned c_b | Returned c_{b²} |
|---|---|---|
| 2+i | [0.47421, 0.47446] | [−0.77552, −0.77449] |
| 2−i | [−1.60528, −1.60503] | [1.57600, 1.57703] |
| 3+2i | [−1.26105, −1.25934] | [0.57813, 0.59805] |
| 3−2i | [−1.25320, −1.25148] | [0.55842, 0.57830] |

At norm 5 every nonzero class occurs among rotations by units. At norm 13 the conjugate of 3+2i is congruent to 6, outside the four unit residues {1,5,8,12}. Neither the prime nor its conjugate is directly available via unit symmetry from class 1 in that case.

All 16 complex boxes have half-diagonal below 0.03, contain the applicable transport prediction and exclude the other narrow reference interval. Dropping the q term failed all eight square comparisons. The eight determinant intervals c_b²−c_{b²} all lie inside [0.98789,1.01211] and contain 1. The determinant law does not distinguish the two orientations.

As in [NEO's separation between numerical and decision checks](../../../../../_refactor/handoffs/NEO-20261222091000.md), a distinct question is whether the two reader boxes themselves separate without the narrower reference. For 3+2i the prime boxes have a gap above 0.006147. The square boxes overlap by about 0.000177. For 3−2i that overlap is about 0.000145. This is a failure to certify disjointness with these enclosures. It does not prove a pair of identical realizable sensor readings.

## Replay

From this folder with python-flint 0.9.0, Pillow and DejaVu Sans,

    for stage in run audit compose plot; do
      taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done

Full acquisition replay took 20.89 seconds with 80,332 KiB peak on one numerical thread. Earlier spectral certificates are dependencies and were not regenerated. No independent OpenCode review was available because managed Scratch could not attribute the automatic turn. No proof-assistant verification. A gas-only sensor and a blind derivation of the symmetry on an unfamiliar family remain open.

Carrier: software_orbit
Geometry: one Gaussian residue and two scales of a Picard wave
Tape-native loop: apply inversion, recover two missing modes and test the determinant
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
Hardware dependency: none
