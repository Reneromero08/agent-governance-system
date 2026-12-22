# Six exact angular coincidences on one critical segment

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error mellin.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window

Research-Gate: diagnostic proof on a previously certified eigenline. No optimization or new band.

At the [first occupied 301 window](../picard_occupancy/OCCUPANCY.md), the two oppositely oriented order-four gas functions coincide **exactly six times** on s = 1+it, 0 ≤ t ≤ 12. The difference has a simple zero at t = 0 and one simple zero in each of (1,2), (3,4), (6,7), (8,9), (10,11). All intervening intervals are covered. These are zeros of the odd combination. The common value could be nonzero. No count of zeros of an individual L-function, or claim about zeros off this line, follows.

![Six zeros and the five open intervals with a crossing](CROSSINGS.png)

## What the spatial reader saw

At s=10+i, the [spatial calculation](spatial.json) gives the following outward-rounded bounds for Z = (L₋₄ − L₄)/(2i) in the [transport convention](../picard_transport/TRANSPORT.md), with |m|⁻ˢ and one representative per Gaussian unit orbit.

| Component | Lower | Upper |
|---|---:|---:|
| Real | 0.0004378962488 | 0.0004378976611 |
| Imaginary | −0.0004483835254 | −0.0004483821348 |

The box lies wholly inside the earlier infinite gas enclosure. Only the original of eight committed [alternatives](../picard_transport/challenge.json) overlaps. Reversing orientation selects its global exchange. The smallest separating coordinate gap to a rival exceeds 2.39 × 10⁻⁸. The [grade](grade.json) also catches a weak test. At this far-right point the discrete upper sum alone selects the same candidate. Agreement there cannot certify reflection. In contrast, at log heights ±1/14, direct spatial sums have opposite signs and magnitudes above 4,757. The sums are compatible with negation and exclude equality. At height one the enclosure includes zero.

The calculation below connects the spatial field to a complex gas, then locates the places where the selected contrast loses its power. At a coincidence there is no amount of extra precision in this difference that can tell which of the two orientations was chosen. Simplicity implies that changing t locally restores a first-order signal.

## Independence and cost

The [design](PLAN.md) and [reader](rebuild.py) use the supplied Gaussian chamber, the first center 64.45547594040859 and the certified half-width 10⁻¹⁰. We inherit existence, odd simplicity and the [Hecke dictionary](../picard_transport/TRANSPORT.md). We knew the earlier grade and its limitations. We do not use the archived eigenvector, gas weights, even fit or odd intervals to manufacture the new spatial field.

Rebuild the [301 inversion dual](../picard_tail301/STUDY301.md) on 2,560 different pairs at angles jπ/84 for j=1,…,20. None equals the old odd multiples of π/160. Heights in hundredths are 51 through 72 in steps of 3 and 52 through 127 in steps of 5. Their ranges keep every previous envelope valid. The matrix still has 655 retained columns. The dual bounds the full normalized supremum by 334 and encloses [171 low coefficients](wave.json). A Python audit hook checks the permitted Lab inputs inside automorphic_instruments during the calculation, including three denied reads per stage. On replay the expected output is read before installing the hook for comparison only. This is a source check, not OS isolation. [The grade](grade.py) opens old challenges only after producing the spatial record.

The inversion kernel, ball library and spectral input are shared. This changes sample sites and the readout method. It is not an independent spectral acquisition or a blind discovery of the operator. Both calculations use the odd symmetry. In particular the critical-line sign law below is derived from the supplied chamber condition.

## Derivation

Put m=a+ib in the open octant a>b>0, ρ=|m| and W(2+i)=1. Let K*(x)=exp(πr/2) K_ir(x). In log height u, y=exp u, form

    F(u) = y⁵ Σ 4ab(a²−b²) W(m) K*(2πρy).

The horizontal basis is sin(2πaX)sin(2πbY) minus its interchange. Its degree-two part cancels. Its degree-four part is proportional to ab(a²−b²) times XY(X²−Y²), hence to the fourth angular sine. Inversion sends horizontal length ℓ to ℓ/(ℓ²+y²) and height y to y/(ℓ²+y²). The height correction cannot feed the fourth harmonic from lower orders. Odd reflection therefore makes the leading coefficient H(y) satisfy H(y)=−y⁻⁸H(1/y). Multiplying by y⁴ yields exactly the parity F(u)=−F(−u), as in the [270 higher harmonic argument](../one_digit/STUDY270.md).

Write I(s)=∫ F(u) exp((s−1)u) du over the real line. Cusp decay at both ends makes it entire. For Re s>3 the [Mellin integral of K](https://dlmf.nist.gov/10.43#E19) and ρ⁴ sin(4 arg m)=4ab(a²−b²) give

    M(s) = exp(πr/2) Γ((s+4+ir)/2) Γ((s+4−ir)/2) / (4 π^(s+4)),
    I(s)/M(s) = Σ W(m) sin(4 arg m) ρ⁻ˢ,
    Z(s) = 2d I(s)/M(s).

The scale d is positive. For p=2+i we use d²=2+W(p³)−3W(p²)²/4 from the Hecke recurrence, with W(p³)=−W(11+2i), W(p²)=−W(4+3i). No gas coefficient is an input. The unscaled Mellin output and scale are saved separately. Analytic continuation gives the same Z on the critical segment. The gamma factor is finite and nonzero throughout. The paired functional equation of the **individual** branches remains supplied [theory, equation 91](https://arxiv.org/pdf/2507.08788#page=21). For the odd measurement I(2−s)=−I(s) follows here from the chamber.

## Full error budget

1. **Nodal balls.** [mellin.py](mellin.py) groups 171 modes into 145 squared radii, evaluates K* at the center in 512-bit Arb and charges motion through the entire spectral interval. For v=x sin α, 0<α<π/2, shifting the [bilateral integral](https://dlmf.nist.gov/10.32#E9) as in 301 gives the derivative envelope exp(66α−v)(α√(π/(2v))+1/v). Take the smallest of seven valid bounds. For x>160 enclose K* by ±10⁴⁶ exp(−x) directly. The multiplier M uses the full r interval.
2. **Unseen modes.** Use |W|≤1000ρ from the 301 projection inequality and the verified supremum below 2000. Shell j≤ρ<j+1 has at most (j+1)² terms. Before multiplying by y⁵ the shell bound is 1000(j+1)⁷ exp(66α−jv)√(π/(2jv)), now v=2πy sin α. Start at j=22 with α=1.1 and sum by the first ratio bound. The angular polynomial has modulus ≤ρ⁴. The lower-height check is at y>0.9.
3. **Whole-line quadrature.** Use h=1/56, positive nodes jh through j=168 and exact odd reflection. The central value is zero by symmetry. For complex u in |Im u|≤0.6 the series is analytic by exponential convergence on compact sets. Parity extends by analytic continuation. On the right half put Y=exp(Re u). The real part of the Bessel argument exceeds 4.8ρY. The unshifted integral bounds the scaled kernel by 10⁴⁶ exp(−4.8ρY). Sum shells from j=2 with ratio <1/2. With B=2·1000·3⁷·10⁴⁶, the integrand is bounded on both halves by B exp(12·0.6) Y¹⁵ exp(−9.6Y), using Y=exp(|Re u|). This covers s=10+i, the full critical segment and the first derivative there since |u|≤Y. A uniform strip integral bound is A=2 B exp(7.2) 14!/9.6¹⁵. The [real-line trapezoid bound, theorem 5.1](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf#page=16) charges 2A/(exp(2π·0.6/h)−1).
4. **Unseen heights.** On the real axis beyond |u|=3 use 2π>6 and Y>20. The omitted decreasing trapezoid sum is bounded by 2B times the integral of Y¹⁴ exp(−12Y) from 20 to infinity. Its logarithmic derivative is below −11, giving 2B·20¹⁴ exp(−240)/11. Both quadrature charges combined are below 10⁻²⁴. The upper-only control is a partial discrete sum, with no separate full-integral claim.

## A proof covering the gaps between samples

Let S(t)=Im I(1+it). The full value of I there is purely imaginary by reality and oddness. The central derivative S′(0) lies in [4438.01,4438.09]. The corresponding real Z′(1) is in [1.66269,1.66273]. The integer endpoint signs at 1 through 12 are +, −, −, +, +, +, −, −, +, +, −, −. These signs only supply a lower bound.

The [whole-interval proof](COUNT.md) came after seeing those signs. No further spectral or t samples enter it. On each unit interval write x=t−j and take the Taylor polynomial P(x) of degree N=24 of the finite sine sum Σ v_k sin((j+x)u_k), where v_k=2hF(u_k). With B₁=Σ |v_k| u_k^(N+1), the value and first derivative errors are bounded by 10⁻²⁴+B₁/(N+1)! and 10⁻²⁴+B₁/N! respectively. [The resulting certificate](count.json) rounds these up to e=16·10⁻¹⁸ and h₁=392·10⁻¹⁸. Interval coefficients additionally charge all uncertainty in v_k.

Convert to Bernstein form with b_j=Σ_{k≤j} c_k binom(j,k)/binom(N,k) for power coefficients c_k. The basis is nonnegative and sums to one. Three tests suffice.

* At the origin b₀=0 and every other coefficient exceeds h₁. The basis weight outside b₀ is 1−(1−x)^N ≥ x. The true error vanishes at zero and grows at most h₁ x. This excludes additional zeros up to 1.
* On same-sign panels orient the left end positive. All coefficients exceed e.
* On opposite-sign panels orient the left end positive and choose α from the unique coefficient sign transition. Apply x(1−x)P′+(Nx−α)P. The coefficients become (k−α)b_k. Each is less than −Ne−h₁/4. The same expression on the true function is strictly negative, so **every zero crosses down with nonzero slope**. Two such zeros would require an intervening upward crossing. Since the endpoints differ in sign this proves exactly one simple zero.

In order of increasing crossing the five α values are 23.5, 2.5, 16.5, 3.5 and 6.5. [count.py](count.py) computes the enclosures. [recount.py](recount.py) ignores the saved classifier and recomputes the signs and margins with integer inequalities alone. Replacing the middle coefficient by zero separately in each of the 12 records, while preserving endpoints, causes 12/12 rejections. The integer check depends on the correctness of the exported balls and the analytic estimates.

## Replay and limits

Run in this directory with python-flint 0.9.0, NumPy 2.5.1, SciPy 1.18.0 and Pillow 13.0.0 with DejaVu Sans for the optional chart. Limit numerical libraries to one thread.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for stage in rebuild mellin grade count plot
    do
        taskset -c 8-11 nice -n 14 python -B -O -W error "$stage.py" --check || exit 1
    done
    python -B -O -W error recount.py

The first four replays took 12.04, 2.81, 0.26 and 3.12 seconds, peak 335,908 KiB. No new spectral search. The first attempted integration stopped before producing values because a check compared two differently rounded balls for 1.1. The corrected check tests containment of the integer 11 after multiplication by ten. OpenCode review was unavailable because the automatic goal turn had no attributable managed Scratch payload. All checks above ran locally. This is a written argument and executable ball certificate, without proof-assistant verification.

**Next falsifier.** The odd readout vanishes at a coincidence. The even readout then equals the shared value. Recover that even channel with independent error control to distinguish a common zero from loss of orientation. The even partner need not be the only even wave there. Using an arbitrary normalized even fit could answer the wrong question.

Carrier: software_orbit
Geometry: angular reflection, critical-line coincidence and transverse crossing
Tape-native loop: rebuild intervals, integrate the spatial harmonic and verify all Bernstein panels
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error mellin.py --check
Hardware dependency: none
