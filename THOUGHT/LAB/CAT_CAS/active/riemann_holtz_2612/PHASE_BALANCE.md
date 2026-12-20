# Riemann, the critical line, L-functions, the torus and conformal maps

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B phase_balance.py and python3 -B prime_phase_forms.py
Research-Gate: diagnostic mathematical checks of finite projections

**Raúl's question** in exchanges 1, 6, 8 and 13 of the December 19 Gemini conversation was what connects the pictures. Think of each prime as a clock. A vertical motion of size t turns clock p by −t log p. An L-function relates those local cycles to a global analytic object. A zero is a global cancellation. The critical line is where a normalized mode has neither growth nor decay. Each picture lets an observer keep some of that structure and forget the rest.

The [Wall](../../THREE_WALLS_INDEX.md) question is precise. Can two objects give the observer exactly the same data while disagreeing about the property we care about? The answer here is **yes, even for all entries of both matrices in Gemini's experiment**. An extra measurement separates the pair. This is the same question as [two torus points with one binary label](../c_wall_2_multitape/catalytic_2026/TORUS_READOUT.md), with an analytic observable in place of a bit.

## A continuation of the experiment

Write L = log q, q = 2053, and z = q^(1/2−s). Consider

    F_c(s) = 1 + c z + z²
    H_c(s) = F_c(s)/z = 2 cosh((s−1/2)L) + c.

All three completions satisfy H(s) = H(1−s). At c=1 the roots in z are distinct unit phases. At c=2 they coincide at −1. At c=3 they split into a reciprocal pair of negative reals. In s the last two systems have **exactly the same heights including multiplicity**, (2k+1)π/L twice at every k. The double zero at c=2 splits horizontally by ±acosh(3/2)/L at c=3. Any phase statistic built only from the ordinates agrees forever. A radius measurement separates them.

The two tests in turns 25–26 use translates of the triangular hat max(1−2|u|,0). Its autocorrelation g has support [−1,1], g(0)=1/3 and g(1/2)=1/12. A matrix entry with translation difference d probes log lengths within 1 of d, with a complex modulation. W2 uses spacing 6.5 and modulation 85.69934848537759. W9 uses spacing 0.5 and modulation zero. Their largest accessible lengths are 7.5 and 5.

**Why both miss the split.** The constant from the completion is 2L times the hat Gram matrix. Expanding −F′/F at z=0 gives L(c z + O(z²)). Every nonconstant term has log length at least L = 7.627057… . Neither test reaches the first term. Equivalently sum over the two vertical zero progressions by Poisson summation. Only the zero Fourier mode survives on this support. Thus the entire matrices coincide, with W2 diagonal 2L/3 and W9 tridiagonal with diagonal 2L/3 and adjacent entries L/6.

Move the second unmodulated hat to L. Now the only new term is the first one, and the matrix is (L/3) times [[2,−c],[−c,2]]. Its smaller eigenvalue measures exactly the split for c ≥ 0.

| c | Zeros | W2 minimum | W9 minimum | New two-hat minimum |
|---:|---|---:|---:|---:|
| 1 | on line, simple | 5.084705 | 2.666784 | +2.542352 |
| 2 | on line, double | 5.084705 | 2.666784 | 0 |
| 3 | off line | 5.084705 | 2.666784 | −2.542352 |

[Independent calculation](prime_phase_forms.py) compares coefficients with the sum over both root progressions, k from −4096 through 4096, within 1e−7. The zero-side pairing uses the analytic continuation of the product, since taking absolute squares at a complex frequency would force positivity by definition.

**What generalizes.** For any fixed finite set of compactly supported probes choose log q larger than all their supports and twice the radial displacement parameter acosh(3/2). The same collision occurs inside the strip. These are synthetic self-dual Dirichlet polynomials. Their large local coefficients violate the usual bounded local parameter hypothesis. They supply a falsifier for finite tests on this broader class. They say nothing against RH or an arithmetic theorem with stronger hypotheses. Choosing L uses knowledge of the example and enlarges the observation range. No computational gain follows.

## What the charts preserve

For s=β+iγ, a normalized mode exp((s−1/2)u) has radius exp((β−1/2)u). The phase exp(iγu) drops β exactly. In the self-dual real case, 1−s pairs points and 1−conjugate(s) fixes the critical line pointwise. For a general L-function the functional equation can exchange dual objects.

| View | Observable | Lost or retained |
|---|---|---|
| Centered square λ=s(1−s) | Real ray [1/4,∞) exactly on the line | Identifies s and 1−s. Real off-line points in the strip fall below 1/4. Imaginary part alone misses them. |
| Li coordinate w=1−1/s | Unit circle on the line, w(1−s)=1/w(s) | Invertible on the sphere. Retain the radius to distinguish sides. |
| exp(s−1/2) | Middle circle of an annulus | Height modulo 2π. Retaining the logarithm sheet recovers height. |
| Raw square and cube | Multiple sheets, critical point at 0 | No descent to a complex torus by a lattice quotient. The difference under translation by a nonzero period varies continuously with the input. |

Bohr's prime torus carries the phases p^(−it). Unique factorization rules out rational relations among the log p. One time parameter can trace a dense orbit in each finite projection without giving independent controls. For σ>1 the zeta Euler product converges absolutely. At 1/2 the prime factors include amplitudes p^(−1/2), and analytic continuation matters. The torus of lattice shapes enters via theta symmetry. A Jacobian over a finite field is an abelian variety, with normalized Frobenius phases and a common base q. The adelic scaling picture has a noncompact real direction. These constructions play different roles.

The modular scattering ratio Λ(2s−1)/Λ(2s) puts the corresponding denominator zeros at ρ/2. Self-adjointness alone allows 0<λ<1/4. Neither a finite spacing histogram nor the GUE analogy in turn 18 implies rigidity. The square lattice even has length degeneracies. A density estimate at each fixed distance from the line does not exclude isolated exceptions.

## Replaying the four pictures and the Lab sensors

[phase_balance.py](phase_balance.py) uses mpmath and the existing [EH-02](../entropy_hardening/eh02_zero_puncture_functor.py). The first 200 ordinates independently computed with zetazero agree with the widget to its four decimal places. The real circular mean is the average of cos(γ log x). For these line zeros the leading Landau term is −T Λ(x)/(2πN√x) with T=396.381854… and N=200. The general sum involves x^ρ and therefore also β.

| x | 2 | e | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | −.155505 | .001975 | −.195931 | −.109949 | −.227862 | .013991 | −.228629 |
| Leading term | −.154602 | 0 | −.200073 | −.109320 | −.227035 | 0 | −.231995 |

The finite means reproduce. The claimed three-decimal agreement with the leading term fails, for example at 3. The widget also supplies β=1/2 to its plotting code. Seeing the displayed points on the circle is therefore a consistency check.

For the rectangular lattice use Q=(m²+k n²)/√k, of determinant one. Splitting the theta integral at 1 gives the completed Epstein function as 1/[s(s−1)] plus the sum over nonzero lattice points of Γ(v,πQ)/(πQ)^v for v=s and 1−s. The square case agrees with 4π^(−s)Γ(s)ζ(s)L(s,χ₋₄) at .31 and 1.7. The central root occurs numerically at k≈49.7801925094 (aspect 7.0555079554). At k=50 the right root is .5287118226. At k=100 it is .8133678368 with λ=.151800599. Each has partner 1−s. The mod-5 Davenport–Heilbronn combination gives .8085171825 + 85.6993484854i.

Circles of radius .04 centered at .813 give winding **0, 0, 1** for ζ, square and stretched respectively. The circle around .81+85.7i gives **1** for Davenport–Heilbronn. A first-zeta-zero control gives **1**. Both 24 and 48 samples agree. Every EH-02 tape replay restores. The tape loop receives the measured winding as input. Restoration cannot establish that winding. A sampled contour can miss turns and only measures zeros minus poles locally. This preserves the [earlier audit](../../5_topological_proofs/34_zeta_eigenbasis/AUDIT_CLAIM_LADDER.md).

For the pole-cleared Epstein completion, λ₁≈7.215582 and λ₂≈−14.614374 by expansion at 1. For Davenport–Heilbronn the first 80 Li coefficients are positive (minimum .097636), checked on 192 and 256 Taylor sampling points. No crossing index near 330,000 was established. W2 finds the known zero with a modulation chosen using its height. This is targeted detection.

## Checking the arithmetic side

[prime_phase_forms.py](prime_phase_forms.py) independently builds the matrices with the digamma integral in log space, triangular division for −F′/F and Jacobi's series for Δ. The supplied script instead cuts off its frequency integral at ±80 relative to the modulation. Values below are numerical, without interval certification. Columns marked filtered remove all coefficients indexed by numbers with at least two distinct prime divisors.

| Function | W2 | W2 filtered | W9 | W9 filtered |
|---|---:|---:|---:|---:|
| ζ | .423159 | .423159 | .00000345 | .00000345 |
| Odd character mod 5, χ(2)=i | 1.291140 | 1.291140 | .00005519 | .00005519 |
| Davenport–Heilbronn | −.786403 | 1.129742 | .00001925 | −.298480 |
| Epstein Z100/2 | 2.781051 | 3.274547 | −.696149 | −.730735 |
| Normalized Δ | 1.454196 | 1.454196 | .00003202 | .00003202 |
| Δ × Δ | 2.756405 | 2.756405 | .00004690 | .00004690 |

The first four rows reproduce Gemini's signs. Changing only the mixed modes reverses the DH sign in opposite directions between windows. Filtering a sequence does not guarantee it still comes from a completed L-function. The mixed coefficient at 6 for DH is (1+κ²)log 6 in −F′/F. For Z100/2 the coefficients at 4 and 25 are 1 while that at 100 is 2. This gives a direct multiplicativity check. The higher-degree W2 numbers 1.379287 and 2.594648 in turns 33 and 47 remain unreproduced. The delivered GL2 script computes Gaussian prime sums alone. Here the gamma factors are Γ_C(s+11/2) and Γ_C(s)Γ_C(s+11), with a pole pair for the latter completion.

### Three different fourth-power calculations

1. The supplied baseline sums Λ_RS(n) for n≤300 and divides by 600, giving **.47114747**. Sampling Λ_RS(j⁴) for j≤300 instead gives **.83048295**. Both numbers reproduce. They are different statistics.
2. Turns 50–51 evaluate H(y)=Σ_{n≤y}Λ_RS(n)(1/n−1/y) at y=j⁴. Subtract log y and the mean residual fitted on j=5…12. RMS after scaling by j² is .088833. Adding −2 Re[y^(ρ−1)/(ρ(ρ−1))] at height 9.222379 gives .097507, .141499, .288488, .683656 at β=.6,.7,.8,.9. A quarter-turn of the injected term changes the last to .459384. This measures sensitivity to an added waveform. There is no construction of an L-function having the perturbed zeros.
3. [Holtz's paper](https://arxiv.org/pdf/2612.03144) requires a signed arithmetic estimate for weighted inert primes. The [existing RH-01 to RH-04 chain](README.md) keeps it external. [RH-03](evidence_rh03.json) records .968586 at U=48, or 185 of 191 finite twist tests. Neither the synthetic residual nor this finite ratio proves the estimate.

For normalized Δ the local trace is 2 cos(kθ). Squaring gives the nonnegative Rankin–Selberg coefficient after multiplication by log p. The sign is gone. The identity L(Δ×Δ)=ζ L(Sym²Δ) gives no factor L(Δ). This is another Wall, since changing a local pair (α,α⁻¹) to (−α,−α⁻¹) preserves every squared trace and changes odd traces. A sign-bearing observable is required to identify that local state. The [divisor experiment](../birth_of_a_compass/divisor_tesseract/README.md) and [automorphic instruments](../birth_of_a_compass/automorphic_instruments/PROTOCOL.md) provide existing controls for this distinction.

Turns 39–46 alternate between incompatible status claims. Use the [family 384 history](https://github.com/openai/math/blob/main/history.md) and [Sutherland's verification record](https://math.mit.edu/~drew/erh/index.html) for the checked statements on Dedekind zeta, Dirichlet, Hecke and Artin challenges. The record separates kernel checks from statement interpretation. No local replay of that external development or transfer to general GL₂ is claimed.

## Where to continue

Compare a phase-only observer, a sign-sensitive observer and a log-length-limited observer on the same prescribed family. For the polynomial pair above, any probe confined below L must tie. A probe centered at L must split. An arithmetic continuation needs to explain which extra hypotheses bound or recover unseen coefficients. Moving the measurement after seeing the answer is calibration. A future predictive test must freeze the accessible lengths and charge for extra observations.

[Wall 3 results and limits](../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md) follow the same question about local observations and global constraints. No implication between the two theories is assumed.

## Source and replay

The [receipt](phase_replay.json) records source hashes, one-based prompt and response lines for all 62 turns, versions, replay output and input hashes. Run both Python files here and the [cap checks](../c_wall_2_multitape/catalytic_2026/phase_cap_checks.py) with Python, NumPy, SciPy and mpmath. The independent tests use the Lab files alone. Original stdout in the receipt records what the supplied programs printed, including claims that exceed their tests. Use the analyses above and in Wall 3 to interpret it.

| Exchanges | Where the argument went |
|---|---|
| 1–5 | Original map audit and widget. The export includes the follow-up markup. It cannot establish why the app froze. |
| 6–13 | Raúl's interpretation, Epstein control, winding, restoration and the distinction between local phase and global cancellation. Commuting translations alone do not restrict an arbitrary readout to be linear. A group commutator can also vanish for commuting nonidentity elements. |
| 14–18 | Figure bundle, novelty and resource cautions. The old hardware and asymptotic claims were not benchmarked here. |
| 19–33 | The finite cancellation argument, Lucas construction, first cap witnesses and two finite analytic tests. The separate cryptanalysis thread is excluded from this work. |
| 34–46 | Global arithmetic hypotheses, status corrections and proposed links. A function-field comparison was suggested, with no delivered comparison in the archive. |
| 47–53 | Distinct fourth-power observables, artificial perturbations and the failed triple-disjointness argument. |
| 54–58 | Exact finite contradiction, sampled ranks and the incomplete product-cap step. |
| 59–62 | Packaging. The final ZIP has 35 entries including the manifest. All 34 listed hashes match. The loose report duplicates the archived report. The nested report has four different PNG byte versions and the same plotting source. |

No private transcript, active widget or unreviewed executable bundle is required to run these checks. The original export remains with its owner.

[The eight-mode continuation](OBSERVER_GEOMETRY.md) measures how many readings are necessary and what happens when the sensor drifts.

## How close does the observation have to get?

[Source decisions and full recovery](PHASE_HISTORY.md) · [experiment](phase_visibility.py)

Turns 25 and 26 raise two different questions. When do the measurements
distinguish two states? When does a negative eigenvalue expose the split?
Here these thresholds can be computed separately.

Use two unmodulated hats spaced by L−δ, where L=log q and 0≤δ≤1.1.
At q=2053 or 8191 the translates are disjoint and the next log length 2L
is outside their support. The diagonal is 2L/3 and the off-diagonal is
−c L g(δ). Consequently the smaller eigenvalue is L(2/3−c g(δ)).

| Distance δ from the first log length | What the observer can tell |
|---|---|
| δ ≥ 1 in this experiment | Both minimum eigenvalues agree. The probe misses the coefficient. |
| .2772485… < δ < 1 | The values differ. Both are positive, so a pass/fail label hides the distinction. |
| 0 ≤ δ < .2772485… | The split example gives a negative value. The double-root example remains nonnegative. |

At the interior threshold the split example gives zero. Solve g(δ)=2/9
with g(δ)=1/3−2δ²+2δ³ on [0,1/2]. At δ=.5 and q=2053 the two values
are 3.813529 and 3.177941. At δ=.25 they are 1.430073 and −.397243.
Run `python3 -B phase_visibility.py` for both lengths and the contact controls.

This is a second projection in the [binary readout experiment](../c_wall_2_multitape/catalytic_2026/TORUS_READOUT.md).
Even after we have measured enough to separate the states, keeping only
the sign can erase the information again. Retain the signed value and the
probe's support when comparing future examples.
