# Where a phase detector should look in the occupied Picard window

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision

Research-Gate: diagnostic post-test transfer of an analytic law. No optimization. This is a prediction from an inherited completion, without an independent new wave measurement.

The [certified window](../picard_occupancy/OCCUPANCY.md) has r = 64.45547594040859 ± 10⁻¹⁰. Use the [two angular channels](../picard_pair/PAIR.md) and [their completed reflection](../picard_contour/CONTOUR.md). In the original length variable w their center is 1. Write w=2s so that the center in s is 1/2. The inherited law is

    R(s) = L₋(2−2s) / L₊(2s) = M(2s)/M(2−2s),
    M(w) = exp(πr/2) Γ((w+4+ir)/2) Γ((w+4−ir)/2) / (4π^(w+4)).

Understand ratios meromorphically at zeros. The shift by one gives

    R(s+1)/R(s) = ((s+2)²+r²/4)((s−2)²+r²/4) / π⁴.

The [same interpolation rule](LAW.md) used by the anonymous reader gives the canonical solution

    B(s) = π^(−4s) ∏ Γ(s±2±ir/2)       over the four sign choices.

The [gamma reflection identity](https://dlmf.nist.gov/5.5#E3) yields exactly

    U(s) = R(s)/B(s)
         = sin(π(s+ir/2)) sin(π(s−ir/2))
         = [cosh(πr) − cos(2πs)]/2.

This is the predicted three-term Fourier polynomial. Relative to its constant coefficient, the cosine coefficient is about −2.28825 × 10⁻⁸⁸. A low-height measurement can miss it by dozens of decimal places even when the reader knows the right basis.

## Phase loss and recovery

Along the whole critical line w=1+iT, U=(cosh(πr)+cosh(πT))/2 is positive. A phase-only comparison of R with B times any positive constant sees no difference anywhere on this line. That statement concerns this observable. Absolute amplitude, enforcing the involution or other structural information can already refute an incorrect constant. In particular the constant rival need not itself define an automorphic wave.

Choose w=4.5+iT so the denominator is in the nonvanishing absolute-convergence region of the inherited [Picard calculation](../picard_contour/CONTOUR.md). Its reflected numerator is at −2.5−iT. Then

    U = [cosh(πr) + i sinh(πT)]/2,
    tan(arg U) = sinh(πT)/cosh(πr).

Only access to a continued or spatially supplied reflected value would make this an actual observation. The gas on the right alone does not hand over the numerator.

For 0≤T≤12 the extra angle is below 2.70 × 10⁻⁷² radians. At T=64.45547594040859 it is within 10⁻⁷ degrees of 45 degrees. [Ball calculation](picard.json) also checks the direct gamma ratio at three heights on both lines and gives a looser angle enclosure within 10⁻⁶ degrees. The predicted effect is a relative phase against the specified canonical interpolation B. It is not the phase of one raw L-value.

**What to falsify next.** Measure the two sides independently of this quotient. Bound both tail and calibration error before computing the relative phase. If the source generates its left reading by the very gamma quotient being tested, agreement supplies no evidence. Prioritize a comparison against a directly unfolded spatial sample. The center r is supplied here and B itself depends on r. This is a test of the missing periodic term rather than an independent energy estimate.

Carrier: software_orbit
Geometry: recurrence on reflected ratios and its periodic ambiguity
Tape-native loop: shuffle banks, infer law, seal forecasts, compare new values and independent phase factors
Repro: bash replay.sh
Hardware dependency: none
