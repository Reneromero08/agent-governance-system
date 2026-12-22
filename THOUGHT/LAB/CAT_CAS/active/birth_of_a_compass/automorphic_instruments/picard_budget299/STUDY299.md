# Study 299. Can the Compass forecast the combined error before seeing a wave?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error stop299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions

Research-Gate: diagnostic one prospective forecast on a fresh panel. Utility failed before acquisition. Coverage gate stopped scoring. No replacement or tuning.

**The forecast did not distinguish any safe prime at the requested precision.** All 15 numeric allowances exceeded 10⁻⁵. The smallest was 1.393×10⁻⁵ at norm 29. A common anchor term alone could veto all 15 targets. The rule therefore behaved like always predicting risk. This says nothing about how many primes could actually be recovered.

**There is no valid score for the accuracy of those budgets.** The searches found 21, 21 and 20 locations. The full contour search missed the candidate with the weakest reference coordinate, also one member of the closest pair. The plan prohibited grading the intersection. No data were dropped, no extra search was performed and no new threshold was chosen. The numbers in the left panel are allowances, never realized errors.

![Arithmetic forecasts and independent spectral coverage](BUDGET299.png)

## Where the coverage check stopped

All 315 [estimates](values299.json) from the [masked fits](waves299.json) and the [verifier](verify299.py) were frozen at f672adea0 before either full search. The [audit](stop299.py) requires the original three-way rejection and verifies the positions separately. Its [record](stop299.json) leaves the score null.

| Search | What it minimizes | Candidates |
|---|---|---:|
| [Masked](fit299.py) | Coprime projected residual with first odd coefficient fixed to one | 21 |
| [Independent singular-value scan](census299.json) | Smallest singular value with columns normalized, no reference entry fixed | 21 |
| [Full contour](answers299.json) | Unrestricted odd residual with first coefficient fixed to one | 20 |

The first two agree on all 21 to within 2.46×10⁻¹¹. The maximum spread among available locations across the searches and resolutions is 2.53×10⁻¹¹ against a tolerance of 10⁻⁷. At r≈64.234780758 the independent singular search has a direct residual of 2.10×10⁻¹². The largest directly recomputed minimum singular value is 2.04×10⁻¹¹. The full contour search produced only 20 in-band minima before its residual cut. Relaxing that cut on the existing list cannot restore the missing candidate. No search proves spectral completeness.

In the two masked resolutions this candidate had the smallest normalized first coordinate of the retained odd vector, about 0.00811 and 0.00752. The next level at r≈64.238196420 is only 0.003416 away, the smallest spacing. The third search uses a different grid, quadrature and objective. These differences confound any causal attribution.

There is a precise reason to suspect the normalization. For a full column rank matrix M away from a root and first unit vector e, write B=MᵀM. The minimizer of ‖Mx‖ subject to eᵀx=1 is B⁻¹e/(eᵀB⁻¹e), by substitution or a Lagrange multiplier. Hence

    min ‖Mx‖ = 1 / √(eᵀ B⁻¹ e)
              = 1 / √(Σⱼ |eᵀvⱼ|² / σⱼ²).

The contour locator also divides by ‖Me‖. A tiny singular value contributes in proportion to the squared first coordinate of its right singular vector. A weak coordinate can make a dip narrow on a sampled grid. For example, M=diag(1,t) has a vanishing smallest singular value as t→0, while the constrained minimum stays one. The measured coordinates here come from the masked system, so this illustration does not prove what happened in the contour matrix. Both anchored searches could in principle suffer this problem, and one succeeded.

## What was frozen

The [plan](PLAN299.md), [forecast](budget299.json) and acquisition code were committed at 03f40f67f before searching. The public interval is 62.30 ≤ r < 64.30. Nine public parameter samples per grid, including endpoints, locate possible amplification. No inputs from a measured spectrum entered these calculations. We reused the operators and tolerance of [298](../picard_reach298/STUDY298.md). "Before a wave" concerns the new data. The instrument and question were informed by earlier studies.

The cutoff is strict. A prime passes only if the maximum error is below 10⁻⁵ over both real weights, every level and all four pairings of two masked resolutions with two full resolutions. This is one correlated panel. Failure concerns this numerical reader.

**New prediction.** The two weights are m ± g, with m=C(p), g=aW(p) and a the positive half-gap at 2+i. Worst branch error is exactly |Δm|+|Δg| for real coordinates. In each parity the reader sees a retained fit and a fresh set of equations. Let u be the vector of hidden coefficients, in branch units. An error in the fitted retained coefficients reappears in the fresh residual. With the plan's notation, its combined action on the missing modes is

    K = D H − S − D F L J.

This is why one cannot simply price the final read. For each row the [calculation](budget299.py) prices the net action of the hidden modes by |K|τ, then adds 10⁻¹⁰ times the sum of the direct and propagated row norms. τ is a divisor-count envelope. The odd calculation works in aW units, so the unknown odd normalization cancels before estimating the new scale. The absolute relative error in replacing a by â then costs up to (2+Egap)·|â/a−1|. The final forecast uses the maximum **sum at a common node and resolution**, avoiding a mix of extrema taken at different parameters.

The propagation is conditional. The anchor floor 1/16, bounded coefficients and two residual allowances are working assumptions. The residual allowance was set to the absolute singular cutoff. That equality is a modeling choice. An inverse cutoff does not determine the actual residual. No fitted errors from past or current waves were used to select it. The nine samples need not contain the true maximum. Location drift, reference error and floating-point effects have no separate certified enclosure here.

**A shared cost.** At r=63.05 and radius 27, the anchor term 2·|â/a−1| alone was budgeted at about 1.37×10⁻⁵ for every prime. It rules out all positive calls even if the direct read is perfect. For norms 29 and 101 this is the dominant term. At norm 149 the propagated fit allowance alone is about 4.64×10⁻⁴ at the worst node. These are two different sources of conservatism. The former is shared across primes, the latter varies strongly with the prime.

## Blinding and controls

The [guard](guard299.py) gives each phase a Python Lab file allowlist and probes forbidden reads. It hashes source and data inputs. It blocks ordinary Python open events in the Lab, subprocess launches and socket connects, without claiming native-level isolation. The masked search has no input data. It excludes every orbit divisible by any target norm from the fitted columns and Fourier test rows, including conjugates and multiples. Public shapes are used to project their responses out. The reader can see masked fits only and estimates every target identically. The other two searches receive neither locations nor estimates. Code reuse and common Fourier assumptions could still produce shared blind spots.

The absence of positive calls was known before acquisition. The preregistered usefulness test already failed. To avoid a vacuous control, [a recorded supplement](CONTROL299.md) required reversal motion and failures of all three controls at the two lowest prime norms. The change could only reject the trial. No thresholds were changed. An OpenCode Go DeepSeek Flash text review (two explorers, two workers and two fresh reviewers) examined anchor sensitivity and identity matching. I rejected tests requiring positive signed coefficients or fitted values at forecast time, and used a strict one-to-one location test throughout.

All acquisition guards passed and all five sealed records replayed byte for byte. The largest masked coupling was 3.00×10⁻¹². The independent audit rejected a missing, repeated, displaced and reordered candidate. Weight-level reversal, zero and cyclic comparisons, and comparisons to the radius and simpler forecasts remain **unscored** because coverage failed first. This includes the supplementary weight-level checks. No advantage can be claimed.

## Is the weak anchor intrinsic?

This is a descriptive check after the forecasts, separate from the test. No target was re-estimated. [Study 286](../one_digit/STUDY286.md) gives K=d dᵀ and W(p)=dₚ/a in a common frame with a=d₂₊ᵢ>0. For R={2+i,3+2i,4+i}, the three squares and primes all survive the mask. Under the same split-prime identities,

    Kⱼⱼ = 1 + C(j²) − C(j)²
    trace K_R = a² ‖W_R‖²
    g(p) = √(trace K_R) · W(p)/‖W_R‖.

The last product separates the total size of the retained gaps from their direction. It is invariant to a common positive rescaling of all odd coefficients. A common sign flip still exchanges the two branch labels.

The [check](trace299.py) uses six even and three odd entries per retained fit. [Across both resolutions](trace299.json), the trace identity disagreed by at most 3.45×10⁻⁸ in absolute terms. At r≈64.234780758 the first anchor is only 0.1040 while the three-coordinate length is 1.7415. Its first coordinate carries **0.357%** of the squared length. Over all 42 fits the length never fell below 1.1006. This is retrospective evidence that a weak coordinate can coexist with a large joint signal.

A future forecast could bound perturbations of the collective length and normalized direction. It would have to control the retained trace from arithmetic, handle simultaneous small gaps, and address the first-coordinate normalization in the fit itself. Rescaling a finished answer alone cannot recover lost information. This observation makes no new recovery or prospective precision claim.

## A discriminating experiment

On fresh data, compare the fixed-coordinate residual and smallest singular value on the **same** matrices at identical sample locations. Keep an independently generated reference census sealed. If changing only the objective restores candidates with weak first coordinates, that supports the proposed mechanism. If both miss the same close pairs, the next question is sampling resolution. Count unmatched candidates as a coverage outcome before considering conditional coefficient error.

## Replay

Use the repository Python with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0 and DejaVu Sans. Run from this directory with disk-backed managed Lab Scratch. The first five commands compare sealed records byte for byte. The stop audit calls the registered coverage check and requires rejection. Running verify299.py --check by itself intentionally raises “no three-way census”.

    bash ../compass_cpu.sh -O -W error guard299.py plan --check
    bash ../compass_cpu.sh -O -W error guard299.py fit --check
    bash ../compass_cpu.sh -O -W error guard299.py read --check
    bash ../compass_cpu.sh -O -W error guard299.py census --check
    bash ../compass_cpu.sh -O -W error guard299.py grade --check
    bash ../compass_cpu.sh -O -W error trace299.py --check
    bash ../compass_cpu.sh -O -W error stop299.py --check
    bash ../compass_cpu.sh -O -W error plot299.py --check

Initial wall times in seconds were 17.53 for geometry, 47.40 for masked search and reconstruction, 17.39 for reads including reversal, 38.07 for the singular search, 96.74 for the full search and reference solves and 1.41 to reject the score. Peak resident memory was 812096 KiB. Replay took 209.74 s for the five identical records plus 0.42 s for the same rejection and 1.23 s for trace, stop and chart checks. Excludes package setup, commentary, Git and text review.

Carrier: software_orbit
Geometry: combined transfer error and independent spectral coverage
Tape-native loop: replay sealed evidence and require the original location rejection
Repro: bash ../compass_cpu.sh -O -W error stop299.py --check
Hardware dependency: none
