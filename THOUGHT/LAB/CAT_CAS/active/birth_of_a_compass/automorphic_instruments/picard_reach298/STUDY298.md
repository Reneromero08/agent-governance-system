# Study 298. Which missing primes can the wave reveal?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error overlap298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy

Research-Gate: diagnostic prospective transfer of fixed geometry thresholds. Single panel, no tuning or promotion.

**The registered evaluation stopped.** Each independent search found 21 numerical candidates. Only 20 matched. The masked search alone located r≈61.168151861. The full search alone located r≈61.866180746. Neither candidate has a counterpart within 1e−7 on the other side. There is no valid whole-band score. We preserved both lists and did not reseed, retune or run another grid.

On the **20 shared levels only**, geometry classified 14 of 15 primes correctly, tied with the elementary radius rule. It overpromised at 13+2i (norm 173). Four matched levels already refute the forecast of universal recovery there, regardless of what happened at the unpaired locations. The no-false-positive condition therefore cannot be rescued by simply filling the missing entries.

![Post-trial diagnostics, restricted to the 20 shared levels](REACH298.png)

## Forecast before the first wave

The [protocol](PLAN298.md) at 3aec170c0 fixed the addresses, reader, criteria, comparators and controls. The [forecast](labels298.json) at 422ccd7f8 preceded both searches. It predicted success on every level at Gaussian prime norms **29, 101, 137, 149 and 173** and at least one failure at **197, 229, 257, 293, 337, 373, 401, 449, 509 and 541**. The odd and even labels coincided. The radius rule predicted exactly the same split. The rule testing each response column separately also accepted 197. These facts were visible before any wave was computed.

Each prime is represented by p = a + bi with a > b > 0. All 15 were hidden together. Every orbit with norm divisible by any of the 15 prime norms was excluded from both fitted variables and Fourier test rows. At radius 29 this removed 60 odd and 61 even modes. This includes all multiples, conjugates and unit rotations. Public basis functions are allowed, observed amplitudes are withheld.

## The geometric question

[Study 297](../picard_hole297/STUDY297.md) recovered three specific coordinates despite loss of rank. This test asks whether the fixed geometry predicts success or failure on new data. For an omitted vector u and retained wave x, testing automorphy against retained frequencies gives A x = H u. The columns of H express how each omitted basis function appears after folding. The mask removes their sampled span before the spectral search. This uses no estimates of u.

For a unit selector s and the truncated inverse H⁺ define d = s H⁺. Suppose the residual b equals H u + e, where e collects numerical and truncation errors. Then

    |d b − s u| ≤ max_entry |d H − s| · ‖u‖₁ + ‖d‖₂ · ‖e‖₂.

The first term measures the part of the desired coordinate the reader discards or confuses with others. The second measures error amplification. The two bounds add. Neither the missing amplitudes nor the realized residual error is known in advance. The decision is a forecast, not a certificate.

[Preflight](pre298.py) uses only nine public spectral parameters, the catalogue of addresses and folded [geometry](geometry298.py). No eigenvectors, discovered levels, automorphy residual fits or target values enter. At both radii and all nine nodes it requires selector error below 1e-6 and inverse-row norm below 1e4 with absolute SVD cutoff 1e-10. The sign convention fixes d_a positive at the anchor a = 2+i. The two relative branch weights are C(p) ± d_a W(p). A pair is forecast yes only if both parity tests say yes. The primary score compares the pair itself, allowing this rule to fail even if one individual coordinate is correctly classified.

## Separation and evidence

* The [guard](guard298.py) is active on both acquisition and replay. Every stage tries to read its forbidden result files and must be denied. Each records its permitted Lab inputs and hashes. Outputs are serialized before opening their paths. The guard checks Python file-open events in the Lab, not every possible native or operating-system access.
* The [masked locator](fit298.py) has no Lab data files. It finds its own odd candidates on 60.30 ≤ r < 62.30 and solves both parities. The [reader](read298.py) receives only [masked fits](waves298.json) as data, with no labels. Every target uses the same estimator on the same three fresh heights, including every predicted failure. All [numeric estimates](values298.json) and reversed-row results are sealed together.
* The [grader](grade298.py) has no Lab data files. It runs the ordinary unmasked sine locator with an independent contour implementation, then two full odd and two full even solves. No fitted centers or masked coefficients cross. The reader derives the anchor gap from the even coefficient at a². The grader uses odd coefficients at a² and a³. Both use the same arithmetic and parity conventions.
* The [scorer](verify298.py) compares the ordered lists and both resolution pairs. A reference mismatch, failed numerical gate or unreported missing candidate invalidates the assessment. The primary unit is the prime. Repeated levels within a prime and the 15 primes themselves share data. No independent-trials interpretation is assumed.

The controls keep the dual rows fixed and reverse the residual within heights, assign the next candidate cyclically, or predict zero. Reversing both the residual and the reader would simply rename the equations. Before search, the smallest diagonal response change on forecast positives was 0.633. The [Compass board](../../../../../_refactor/handoffs/COMPASS-20261222023557.md) flagged that simple rules may transfer as well as more elaborate ones. The turning-point baseline uses |p| ≤ 61.30√2/(2π), comparing the minimum folded-height radial argument with the middle of the band. The independent-column rule ignores confusion with other hidden slots. A fitted radius prefix is descriptive hindsight only.

## Stopped score and separate diagnostic

The 315 masked estimates were sealed at a90ca9b22 before [reference acquisition](answers298.json). The original [verifier](verify298.py) fails closed at the registered location test with “reference or fit”. The largest ordered mismatch was 0.22733. The maximum numerical reference discrepancy was 2.41 × 10⁻¹⁰, and the largest fitted coupling of a projected-out template was 2.81 × 10⁻¹². The issue was candidate identity. Neither search certifies spectral completeness. This trial cannot distinguish a missed minimum from a spurious one. A discrepancy in either direction invalidates grading by row index.

[Overlap audit](overlap298.py) rechecks that exact rejection first, then pairs only locations agreeing within 1e-7 across all resolutions using the existing records. It requires unique matches in both directions. The [diagnostic file](overlap298.json) records a null registered score and the unmatched centers. The worst difference on the 20 matches is 7.54 × 10⁻¹³. All 300 shared prime-level tests remain, including predicted misses. Only 20 shared levels are used for every number below. This selection may favor more easily resolved levels.

| Norm | Odd W passed | Even C passed | Both weights passed | Worst pair error |
|---|---:|---:|---:|---:|
| 29 | 20 | 20 | 20 | 4.08 × 10⁻⁹ |
| 101 | 20 | 20 | 20 | 1.55 × 10⁻⁸ |
| 137 | 20 | 20 | 20 | 8.76 × 10⁻⁷ |
| 149 | 20 | 20 | 20 | 4.85 × 10⁻⁶ |
| 173 | 13 | 20 | 16 | 4.44 × 10⁻⁵ |
| 197 | 0 | 16 | 0 | 3.75 × 10⁻⁴ |
| Each of the nine higher norms | 0 | 0 | 0 | See figure |

The absolute tolerance is 1e-5. The pair rule requires both weights accurate on every level across all resolution combinations. The odd label matched 14/15 primes, even 15/15, and the conjunction 14/15. For pairs the separate-column baseline matched 13/15, reversed labels 6/15, always yes 4/15, and always no 11/15. A hindsight radius cut after 149 would match all 15. That cut used outcomes and is ineligible as a forecast. The predeclared radius rule, which accepted 173, tied the full geometry. No advantage is established.

Every reversed residual, zero pair and next-level control missed every shared prime-level test. The cyclic shift here is defined on the overlap. Reversal changed the predicted pair by at least 0.2158 in max norm on forecast positives at each resolution. Without the projection, zero-filling missing coordinates left relative residuals above 0.106 on the masked fits. Controls were live.

## Why the pair threshold changes

Write the two weights as m ± g with m = C(p) and g = d_a W(p). Since the weights are real, there is an exact identity for each comparison.

    max(|Δm + Δg|, |Δm − Δg|) = |Δm| + |Δg|.

The target error budget is a diamond in the mean and gap coordinates. Independently thresholding W and C gives a different region. The conversion from W to g depends on the wave through the anchor. [Direct decomposition](parts298.py) checks the identity to 1e-12 for every shared case and records the worst resolution pairing in [parts298.json](parts298.json).

At norm 173 the gap term accounted for at least 97.7% of the worst pair error on each of the four misses. At r≈62.246483365 both component checks passed, yet the pair missed at 1.00121 × 10⁻⁵. At r≈61.549456383 the odd error was 4.68 × 10⁻⁵ but the pair passed at 9.99561 × 10⁻⁶. Even dropping the borderline miss would leave three clear counterexamples. At norm 197 the odd channel failed everywhere while the even channel worked 16 times. A joint forecast needs a bound on the converted gap and mean together.

These results concern this fixed finite reader and its precision. Failure here is not a proof that no automorphic method can recover those local factors. A next prospective study should separate candidate coverage from coefficient accuracy using a fixed independent location census, then test a bound on the sum above on fresh cases. The individual weights were predicted using supplied equations. There is no infinite-product validation.

## Replay

In this folder use the repository Python, NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0, DejaVu fonts and managed disk Scratch. The first four commands reproduce the four sealed outputs. The overlap audit explicitly requires the registered rejection and checks the remaining gates separately. To see the original failing check directly, run verify298.py --check with the same launcher.

    bash ../compass_cpu.sh -O -W error guard298.py plan --check
    bash ../compass_cpu.sh -O -W error guard298.py fit --check
    bash ../compass_cpu.sh -O -W error guard298.py read --check
    bash ../compass_cpu.sh -O -W error guard298.py grade --check
    bash ../compass_cpu.sh -O -W error overlap298.py --check
    bash ../compass_cpu.sh -O -W error parts298.py --check
    bash ../compass_cpu.sh -O -W error plot298.py --check

Initial single-thread wall costs were 7.52 s for public geometry, 40.21 s for masked search and fits, 21.05 s for unconditional reads and reversal, and 82.09 s for unrestricted reference acquisition. The registered check stopped after 1.78 s. The overlap audit, decomposition and plot used about 1.73 s combined. Peak reported memory was 810460 KiB during reference acquisition. Times exclude setup, review, Git, replay and initial import fixes. The OpenCode Go DeepSeek Flash text reviews stressed unconditional reads and separate scoring of misses. The proposed product of the two geometric thresholds was rejected in favor of the additive error bound.

Carrier: software_orbit
Geometry: annihilating projections and coprime Fourier equations
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh -O -W error overlap298.py --check
Hardware dependency: none
