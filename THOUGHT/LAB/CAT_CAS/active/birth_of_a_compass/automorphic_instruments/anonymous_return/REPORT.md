# Learning what a shift cannot see

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision

Research-Gate: diagnostic theory transfer, one frozen battery of anonymous functions, controls and a subsequent obstruction. No optimization.

The Compass found **11 of 11 partner channels and reflection centers**, rejected both out-of-family controls and predicted **44 of 44** withheld complex responses. Keeping the same shift law with a constant periodic remainder missed all 44. In two channels the shift law had erased exactly the difference between even and odd parity. The root of the recovered periodic polynomial restored that distinction.

![Two channels with an identical shift and opposite periodic roots](PHASE.png)

**The big picture.** The finite observations have an exact structural blind spot. Once an actual polynomial shift law and a growth bound are known globally, the entire missing periodic function has only d+1 Fourier coefficients for a degree-2d polynomial of the indicated sign. [Proof](LAW.md). Finite agreement alone leaves room for a genuine higher-level form with a different central answer, even after every sampled position and every squarefree coefficient agree. [Counterexample and sharp boundary](FORK.md).

For the occupied [Picard system](PICARD.md) the same polynomial analysis predicts a periodic factor invisible to phase alone everywhere on the critical line. At w=4.5+64.45547594040859i it gives a 45-degree phase correction. This is computed from the known completion and has yet to be observed independently.

## What was learned

The [previous reader](../gas_choice/REPORT.md) knew the functional equation and spectral center. The [Picard completion experiment](../picard_completion/REPORT.md) compared the spatial transform with the gas at a supplied step. Here the reader sees only two independently shuffled banks of raw complex values and their coordinates.

| Check | Result |
| --- | ---: |
| Partner and center within the offset menu | 11/11 |
| Rejected controls | 2/2 |
| One-step minimal shift among {1,2} | 3 holomorphic cases |
| Two-step minimal shift among {1,2} | 8 character products |
| Predicted reflected value from new input | 44/44 |
| Predicted ratio against independent factor formula | 44/44 |
| Constant periodic remainder rejected | 44/44 |
| Product conductor, after interpretation | 8/8 |
| Imaginary translation and parity paired correctly | 14/14 |
| Holomorphic weight, after interpretation | 3/3 |

[Audit](audit.json) · [inferred signatures](signatures.json) · [models](fit.json) · [predictions](prediction.json). For reflected values the maximum enclosed error divided by max(1, magnitude) was below 1.90 × 10⁻³¹ against a threshold of 10⁻¹⁴. This is high-precision numerical evidence. The 44 values use the same 11 structural cases. The baseline anchors the canonical solution at one sample. Its loss does not prove superiority to every analytic method.

## Observations and protocol

* [Plan](PLAN.md), [initial seal](frozen.sha256) and [source](emit.py). Eight products of one to three imaginary translations of primitive Dirichlet functions include complex conjugate partners. Each is computed directly by the [Hurwitz representation](https://dlmf.nist.gov/25.15#E3). Three genuine holomorphic cusp forms at weights 52, 58 and 64 use the [Mellin calculation and infinite remainder](../gas_choice/REPORT.md). Their source integral uses modular inversion, so this branch partly recovers structure used by its generator. The character sums do not explicitly use the return equation. All use python-flint. Controls remove an Euler factor or mix opposite parities. They remain arithmetic functions. Rejection only concerns the tested single polynomial and Fourier family.
* [Input seal](bank.sha256). Per channel 60 values on the first side and 70 on the other, 1,690 complex samples total. The imaginary heights and their negatives and the side assignments are supplied. Every real and imaginary component is rounded on the same absolute 10⁻⁵⁵ mesh. Costs in bits grow with magnitude. Numerical enclosures use ball arithmetic with 512-bit reader precision and inherited source enclosures. This is a demanding measurement assumption.
* [Reader](learn.py) and [reader seal](reader.sha256). The search is over 13² partner choices, b in {0,1,2}, h in {1,2}. For R=G(b−s)/F(s) use finite differences to infer a degree at most six for R(s+h)/R(s), then interpolate and check every training row. The center is b/2. The smallest successful h is kept when the partner and b are unique. The three one-step channels also admit two-step compositions. A general gamma interpolator is supplied for an arbitrary factorization of the polynomial. The residual is fitted to consecutive Fourier modes starting at zero, then −1, +1, −2, +2. No list of actual gamma factors, phases, conductors, spectral shifts, pairings or character labels is in the reader. The search grammar and analytic building blocks are substantial priors.
* [Fit seal](learned.sha256). Only after the fit does [prediction](predict.py) get four new first-side readings per channel. It evaluates its rule on these arguments and commits [forecasts](blind.sha256) before grading. The opposite readings at those arguments are absent during inference. [Interpretation](interpret.py) applies known arithmetic templates after the forecast, then [seals](interpretations.sha256) its results. [Grade](grade.py) evaluates reflected values directly and checks the ratios separately by Gauss sums or holomorphic gamma factors. Labels are known to the designer. The file guards and local digests check data flow rather than provide hostile-process isolation or external timestamps.
* The post-test [old-form construction](obstruction.py) uses the exact sampled grid of the weight-52 source and the analytic continuation of its old copies. [FormalGen](kernel.json) locked three [Lean identities](Period.lean) for parity loss, reciprocal factors and the central fork. It does not verify the complex analytic proof, arithmetic classification or interval calculations.

## Scope

Run bash replay.sh from this directory with the Lab python-flint, Pillow, Lean and FormalGen environment. The replay uses a single numerical thread and reduced priority. The sources and measurements are generated mathematical functions. No external observation, physical black-hole measurement or new Picard band was used. OpenCode review could not start because the Scratch allocator could not attribute this turn. The frozen synthetic nuisance series remains untouched.

The [Canon](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) asks which distinctions survive a change of boundary. A shift drops parity, a periodic root keeps it, and a finite sample set still cannot certify global compatibility without a restriction on hidden levels. The practical test is to change the observable in a way that exposes exactly the missing information.

Carrier: software_orbit
Geometry: recurrence on reflected ratios and its periodic ambiguity
Tape-native loop: shuffle banks, infer law, seal forecasts, compare new values and independent phase factors
Repro: bash replay.sh
Hardware dependency: none
