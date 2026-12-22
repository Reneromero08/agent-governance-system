# Study 296. A missing prime from global automorphy

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry

Research-Gate: diagnostic fixed identity, failed intervention, stop. No optimization or second attempt.

**All 15 numerical predictions matched. The preregistered study failed its control.** The spatial calculation recovered both relative branch weights of 30 + 11i from an odd expansion with no fitted multiple of that prime. The worst discrepancy from the separately solved even wave was 2.071 × 10⁻¹⁰ against 10⁻⁵. Dropping the zero residue changed nothing at either resolution. The [score](score296.json) records false. There was no replacement control on this band.

![Branches and error by candidate](MISSING296.png)

## What was withheld

[Plan](PLAN296.md) at fb0311677. [Forecast](forecast296.json), [centers](centers296.json), and both grade interfaces at d141c0b68 before answer generation. Two superscripts in source comments were converted to ASCII before sealing. The syntax tree was compared, and only the source digest changed in the forecast file.

The [search](forecast296.py) started from 56.20 ≤ r < 58.20, with no supplied level list. Every one of the 15 interior minima passed both refinements. The centers ran from 56.2617485800 to 58.0803267682. These are numerical candidates. A finite scan can miss levels and does not prove their existence.

The Gaussian prime p=30+11i and its conjugate have norm 1021. Norms multiply, so any nonzero multiple in any unit or reflection orbit has norm at least 1021. The locator and the two odd fits had 224, 243 and 304 modes with maximum norms 625, 676 and 841. The omission precedes the search. This is an out-of-basis test. It does not establish how to remove a low prime embedded inside a necessary basis. The public p determines the measurement addresses.

## The invariant

Write the simultaneous eigenwaves as E ± d_a W, where E is even, W odd, W(a)=1, a=2+i and d_a>0 fixes the otherwise arbitrary global branch swap. The eigenvalues at q are m_q ± d_q. Subtract the two equations for the [normalized spatial Hecke action, equation 141](https://arxiv.org/pdf/2507.08788#page=33).

    T_q W = m_q W + (d_q/d_a) E
    odd(T_q W) = m_q W
    even(T_q W) = (d_q/d_a) even(T_a W)

**The same even spatial pattern must reappear for each prime, up to one scalar.** This is a consequence of the paired model. A change of normalization of the latent even wave cancels in the ratio. The low odd anchor obeys m_a=W(a²)/2 and d_a²=W(a³)+2−3m_a². No new law was learned. Without the global relation, arbitrary replacement of a pair of local weights leaves all formal multiplicative coefficients coprime to that pair unchanged. That counterexample makes no assertion about existence of two corresponding global forms.

For q=p,a the reader folds the high image (qz, |q|h) and all low images ((z+b)/q, h/|q|) into the fundamental domain. It sums the field and divides by |q|. Six sites and their conjugates yield the two slopes. At each resolution the reader evaluates 12 × (1022 + 6) operator images plus six base values, and 12 × 1021 unfolded low images for the null. The two resolutions also change the test height. The largest scaled spatial residual was 4.88 × 10⁻¹².

## Where the information came from

On the unfolded truncated field the p sum over translations is zero in exact arithmetic. Each nonzero included mode restricts to a nontrivial character of the residue group. The script checks both signs and coordinate orders modulo 1021. The remaining high image is zero at the solver's radial cutoff. The largest computed null amplitude was 2.08 × 10⁻¹³. Folding invokes the global automorphic equations at points where the unfolded truncation is inadequate. In this model those equations extend a low expansion to a much richer field. No independent spatial observations were injected.

Only the newly computed centers went to the [even reader](even296.py). It solved cosine expansions at radii 27 and 30 with no Hecke constraints, projected p, pa and p conjugate(a) outside both bases, and obtained d_a²=C(a²)+1−C(a)². The difference of the last two projected products is 2d_p d_a. This grades the orientation relative to a. The readers share r, the group, numerical conventions and a paired interpretation. A precise r may itself identify the wave. This experiment cannot separate information carried by the low amplitudes from information carried by the inferred r combined with automorphy.

| Frozen check | Passing levels | Worst absolute error |
|---|---:|---:|
| Both weights, all resolution pairs | 15/15 | 2.071 × 10⁻¹⁰ |
| All five outputs together | 15/15 | 2.071 × 10⁻¹⁰ |
| Direct odd Fourier projection after seal | 15/15 | 2.140 × 10⁻¹⁰ |
| Omit residue zero | 15/15 | 2.071 × 10⁻¹⁰ |
| Next candidate's forecast | 0/15 | 3.635 |
| Zero estimate | 0/15 | 1.903 |

The [direct comparator](direct296.py) also folds the odd wave. It projects W(p), W(pa) and W(p conjugate(a)) at the higher fit resolution after sealing. It ties on success count. The three even projections and two branch weights are correlated. The worst case at r≈56.49774 has an even resolution spread of about 1.60 × 10⁻¹⁰. Agreement to more digits than the numerical reader resolves has no special significance.

## Why the control failed

[Diagnosis](diagnose296.py) after grading. For b=0 the low image inverts once to height |p|h/(|z|²+h²). Its minimum over the frozen sites was 22.518. The smallest odd frequency is 2π√5, so every radial argument was at least 316.37. The kernel sets all arguments above 120 to zero. Thus all 30 action arrays were identical with and without that residue. This says nothing about exact vanishing in an infinite wave. The intended perturbation never reached the reader. A prospective control needs a demonstrably nonzero effect on the actual instrument before it can test necessity. No conclusion about necessity of the complete coset sum follows.

At s=1/2+i, z=1021^(−s), the derived product over the two conjugate factors is 1/[(1−x₊z+z²)(1−x₋z+z²)]. The cross-reader discrepancy was at most 1.33 × 10⁻¹¹. This is a transformation of the same weights. There is no evaluation of the infinite Euler product or independent critical-line validation.


## A necessary check for future deletion controls

The cutoff failure generalizes before any spectrum is known. Let B be the maximum of h + |z|²/h over all sites and heights. With the same odd sector and radial cutoff, for a Gaussian prime q where z/q needs no translation, |q| > B implies that one inversion takes the zero-residue image to height at least |q|/B > 1. All available modes vanish numerically whenever

    N(q) > [120 B / (2π√5)]².

Here B = 1.41899160 and the right side is 146.89006. Thus **every prime of norm at least 147** at these sites has the same dead zero residue. At that size |z/q| < 1/2 everywhere on this panel. The conclusion concerns this numerical cutoff, regardless of the particular Hecke weights. Passing the reverse inequality alone cannot guarantee a live perturbation, since further cancellations can occur.

## Replay and cost

In this directory use the repository Python with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0, DejaVu fonts and managed disk Scratch. Run each line with the shared single-thread launcher. The first two lines regenerate the sealed numerical outputs in memory with Python file-access checks. Ordinary standalone equivalents are forecast296.py and even296.py with --check.

    bash ../compass_cpu.sh -O -W error guard296.py forecast --check
    bash ../compass_cpu.sh -O -W error guard296.py even --check
    bash ../compass_cpu.sh -O -W error direct296.py --check
    bash ../compass_cpu.sh -O -W error verify296.py --check
    bash ../compass_cpu.sh -O -W error diagnose296.py --check
    bash ../compass_cpu.sh -O -W error chart296.py --check

The [guard](guard296.py) replayed both sides in separate processes. The first audit exposed an unused legacy import chain reaching node_guard. For replay the guard blocks that chain, empties the legacy seed tuple, substitutes raising stubs for unused calls and checks a forbidden open fails on each side. The forecast matched both digests in memory with no Lab data reads beyond the plan and Python source. The even side matched its digest with only the centers and source. This checks Python open events under the Lab directory on replay. It is not an OS sandbox or a contemporaneous trace of acquisition. Guarded replay took 80.00 and 19.03 s, followed by 25.16 s for the comparator and 0.12 s to rescore.

Acquisition and forecasting took 70.26 s wall, peak 719636 KiB. Even grading took 20.82 s and the separate direct comparator 24.87 s including re-solving the odd wave at the higher resolution. Scoring took 0.11 s. These are local costs under load, without setup, Git or review. No speed comparison. DeepSeek Flash text review highlighted the shared sign convention. The initial scalar cosine analogy was discarded. C is the mean of two multiplicative branches.

Carrier: software_orbit
Geometry: spatial Hecke action on a reflection doublet
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh verify296.py --check
Hardware dependency: none
