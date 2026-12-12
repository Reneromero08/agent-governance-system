# Which parts of a Maass state do four zeros identify?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify transferable distinctions and detect inconsistent inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test with a supplied modular model

**Changing one summation weight let 13 primes recover all 101 states in
the 130–140 band.** The original rule recovered 87 at that budget and
100 at 19. In a separate control, exchanging the weights of nearby
states transferred all 101 four-root signatures, even though the swaps
made the modular reflection fit worse in every case. The distinction
between identifying a state and validating its inputs matters here.

## Test on a fresh band

The [protocol](PROTOCOL.md) and input packets were fixed in 408ab2e6.
The [predictions](predictions.json), [first-three decisions](matches.json)
and separately computed [reference roots](references.json) were recorded
in bf1d3198 before scoring. The hypothesis was full coverage at 16 with
a reduction of at least fivefold in the largest first-three error.

The [public release](https://doi.org/10.5281/zenodo.15490636) supplies
101 odd level-one forms with $130\le r<140$. The wave reconstruction
uses only each rounded spectral seed and the modular model. The prime
calculation gets the consecutive prefix of labeled Hecke coefficients
and estimates its own $r$ by reflection with the same ±144 window. Each
pair of weightings shares the same fitted $r$, Hecke recurrence to
index 512, and root scan. The key change is the auxiliary Gaussian
$G_A(z)=\exp((z/A)^2)$ in the approximate functional equation.
[Farmer and Ryan](https://arxiv.org/abs/1211.4181) explain how varying
auxiliary functions can help with limited coefficients.

All counts below have denominator 101. The first three positive
sign-changing roots must give a unique pair in both directions within
0.03 per coordinate. The fourth must then agree within 0.03 with a
separate direct Mellin computation. The true-label fourth column also
scores states that failed identification. The two maxima compare the
prime predictions with the direct zeros on true labels.

| Primes | A | Identities | True-label fourth | End to end | Max error 1–3 | Max error 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 90 | 96 | 87 | .063765 | .054679 |
| 13 | 4 | 101 | 101 | 101 | .011245 | .009903 |
| 16 | 2 | 99 | 100 | 99 | .031734 | .055514 |
| 16 | 4 | 101 | 101 | 101 | .000592 | .000996 |
| 19 | 2 | 100 | 100 | 100 | .042408 | .043265 |
| 19 | 4 | 101 | 101 | 101 | .000392 | .000401 |

The worst first-three error decreased **53.6-fold at 16**. No wrong
pair passed the cutoff among 10,100 alternatives in any of the six
comparisons. Thirteen was the smallest budget tested on this band.
The results give upper bounds on sufficient budgets for this instrument.

- The 1,537-point wave reconstruction agreed with the direct first three
  roots to within $9.14\times10^{-7}$ throughout, passing the .001 gate.
  The two PARI/GP meshes differed by at most $5.13\times10^{-16}$ on the
  panel. The largest discrepancy against four published benchmark cases
  was $4.70\times10^{-14}$ or less. Extending the $G_4$ root quadrature
  from ±18 to ±36 moved no recorded zero by more than $1.5\times10^{-8}$.
- These checks concern numerical agreement. The methods share a catalogue
  and mathematical assumptions. The zeros are numerical sign changes.
  No completeness proof, physical observation or statistically
  independent data source is implied.
- At 16, the preset warning rule flagged **1169 and 1195** by disagreement
  greater than .03 between $G_2$ and $G_4$ on the first three roots.
  They were the only two $G_2$ first-three failures. Ranking by the
  highest fitted $r$ or smallest gap among the first three predicted
  zeros gave zero hits at the same two-alert budget. Only two positives
  were available. Two approximations can also share a bias.
  [All rows and checks](results.json)

## Why a staircase appeared

For the first $k$ primes let $q=p_{k+1}$ be the first missing index.
The Hecke recurrence fills the other indices whose factors are known.
As $r$ grows, more terms contribute at the same low zero ordinate $t$.
For fixed contour variable $z$, the leading Stirling approximation
to the ratio of the two shifted gamma factors, including the power of
$\pi$, gives the scale $X=\sqrt{r^2-t^2}/(2\pi)\approx r/(2\pi)$
when $|t|\ll r$. See [Harcos on the conductor and the length of the
sum](https://arxiv.org/abs/math/0111312). The large-$t$ limit in
[Hartnoll and Yang, §5](https://arxiv.org/html/2502.02661v2#S5)
has a different ordering of scales.

Substituting $(X/n)^z$ into the Gaussian contour integral gives a useful
leading estimate for the weight at index $n$,

$$
V_A(n)\simeq \tfrac12\operatorname{erfc}
          \left(\tfrac A2\log(n/X)\right).
$$

At $r=135$ and $k=16$, the leading weight on the first missing term
$q=59$ drops from .07657 to .00214. The exact gamma factors are used
in the experiment. This approximation explains the direction of the
change. It does not bound the total omitted contribution or determine
a minimum budget.

Across the nine earlier bands from 40–50 through 120–130, one documented
passing $G_2$ budget per band gave $2\pi q/r_{\rm mid}$ between 3.00 and
3.90, with median 3.47. This is descriptive. The old panels used different
wave resolutions and windows, and 100–110 used recovered inputs.
A [retrospective replay](history.json) kept the archived fitted parameters
and confirmation wave readings across the last six bands. Each original
arithmetic root reproduced within $1.1\times10^{-9}$.

| Band | Prefix | Original end to end | Sharper end to end |
|---|---:|---:|---:|
| 70–80 | 10 | 49/52 | 52/52 |
| 80–90 | 12 | 59/62 | 62/62 |
| 90–100 | 14 | 68/69 | 69/69 |
| 100–110 | 16 | 81/81 | 81/81 |
| 110–120 | 15 | 84/85 | 85/85 |
| 120–130 | 16 | 94/96 | 96/96 |
| Total | | 435/445 | 445/445 |

### Why a state can fail again after adding a prime

Omitted terms have signs and phases. Removing one can reduce cancellation
among the rest. Near a simple zero, a small residual in the function
can produce a large shift if the slope is small. For $Z_2(\hat t)=0$
and an additive correction $\Delta Z$, the first-order prediction is
$\hat t-t_{\rm true}\approx\Delta Z(\hat t)/Z_2'(\hat t)$.
This is the [Newton correction](https://dlmf.nist.gov/3.8).
For state 1169, the original third-root error went from −.03173 at
16 to −.04241 at 19, while the fourth moved from +.02758 to +.04327.

The following [explanation](explanation.json) uses withheld data *after*
scoring. At each of the 303 original first-three roots at 16, I summed
the actual contributions of all previously omitted indices up to 256.
Dividing this sum by the measured slope gave the right direction for
303/303 errors and a signed correlation of .99894. The first omitted
term alone gave 209/303 directions and .432 correlation. At the same
points $G_4$ reduced the median absolute omitted contribution by 52.5
times. The correlation is a consistency check on the mechanism using
the fuller catalogue. The two-alert test above used no withheld terms.

## What follows the prime weights?

These [exploratory exchanges](exchange.json) came after the registered
test. They keep the original 16-prime fitted $r$ for each recipient and
rerun the $G_4$ readout. For the nearby exchange, sort by fitted $r$,
swap adjacent pairs and rotate the final three. For the distant exchange,
rotate the sorted panel by 50. Reassign labels only for the separate
donor score. The hybrids need not be genuine Maass forms.

| Coefficients at fixed recipient $r$ | Median distance in $r$ | Recipient passes | Donor identities | Donor passes |
|---|---:|---:|---:|---:|
| Original | 0 | 101 | — | — |
| All coefficients at primes set to 1 | — | 0 | — | — |
| Rotate weights by one prime within each row | — | 0 | — | — |
| Exchange nearby rows | .0812 | 0 | 101 | 101 |
| Exchange distant rows | 4.8818 | 0 | 10 | 0 |

All nearby signatures followed their donor, yet the normalized squared
reflection defect was at least 444 times the donor's own fitted value
in every case. In 100 of 101 hybrids it exceeded the largest genuine
fitted defect. This is an in-sample fit diagnostic. The original $r$
was optimized for that defect, so the comparison is descriptive.
A fixed tolerance can admit a convincing local signature while a
separate model constraint detects inconsistent inputs.

## Physical scope

In [Hartnoll and Yang, equations 53–54](https://arxiv.org/html/2502.02661v2#S4.SS3),
critical-line zeros are nodes of one state's dilatation amplitude in a
semiclassical model near a spacelike singularity. The authors qualify
the absorption analogy. A node in one state does not remove a possible
dilatation eigenvalue from the theory. The common prime labels acquire
state-specific Hecke weights. A finite product of reciprocal local
polynomials cannot produce zeros at regular finite arguments. We use
a supplied functional equation to estimate the continued function.
The finite packet alone does not specify a unique analytic continuation
without assumptions about the family.

The [uniform prime register](https://arxiv.org/abs/2005.02422) is a
different quantum state. Its amplitudes describe primality of integers.
This experiment concerns the weighted Maass state, with no evidence
about physical black-hole interiors or a quantum register implementation.

## Replay

Use Python 3 with NumPy and SciPy. Set OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Run from this directory.

    python3 -B probe.py match --check
    python3 -B probe.py score --check
    python3 -B history_check.py --check
    python3 -B exchange.py --check
    python3 -B explain.py --check

To recompute expensive parts from the committed inputs, run the following.
The direct reference requires PARI/GP 2.17.3. Exact byte comparisons
can depend on numerical library versions.

    python3 -B panel.py wave --check
    python3 -B smoothing.py --check
    python3 -B panel.py reference --gp /path/to/gp --check

carrier: catalytic_tape
geometry: identification by low zeros and consistency by modular reflection
tape-native loop: borrow, disturb, read, restore, verify, compare
repro: python3 -B probe.py score --check
hardware dependency: none
