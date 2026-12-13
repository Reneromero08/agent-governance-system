# The test on 192–194

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**One full wide search recovered all 26 registered candidates.
The selective search recovered 25, with more total work.**
Two rejections during catalogue construction led to a separate
test of four additional states. The registered denominator stays at
26. See [the instrument description](README.md) for the
12-input, 3-output design, the numerical references and the
distinction between the modular model and a physical singularity.

## Registered experiment

The [plan](JOINT.md) was frozen at `0b13e8b4`, the [actions](t192_choices.json)
at `502d4790`, the [predictions](t192_predictions.json) at `aa9adf0f`
and the [pairings](t192_matches.json) at `18225c66`. The
[score](t192_results.json) at `53433e70` uses all admitted
candidates. The first grid found 28 minima. The two grids
disagreed on two, discussed below. The remaining 26 agree on
312 of 312 coarse cells and on all 312 refined cells.

End to end means all three hidden weights within .01, a correct
reciprocal match by the first three zeros at .03, and an
independent fourth zero within .001. Each extra digit is one
of ten subintervals of an input. A full search from 8 through
194 uses a narrow (±192) or wide (±224) integration window.
Every full search includes a wide local correction of at most
.01 in the spectral parameter. These widths are unrelated to
the prime budget.

| Method | Full searches | Within .003 at 47 | Match at .03 and fourth at .001 | End to end |
|---|---:|---:|---:|---:|
| Original narrow search | 26 | 4/26 | 6/26 | 4/26 |
| Restart on residual | 47 | 25/26 | 26/26 | 25/26 |
| Restart on residual or Hecke violation | 47 | 25/26 | 26/26 | 25/26 |
| One wide search | 26 | 26/26 | 26/26 | 26/26 |
| Both checks and one extra digit at 2 | 94 | 25/26 | 26/26 | 25/26 |
| Both checks and one adaptive digit | 94 | 25/26 | 26/26 | 25/26 |

The original matched seven identities. Six passed the tighter
fourth check and all seven passed .03. Each buyer paid for 26
digits and repeated the whole search on revised packets. The
adaptive buyer also ran 624 local probes. It selected 2, 3,
5 and 13 on 17, 4, 4 and 1 packets. Against always choosing 2,
it won six cases, lost three and tied seventeen in absolute
error at 47. Always choosing 2 had lower mean squared error
(.002169 versus .002186). One large miss dominated both losses.

The [two direct meshes](t192_direct.json) agreed within
$6.58\times10^{-10}$ and the separately computed comparison
wave agreed with the reference within $2.10\times10^{-6}$.
The [integer audit](counts192.py) covered 4,136 cells, 895
positive zeros and 87 distinct finite waves. Six had no positive
zero on $(0,12]$. Seven had one to three. After seeing the
partial counts we extended the verifier to check every available
bracket on these seven waves. The predicates for a match and a
fourth stayed fixed. A missing fourth always fails. [Corruption
tests](test_counts192.py) cover all three short lengths.
The count proof concerns the stored finite sums. Numerical
quadrature and completeness of the true spectrum remain open.

### The failed prediction

The original estimates missed 22 states at .01. The classical
Hecke bound caught 20 even allowing .01 around each prediction.
All 20 also tripped the residual threshold, which caught 21.
There were no extra flags. This leaves the marginal gain of
adding Hecke **untested** here. The [earlier replay](t190_hecke.json)
had one case only the Hecke check caught.

State 3 slipped past both guards. Its narrow search chose
192.4714179341. The reference was 192.4608449487, just beyond
the reach of a move capped at .01. The local correction went
.00999999978 toward that value. Its squared defect
$8.835\times10^{-7}$ was under the threshold of $10^{-6}$.
Its estimate at 47 was a plausible 1.639395. The reference
was 1.401734. Both the identity and fourth check passed.
The full wide search gave 1.401293. Its largest error at 47
across the whole band was .001982 or less.

### What the boundary tells the observer

A minimum attained at the search boundary does not establish
that the optimum lies within the window. A [retrospective
audit](boundary.json) looked at the original wide local
corrections on 24, 30, 29, 28, 26 and 4 distinct candidates
from 184 through 194, including the supplementary four below.
Count the step as saturated within $10^{-8}$ of .01.

| Diagnostic | Detected among 41 misses | Flags among 100 successes |
|---|---:|---:|
| Hecke violation | 34 | 0 |
| Residual above $10^{-6}$ | 39 | 0 |
| Saturated local step | 12 | 0 |
| Hecke or residual | 40 | 0 |
| Hecke or saturation | 41 | 0 |

The last row also holds with the [buffered bound](margin.json).
In the seven saturated cases with admissible coefficients,
[one more local correction](boundary192.py) centered on the
previous answer fixed five. The two remaining misses hit the
boundary again. This check was designed after observing the
failure and needs prospective testing.

### Cost of searching twice

For a narrow sweep of cost $N$, a wide sweep of cost $W$ and
a restart fraction $f$, the two-stage cost $N+fW$ beats $W$
only when $N/W<1-f$, if sweep costs are constant and additive.
Here $1-f=5/26$. The narrow window uses 3,073 ordinates and
the wide one 3,585 per trial. Both use 745 grid points and 9
sites. The joint strategy requires 1,040,502,015 products on
the initial grids. Going wide immediately needs 624,973,050.
This ratio of 1.665 counts the site matrix products, excluding
minimum refinements, common factors, local correction and
wave work. It is no estimate of elapsed time.

## The two rejected minima

The first and second grids both found tiny residuals, yet
returned different values inside a scan step of .0025.
[The follow-up](NEIGHBORS.md) at `14647c69` specified two
windows at 100 times the density. The [finer scan](x192_catalogue.json)
found two candidates in each window, and both grids now agreed
within $2.0\times10^{-13}$ in parameter and $4.82\times10^{-9}$
in coefficients. Each pair differed by over 2.75 in at least
one coefficient. All 48 new input cells and subcells agreed.

| Pair | Spectral gap | Maximum difference in first three wave zeros |
|---|---:|---:|
| 27 and 28 | .000854019 | 1.242989003 |
| 29 and 30 | .000189364 | .775405967 |
| 1 and 9, closest wave triples | .846559855 | .068885300 |

The [stability calculation](STABILITY.md) gives the first
possible change to any existing match under independent errors
in reported zeros. For the joint reader the expanded set
tolerates moves of .014974451 in every coordinate. One more
tick of $10^{-9}$ can make the distance gate reject a pair.
The nearest-rival comparison takes .017221167 to break.
Both constructed witnesses have positive ordered triples.

### A different way to find candidates

The [matrix search](MATRIX.md), specified at `53433e70`, searched
all 800 intervals using two independent projections without any
catalogue locations. It can propose several solutions in one
interval. The [sealed lists](pencil.json) at `3269da2f` had
66 and 68 proposals. On each grid, 30 were duplicate proposals.
Six and eight respectively failed the interpolated residual
screen. Both grids kept 30 candidates after checking the
unprojected equations.

[Comparison](pencil_comparison.json) recovered the same 30,
with two candidates each in cells 39 and 144 (indexed from
zero). The largest difference in parameter from the earlier
searches was below $7.4\times10^{-13}$. This checks the
candidate generator on a known band using the same physical
equations and collocation grids. No exhaustive claim follows.


## The four additions

The supplementary [decisions](x192_choices.json) were saved at
`a3d57988`, [forecasts](x192_predictions.json) at `41d20807`
and the [new graph](x192_matches.json) at `18225c66`. This time
each new triple competed with all the earlier ones. The
[comparison](x192_extension.json) found **no lost identities**
for any method. Two independent [direct integrations](x192_direct.json)
on the new cases reproduced in reverse order. Across 30 states
the meshes agreed to within $6.58\times10^{-10}$ and the comparison
triples were within .000052 of the direct reference.

| Method | Added, end to end | All, match at .03 and fourth at .001 | All, end to end |
|---|---:|---:|---:|
| Original | 0/4 | 7/30 | 4/30 |
| Residual | 4/4 | 30/30 | 29/30 |
| Residual or Hecke | 4/4 | 30/30 | 29/30 |
| One wide search | 4/4 | 30/30 | 30/30 |
| One digit at 2 | 4/4 | 30/30 | 29/30 |
| One adaptive digit | 4/4 | 30/30 | 29/30 |

The [expanded score](x192_results.json) still records a failed
overall prediction for the combined detector. The miss on state
3 persists. The integer count checks now cover 1,045 positive
zeros on 4,819 cells in 101 distinct finite reconstructions.

## One search with a moving window

On this **known panel**, [a bound on the gamma tail](MOVING.md)
at `69300fa7` suggested spending fewer samples at low trial
parameters. For each $r\ge 8$ use a global integration half-width
$T=\lceil 8r\rceil/8+30$. Keep the final local correction at
±224. The bound on each unweighted real component of the
discrete sum is $7\times10^{-17}\sum_n |c_n|n^{-5/2}$.
It concerns truncation of a discrete lattice in exact arithmetic.
The error in the continuous integral, the effect of rounding
and the choice between competing minima still need separate
checks.

The [predictions](moving_predictions.json) at `7837a4e9`
preceded [matching](moving_matches.json) at `a1b00812`.
[All 30 passed](moving_results.json) end to end, including the
four additions. The largest absolute error was .001982 or less
at 47 and below .000001285 on the independent fourth. Against
the wide search, 24 final parameters and triples of raw weights
were unchanged. The maximum shifts were $1.502\times10^{-9}$
in parameter and $3.364\times10^{-6}$ at 47, rounded up.

| Site-frequency products | Fixed width at the same trials | Moving width | Saved |
|---|---:|---:|---:|
| Initial grid | 721,122,750 | 421,811,550 | 41.506% |
| All 40,017 global evaluations | 1,291,148,505 | 755,214,867 | 41.508% |

The initial saving exceeded the predicted 35%. This comparison
counts products at the trial points the moving search actually
visited. It excludes the local correction, wave checks and
other costs. Elapsed time can change by a different fraction.

The [real-axis prime budget](PRIME_BUDGET.md) addresses another
question. A worst-case guarantee on the gas partition function
under independent coefficient intervals has its own optimal
query order. It supplies no lower bound on the cost of
identification within a finite modular catalogue.

## Reproduction

Use the [same environment](README.md#evidence-and-reproduction)
from this directory. The score commands can check the saved
records without rerunning the integrations. To recompute each
stage for byte comparison, use the following sequence. The two
direct stages require PARI/GP. The stability and prime budget
checks require Lean and FormalGen.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v test_choice test_joint test_counts192
python3 -B reference192.py scan --workers 2 --check
python3 -B joint192.py --workers 2 --check
python3 -B forecast192.py reply --workers 2 --check
python3 -B forecast192.py fit --workers 2 --check
python3 -B reference192.py wave --workers 2 --check
python3 -B forecast192.py match --workers 2 --check
python3 -B forecast192.py fourth --workers 2 --check
python3 -B reference192.py direct --gp "$PARI_GP" --workers 2 --check
python3 -B score192.py --check
python3 -B neighbors192.py extend --workers 2 --check
python3 -B append192.py choose --workers 2 --check
python3 -B append192.py reply --workers 2 --check
python3 -B append192.py fit --workers 2 --check
python3 -B append192.py wave --workers 2 --check
python3 -B append192.py match --workers 2 --check
python3 -B append192.py fourth --workers 2 --check
python3 -B append192.py direct --gp "$PARI_GP" --workers 2 --check
python3 -B append192.py score --workers 2 --check
python3 -B append192.py report --workers 2 --check
python3 -B boundary192.py --workers 2 --check
python3 -B stability192.py --check
python3 -B moving192.py fit --workers 2 --check
python3 -B moving192.py match --workers 2 --check
python3 -B moving192.py fourth --workers 2 --check
python3 -B score_moving.py --check
python3 -B pencil192.py generate --workers 1 --check
python3 -B compare_pencil.py --check
python3 -B budget192.py --check
python3 -B reply192.py --check
```

carrier: catalytic_tape
geometry: coefficient feasibility, rank and reciprocal wave matches
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B score192.py --check
hardware dependency: none
