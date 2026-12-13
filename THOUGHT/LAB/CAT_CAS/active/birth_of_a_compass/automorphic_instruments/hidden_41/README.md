# How two measurements separate the weights at 41 and 43

**On 26 new numerical states the Compass recovered both hidden
coefficients within .01 from twelve rounded inputs.** A fixed pair
did too. Ordinary least squares on all 17 sites reached 15 of 26.
Afterwards, modelling a third unknown explained much of that gap.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

## What did the observer see?

In [Hartnoll and Yang's model](https://arxiv.org/abs/2502.02661) the
prime-oscillator partition function and the dilatation wavefunction
encode different aspects of one automorphic L-function. The weights
of the prime factors depend on the state. Given twelve of those
Hecke coefficients, can we reconstruct the next ones by asking how
the wave must transform under modular inversion?

The arithmetic observer knew the odd level-one model and the labeled
six-decimal coefficients through 37. It fitted the spectral parameter
itself. It evaluated modular inversion at 17 log heights. Each gives
one linear equation in the contributions at 41 and 43, contaminated
by omitted terms. The Compass chose two equations by minimizing a
predicted error bound for 41 without using their observed right sides.
It evaluated all 17 responses to make this choice. These are computed
equations, with no further raw observations. [Method and predictions](PROTOCOL.md)

Registration `45641e85` preceded the scan of 180 to 182. Two
collocation grids found 26 consistent candidates, with no rejected
local minima. A third grid used only each first-grid radius rounded
to six decimals to construct a comparison wave. The second grid
supplied the grading coefficients and a separate two-mesh Mellin
calculation in PARI/GP for the fourth zero. The channels share the
model and approximate spectral state. The experiment offers no
guarantee of completeness or empirical evidence about an actual
black hole.

## Registered result

[All four predictions passed](results.json). Each count uses .01.
A single equation estimates 41 and sets 43 to zero.

| Design | 41 | 43 | Both | Mean error at 41 | Mean error at 43 |
|---|---:|---:|---:|---:|---:|
| Compass pair | 26 | 26 | 26 | .00003686 | .00099808 |
| Fixed pair at −.02 and 0 | 26 | 26 | 26 | .00004498 | .00095450 |
| Largest determinant | 26 | 15 | 15 | .002956 | .010176 |
| All 17, unweighted | 26 | 15 | 15 | .001941 | .008577 |
| Best single by budget | 21 | 0 | 0 | .007528 | .632056 |
| Previous single at −.02 | 2 | 0 | 0 | .039144 | .632056 |
| Turning point | 0 | 0 | 0 | .070859 | .632056 |
| Zero fill | 0 | 0 | 0 | .897716 | .632056 |

Errors are absolute. The fixed pair had slightly lower mean error at
43. The Compass improved the 41 error on 15 of 26 states. Its worst
absolute errors were .0001062 and .002449. The raw 41 estimates fell
inside their proposed bounds in all 26 cases. All 442 site residuals
met the assumed limits. The largest ratio to a limit was .9332 or
less. The two direct meshes agreed to within 1.65e-13 and the wave
triples to within 5.29e-7 of the direct zeros.

### Identity has a blind spot

The pair, joint, inward and zero arms each matched 26/26 and passed
all independent fourth checks at .03. **Setting both hidden weights
to zero recovered neither on any of the new states.** The worst
fourth error was .008450 or less for zero fill and .000448 or less
for the chosen pair. At an exploratory .001 threshold the counts
would be 10 and 26. The width and precision of a downstream test
determine which errors it can see.

On the 469 [published states](https://zenodo.org/records/15490636)
and the 28 previous numerical states the Compass also recovered
both weights for every state. These were development cases. Across
all 523, zero fill passed all identity and fourth checks at .03 and
recovered both weights on **zero** states. The fixed pair recovered
both on 522. On catalogue state 1262 it gave .280761 for .270648
at 43. The chosen pair gave .275724. The 17-site unweighted fit
recovered both on 221. No fit flags or site violations occurred
among 8,891 readings. The .001 and per-state comparisons are
[post hoc diagnostics](diagnosis.json).

## What did we learn about placement?

[The proof](THEORY.md) gives the best uniform error for one weight
if every error in a prescribed box is possible. The selected pair
attains it. After unblinding we saw that the primary and joint
objectives always picked the same pair. There is a sufficient
condition for that coincidence.

Write a normalized equation as $m_i=s_i x+z+e_i$ with
$|e_i|\le w_i$. Suppose the pair attaining the optimal radius $R$
for $x$ has $0\le s_i<s_j$. Estimate $z$ by $m_i-s_i\hat x$.
Its error is at most $w_i+s_iR$. In the proof's two indistinguishable
states, the two active intervals touch. This forces $z$ to be
$\pm(w_i+s_iR)$. Therefore **the same pair simultaneously attains
both optimal worst-case errors**, among all estimators using all
sites. Equality of the two minimizing pairs is unnecessary when
there are ties. Opposite signs can break the conclusion.

[Lean](Joint.lean) and [FormalGen](corollary.json) checked the
rational corollary and [the original proof](Placement.lean).
The independent [decimal replay](audit.json) checked all 136
pairs per state. The lowest selected slope was above 5.06.
The box represents independent choices of bounded errors and
unrestricted unknown coefficients. Real omitted modes link site
errors. We do not claim that the box is sharp for modular waves.

## Turning the missing term into a third unknown

On the **469 published controls**, projecting the known 47 term
through the unweighted two-column fit reduced mean raw error at
43 from .01431 to .00000273 after subtraction. The term includes
the multiple at 94. This used the true weight as a diagnostic.
It explained all 280 misses at 43 to the .01 tolerance.

We then added the response to 47 as a third column and solved
for all three using the same twelve inputs. [The predictions](third.json)
were frozen at `8374bfa3` before extending the two collocation
outputs from 45 to 47. All archived first 45 values reproduced
exactly. The two grids differed by less than 1e-7 at 47.
[All 523 exploratory triples](grade47.json) were within .01 without
clipping. The maximum errors in order were .00001863, .00008500
and .009272. The closest call was candidate 17 on 180 to 182.
This additional fit came after observing errors on these panels.
Its [fresh test](../hidden_47/PROTOCOL.md) starts at 182.

## Reproduce

Use single-threaded BLAS, Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3,
mpmath 1.3.0, PARI/GP 2.17.3 and Lean 4.35.0. Run in this directory.
The score and audit use archived observations. Full replay includes
the more expensive grid, wave, fit and reference calculations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test41
python3 -B scan41.py --workers 4 --check
python3 -B readers41.py split --check
python3 -B readers41.py wave --workers 4 --check
python3 -B readers41.py reference --gp gp --workers 4 --check
python3 -B fit41.py --workers 2 --check
python3 -B nodes41.py match --check
python3 -B nodes41.py fourth --workers 2 --check
python3 -B score.py --check
python3 -B audit41.py --check
python3 -B verify.py --check
python3 -B corollary.py --check
python3 -B diagnosis.py --check
python3 -B third.py --check
python3 -B labels47.py --workers 2 --check
python3 -B grade47.py --check
```

[Local seals](FREEZE.md) record estimates and matches. The first
fourth-forecast process exited before writing a file. The retry
used two workers and the same sealed inputs. Forecasts reproduced
byte for byte. The solver fits were replayed in reverse order.
The independent audit checks all 2,092 forecast decisions. The
seven tests include a 75-digit Bessel and derivative spot check.
FormalGen checks the original two linked receipts, and the
corollary checker combines the exact two Lean sources in a single
kernel context. No numerical error estimate is a proof about the
underlying automorphic functions.

carrier: catalytic_tape
geometry: two reflection sites with different responses to the next prime
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
